using System;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;

namespace Doji.AI.Fusion {

    /// <summary>
    /// Replaces groups of elementwise and layout layers of a model, optionally closed by a row reduction, with one
    /// <c>FusedElementwise</c> layer each: phases 2 to 4 of the fusion compiler. The layer runs a kernel generated in the Editor when one is registered
    /// for it, and its original layers otherwise.
    /// </summary>
    /// <remarks>
    /// Elementwise layers on floats join (see <c>FusedOp</c>), and layout layers on floats (Reshape, Flatten, Squeeze,
    /// Unsqueeze, Identity, Transpose, MoveDim, Slice, Narrow, Select, Split, Expand, Concat of two or three tensors),
    /// which become index math in the kernel (see <c>FusedIndexing</c>). A group may end with one reduction over the
    /// last axis: ReduceSum, ReduceMean, Softmax, RMSNormalization or LayerNormalization. Inputs may broadcast. A model with fused layers cannot be saved with <c>ModelWriter</c>. Run it before a worker is created.
    /// </remarks>
    public static class ElementwiseFusion {

        /// <summary>The grouping options of the rewrite: the limits of a kernel's buffers.</summary>
        public static FusionOptions DefaultOptions() => new() {
            MaxInputs = FusedArgs.MaxInputs,
            MaxOutputs = FusedArgs.MaxOutputs,
        };

        /// <summary>
        /// Replaces each group of two or more elementwise and layout layers of <paramref name="model"/> with one fused layer.
        /// </summary>
        /// <param name="model">The model to change.</param>
        /// <param name="inputShapes">Concrete input shapes by name, if the model has dynamic ones. Without them, a layer
        /// joins a group only where shape inference proves that it does not broadcast its input.</param>
        /// <param name="options">The grouping limits, or null for <see cref="DefaultOptions"/>.</param>
        /// <returns>The number of fused layers added.</returns>
        public static int Apply(Model model, IReadOnlyDictionary<string, TensorShape> inputShapes = null, FusionOptions options = null) {
            var fused = Plan(model, inputShapes, options, out var keep, out var throughs);
            if (fused.Count == 0) {
                return 0;
            }
            UseShapeThrough(model, throughs);
            Replace(model, fused, keep);
            return fused.Count;
        }

        /// <summary>
        /// The groups that the last <see cref="Apply"/> found and left unfused, by reason and layer types, with their
        /// number. For finding what a model loses.
        /// </summary>
        public static IReadOnlyDictionary<string, int> LastSkipped => s_Skipped;

        private static Dictionary<string, int> s_Skipped = new();

        private static void Skip(Dictionary<string, int> skipped, string reason, FusionGroup group) {
            string key = $"{reason}: {string.Join(", ", group.Layers.Select(l => l.GetType().Name).Distinct())}";
            skipped.TryGetValue(key, out int n);
            skipped[key] = n + 1;
        }

        /// <summary>The fused layers for the groups of <paramref name="model"/>. The model is not changed.</summary>
        internal static List<FusedElementwise> Plan(Model model, IReadOnlyDictionary<string, TensorShape> inputShapes, FusionOptions options) =>
            Plan(model, inputShapes, options, out _, out _);

        /// <param name="keep">The layers of the groups that stay in the model as they are, because a part of their
        /// group was left unfused and a layer outside reads what they compute.</param>
        private static List<FusedElementwise> Plan(Model model, IReadOnlyDictionary<string, TensorShape> inputShapes, FusionOptions options,
            out HashSet<Layer> keep, out IReadOnlyDictionary<Layer, ShapeThrough> throughs) {
            options ??= DefaultOptions();
            options.MaxInputs = Math.Min(options.MaxInputs, FusedArgs.MaxInputs);
            options.MaxOutputs = Math.Min(options.MaxOutputs, FusedArgs.MaxOutputs);
            options.NormEpilogue = true;
            options.ShapeThrough = true;
            options.Accept = (layer, sizes) => FusedProgram.Supports(layer, sizes);
            var plan = FusionGrouping.Plan(model, inputShapes, options);
            throughs = plan.ShapeThroughs;
            var constants = model.constants.ToDictionary(c => c.index);
            float? ScalarConstant(int tensor) {
                if (!constants.TryGetValue(tensor, out var c) || c.dataType != DataType.Float || c.shape.length != 1 || c.array.Array == null) {
                    return null;
                }
                return c.AsSpan<float>()[0];
            }
            var result = new List<FusedElementwise>();
            var skipped = new Dictionary<string, int>();
            keep = new HashSet<Layer>();
            var sizes = plan.Sizes;
            TensorShape? ShapeOf(int t) => sizes.TryGetShape(t, out var shape) ? shape : null;
            int[] IntsOf(int t) => sizes.TryGetInts(t, out var values) ? values : null;
            foreach (var whole in plan.Groups) {
                var written = new HashSet<int>();
                foreach (var group in Split(whole, sizes)) {
                    if (group.Layers.Count < 2 && !(group.Layers.Count == 1 && FusedProgram.FusesAlone(group.Layers[0]))) {
                        continue;
                    }
                    FusedProgram program;
                    FusedGraph graph;
                    try {
                        program = FusedGraph.Build(group.Layers, group.Outputs, ScalarConstant, out graph, group.Reduction);
                    } catch (NotSupportedException e) {
                        Skip(skipped, e.Message, group);
                        continue;
                    }
                    if (program.InputCount > FusedArgs.MaxInputs || group.Outputs.Count > FusedArgs.MaxOutputs || program.Outputs.Count == 0) {
                        Skip(skipped, $"{program.InputCount} reads, {group.Outputs.Count} outputs", group);
                        continue;
                    }
                    // With every shape known, plan the launch now: a group whose index math fails would run its
                    // layers at every run.
                    if (group.Inputs.All(t => ShapeOf(t) != null) &&
                        !FusedIndexing.TryPlan(program, graph, group.Layers, ShapeOf, IntsOf, out _) && FusedIndexing.Failure != null &&
                        group.Layers.SelectMany(l => l.inputs.Where((t, slot) => t >= 0 && l.IsInputCPURead(slot))).All(t => IntsOf(t) != null)) {
                        Skip(skipped, FusedIndexing.Failure, group);
                        continue;
                    }
                    written.UnionWith(group.Outputs);
                    result.Add(new FusedElementwise(group.Layers.ToArray(), program, graph, group.Inputs, group.Outputs.ToArray()));
                }
                KeepUnwritten(whole, written, keep);
            }
            s_Skipped = skipped;
            return result;
        }

        /// <summary>
        /// Splits a group whose outputs have different shapes into one group per shape: a kernel writes each output at
        /// each position of one index space. Each part holds the layers its outputs need, and recomputes the layers
        /// it shares with another part, except an output of another part, which it reads. Groups with a reduction, or
        /// whose output shapes are not all known, are not split.
        /// </summary>
        private static List<FusionGroup> Split(FusionGroup group, TensorSizes sizes) {
            var whole = new List<FusionGroup> { group };
            if (group.Reduction != null || group.Outputs.Count < 2) {
                return whole;
            }
            var classes = new List<(TensorShape shape, List<int> outputs)>();
            foreach (int t in group.Outputs) {
                if (!sizes.TryGetShape(t, out var shape)) {
                    return whole;
                }
                int c = classes.FindIndex(k => k.shape == shape);
                if (c < 0) {
                    classes.Add((shape, new List<int> { t }));
                } else {
                    classes[c].outputs.Add(t);
                }
            }
            if (classes.Count < 2) {
                return whole;
            }
            var producer = new Dictionary<int, Layer>();
            foreach (var layer in group.Layers) {
                foreach (int t in layer.outputs) {
                    if (t >= 0) {
                        producer[t] = layer;
                    }
                }
            }
            var order = group.Layers.Select((l, i) => (l, i)).ToDictionary(p => p.l, p => p.i);
            var parts = new List<FusionGroup>();
            var reads = new List<HashSet<int>>();
            foreach (var (_, outputs) in classes) {
                var mine = new HashSet<int>(outputs);
                var layers = new HashSet<Layer>();
                var inputs = new List<int>();
                var stack = new Stack<int>(outputs);
                while (stack.Count > 0) {
                    int t = stack.Pop();
                    if (!producer.TryGetValue(t, out var layer) || !mine.Contains(t) && group.Outputs.Contains(t)) {
                        if (!inputs.Contains(t)) {
                            inputs.Add(t);
                        }
                        continue;
                    }
                    if (!layers.Add(layer)) {
                        continue;
                    }
                    for (int slot = 0; slot < layer.inputs.Length; slot++) {
                        int input = layer.inputs[slot];
                        if (input < 0) {
                            continue;
                        }
                        if (layer.IsInputCPURead(slot)) {
                            if (!inputs.Contains(input)) {
                                inputs.Add(input);
                            }
                            continue;
                        }
                        stack.Push(input);
                    }
                }
                parts.Add(new FusionGroup {
                    Layers = layers.OrderBy(l => order[l]).ToList(),
                    Inputs = inputs,
                    Outputs = outputs,
                    Signature = FusionGrouping.Signature(layers),
                });
                reads.Add(new HashSet<int>(inputs));
            }
            // Parts that read each other's outputs both ways would make a cycle.
            for (int a = 0; a < parts.Count; a++) {
                for (int b = a + 1; b < parts.Count; b++) {
                    if (parts[b].Outputs.Any(reads[a].Contains) && parts[a].Outputs.Any(reads[b].Contains)) {
                        return whole;
                    }
                }
            }
            return parts;
        }

        /// <summary>
        /// Adds to <paramref name="keep"/> the layers of <paramref name="group"/> that compute an output no fused part
        /// writes, and the layers those need.
        /// </summary>
        private static void KeepUnwritten(FusionGroup group, HashSet<int> written, HashSet<Layer> keep) {
            var producer = new Dictionary<int, Layer>();
            foreach (var layer in group.Layers) {
                foreach (int t in layer.outputs) {
                    if (t >= 0) {
                        producer[t] = layer;
                    }
                }
            }
            var stack = new Stack<int>(group.Outputs.Where(t => !written.Contains(t)));
            while (stack.Count > 0) {
                int t = stack.Pop();
                if (written.Contains(t) || !producer.TryGetValue(t, out var layer) || !keep.Add(layer)) {
                    continue;
                }
                foreach (int input in layer.inputs) {
                    if (input >= 0) {
                        stack.Push(input);
                    }
                }
            }
        }

        /// <summary>
        /// Puts each fused layer in place of its sublayers and sorts the layers so each runs after the producers of
        /// its inputs. Among the layers that are ready, the one earliest in the old order runs first.
        /// </summary>
        /// <summary>
        /// Replaces each Shape layer that the plan let read the shapes of earlier tensors with its
        /// <see cref="ShapeThrough"/>. All of them: a group may need the Shape layer's output before the Shape layer's
        /// input exists.
        /// </summary>
        private static void UseShapeThrough(Model model, IReadOnlyDictionary<Layer, ShapeThrough> throughs) {
            if (throughs == null || throughs.Count == 0) {
                return;
            }
            for (int i = 0; i < model.layers.Count; i++) {
                if (model.layers[i] is Unity.InferenceEngine.Layers.Shape shape && throughs.TryGetValue(shape, out var through)) {
                    model.layers[i] = through;
                }
            }
        }

        private static void Replace(Model model, List<FusedElementwise> fused, HashSet<Layer> keep) {
            // The groups hold layers unwrapped from ZeroCopyView, as the grouping sees them: match the model's layers
            // by the layer they wrap.
            var order = new Dictionary<Layer, int>();
            for (int i = 0; i < model.layers.Count; i++) {
                order[Unity.InferenceEngine.Layers.ZeroCopyView.Unwrap(model.layers[i])] = i;
            }
            var replaced = new HashSet<Layer>();
            var nodes = new List<(Layer layer, int key)>();
            foreach (var f in fused) {
                int first = int.MaxValue;
                foreach (var sub in f.sublayers) {
                    if (!keep.Contains(sub)) {
                        replaced.Add(sub);
                    }
                    first = Math.Min(first, order[sub]);
                }
                nodes.Add((f, first));
            }
            for (int i = 0; i < model.layers.Count; i++) {
                if (!replaced.Contains(Unity.InferenceEngine.Layers.ZeroCopyView.Unwrap(model.layers[i]))) {
                    nodes.Add((model.layers[i], i));
                }
            }
            // Kahn's algorithm with a priority on the old position.
            var producer = new Dictionary<int, int>();
            for (int n = 0; n < nodes.Count; n++) {
                foreach (int t in nodes[n].layer.outputs) {
                    if (t >= 0) {
                        producer[t] = n;
                    }
                }
            }
            var waiting = new int[nodes.Count];
            var dependents = new List<int>[nodes.Count];
            for (int n = 0; n < nodes.Count; n++) {
                foreach (int t in nodes[n].layer.inputs.Distinct()) {
                    if (t >= 0 && producer.TryGetValue(t, out int p) && p != n) {
                        waiting[n]++;
                        (dependents[p] ??= new List<int>()).Add(n);
                    }
                }
            }
            var ready = new SortedSet<(int key, int node)>();
            for (int n = 0; n < nodes.Count; n++) {
                if (waiting[n] == 0) {
                    ready.Add((nodes[n].key, n));
                }
            }
            var layers = new List<Layer>(nodes.Count);
            while (ready.Count > 0) {
                var next = ready.Min;
                ready.Remove(next);
                layers.Add(nodes[next.node].layer);
                if (dependents[next.node] == null) {
                    continue;
                }
                foreach (int d in dependents[next.node]) {
                    if (--waiting[d] == 0) {
                        ready.Add((nodes[d].key, d));
                    }
                }
            }
            if (layers.Count != nodes.Count) {
                throw new InvalidOperationException("ElementwiseFusion made a cycle in the model's layers.");
            }
            model.layers.Clear();
            model.layers.AddRange(layers);
        }
    }
}
