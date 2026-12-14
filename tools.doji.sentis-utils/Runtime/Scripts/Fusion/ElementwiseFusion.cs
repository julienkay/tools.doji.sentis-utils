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
            var fused = Plan(model, inputShapes, options);
            if (fused.Count == 0) {
                return 0;
            }
            Replace(model, fused);
            return fused.Count;
        }

        /// <summary>The fused layers for the groups of <paramref name="model"/>. The model is not changed.</summary>
        internal static List<FusedElementwise> Plan(Model model, IReadOnlyDictionary<string, TensorShape> inputShapes, FusionOptions options) {
            options ??= DefaultOptions();
            options.MaxInputs = Math.Min(options.MaxInputs, FusedArgs.MaxInputs);
            options.MaxOutputs = Math.Min(options.MaxOutputs, FusedArgs.MaxOutputs);
            options.NormEpilogue = false;
            options.Accept = (layer, sizes) => FusedProgram.Supports(layer, sizes);
            var plan = FusionGrouping.Plan(model, inputShapes, options);
            var constants = model.constants.ToDictionary(c => c.index);
            float? ScalarConstant(int tensor) {
                if (!constants.TryGetValue(tensor, out var c) || c.dataType != DataType.Float || c.shape.length != 1 || c.array.Array == null) {
                    return null;
                }
                return c.AsSpan<float>()[0];
            }
            var result = new List<FusedElementwise>();
            foreach (var group in plan.Groups) {
                FusedProgram program;
                FusedGraph graph;
                try {
                    program = FusedGraph.Build(group.Layers, group.Outputs, ScalarConstant, out graph, group.Reduction);
                } catch (NotSupportedException) {
                    continue;
                }
                if (program.InputCount > FusedArgs.MaxInputs || group.Outputs.Count > FusedArgs.MaxOutputs || program.Outputs.Count == 0) {
                    continue;
                }
                result.Add(new FusedElementwise(group.Layers.ToArray(), program, graph, group.Inputs, group.Outputs.ToArray()));
            }
            return result;
        }

        /// <summary>
        /// Puts each fused layer in place of its sublayers and sorts the layers so each runs after the producers of
        /// its inputs. Among the layers that are ready, the one earliest in the old order runs first.
        /// </summary>
        private static void Replace(Model model, List<FusedElementwise> fused) {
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
                    replaced.Add(sub);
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
