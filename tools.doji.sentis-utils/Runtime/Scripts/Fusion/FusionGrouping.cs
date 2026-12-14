using System;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;
using L = Unity.InferenceEngine.Layers;

namespace Doji.AI.Fusion {

    /// <summary>The limits of <see cref="FusionGrouping.Plan"/>.</summary>
    public sealed class FusionOptions {

        /// <summary>
        /// The most distinct input tensors of one group: each one is a buffer that the kernel binds.
        /// </summary>
        public int MaxInputs { get; set; } = 16;

        /// <summary>
        /// The most work a group may repeat, in simple operations per value it writes. A value is computed again when
        /// two readers in the group read it at different positions, or in each pass of a closing reduction. A merge
        /// that goes over this is refused, as XLA refuses to duplicate a producer too often.
        /// </summary>
        public double RecomputeBudget { get; set; } = 8;

        /// <summary>
        /// Also fuse elementwise layers after a closing row normalization (Softmax, RMSNormalization,
        /// LayerNormalization), as the hand-fused <c>GatedAddRMSNorm</c> applies the scale and shift after its norm.
        /// The plan's base rule (false) ends a group at its reduction.
        /// </summary>
        public bool NormEpilogue { get; set; }

        /// <summary>
        /// Lets a Shape layer read the shape of a tensor a group computes without splitting the group there: the
        /// rewrite replaces it with a <c>ShapeThrough</c> layer that computes the shape from the group's inputs. The
        /// plan's base rule (false) treats the Shape layer as a reader of the tensor.
        /// </summary>
        public bool ShapeThrough { get; set; }

        /// <summary>
        /// The most distinct tensors one group may write. A kernel binds each as a writable buffer, and Direct3D 11
        /// allows 8 of them.
        /// </summary>
        public int MaxOutputs { get; set; } = int.MaxValue;

        /// <summary>
        /// Which elementwise, layout and reduction layers may join a group; the others count as opaque. Null accepts
        /// all. A graph rewrite sets it to the layers its kernels can run.
        /// </summary>
        internal Func<Layer, TensorSizes, bool> Accept { get; set; }
    }

    /// <summary>
    /// One group of layers that a generated kernel would run as one: connected elementwise and layout layers, and at
    /// most one closing reduction over the last axis.
    /// </summary>
    public sealed class FusionGroup {

        /// <summary>The layers, in the order of the model.</summary>
        public IReadOnlyList<Layer> Layers { get; internal set; }

        /// <summary>The closing reduction, or null.</summary>
        public Layer Reduction { get; internal set; }

        /// <summary>The tensors the group reads that it does not compute: model inputs, constants, other layers' outputs.</summary>
        public IReadOnlyList<int> Inputs { get; internal set; }

        /// <summary>
        /// The tensors the group writes: model outputs, tensors that a layer outside the group reads, and tensors no
        /// layer reads. More than one makes a multi-output kernel.
        /// </summary>
        public IReadOnlyList<int> Outputs { get; internal set; }

        /// <summary>The bytes that the layers of the group read and write when each runs alone.</summary>
        public long BytesUnfused { get; internal set; }

        /// <summary>The bytes that the group reads and writes as one kernel: its inputs once, its outputs once.</summary>
        public long BytesFused { get; internal set; }

        /// <summary>The layer types of the group, sorted by name, with a count where a type repeats: "Add, Mul x2, Reshape".</summary>
        public string Signature { get; internal set; }

        public override string ToString() => $"{Layers.Count} layers ({Signature}), {Inputs.Count} in, {Outputs.Count} out";
    }

    /// <summary>The groups of a model and the class of each layer.</summary>
    public sealed class FusionPlan {

        /// <summary>Every layer of the model, unwrapped from <c>ZeroCopyView</c>, in order.</summary>
        public IReadOnlyList<Layer> Layers { get; internal set; }

        /// <summary>The class of each layer of <see cref="Layers"/>.</summary>
        public IReadOnlyList<OpClass> Classes { get; internal set; }

        /// <summary>
        /// The groups of two or more layers. A fusible layer that is in none of them stays one kernel of its own.
        /// </summary>
        public IReadOnlyList<FusionGroup> Groups { get; internal set; }

        /// <summary>The bytes each layer of <see cref="Layers"/> reads and writes when it runs alone.</summary>
        public IReadOnlyList<long> LayerBytes { get; internal set; }

        /// <summary>The number of tensors whose shape inference gave no concrete shape. Their bytes count as 0.</summary>
        public int UnknownShapes { get; internal set; }

        /// <summary>The shapes that shape inference found, for the rewrite.</summary>
        internal TensorSizes Sizes { get; set; }

        /// <summary>
        /// With <see cref="FusionOptions.ShapeThrough"/>: the Shape layers that the plan treated as readers of the
        /// tensors their shapes come from, and the layer that replaces each one.
        /// </summary>
        internal IReadOnlyDictionary<Layer, ShapeThrough> ShapeThroughs { get; set; }

        /// <summary>The group that holds <paramref name="layer"/>, or null.</summary>
        public FusionGroup GroupOf(Layer layer) {
            layer = Unity.InferenceEngine.Layers.ZeroCopyView.Unwrap(layer);
            return Groups.FirstOrDefault(g => g.Layers.Contains(layer));
        }
    }

    /// <summary>
    /// Finds the groups of layers of a model that one generated kernel could run: phase 1 of the fusion compiler,
    /// which only counts and estimates, and changes nothing.
    /// </summary>
    /// <remarks>
    /// <para>The rules, after TVM and XLA:</para>
    /// <list type="bullet">
    /// <item>Elementwise and layout layers (<see cref="OpClass"/>) join the group of the layer that produces their
    /// input, along data inputs only (not the shape inputs that a layer reads on the CPU).</item>
    /// <item>A reduction over the last axis (Reduce* with axes {-1}, Softmax and LogSoftmax on the last axis,
    /// RMSNormalization, LayerNormalization) can close a group: it joins the group of its data input. A group holds
    /// at most one. With <see cref="FusionOptions.NormEpilogue"/>, elementwise layers of the same size after a row
    /// normalization join too.</item>
    /// <item>A broadcast edge is not merged: an elementwise layer or an Expand whose output is larger than the input
    /// would compute the small producer once per output value. The small tensor stays its own group.</item>
    /// <item>A merge is refused if it would make a cycle (a path out of the group and back in), if the group would
    /// read more than <see cref="FusionOptions.MaxInputs"/> tensors, if the bytes moved would grow, or if the
    /// repeated work would pass <see cref="FusionOptions.RecomputeBudget"/>.</item>
    /// <item>A tensor that a layer outside the group reads is an extra output of the group.</item>
    /// </list>
    /// <para>Bytes are estimates: each layer alone reads each data input once and writes each output once; a group
    /// reads each of its inputs once (broadcast inputs from cache) and writes each output once.</para>
    /// </remarks>
    public static class FusionGrouping {

        /// <summary>
        /// Groups the layers of <paramref name="model"/>. The model is not changed.
        /// </summary>
        /// <param name="model">The model, with <c>ZeroCopyView</c> layers or without.</param>
        /// <param name="inputShapes">The concrete shape of each input by name, for the bytes; inputs not named keep
        /// the model's shape.</param>
        /// <param name="options">The limits, or null for the defaults.</param>
        public static FusionPlan Plan(Model model, IReadOnlyDictionary<string, TensorShape> inputShapes = null, FusionOptions options = null) {
            return new Planner(model, inputShapes, options ?? new FusionOptions()).Run();
        }

        private sealed class Planner {

            private readonly FusionOptions _options;
            private readonly TensorSizes _sizes;
            private readonly GraphIndex _graph;
            private readonly Layer[] _layers;
            private readonly Dictionary<Layer, int> _position = new();
            private readonly OpClass[] _class;
            private readonly int[][] _dataInputs;
            /// <summary>The data readers of each tensor: layer position and input slot.</summary>
            private readonly Dictionary<int, List<(int node, int slot)>> _readers = new();
            /// <summary>Every layer that reads each tensor, shape and CPU reads included: the order a fused layer must keep.</summary>
            private readonly Dictionary<int, List<int>> _dependents = new();
            /// <summary>The Shape layers that read the shapes of earlier tensors instead of their input, by position.</summary>
            private readonly Dictionary<int, ShapeThrough> _shapeThroughs = new();
            private readonly Dictionary<int, int> _producer = new();

            /// <summary>The group of each layer: a representative layer position (union-find).</summary>
            private readonly int[] _parent;
            private readonly Dictionary<int, List<int>> _members = new();
            /// <summary>The closing reduction of each group, by representative; -1 for none.</summary>
            private readonly Dictionary<int, int> _reduction = new();
            /// <summary>Layers after the closing reduction of their group (its epilogue).</summary>
            private readonly HashSet<int> _epilogue = new();

            public Planner(Model model, IReadOnlyDictionary<string, TensorShape> inputShapes, FusionOptions options) {
                _options = options;
                _sizes = new TensorSizes(model, inputShapes);
                _graph = new GraphIndex(model);
                _layers = model.layers.Select(Unity.InferenceEngine.Layers.ZeroCopyView.Unwrap).ToArray();
                _class = new OpClass[_layers.Length];
                _dataInputs = new int[_layers.Length][];
                _parent = new int[_layers.Length];
                for (int i = 0; i < _layers.Length; i++) {
                    _position[_layers[i]] = i;
                    _parent[i] = i;
                    _members[i] = new List<int> { i };
                    _reduction[i] = -1;
                    foreach (int output in _layers[i].outputs) {
                        if (output >= 0) {
                            _producer[output] = i;
                        }
                    }
                }
                if (options.ShapeThrough) {
                    for (int i = 0; i < _layers.Length; i++) {
                        if (_layers[i] is L.Shape shape) {
                            var through = Doji.AI.Fusion.ShapeThrough.TryCreate(shape, t => _producer.TryGetValue(t, out int p) ? _layers[p] : null,
                                l => _position[l], t => _sizes.TryGetShape(t, out var s) ? s : null, t => _sizes.TryGetInts(t, out var v) ? v : null);
                            if (through != null) {
                                _shapeThroughs[i] = through;
                            }
                        }
                    }
                }
                for (int i = 0; i < _layers.Length; i++) {
                    var layer = _layers[i];
                    var inputs = new List<int>();
                    if (_shapeThroughs.TryGetValue(i, out var replacement)) {
                        // The Shape layer depends on the tensors its shape comes from, not on its input.
                        foreach (int tensor in replacement.inputs) {
                            if (!_dependents.TryGetValue(tensor, out var all)) {
                                _dependents[tensor] = all = new List<int>();
                            }
                            all.Add(i);
                        }
                        _dataInputs[i] = Array.Empty<int>();
                        continue;
                    }
                    for (int slot = 0; slot < layer.inputs.Length; slot++) {
                        int tensor = layer.inputs[slot];
                        if (tensor >= 0) {
                            if (!_dependents.TryGetValue(tensor, out var all)) {
                                _dependents[tensor] = all = new List<int>();
                            }
                            all.Add(i);
                        }
                        if (tensor < 0 || layer.IsInputCPURead(slot) || layer.IsInputNoDataDependency(slot)) {
                            continue;
                        }
                        inputs.Add(tensor);
                        if (!_readers.TryGetValue(tensor, out var list)) {
                            _readers[tensor] = list = new List<(int, int)>();
                        }
                        list.Add((i, slot));
                    }
                    _dataInputs[i] = inputs.Distinct().ToArray();
                }
                Classify();
                for (int i = 0; i < _layers.Length; i++) {
                    if (_class[i] == OpClass.Reduction && IsClosingReduction(i)) {
                        _reduction[i] = i;
                    }
                }
            }

            /// <summary>
            /// Sets <see cref="_class"/>: the class of each layer, and <see cref="OpClass.ShapeComputation"/> for a
            /// layer whose outputs only CPU reads (shape inputs) or other shape computations read.
            /// </summary>
            private void Classify() {
                var shapeTensor = new HashSet<int>();
                for (int i = _layers.Length - 1; i >= 0; i--) {
                    var layer = _layers[i];
                    _class[i] = OpClasses.Classify(layer);
                    if (_class[i] is OpClass.Elementwise or OpClass.Layout or OpClass.Reduction && _options.Accept != null &&
                        !_options.Accept(layer, _sizes)) {
                        _class[i] = OpClass.Opaque;
                    }
                    bool allShape = layer.outputs.Length > 0;
                    foreach (int output in layer.outputs) {
                        allShape &= output >= 0 && IsShapeTensor(output, shapeTensor);
                    }
                    if (_class[i] == OpClass.ShapeComputation || allShape) {
                        _class[i] = OpClass.ShapeComputation;
                        foreach (int output in layer.outputs) {
                            if (output >= 0) {
                                shapeTensor.Add(output);
                            }
                        }
                    }
                }
            }

            private bool IsShapeTensor(int tensor, HashSet<int> shapeTensor) {
                if (_graph.IsOutput(tensor)) {
                    return false;
                }
                var readers = _graph.Readers(tensor);
                if (readers.Count == 0) {
                    return false;
                }
                foreach (var (reader, slot) in readers) {
                    bool cpu = reader.IsInputCPURead(slot) || reader.IsInputNoDataDependency(slot);
                    bool shapeReader = reader.outputs.Length > 0 && reader.outputs.All(o => o >= 0 && shapeTensor.Contains(o));
                    if (!cpu && !shapeReader) {
                        return false;
                    }
                }
                return true;
            }

            public FusionPlan Run() {
                for (int c = 0; c < _layers.Length; c++) {
                    var cls = _class[c];
                    if (cls is not (OpClass.Elementwise or OpClass.Layout or OpClass.Reduction)) {
                        continue;
                    }
                    if (cls == OpClass.Reduction && _reduction[c] != c) {
                        continue;
                    }
                    foreach (int tensor in _dataInputs[c]) {
                        if (_producer.TryGetValue(tensor, out int p)) {
                            TryMerge(p, c, tensor);
                        }
                    }
                }
                return BuildPlan();
            }

            private int Find(int i) {
                while (_parent[i] != i) {
                    _parent[i] = _parent[_parent[i]];
                    i = _parent[i];
                }
                return i;
            }

            private bool Fusible(int node) => _class[node] is OpClass.Elementwise or OpClass.Layout;

            /// <summary>Whether the reduction at <paramref name="node"/> reduces over the last axis only.</summary>
            private bool IsClosingReduction(int node) {
                var layer = _layers[node];
                if (!FusedProgram.TryGetReduction(layer, out _, out _)) {
                    return false;
                }
                switch (layer) {
                    case L.RMSNormalization or L.LayerNormalization:
                        return true;
                    case L.InstanceNormalization:
                        return _sizes.Rank(layer.inputs[0]) >= 3; // a row per channel: axes 2 and on
                    case L.Softmax softmax:
                        return IsLastAxis(softmax.axis, layer.inputs[0]);
                    case L.LogSoftmax logSoftmax:
                        return IsLastAxis(logSoftmax.axis, layer.inputs[0]);
                }
                if (!OpClasses.IsReduce(layer) || layer.inputs.Length < 2 || !_sizes.TryGetInts(layer.inputs[1], out var axes)) {
                    return false;
                }
                // Any set of axes: the kernel walks the reduced axes innermost, so each output value is one row.
                int rank = _sizes.Rank(layer.inputs[0]);
                return axes.Length >= 1 && rank > 0 && axes.All(a => a >= -rank && a < rank) &&
                    axes.Select(a => a < 0 ? a + rank : a).Distinct().Count() == axes.Length;
            }

            private bool IsLastAxis(int axis, int tensor) {
                int rank = _sizes.Rank(tensor);
                return axis == -1 || rank > 0 && axis == rank - 1;
            }

            private long OutputElements(int node) {
                long sum = 0;
                foreach (int output in _layers[node].outputs) {
                    long n = _sizes.Elements(output);
                    if (n < 0) {
                        return -1;
                    }
                    sum += n;
                }
                return sum;
            }

            /// <summary>
            /// Merges the group of producer <paramref name="p"/> with the group of consumer <paramref name="c"/>,
            /// which reads <paramref name="tensor"/> of <paramref name="p"/>, if the rules allow it.
            /// </summary>
            private void TryMerge(int p, int c, int tensor) {
                int gp = Find(p), gc = Find(c);
                if (gp == gc) {
                    return;
                }
                // The producer is fusible, or it is the closing reduction of its group (an epilogue edge).
                bool producerIsReduction = _class[p] == OpClass.Reduction;
                if (!Fusible(p) && !(producerIsReduction && _reduction[gp] == p)) {
                    return;
                }
                long n = _sizes.Elements(tensor), nOut = OutputElements(c);
                var consumer = _layers[c];
                bool known = n >= 0 && nOut >= 0;
                // With dynamic shapes, an elementwise layer still joins when its input has the same shape as its
                // output for any input shapes: no broadcast.
                if (!known && !(_class[c] == OpClass.Elementwise && consumer.outputs.Length == 1 && _sizes.SameShape(tensor, consumer.outputs[0]))) {
                    return;
                }

                if (!GatherEdgeOk(p, c, tensor)) {
                    return;
                }

                // The consumer's side of the edge.
                if (_class[c] == OpClass.Reduction) {
                    // A closing reduction joins the group of its data input 0 only; the scale and bias stay inputs.
                    if (consumer.inputs[0] != tensor || _reduction[gp] >= 0 || _reduction[gc] >= 0 && _reduction[gc] != c) {
                        return;
                    }
                } else if (_class[c] == OpClass.Elementwise) {
                    if (known && n != nOut) {
                        return; // broadcast: the producer would run once per output value
                    }
                } else if (OpClasses.Replicates(consumer) && n < nOut) {
                    return;
                }

                // Epilogue: the consumer reads the reduction or a layer after it.
                bool epilogue = (_reduction[gp] >= 0 && (_reduction[gp] == p || _epilogue.Contains(p)));
                if (epilogue) {
                    int r = _reduction[gp];
                    bool joins = _class[c] == OpClass.Elementwise || _class[c] == OpClass.Layout && OpClasses.KeepsOrder(consumer);
                    if (!known || !_options.NormEpilogue || !OpClasses.IsRowNormalization(_layers[r]) || !joins ||
                        n != nOut || nOut != OutputElements(r)) {
                        return;
                    }
                }
                if (producerIsReduction && !epilogue) {
                    return;
                }
                if (_reduction[gp] >= 0 && _reduction[gc] >= 0) {
                    return;
                }

                var merged = _members[gp].Concat(_members[gc]).OrderBy(i => i).ToList();
                var mergedSet = new HashSet<int>(merged);
                if (MakesCycle(mergedSet, merged[merged.Count - 1])) {
                    return;
                }
                var (inputs, outputs) = Boundary(mergedSet);
                if (inputs.Count > _options.MaxInputs || outputs.Count > _options.MaxOutputs) {
                    return;
                }
                long fused = Bytes(mergedSet, inputs, outputs);
                var pSet = new HashSet<int>(_members[gp]);
                var cSet = new HashSet<int>(_members[gc]);
                var (pIn, pOut) = Boundary(pSet);
                var (cIn, cOut) = Boundary(cSet);
                if (fused > Bytes(pSet, pIn, pOut) + Bytes(cSet, cIn, cOut)) {
                    return;
                }
                int reduction = Math.Max(_reduction[gp], _reduction[gc]);
                if (Recompute(merged, mergedSet, outputs) > _options.RecomputeBudget * WrittenElements(outputs)) {
                    return;
                }
                if (!GathersOk(merged, mergedSet, outputs, reduction)) {
                    return;
                }

                // Merge gc into gp.
                _parent[gc] = gp;
                _members[gp] = merged;
                _members.Remove(gc);
                _reduction[gp] = reduction;
                _reduction.Remove(gc);
                if (epilogue) {
                    _epilogue.Add(c);
                }
            }

            /// <summary>
            /// Whether the edge from <paramref name="p"/> to <paramref name="c"/> over <paramref name="tensor"/> may join
            /// a Gather to its neighbor. A Gather joins through its data input only: its indices are a table the kernel
            /// reads. An elementwise producer does not join a Gather that reads its values more than once (an upsample),
            /// as for a broadcast. A Gather whose output several layers read, one of them a layout layer, does not join
            /// them: each path through a layout layer is a lookup of its own (a blur's seven windows of one gathered
            /// block would be fourteen), so the gathered tensor is written once instead.
            /// </summary>
            private bool GatherEdgeOk(int p, int c, int tensor) {
                if (_layers[c] is L.Gather gather && (gather.inputs[0] != tensor ||
                    _class[p] == OpClass.Elementwise && _sizes.Elements(tensor) is var n && (n < 0 || n < OutputElements(c)))) {
                    return false;
                }
                if (_layers[p] is L.Gather && _readers.TryGetValue(tensor, out var readers) && readers.Count > 1 &&
                    readers.Any(r => _class[r.node] == OpClass.Layout)) {
                    return false;
                }
                return true;
            }

            /// <summary>
            /// Whether the group <paramref name="members"/> keeps its Gathers within what a kernel does: no closing
            /// reduction, no Reshape or Concat between a Gather and the tensors it reads (a gathered coordinate is not a
            /// multiple of the positions), and at most <see cref="FusedProgram.MaxLookups"/> lookups and
            /// <see cref="FusedProgram.MaxTerms"/> lookup terms, which the program of the group counts.
            /// </summary>
            private bool GathersOk(List<int> merged, HashSet<int> members, List<int> outputs, int reduction) {
                var gathers = merged.Where(i => _layers[i] is L.Gather).ToList();
                if (gathers.Count == 0) {
                    return true;
                }
                if (reduction >= 0) {
                    return false;
                }
                var stack = new Stack<int>();
                var seen = new HashSet<int>();
                foreach (int g in gathers) {
                    stack.Push(_layers[g].inputs[0]);
                }
                while (stack.Count > 0) {
                    int t = stack.Pop();
                    if (!seen.Add(t) || !_producer.TryGetValue(t, out int q) || !members.Contains(q)) {
                        continue;
                    }
                    var layer = _layers[q];
                    if (OpClasses.KeepsOrder(layer) && layer is not L.Identity || layer is L.Concat) {
                        return false;
                    }
                    foreach (int input in _dataInputs[q]) {
                        stack.Push(input);
                    }
                }
                try {
                    FusedGraph.Build(merged.Select(i => _layers[i]).ToList(), outputs, _ => null, out _);
                } catch (Exception) {
                    return false;
                }
                return true;
            }

            /// <summary>
            /// Whether a path leaves the group <paramref name="members"/> and comes back into it, so one kernel could
            /// not run it. Layers are in topological order, so the search stops at the last member.
            /// </summary>
            private bool MakesCycle(HashSet<int> members, int last) {
                var stack = new Stack<int>();
                var seen = new HashSet<int>();
                foreach (int m in members) {
                    foreach (int output in _layers[m].outputs) {
                        if (output < 0 || !_dependents.TryGetValue(output, out var readers)) {
                            continue;
                        }
                        foreach (int reader in readers) {
                            if (!members.Contains(reader) && reader < last && seen.Add(reader)) {
                                stack.Push(reader);
                            }
                        }
                    }
                }
                while (stack.Count > 0) {
                    int node = stack.Pop();
                    foreach (int output in _layers[node].outputs) {
                        if (output < 0 || !_dependents.TryGetValue(output, out var readers)) {
                            continue;
                        }
                        foreach (int reader in readers) {
                            if (members.Contains(reader)) {
                                return true;
                            }
                            if (reader < last && seen.Add(reader)) {
                                stack.Push(reader);
                            }
                        }
                    }
                }
                return false;
            }

            /// <summary>The input tensors and the written tensors of a set of layers.</summary>
            private (List<int> inputs, List<int> outputs) Boundary(HashSet<int> members) {
                var inputs = new List<int>();
                var outputs = new List<int>();
                var seen = new HashSet<int>();
                foreach (int m in members.OrderBy(i => i)) {
                    foreach (int tensor in _dataInputs[m]) {
                        if ((!_producer.TryGetValue(tensor, out int p) || !members.Contains(p)) && seen.Add(tensor)) {
                            inputs.Add(tensor);
                        }
                    }
                    foreach (int output in _layers[m].outputs) {
                        if (output < 0) {
                            continue;
                        }
                        // A reader outside the set needs the tensor, a Shape or other CPU read included.
                        bool written = _graph.IsOutput(output) || !_readers.ContainsKey(output) ||
                            (_dependents.TryGetValue(output, out var readers) && readers.Any(r => !members.Contains(r))) ||
                            ReadOnCpuOnly(output);
                        if (written) {
                            outputs.Add(output);
                        }
                    }
                }
                return (inputs, outputs);
            }

            /// <summary>
            /// Whether only CPU reads (shape inputs) read <paramref name="output"/>: it has no data readers but has
            /// readers, so it must still be written.
            /// </summary>
            private bool ReadOnCpuOnly(int output) => !_readers.ContainsKey(output) &&
                _graph.Readers(output).Any(r => !(_position.TryGetValue(r.layer, out int i) && _shapeThroughs.ContainsKey(i)));

            /// <summary>
            /// The bytes a set of layers reads and writes: each output once, and of each input what its readers in the
            /// set need. A Slice, Narrow, Split, Select or Gather reads only its output's worth of the input; other
            /// layers read all of it.
            /// </summary>
            private long Bytes(HashSet<int> members, List<int> inputs, List<int> outputs) {
                long sum = 0;
                foreach (int t in inputs) {
                    long whole = _sizes.Bytes(t), needed = 0;
                    foreach (var (reader, _) in _readers[t]) {
                        if (!members.Contains(reader)) {
                            continue;
                        }
                        needed += OpClasses.ReadsPart(_layers[reader])
                            ? _layers[reader].outputs.Where(o => o >= 0).Sum(o => _sizes.Elements(o) < 0 ? 0 : _sizes.Elements(o) * _sizes.ElementBytes(t))
                            : whole;
                        if (needed >= whole) {
                            break;
                        }
                    }
                    sum += Math.Min(whole, needed);
                }
                foreach (int t in outputs) {
                    sum += _sizes.Bytes(t);
                }
                return sum;
            }

            private long WrittenElements(List<int> outputs) {
                long sum = 0;
                foreach (int t in outputs) {
                    sum += Math.Max(0, _sizes.Elements(t));
                }
                return Math.Max(1, sum);
            }

            /// <summary>
            /// The work the merged group repeats: for each layer, the values it computes beyond its own size, times
            /// its cost. A value read at the same position by elementwise readers of its size is computed once per
            /// position; otherwise each reader pulls its own copy, and a closing reduction pulls one per pass.
            /// </summary>
            private double Recompute(List<int> members, HashSet<int> set, List<int> outputs) {
                var written = new HashSet<int>(outputs);
                var evaluations = new Dictionary<int, double>();
                double extra = 0;
                for (int k = members.Count - 1; k >= 0; k--) {
                    int m = members[k];
                    double total = 0;
                    foreach (int output in _layers[m].outputs) {
                        if (output < 0) {
                            continue;
                        }
                        long n = Math.Max(0, _sizes.Elements(output));
                        var demands = new List<double>();
                        bool sameIndex = true;
                        if (_readers.TryGetValue(output, out var readers)) {
                            foreach (var (reader, _) in readers) {
                                if (!set.Contains(reader)) {
                                    continue;
                                }
                                double demand;
                                if (_class[reader] == OpClass.Reduction) {
                                    demand = OpClasses.Passes(_layers[reader]) * (double)n;
                                    sameIndex = false;
                                } else if (_layers[reader] is L.Concat) {
                                    demand = evaluations[reader] * n / Math.Max(1, OutputElements(reader));
                                    sameIndex = false;
                                } else {
                                    demand = evaluations[reader];
                                    sameIndex &= _class[reader] == OpClass.Elementwise && OutputElements(reader) == n;
                                }
                                demands.Add(demand);
                            }
                        }
                        double pulled = demands.Count == 0 ? 0 : sameIndex ? demands.Max() : demands.Sum();
                        total += Math.Max(pulled, written.Contains(output) ? n : 0);
                    }
                    evaluations[m] = Math.Max(total, 0);
                    long own = Math.Max(0, OutputElements(m));
                    if (_class[m] != OpClass.Reduction && evaluations[m] > own) {
                        extra += (evaluations[m] - own) * OpClasses.Cost(_layers[m]);
                    }
                    if (_class[m] == OpClass.Reduction) {
                        evaluations[m] = own;
                    }
                }
                return extra;
            }

            private FusionPlan BuildPlan() {
                var layerBytes = new long[_layers.Length];
                for (int i = 0; i < _layers.Length; i++) {
                    var single = new HashSet<int> { i };
                    var (inputs, outputs) = Boundary(single);
                    layerBytes[i] = Bytes(single, inputs, outputs);
                }
                var groups = new List<FusionGroup>();
                foreach (var (root, members) in _members.OrderBy(kv => kv.Value[0])) {
                    if (members.Count < 2) {
                        continue;
                    }
                    var set = new HashSet<int>(members);
                    var (inputs, outputs) = Boundary(set);
                    var layers = members.Select(i => _layers[i]).ToList();
                    groups.Add(new FusionGroup {
                        Layers = layers,
                        Reduction = _reduction[root] >= 0 ? _layers[_reduction[root]] : null,
                        Inputs = inputs,
                        Outputs = outputs,
                        BytesUnfused = members.Sum(i => layerBytes[i]),
                        BytesFused = Bytes(set, inputs, outputs),
                        Signature = Signature(layers),
                    });
                }
                var tensors = new HashSet<int>();
                foreach (var layer in _layers) {
                    foreach (int t in layer.outputs) {
                        if (t >= 0) {
                            tensors.Add(t);
                        }
                    }
                }
                return new FusionPlan {
                    Layers = _layers,
                    Classes = _class,
                    Groups = groups,
                    LayerBytes = layerBytes,
                    UnknownShapes = tensors.Count(t => _sizes.Elements(t) < 0),
                    Sizes = _sizes,
                    ShapeThroughs = _shapeThroughs.ToDictionary(p => (Layer)_layers[p.Key], p => p.Value),
                };
            }
        }

        /// <summary>The layer types of <paramref name="layers"/>, sorted, with a count where one repeats.</summary>
        internal static string Signature(IEnumerable<Layer> layers) {
            return string.Join(", ", layers.GroupBy(l => l.GetType().Name).OrderBy(g => g.Key, StringComparer.Ordinal)
                .Select(g => g.Count() == 1 ? g.Key : $"{g.Key} x{g.Count()}"));
        }
    }
}
