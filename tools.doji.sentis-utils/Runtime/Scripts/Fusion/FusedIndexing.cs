using System;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;
using L = Unity.InferenceEngine.Layers;

namespace Doji.AI.Fusion {

    /// <summary>
    /// Turns the layout layers of a fused group into index math: for given shapes, the offset of each read, each
    /// output and each Concat position as a base plus strides over the output positions. This is Inductor's approach
    /// (index functions instead of copies), computed on the CPU before each run instead of in generated code.
    /// </summary>
    /// <remarks>
    /// <para>The output positions form an index space of axes. Each tensor of the group gets a map: its coordinate
    /// along each of its axes as a base plus a multiple of some space axes. A Transpose permutes the coordinates, a
    /// Slice scales and shifts them, an Expand or a broadcast drops them, a Concat shifts them per input. A Reshape
    /// goes through the linear offset: each space axis must land in one axis of the new shape without a carry, and the
    /// space splits an axis in two where it crosses an axis boundary of the new shape. A layout that cannot be written
    /// so (a Tile, a Reshape of a transposed view that mixes axes) fails, and the fused layer runs its layers.</para>
    /// <para>Then the space axes collapse where every map reads them contiguously, as in <c>TensorIterator</c>.</para>
    /// </remarks>
    internal static class FusedIndexing {

        /// <summary>The slot of the first output in the forms of a <see cref="Launch"/>: after the reads.</summary>
        public const int OutputSlot = FusedArgs.MaxInputs;

        /// <summary>The slot of the first Concat position in the forms of a <see cref="Launch"/>: after the outputs.</summary>
        public const int ConcatSlot = FusedArgs.MaxInputs + FusedArgs.MaxOutputs;

        /// <summary>The slot of the first lookup position (where a kernel reads a Gather's indices): after the Concat positions.</summary>
        public const int LookupSlot = ConcatSlot + FusedProgram.MaxConcats;

        /// <summary>Whether <paramref name="layer"/> is a layout layer that <see cref="TryPlan"/> can map.</summary>
        public static bool IsLayout(Layer layer) => layer is L.Reshape or L.Flatten or L.Squeeze or L.Unsqueeze or L.Identity or
            L.Transpose or L.MoveDim or L.Slice or L.Narrow or L.Select or L.Split or L.Expand or L.Concat or L.Gather;

        /// <summary>What a kernel needs for one run: the shapes, the collapsed output space and each form.</summary>
        internal sealed class Launch {
            /// <summary>The shape of each tensor of the group.</summary>
            public readonly Dictionary<int, TensorShape> Shapes = new();
            public int Length;
            public int Rank;
            public readonly int[] Dims = new int[FusedArgs.MaxRank];
            /// <summary>The base offset of each form: reads at 0, outputs at <see cref="OutputSlot"/>, Concat positions at <see cref="ConcatSlot"/>.</summary>
            public readonly int[] Base = new int[FusedArgs.Forms];
            /// <summary>The stride of each form along each axis of <see cref="Dims"/>.</summary>
            public readonly int[][] Strides = new int[FusedArgs.Forms][];
            /// <summary>The positions where each Concat's inputs 1 and 2 start.</summary>
            public readonly int[] Splits = new int[2 * FusedProgram.MaxConcats];
            /// <summary>The size of the gathered axis of each lookup.</summary>
            public readonly int[] TableDim = new int[FusedProgram.MaxLookups];
            /// <summary>The stride of each lookup term (<see cref="FusedProgram.Terms"/>).</summary>
            public readonly int[] TermStride = new int[FusedProgram.MaxTerms];
            /// <summary>
            /// One letter per read and per output: F (full), S (scalar), B (strided), separated by a slash, and "/T"
            /// at the end for a tiled kernel.
            /// </summary>
            public string Modes;
            /// <summary>
            /// For a program with a closing reduction: the length of a row (the last axis of the reduction's input, or its reduced axes). The
            /// rows are the runs of <see cref="RowLength"/> output positions; there are <see cref="Length"/> /
            /// <see cref="RowLength"/> of them.
            /// </summary>
            public int RowLength;
            public int Rows => RowLength == 0 ? 0 : Length / RowLength;
            /// <summary>Whether the rows run over other axes than the last: a reduction over inner axes.</summary>
            public bool InnerRows;
            /// <summary>
            /// The axis that a tiled kernel tiles with the innermost axis, or -1. Tiles keep both the forms contiguous
            /// along the innermost axis and those contiguous along this one (a transposed read) in contiguous runs.
            /// </summary>
            public int TileAxis = -1;
        }

        /// <summary>
        /// Computes the shapes and the index math of one run.
        /// </summary>
        /// <param name="shapeOf">The shape of a tensor the group reads, or null if not known.</param>
        /// <param name="intsOf">The values of a shape input of a layout layer, or null if not known.</param>
        /// <returns>False when the shapes do not fit the program: the layer then runs its layers.</returns>
        public static bool TryPlan(FusedProgram program, FusedGraph graph, IReadOnlyList<Layer> sublayers,
            Func<int, TensorShape?> shapeOf, Func<int, int[]> intsOf, out Launch launch) {
            launch = new Launch();
            Failure = null;
            var shapes = launch.Shapes;
            try {
                foreach (var layer in sublayers) {
                    for (int slot = 0; slot < layer.inputs.Length; slot++) {
                        int t = layer.inputs[slot];
                        if (t < 0 || layer.IsInputCPURead(slot) || shapes.ContainsKey(t)) {
                            continue;
                        }
                        if (shapeOf(t) is not { } s) {
                            return Fail("an input shape is not known");
                        }
                        shapes[t] = s;
                    }
                    if (!TryForward(layer, shapes, intsOf)) {
                        return Fail($"no shapes for {layer.GetType().Name}");
                    }
                }
                return TryMap(program, graph, intsOf, launch);
            } catch (Exception e) {
                // An invalid shape or index throws in TensorShape and ShapeInference: the layers will report it.
                return Fail($"{e.GetType().Name} in the shapes");
            }
        }

        /// <summary>Why the last <see cref="TryPlan"/> returned false, or null. Set on the thread that plans.</summary>
        [ThreadStatic]
        public static string Failure;

        private static bool Fail(string reason) {
            Failure = reason;
            return false;
        }

        private static int[] Ints(Func<int, int[]> intsOf, Layer layer, int slot, bool optional) {
            int t = slot < layer.inputs.Length ? layer.inputs[slot] : -1;
            if (t < 0) {
                return optional ? null : throw new InvalidOperationException("Missing shape input.");
            }
            return intsOf(t) ?? throw new InvalidOperationException("Shape input not known.");
        }

        /// <summary>
        /// Computes the output shapes of <paramref name="layers"/> in order, from the shapes already in
        /// <paramref name="shapes"/>. False when a layer has no shape rule here or a shape or shape input is unknown.
        /// </summary>
        internal static bool TryForward(IEnumerable<Layer> layers, Dictionary<int, TensorShape> shapes, Func<int, int[]> intsOf) {
            try {
                foreach (var layer in layers) {
                    if (!TryForward(layer, shapes, intsOf)) {
                        return false;
                    }
                }
                return true;
            } catch (Exception) {
                // An unknown shape (KeyNotFoundException), shape input or invalid shape: no shapes.
                return false;
            }
        }

        /// <summary>Computes the output shapes of <paramref name="layer"/>, as its Execute does.</summary>
        private static bool TryForward(Layer layer, Dictionary<int, TensorShape> s, Func<int, int[]> ints) {
            if (FusedProgram.TryGetOp(layer, out _, out _, out _)) {
                TensorShape? shape = null;
                foreach (int t in layer.inputs) {
                    if (t >= 0) {
                        shape = shape is { } a ? a.Broadcast(s[t]) : s[t];
                    }
                }
                s[layer.outputs[0]] = shape.Value;
                return true;
            }
            var x = s[layer.inputs[0]];
            switch (layer) {
                case L.ReduceSum or L.ReduceMean or L.ReduceMax or L.ReduceMin: {
                    bool keepdims = layer switch {
                        L.ReduceSum r => r.keepdims,
                        L.ReduceMean r => r.keepdims,
                        L.ReduceMax r => r.keepdims,
                        _ => ((L.ReduceMin)layer).keepdims,
                    };
                    s[layer.outputs[0]] = x.Reduce(Ints(ints, layer, 1, false), keepdims);
                    return true;
                }
                case L.Softmax or L.LogSoftmax or L.RMSNormalization or L.LayerNormalization or L.InstanceNormalization:
                    s[layer.outputs[0]] = x;
                    return true;
                case L.Reshape r:
                    s[r.outputs[0]] = x.Reshape(Ints(ints, r, 1, false), r.allowZero);
                    return true;
                case L.Flatten f:
                    s[f.outputs[0]] = x.Flatten(f.axis);
                    return true;
                case L.Squeeze q: {
                    var axes = Ints(ints, q, 1, true);
                    s[q.outputs[0]] = axes != null ? x.Squeeze(axes) : x.Squeeze();
                    return true;
                }
                case L.Unsqueeze u:
                    s[u.outputs[0]] = x.Unsqueeze(Ints(ints, u, 1, false));
                    return true;
                case L.Identity i:
                    s[i.outputs[0]] = x;
                    return true;
                case L.Transpose t:
                    s[t.outputs[0]] = t.permutations == null ? x.Transpose() : x.Transpose(t.permutations);
                    return true;
                case L.MoveDim m:
                    s[m.outputs[0]] = x.Transpose(MovePermutation(x, m));
                    return true;
                case L.Slice sl: {
                    SliceParams(x, sl, ints, out var starts, out var ends, out var axes, out var steps);
                    s[sl.outputs[0]] = x.Slice(starts, ends, axes, steps);
                    return true;
                }
                case L.Narrow n: {
                    int dim = Ints(ints, n, 1, false)[0], start = Ints(ints, n, 2, false)[0], length = Ints(ints, n, 3, false)[0];
                    s[n.outputs[0]] = Unity.InferenceEngine.ShapeInference.MoveDim(x, ref dim, ref start, ref length);
                    return true;
                }
                case L.Select sel:
                    s[sel.outputs[0]] = x.Reduce(Ints(ints, sel, 1, false)[0], false);
                    return true;
                case L.Split sp: {
                    var starts = SplitStarts(x, sp, ints, out var ends);
                    for (int o = 0; o < sp.outputs.Length; o++) {
                        if (sp.outputs[o] >= 0) {
                            s[sp.outputs[o]] = x.Split(sp.axis, starts[o], ends[o]);
                        }
                    }
                    return true;
                }
                case L.Expand e:
                    s[e.outputs[0]] = x.Broadcast(new TensorShape(Ints(ints, e, 1, false)));
                    return true;
                case L.Concat c: {
                    var shape = x;
                    for (int i = 1; i < c.inputs.Length; i++) {
                        shape = shape.Concat(s[c.inputs[i]], c.axis);
                    }
                    s[c.outputs[0]] = shape;
                    return true;
                }
                case L.Gather g:
                    s[g.outputs[0]] = Unity.InferenceEngine.ShapeInference.Gather(x, s[g.inputs[1]], g.axis);
                    return true;
            }
            return false;
        }

        private static int[] MovePermutation(TensorShape x, L.MoveDim m) {
            Span<int> permutations = stackalloc int[x.rank];
            Unity.InferenceEngine.ShapeInference.MoveDim(x, m.source, m.destination, ref permutations);
            return permutations.ToArray();
        }

        private static void SliceParams(TensorShape x, Layer layer, Func<int, int[]> ints, out int[] starts, out int[] ends, out int[] axes, out int[] steps) {
            var startsIn = Ints(ints, layer, 1, false);
            var endsIn = Ints(ints, layer, 2, false);
            var axesIn = Ints(ints, layer, 3, true);
            var stepsIn = Ints(ints, layer, 4, true);
            int n = startsIn.Length;
            Span<int> s = stackalloc int[n], e = stackalloc int[n], a = stackalloc int[n], st = stackalloc int[n];
            Unity.InferenceEngine.ShapeInference.Slice(x, startsIn, endsIn, axesIn, stepsIn, ref s, ref e, ref a, ref st);
            starts = s.ToArray();
            ends = e.ToArray();
            axes = a.ToArray();
            steps = st.ToArray();
        }

        private static int[] SplitStarts(TensorShape x, L.Split sp, Func<int, int[]> ints, out int[] ends) {
            int dim = x[sp.axis];
            var split = Ints(ints, sp, 1, true);
            int equal = split == null ? (int)Math.Ceiling(dim / (double)sp.numOutputs) : 0;
            var starts = new int[sp.outputs.Length];
            ends = new int[sp.outputs.Length];
            int start = 0;
            for (int i = 0; i < sp.outputs.Length; i++) {
                int end = Math.Min(start + (split != null ? split[i] : equal), dim);
                starts[i] = start;
                ends[i] = end;
                start = end;
            }
            return starts;
        }

        /// <summary>The axes of the output positions, and the maps that use them.</summary>
        private sealed class Space {
            /// <summary>The size of each axis by id. An axis that was split keeps its id with size 1.</summary>
            public readonly List<int> Size = new();
            /// <summary>The live axes, outermost first: the output positions in row-major order.</summary>
            public readonly List<int> Order = new();
            private readonly List<Map> _maps = new();

            /// <summary>
            /// The branch axes: an axis that stands for positions lo to lo + size - 1 of another axis, inside one input of
            /// a Concat. Maps inside the input use it, so the index math sees the input's own length; the forms count it
            /// as the other axis minus lo. Never in <see cref="Order"/>.
            /// </summary>
            public readonly Dictionary<int, (int of, long lo)> Alias = new();

            public int AddAxis(int size) {
                Size.Add(size);
                return Size.Count - 1;
            }

            public int AddAlias(int of, long lo, int size) {
                int id = AddAxis(size);
                Alias[id] = (of, lo);
                return id;
            }

            /// <summary>The axis of <see cref="Order"/> that a branch axis stands for, or the axis itself.</summary>
            private int Root(int id) => Alias.TryGetValue(id, out var a) ? Root(a.of) : id;

            /// <summary>The branch axes that stand for part of <paramref name="id"/>.</summary>
            private List<int> Branches(int id) => Alias.Where(kv => kv.Value.of == id).Select(kv => kv.Key).ToList();

            /// <summary>
            /// Whether axis <paramref name="id"/> can be split with an inner axis of <paramref name="inner"/>: the axis it
            /// stands for, and each branch axis of that axis, must split at whole steps of <paramref name="inner"/>, or
            /// be a single position.
            /// </summary>
            public bool CanSplit(int id, int inner) {
                int root = Root(id);
                if (Size[root] % inner != 0) {
                    return false;
                }
                var work = new Stack<int>(Branches(root));
                while (work.Count > 0) {
                    int b = work.Pop();
                    if (Size[b] == 1) {
                        continue;
                    }
                    if (Size[b] % inner != 0 || Alias[b].lo % inner != 0) {
                        return false;
                    }
                    foreach (int c in Branches(b)) {
                        work.Push(c);
                    }
                }
                return true;
            }

            public (long @base, Dictionary<int, long> coef) Resolve((long b, Dictionary<int, long> coef) form) => Resolve(form.b, form.coef);

            /// <summary>Writes a form over branch axes as a form over the axes of <see cref="Order"/>.</summary>
            public (long @base, Dictionary<int, long> coef) Resolve(long b, Dictionary<int, long> coef) {
                var result = new Dictionary<int, long>();
                var work = new Stack<(int id, long c)>(coef.Select(kv => (kv.Key, kv.Value)));
                while (work.Count > 0) {
                    var (id, c) = work.Pop();
                    if (Alias.TryGetValue(id, out var a)) {
                        b -= c * a.lo;
                        work.Push((a.of, c));
                    } else {
                        result[id] = result.TryGetValue(id, out long old) ? old + c : c;
                    }
                }
                return (b, result);
            }

            public Map NewMap(int rank) {
                var map = new Map(rank);
                _maps.Add(map);
                return map;
            }

            /// <summary>
            /// Splits axis <paramref name="id"/> into an outer and an inner axis of size <paramref name="inner"/>, in every
            /// map. A branch axis splits the axis it stands for. Every branch axis of a split axis splits with it, into a
            /// branch axis of the outer part and the inner axis; a branch axis of a single position drops out of the
            /// maps, where its coordinate is 0. Call <see cref="CanSplit"/> first.
            /// </summary>
            public void Split(int id, int inner, out int outerId, out int innerId) {
                int root = Root(id);
                var parts = new Dictionary<int, int>(); // a split axis: its outer part
                int o = AddAxis(Size[root] / inner);
                int i = AddAxis(inner);
                int position = Order.IndexOf(root);
                Order[position] = o;
                Order.Insert(position + 1, i);
                Rewrite(root, o, i, inner);
                parts[root] = o;
                var work = new Queue<int>(Branches(root));
                while (work.Count > 0) {
                    int b = work.Dequeue();
                    var (of, lo) = Alias[b];
                    var children = Branches(b);
                    Alias.Remove(b);
                    if (Size[b] == 1) {
                        Rewrite(b, -1, -1, inner);
                        foreach (int c in children) {
                            Alias[c] = (b, 0);
                            work.Enqueue(c);
                        }
                        continue;
                    }
                    int bo = AddAlias(parts[of], lo / inner, Size[b] / inner);
                    Rewrite(b, bo, i, inner);
                    parts[b] = bo;
                    foreach (int c in children) {
                        work.Enqueue(c);
                    }
                }
                outerId = parts[id];
                innerId = i;
            }

            /// <summary>Puts outer * inner + the inner axis in place of axis <paramref name="id"/> in every map, or drops it for -1.</summary>
            private void Rewrite(int id, int outerId, int innerId, int inner) {
                Size[id] = 1;
                foreach (var map in _maps) {
                    foreach (var row in map.Rows) {
                        if (row.TryGetValue(id, out long c)) {
                            row.Remove(id);
                            if (outerId >= 0) {
                                row[outerId] = (row.TryGetValue(outerId, out long a) ? a : 0) + c * inner;
                                row[innerId] = (row.TryGetValue(innerId, out long b) ? b : 0) + c;
                            }
                        }
                    }
                }
            }
        }

        /// <summary>
        /// The coordinate along each axis of a tensor: Base[a] + the sum of Rows[a][id] * position[id], plus, on an axis
        /// a Gather walks, Lookups[a].Scale times the value of the lookup's table at its position.
        /// </summary>
        private sealed class Map {
            public readonly long[] Base;
            public readonly Dictionary<int, long>[] Rows;
            public readonly Lookup[] Lookups;

            public Map(int rank) {
                Base = new long[rank];
                Rows = new Dictionary<int, long>[rank];
                Lookups = new Lookup[rank];
                for (int a = 0; a < rank; a++) {
                    Rows[a] = new Dictionary<int, long>();
                }
            }

            public bool HasLookups => Lookups.Any(l => l != null);

            public void Copy(int to, Map from, int a) {
                Base[to] = from.Base[a];
                foreach (var (id, c) in from.Rows[a]) {
                    Rows[to][id] = c;
                }
                Lookups[to] = from.Lookups[a];
            }
        }

        /// <summary>
        /// A Gather's part of a coordinate: <see cref="Scale"/> times the value of lookup <see cref="Index"/>'s table at
        /// the position <see cref="Position"/> (a map of rank 1 over the space axes).
        /// </summary>
        private sealed class Lookup {
            public readonly int Index;
            public readonly long Scale;
            public readonly Map Position;

            public Lookup(int index, long scale, Map position) {
                Index = index;
                Scale = scale;
                Position = position;
            }
        }

        private static bool TryMap(FusedProgram program, FusedGraph graph, Func<int, int[]> ints, Launch launch) {
            var shapes = launch.Shapes;
            // The domain: the sink of the highest rank, or the input of the closing reduction. Every sink has its
            // shape, up to leading axes of size 1.
            int domainNode = graph.Sinks[0];
            if (graph.Reduction == null) {
                foreach (int n in graph.Sinks) {
                    if (shapes[graph.Nodes[n].Tensor].rank > shapes[graph.Nodes[domainNode].Tensor].rank) {
                        domainNode = n;
                    }
                }
            }
            var domain = shapes[graph.Nodes[domainNode].Tensor];
            launch.Length = domain.length;
            bool[] reduced = null; // the axes of a reduction over other axes than the last, walked innermost
            if (graph.Reduction != null) {
                if (domain.rank == 0) {
                    return Fail("a reduction of a scalar");
                }
                if (program.Row.Kind == FusedReduction.InstanceNorm) {
                    if (domain.rank < 3) {
                        return Fail("an InstanceNormalization of fewer than 3 axes");
                    }
                    launch.RowLength = domain.Length(2); // one row per channel
                } else if (program.Row.PerRow) {
                    // ReduceSum, ReduceMean, ReduceMax and ReduceMin over any axes: the kernel walks the kept axes in
                    // order, then the reduced axes, so a row is the values of one output value.
                    var axes = Ints(ints, graph.Reduction, 1, false);
                    if (axes.Length == 0) {
                        return Fail("a reduction without axes");
                    }
                    reduced = new bool[domain.rank];
                    foreach (int axis in axes) {
                        reduced[domain.Axis(axis)] = true;
                    }
                    launch.RowLength = 1;
                    for (int a = 0; a < domain.rank; a++) {
                        launch.RowLength *= reduced[a] ? domain[a] : 1;
                        launch.InnerRows |= reduced[a] && a < domain.rank - 1 && domain[a] > 1;
                    }
                } else {
                    launch.RowLength = domain[-1];
                }
                if (launch.RowLength == 0) {
                    return Fail("empty rows"); // the layers write what a reduction of nothing gives
                }
                if (program.Row.PerRow && shapes[graph.Reduction.outputs[0]].length != launch.Rows) {
                    return Fail("the reduction does not reduce the last axis alone");
                }
            }
            var space = new Space();
            var root = space.NewMap(domain.rank);
            var innermost = new List<int>();
            for (int a = 0; a < domain.rank; a++) {
                if (domain[a] > 1) {
                    int id = space.AddAxis(domain[a]);
                    (reduced != null && reduced[a] ? innermost : space.Order).Add(id);
                    root.Rows[a][id] = 1;
                }
            }
            space.Order.AddRange(innermost);
            var maps = new Map[graph.Nodes.Length];
            foreach (int n in graph.Sinks) {
                var shape = shapes[graph.Nodes[n].Tensor];
                if (shape.length == domain.length && SameUpToLeadingOnes(shape, domain)) {
                    maps[n] = Restrict(space, root, domain, shape);
                } else if (graph.Reduction != null && shape.length == domain.length) {
                    // An output after a Reshape of the normalized values (GroupNorm's reshape back): its values in
                    // the order of the domain. The check of the epilogue's reads below keeps that order honest.
                    maps[n] = Reshape(space, root, domain, shape);
                    if (maps[n] == null) {
                        return Fail($"no index math from {domain} to an output of {shape}");
                    }
                } else {
                    return Fail($"two outputs of different shapes ({shape} and {domain})");
                }
            }
            for (int n = 0; n < graph.Nodes.Length; n++) {
                var node = graph.Nodes[n];
                if (node.Parent < 0) {
                    continue;
                }
                maps[n] = Step(space, maps[node.Parent], graph.Nodes[node.Parent].Tensor, node, shapes, ints);
                if (maps[n] == null) {
                    return Fail($"no index math through {node.Step?.GetType().Name} ({shapes[graph.Nodes[node.Parent].Tensor]} from {shapes[node.Tensor]})");
                }
                if (node.Lookup >= 0) {
                    var data = shapes[node.Tensor];
                    launch.TableDim[node.Lookup] = data[data.Axis(((L.Gather)node.Step).axis)];
                }
            }
            foreach (int n in graph.Sinks.Concat(graph.OutputNodes.Where(o => o >= 0)).Concat(graph.RowValueNodes)) {
                if (maps[n].HasLookups) {
                    return Fail("an output or a normalized value at gathered positions");
                }
            }
            if (launch.Length == 0) {
                launch.Modes = "";
                return true;
            }
            if (graph.RowValueNodes.Length > 0) {
                var (rb, rcoef) = space.Resolve(Linear(maps[graph.Sinks[0]], domain));
                foreach (int node in graph.RowValueNodes) {
                    var (vb, vcoef) = space.Resolve(Linear(maps[node], shapes[graph.Nodes[node].Tensor]));
                    if (vb != rb || !SameForm(vcoef, rcoef)) {
                        return Fail("the epilogue reads the normalized values at other positions");
                    }
                }
            }

            // The forms over the space axes.
            var forms = new List<(int slot, long @base, Dictionary<int, long> coef)>();
            var positions = new Map[program.LookupCount];
            for (int k = 0; k < program.InputCount; k++) {
                int node = graph.ReadNodes[k];
                var shape = shapes[graph.Nodes[node].Tensor];
                var (b, coef) = space.Resolve(Linear(maps[node], shape));
                forms.Add((k, b, coef));
                // The lookup terms of the read: the stride of each gathered axis times the lookup's scale.
                var strides = ContiguousStrides(shape);
                var termStride = new Dictionary<int, long>();
                for (int a = 0; a < shape.rank; a++) {
                    if (maps[node].Lookups[a] is { } l) {
                        termStride[l.Index] = (termStride.TryGetValue(l.Index, out long old) ? old : 0) + strides[a] * l.Scale;
                        positions[l.Index] = l.Position;
                    }
                }
                for (int t = 0; t < program.Terms.Count; t++) {
                    var (read, lookup) = program.Terms[t];
                    if (read != k) {
                        continue;
                    }
                    long value = termStride.TryGetValue(lookup, out long st) ? st : 0;
                    if (value < int.MinValue || value > int.MaxValue) {
                        return Fail("a lookup stride out of the int range");
                    }
                    launch.TermStride[t] = (int)value;
                }
            }
            for (int l = 0; l < program.LookupCount; l++) {
                // A lookup no read sees (an axis of size 1 that broadcasts) reads the table at its first value.
                var (b, coef) = positions[l] == null ? (0L, new Dictionary<int, long>()) : space.Resolve(positions[l].Base[0], positions[l].Rows[0]);
                forms.Add((LookupSlot + l, b, coef));
            }
            for (int j = 0; j < program.Outputs.Count; j++) {
                int node = graph.OutputNodes[j];
                if (node < 0) {
                    continue; // the reduction's result: by row, or at the position of its input value
                }
                var shape = shapes[graph.Nodes[node].Tensor];
                var (b, coef) = space.Resolve(Linear(maps[node], shape));
                if (!IsBijection(space, b, coef, shape.length)) {
                    return Fail("an output would be written in part or twice");
                }
                forms.Add((OutputSlot + j, b, coef));
            }
            for (int q = 0; q < graph.ConcatNodes.Length; q++) {
                int node = graph.ConcatNodes[q];
                var concat = graph.ConcatLayers[q];
                var shape = shapes[graph.Nodes[node].Tensor];
                int axis = shape.Axis(concat.axis);
                var (qb, qcoef) = space.Resolve(maps[node].Base[axis], maps[node].Rows[axis]);
                forms.Add((ConcatSlot + q, qb, qcoef));
                int offset = 0;
                for (int i = 0; i < concat.inputs.Length - 1; i++) {
                    offset += shapes[concat.inputs[i]][axis];
                    launch.Splits[2 * q + i] = offset;
                }
            }
            return Collapse(space, forms, program, launch);
        }

        private static bool SameForm(Dictionary<int, long> a, Dictionary<int, long> b) {
            foreach (var (id, c) in a) {
                if (c != (b.TryGetValue(id, out long d) ? d : 0)) {
                    return false;
                }
            }
            foreach (var (id, c) in b) {
                if (c != (a.TryGetValue(id, out long d) ? d : 0)) {
                    return false;
                }
            }
            return true;
        }

        private static bool SameUpToLeadingOnes(TensorShape a, TensorShape b) {
            int ra = a.rank, rb = b.rank;
            for (int i = 0; i < Math.Max(ra, rb); i++) {
                int da = i < ra ? a[ra - 1 - i] : 1, db = i < rb ? b[rb - 1 - i] : 1;
                if (da != db) {
                    return false;
                }
            }
            return true;
        }

        /// <summary>The map of the child of <paramref name="node"/>'s step: the tensor that the step reads.</summary>
        private static Map Step(Space space, Map v, int vTensor, FusedNode node, Dictionary<int, TensorShape> shapes, Func<int, int[]> ints) {
            var layer = node.Step;
            var vs = shapes[vTensor];
            var us = shapes[node.Tensor];
            if (layer is L.InstanceNormalization) {
                // The scale and bias of a channel: axis 1 of the input.
                if (us.rank != 1 || vs.rank < 3) {
                    return null;
                }
                var u = space.NewMap(1);
                u.Copy(0, v, 1);
                return u;
            }
            if (FusedProgram.TryGetOp(layer, out _, out _, out _) || layer is L.Expand or L.RMSNormalization or L.LayerNormalization) {
                // A norm's scale and bias broadcast to its input as an elementwise layer's input does.
                return Restrict(space, v, vs, us);
            }
            switch (layer) {
                case L.Reshape or L.Flatten or L.Squeeze or L.Unsqueeze or L.Identity:
                    return Reshape(space, v, vs, us);
                case L.Transpose t: {
                    var perm = t.permutations ?? Enumerable.Range(0, us.rank).Reverse().ToArray();
                    return Permute(space, v, perm.Select(p => us.Axis(p)).ToArray());
                }
                case L.MoveDim m:
                    return Permute(space, v, MovePermutation(us, m));
                case L.Slice sl: {
                    SliceParams(us, sl, ints, out var starts, out _, out var axes, out var steps);
                    var u = Copy(space, v);
                    for (int i = 0; i < axes.Length; i++) {
                        Scale(u, axes[i], starts[i], steps[i]);
                    }
                    return u;
                }
                case L.Narrow n: {
                    int dim = Ints(ints, n, 1, false)[0], start = Ints(ints, n, 2, false)[0], length = Ints(ints, n, 3, false)[0];
                    Unity.InferenceEngine.ShapeInference.MoveDim(us, ref dim, ref start, ref length);
                    var u = Copy(space, v);
                    Scale(u, dim, start, 1);
                    return u;
                }
                case L.Split sp: {
                    var starts = SplitStarts(us, sp, ints, out _);
                    int o = Array.IndexOf(sp.outputs, vTensor);
                    var u = Copy(space, v);
                    Scale(u, us.Axis(sp.axis), starts[o], 1);
                    return u;
                }
                case L.Select sel: {
                    int dim = us.Axis(Ints(ints, sel, 1, false)[0]);
                    int index = Ints(ints, sel, 2, false)[0];
                    index = index < 0 ? index + us[dim] : index;
                    var u = space.NewMap(us.rank);
                    for (int a = 0; a < us.rank; a++) {
                        if (a < dim) {
                            u.Copy(a, v, a);
                        } else if (a > dim) {
                            u.Copy(a, v, a - 1);
                        } else {
                            u.Base[a] = index;
                        }
                    }
                    return u;
                }
                case L.Gather g: {
                    // The data input: the axes of the indices (in the output) give a position in the table, whose
                    // value is the coordinate along the gathered axis.
                    if (node.Lookup < 0) {
                        return null;
                    }
                    int axis = us.Axis(g.axis);
                    int indexRank = vs.rank - us.rank + 1;
                    var u = space.NewMap(us.rank);
                    for (int a = 0; a < us.rank; a++) {
                        if (a < axis) {
                            u.Copy(a, v, a);
                        } else if (a > axis) {
                            u.Copy(a, v, a + indexRank - 1);
                        }
                    }
                    var position = space.NewMap(1);
                    long stride = 1;
                    for (int j = indexRank - 1; j >= 0; j--) {
                        int va = axis + j;
                        if (v.Lookups[va] != null) {
                            return null; // a gather of gathered positions
                        }
                        position.Base[0] += stride * v.Base[va];
                        foreach (var (id, c) in v.Rows[va]) {
                            position.Rows[0][id] = (position.Rows[0].TryGetValue(id, out long old) ? old : 0) + stride * c;
                        }
                        stride *= vs[va];
                    }
                    u.Lookups[axis] = new Lookup(node.Lookup, 1, position);
                    return u;
                }
                case L.Concat c: {
                    int axis = vs.Axis(c.axis);
                    if (v.Lookups[axis] != null) {
                        return null; // a Concat along a gathered axis
                    }
                    int offset = 0;
                    for (int i = 0; i < node.Slot; i++) {
                        offset += shapes[c.inputs[i]][axis];
                    }
                    var u = Copy(space, v);
                    Scale(u, axis, -offset, 1);
                    Branch(space, u, axis, us[axis]);
                    return u;
                }
            }
            return null;
        }

        /// <summary>
        /// Inside one input of a Concat: puts a branch axis in place of the space axis that walks the input along
        /// <paramref name="axis"/>, so a Reshape or a Narrow further in sees only the input's positions. The coordinate
        /// must count the positions in order: one space axis of step 1, or a split axis, outer part last; the input
        /// must start and end on whole steps of the outer part.
        /// </summary>
        private static void Branch(Space space, Map u, int axis, int length) {
            var entries = u.Rows[axis].Where(kv => space.Size[kv.Key] > 1).OrderBy(kv => kv.Value).ToList();
            if (entries.Count == 0) {
                return;
            }
            long expected = 1;
            foreach (var (id, c) in entries) {
                if (c != expected) {
                    return;
                }
                expected *= space.Size[id];
            }
            var (outer, step) = entries[entries.Count - 1];
            long lo = -u.Base[axis];
            if (lo < 0 || lo % step != 0 || length % step != 0) {
                return;
            }
            lo /= step;
            int size = (int)(length / step);
            if (lo + size > space.Size[outer] || size == space.Size[outer]) {
                return;
            }
            int alias = space.AddAlias(outer, lo, size);
            for (int a = 0; a < u.Rows.Length; a++) {
                if (u.Rows[a].TryGetValue(outer, out long k)) {
                    u.Rows[a].Remove(outer);
                    u.Rows[a][alias] = k;
                    u.Base[a] += k * lo;
                }
            }
        }

        private static Map Copy(Space space, Map v) {
            var u = space.NewMap(v.Base.Length);
            for (int a = 0; a < v.Base.Length; a++) {
                u.Copy(a, v, a);
            }
            return u;
        }

        /// <summary>Coordinate <paramref name="axis"/> becomes start + step * coordinate.</summary>
        private static void Scale(Map u, int axis, long start, long step) {
            u.Base[axis] = start + step * u.Base[axis];
            foreach (int id in u.Rows[axis].Keys.ToList()) {
                u.Rows[axis][id] *= step;
            }
            if (u.Lookups[axis] is { } l) {
                u.Lookups[axis] = new Lookup(l.Index, l.Scale * step, l.Position);
            }
        }

        /// <summary>The map of an input that broadcasts to <paramref name="vs"/>: its axes align on the right, and an axis of size 1 reads coordinate 0.</summary>
        private static Map Restrict(Space space, Map v, TensorShape vs, TensorShape us) {
            var u = space.NewMap(us.rank);
            int shift = vs.rank - us.rank;
            for (int a = 0; a < us.rank; a++) {
                if (us[a] != 1) {
                    u.Copy(a, v, a + shift);
                }
            }
            return u;
        }

        /// <summary>The map of the input of a Transpose: input axis perm[i] is output axis i.</summary>
        private static Map Permute(Space space, Map v, int[] perm) {
            var u = space.NewMap(v.Base.Length);
            for (int i = 0; i < perm.Length; i++) {
                u.Copy(perm[i], v, i);
            }
            return u;
        }

        private static long[] ContiguousStrides(TensorShape shape) {
            var strides = new long[shape.rank];
            long stride = 1;
            for (int a = shape.rank - 1; a >= 0; a--) {
                strides[a] = stride;
                stride *= shape[a];
            }
            return strides;
        }

        /// <summary>The linear offset of a map in a contiguous tensor of <paramref name="shape"/>: a base plus a multiple of each space axis.</summary>
        private static (long @base, Dictionary<int, long> coef) Linear(Map map, TensorShape shape) {
            var strides = ContiguousStrides(shape);
            long b = 0;
            var coef = new Dictionary<int, long>();
            for (int a = 0; a < shape.rank; a++) {
                b += strides[a] * map.Base[a];
                foreach (var (id, c) in map.Rows[a]) {
                    coef[id] = coef.TryGetValue(id, out long old) ? old + strides[a] * c : strides[a] * c;
                }
            }
            return (b, coef);
        }

        /// <summary>
        /// The map of the input of a Reshape: the output's linear offset, written as coordinates of the input shape.
        /// Each space axis must step inside one input axis; one that crosses an axis boundary is split there. Null
        /// when the offset cannot be written so.
        /// </summary>
        private static Map Reshape(Space space, Map v, TensorShape vs, TensorShape us) {
            if (v.HasLookups) {
                return null; // a gathered coordinate is not a multiple of the positions
            }
            var (b, coef) = Linear(v, vs);
            var u = space.NewMap(us.rank);
            var ustride = ContiguousStrides(us);
            var work = new Stack<(int id, long c)>(coef.Where(kv => kv.Value != 0 && space.Size[kv.Key] > 1).Select(kv => (kv.Key, kv.Value)));
            while (work.Count > 0) {
                var (id, c) = work.Pop();
                long s = Math.Abs(c);
                long sign = Math.Sign(c);
                int axis = -1;
                for (int a = us.rank - 1; a >= 0; a--) {
                    if (us[a] != 1 && s % ustride[a] == 0 && s / ustride[a] < us[a]) {
                        axis = a;
                        break;
                    }
                }
                if (axis < 0) {
                    return null;
                }
                long k = s / ustride[axis];
                int n = space.Size[id];
                if (k * (n - 1) <= us[axis] - 1) {
                    u.Rows[axis][id] = (u.Rows[axis].TryGetValue(id, out long old) ? old : 0) + sign * k;
                    continue;
                }
                if (us[axis] % k != 0) {
                    return null;
                }
                int m = (int)(us[axis] / k);
                if (!space.CanSplit(id, m)) {
                    return null;
                }
                space.Split(id, m, out int outer, out int inner);
                u.Rows[axis][inner] = sign * k;
                work.Push((outer, c * m));
            }
            if (b < 0 || b >= Math.Max(1, us.length)) {
                return null;
            }
            for (int a = 0; a < us.rank; a++) {
                u.Base[a] = b / ustride[a] % us[a];
            }
            // No carry: each coordinate stays inside its axis for every position.
            for (int a = 0; a < us.rank; a++) {
                long lo = u.Base[a], hi = u.Base[a];
                foreach (var (id, c) in u.Rows[a]) {
                    long span = c * (space.Size[id] - 1);
                    if (span < 0) {
                        lo += span;
                    } else {
                        hi += span;
                    }
                }
                if (lo < 0 || hi > us[a] - 1) {
                    return null;
                }
            }
            return u;
        }

        /// <summary>Whether the offsets of a form visit each value of a tensor of <paramref name="length"/> exactly once.</summary>
        private static bool IsBijection(Space space, long b, Dictionary<int, long> coef, int length) {
            if (b != 0) {
                return false;
            }
            var steps = new List<(long c, int n)>();
            foreach (int id in space.Order) {
                int n = space.Size[id];
                if (n == 1) {
                    continue;
                }
                long c = coef.TryGetValue(id, out long value) ? value : 0;
                if (c <= 0) {
                    return false;
                }
                steps.Add((c, n));
            }
            long expected = 1;
            foreach (var (c, n) in steps.OrderBy(s => s.c)) {
                if (c != expected) {
                    return false;
                }
                expected *= n;
            }
            return expected == length;
        }

        /// <summary>
        /// Drops axes of size 1 and merges neighbor axes that every form reads contiguously, then fills the launch and
        /// the modes.
        /// </summary>
        private static bool Collapse(Space space, List<(int slot, long @base, Dictionary<int, long> coef)> forms, FusedProgram program, Launch launch) {
            var ids = space.Order.Where(id => space.Size[id] > 1).ToList();
            var axes = new List<(long size, long[] stride)>(); // inner axis first
            for (int a = ids.Count - 1; a >= 0; a--) {
                int id = ids[a];
                var st = forms.Select(f => f.coef.TryGetValue(id, out long c) ? c : 0).ToArray();
                if (axes.Count > 0) {
                    var (innerSize, innerStride) = axes[axes.Count - 1];
                    bool merge = true;
                    for (int j = 0; j < st.Length; j++) {
                        merge &= st[j] == innerStride[j] * innerSize;
                    }
                    if (merge) {
                        axes[axes.Count - 1] = (innerSize * space.Size[id], innerStride);
                        continue;
                    }
                }
                axes.Add((space.Size[id], st));
            }
            int rank = axes.Count;
            if (rank > FusedArgs.MaxRank) {
                return Fail($"{rank} axes after collapsing, more than {FusedArgs.MaxRank}");
            }
            launch.Rank = rank;
            for (int a = 0; a < rank; a++) {
                launch.Dims[a] = (int)axes[rank - 1 - a].size;
            }
            var contiguous = new long[rank];
            long stride = 1;
            for (int a = rank - 1; a >= 0; a--) {
                contiguous[a] = stride;
                stride *= launch.Dims[a];
            }
            var modes = new char[program.InputCount + 1 + program.Outputs.Count];
            for (int j = 0; j < program.Outputs.Count; j++) {
                modes[program.InputCount + 1 + j] = 'R'; // the forms below overwrite all but the reduction's result
            }
            for (int f = 0; f < forms.Count; f++) {
                var (slot, b, _) = forms[f];
                var s = new int[FusedArgs.MaxRank];
                bool full = b == 0, zero = true;
                for (int a = 0; a < rank; a++) {
                    long value = axes[rank - 1 - a].stride[f];
                    if (value < int.MinValue || value > int.MaxValue) {
                        return Fail("a stride out of the int range");
                    }
                    s[a] = (int)value;
                    full &= value == contiguous[a];
                    zero &= value == 0;
                }
                if (b < int.MinValue || b > int.MaxValue) {
                    return Fail("an offset out of the int range");
                }
                launch.Base[slot] = (int)b;
                launch.Strides[slot] = s;
                char mode = full ? 'F' : zero ? 'S' : 'B';
                if (slot < OutputSlot && program.HasTerms(slot)) {
                    mode = 'B'; // the lookups add to the offset of each value
                }
                if (slot < OutputSlot) {
                    modes[slot] = mode;
                } else if (slot < ConcatSlot) {
                    modes[program.InputCount + 1 + slot - OutputSlot] = mode == 'F' ? 'F' : 'B';
                }
            }
            modes[program.InputCount] = '/';
            launch.Modes = new string(modes);
            // A row kernel walks rows in order, and a lookup reads its table along the innermost axis: no tiles.
            launch.TileAxis = program.HasRow || program.LookupCount > 0 ? -1 : TileAxis(forms, launch);
            if (launch.TileAxis >= 0) {
                launch.Modes += "/T";
            }
            return true;
        }

        /// <summary>
        /// The axis to tile with the innermost one, or -1: the axis along which the most forms that step across the
        /// innermost axis are contiguous, as a transposed read is.
        /// </summary>
        private static int TileAxis(List<(int slot, long @base, Dictionary<int, long> coef)> forms, Launch launch) {
            int rank = launch.Rank;
            if (rank < 2) {
                return -1;
            }
            var votes = new int[rank];
            foreach (var (slot, _, _) in forms) {
                if (slot >= ConcatSlot) {
                    continue;
                }
                var s = launch.Strides[slot];
                if (Math.Abs(s[rank - 1]) <= 1) {
                    continue;
                }
                for (int a = rank - 2; a >= 0; a--) {
                    if (Math.Abs(s[a]) == 1) {
                        votes[a]++;
                        break;
                    }
                }
            }
            int best = -1;
            for (int a = 0; a < rank - 1; a++) {
                if (votes[a] > 0 && (best < 0 || votes[a] > votes[best])) {
                    best = a;
                }
            }
            return best;
        }

        /// <summary>The number of tiles of <paramref name="size"/> by <paramref name="size"/> values over the tiled axes, times the other axes.</summary>
        public static int Tiles(Launch launch, int size) {
            int tiles = 1;
            for (int a = 0; a < launch.Rank; a++) {
                tiles *= a == launch.Rank - 1 || a == launch.TileAxis ? (launch.Dims[a] + size - 1) / size : launch.Dims[a];
            }
            return tiles;
        }
    }
}
