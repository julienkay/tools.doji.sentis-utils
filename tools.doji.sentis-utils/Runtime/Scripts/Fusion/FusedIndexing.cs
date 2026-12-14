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

        /// <summary>Whether <paramref name="layer"/> is a layout layer that <see cref="TryPlan"/> can map.</summary>
        public static bool IsLayout(Layer layer) => layer is L.Reshape or L.Flatten or L.Squeeze or L.Unsqueeze or L.Identity or
            L.Transpose or L.MoveDim or L.Slice or L.Narrow or L.Select or L.Split or L.Expand or L.Concat;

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
            /// <summary>
            /// One letter per read and per output: F (full), S (scalar), B (strided), separated by a slash, and "/T"
            /// at the end for a tiled kernel.
            /// </summary>
            public string Modes;
            /// <summary>
            /// For a program with a closing reduction: the length of a row, the last axis of the reduction's input. The
            /// rows are the runs of <see cref="RowLength"/> output positions; there are <see cref="Length"/> /
            /// <see cref="RowLength"/> of them.
            /// </summary>
            public int RowLength;
            public int Rows => RowLength == 0 ? 0 : Length / RowLength;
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
            var shapes = launch.Shapes;
            try {
                foreach (var layer in sublayers) {
                    for (int slot = 0; slot < layer.inputs.Length; slot++) {
                        int t = layer.inputs[slot];
                        if (t < 0 || layer.IsInputCPURead(slot) || shapes.ContainsKey(t)) {
                            continue;
                        }
                        if (shapeOf(t) is not { } s) {
                            return false;
                        }
                        shapes[t] = s;
                    }
                    if (!TryForward(layer, shapes, intsOf)) {
                        return false;
                    }
                }
                return TryMap(program, graph, intsOf, launch);
            } catch (Exception) {
                // An invalid shape or index throws in TensorShape and ShapeInference: the layers will report it.
                return false;
            }
        }

        private static int[] Ints(Func<int, int[]> intsOf, Layer layer, int slot, bool optional) {
            int t = slot < layer.inputs.Length ? layer.inputs[slot] : -1;
            if (t < 0) {
                return optional ? null : throw new InvalidOperationException("Missing shape input.");
            }
            return intsOf(t) ?? throw new InvalidOperationException("Shape input not known.");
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
                case L.ReduceSum or L.ReduceMean: {
                    bool keepdims = layer is L.ReduceSum sum ? sum.keepdims : ((L.ReduceMean)layer).keepdims;
                    s[layer.outputs[0]] = x.Reduce(Ints(ints, layer, 1, false), keepdims);
                    return true;
                }
                case L.Softmax or L.RMSNormalization or L.LayerNormalization:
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

            public int AddAxis(int size) {
                Size.Add(size);
                return Size.Count - 1;
            }

            public Map NewMap(int rank) {
                var map = new Map(rank);
                _maps.Add(map);
                return map;
            }

            /// <summary>Splits axis <paramref name="id"/> into an outer and an inner axis of size <paramref name="inner"/>, in every map.</summary>
            public void Split(int id, int inner, out int outerId, out int innerId) {
                outerId = AddAxis(Size[id] / inner);
                innerId = AddAxis(inner);
                int position = Order.IndexOf(id);
                Order[position] = outerId;
                Order.Insert(position + 1, innerId);
                Size[id] = 1;
                foreach (var map in _maps) {
                    foreach (var row in map.Rows) {
                        if (row.TryGetValue(id, out long c)) {
                            row.Remove(id);
                            row[outerId] = c * inner;
                            row[innerId] = c;
                        }
                    }
                }
            }
        }

        /// <summary>The coordinate along each axis of a tensor: Base[a] + the sum of Rows[a][id] * position[id].</summary>
        private sealed class Map {
            public readonly long[] Base;
            public readonly Dictionary<int, long>[] Rows;

            public Map(int rank) {
                Base = new long[rank];
                Rows = new Dictionary<int, long>[rank];
                for (int a = 0; a < rank; a++) {
                    Rows[a] = new Dictionary<int, long>();
                }
            }

            public void Copy(int to, Map from, int a) {
                Base[to] = from.Base[a];
                foreach (var (id, c) in from.Rows[a]) {
                    Rows[to][id] = c;
                }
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
            if (graph.Reduction != null) {
                if (domain.rank == 0) {
                    return false;
                }
                launch.RowLength = domain[-1];
                if (launch.RowLength == 0) {
                    return false; // empty rows: the layers write what a reduction of nothing gives
                }
                if (program.Row.PerRow && shapes[graph.Reduction.outputs[0]].length != launch.Rows) {
                    return false; // the Reduce does not reduce the last axis alone
                }
            }
            var space = new Space();
            var root = space.NewMap(domain.rank);
            for (int a = 0; a < domain.rank; a++) {
                if (domain[a] > 1) {
                    int id = space.AddAxis(domain[a]);
                    space.Order.Add(id);
                    root.Rows[a][id] = 1;
                }
            }
            var maps = new Map[graph.Nodes.Length];
            foreach (int n in graph.Sinks) {
                var shape = shapes[graph.Nodes[n].Tensor];
                if (shape.length != domain.length || !SameUpToLeadingOnes(shape, domain)) {
                    return false;
                }
                maps[n] = Restrict(space, root, domain, shape);
            }
            for (int n = 0; n < graph.Nodes.Length; n++) {
                var node = graph.Nodes[n];
                if (node.Parent < 0) {
                    continue;
                }
                maps[n] = Step(space, maps[node.Parent], graph.Nodes[node.Parent].Tensor, node, shapes, ints);
                if (maps[n] == null) {
                    return false;
                }
            }
            if (launch.Length == 0) {
                launch.Modes = "";
                return true;
            }

            // The forms over the space axes.
            var forms = new List<(int slot, long @base, Dictionary<int, long> coef)>();
            for (int k = 0; k < program.InputCount; k++) {
                int node = graph.ReadNodes[k];
                var (b, coef) = Linear(maps[node], shapes[graph.Nodes[node].Tensor]);
                forms.Add((k, b, coef));
            }
            for (int j = 0; j < program.Outputs.Count; j++) {
                int node = graph.OutputNodes[j];
                if (node < 0) {
                    continue; // the reduction's result: by row, or at the position of its input value
                }
                var shape = shapes[graph.Nodes[node].Tensor];
                var (b, coef) = Linear(maps[node], shape);
                if (!IsBijection(space, b, coef, shape.length)) {
                    return false; // the output would be written in part, or twice
                }
                forms.Add((OutputSlot + j, b, coef));
            }
            for (int q = 0; q < graph.ConcatNodes.Length; q++) {
                int node = graph.ConcatNodes[q];
                var concat = graph.ConcatLayers[q];
                var shape = shapes[graph.Nodes[node].Tensor];
                int axis = shape.Axis(concat.axis);
                forms.Add((ConcatSlot + q, maps[node].Base[axis], maps[node].Rows[axis]));
                int offset = 0;
                for (int i = 0; i < concat.inputs.Length - 1; i++) {
                    offset += shapes[concat.inputs[i]][axis];
                    launch.Splits[2 * q + i] = offset;
                }
            }
            return Collapse(space, forms, program, launch);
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
                case L.Concat c: {
                    int axis = vs.Axis(c.axis);
                    int offset = 0;
                    for (int i = 0; i < node.Slot; i++) {
                        offset += shapes[c.inputs[i]][axis];
                    }
                    var u = Copy(space, v);
                    Scale(u, axis, -offset, 1);
                    return u;
                }
            }
            return null;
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
                if (n % m != 0) {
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
                return false;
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
                        return false;
                    }
                    s[a] = (int)value;
                    full &= value == contiguous[a];
                    zero &= value == 0;
                }
                if (b < int.MinValue || b > int.MaxValue) {
                    return false;
                }
                launch.Base[slot] = (int)b;
                launch.Strides[slot] = s;
                char mode = full ? 'F' : zero ? 'S' : 'B';
                if (slot < OutputSlot) {
                    modes[slot] = mode;
                } else if (slot < ConcatSlot) {
                    modes[program.InputCount + 1 + slot - OutputSlot] = mode == 'F' ? 'F' : 'B';
                }
            }
            modes[program.InputCount] = '/';
            launch.Modes = new string(modes);
            // A row kernel walks rows in order: no tiles.
            launch.TileAxis = program.HasRow ? -1 : TileAxis(forms, launch);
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
