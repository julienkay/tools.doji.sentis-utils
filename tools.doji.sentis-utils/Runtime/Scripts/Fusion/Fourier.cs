using System;
using System.Collections.Generic;
using System.Linq;
using EValue = SentisFlatBuffer.EValue;
using Unity.InferenceEngine;
using Unity.InferenceEngine.Google.FlatBuffers;
using Unity.Profiling;
using UnityEngine;
using L = Unity.InferenceEngine.Layers;

namespace Doji.AI.Fusion {
    /// <summary>Recognizes orthonormal, separable real 2D DFTs before elementwise fusion.</summary>
    public static class Fourier {
        /// <summary>GPU schedules that used the original subgraph because a runtime shape differed.</summary>
        public static int ShapeFallbacks { get; private set; }

        /// <summary>Reset the diagnostic counter before measuring a Worker.</summary>
        public static void ResetCounters() => ShapeFallbacks = 0;

        /// <summary>Replace verified regions with supported kernels from the generated shader. Apply before Worker construction.</summary>
        public static int Apply(Model model, ComputeShader shader) =>
            Rewrite(model, shader, null, null);

        internal static int Rewrite(Model model, ComputeShader shader, ISet<string> collect, Func<int, byte[]> read) {
            if (collect == null && (!shader || !SystemInfo.supportsComputeShaders))
                return 0;
            var matcher = new Matcher(model, read);
            var remove = new HashSet<Layer>();
            var replace = new Dictionary<Layer, Layer>();
            var kernels = new Dictionary<string, ComputeFunction>();
            foreach (var end in model.layers) {
                if (end is not (L.Add or L.Reshape) || !matcher.TryMatch(end, out var region) ||
                    region.Nodes.Overlaps(remove))
                    continue;

                string key = (region.Inverse ? "Inverse" : "Forward") + region.Size;
                if (!kernels.TryGetValue(key, out var fn)) {
                    if (collect != null)
                        collect.Add(key);
                    else if (shader.HasKernel(key) && shader.IsSupported(shader.FindKernel(key)))
                        fn = new ComputeFunction(shader, key);
                    kernels.Add(key, fn);
                }
                if (fn == null && collect == null)
                    continue;
                remove.UnionWith(region.Nodes);
                replace.Add(end, new FourierLayer(region, end.outputs[0], fn));
            }
            if (replace.Count > 0) {
                model.layers.RemoveAll(l => remove.Contains(l) && !replace.ContainsKey(l));
                for (int i = 0; i < model.layers.Count; i++)
                    if (replace.TryGetValue(model.layers[i], out var layer))
                        model.layers[i] = layer;
            }
            return replace.Count;
        }

        private sealed class Region {
            public bool Inverse;
            public int Size, Channels, Source;
            public readonly HashSet<Layer> Nodes = new();
            public Layer[] Ordered;
        }

        private sealed class Matcher {
            private readonly GraphIndex graph;
            private readonly TensorSizes sizes;
            private readonly Dictionary<int, int> constants;
            private readonly Dictionary<Layer, int> order;
            private readonly Func<int, byte[]> read;
            private readonly Model model;
            private readonly Dictionary<(int, string), float[]> reference = new();
            private Region current;

            public Matcher(Model model, Func<int, byte[]> read) {
                this.model = model;
                this.read = read;
                graph = new GraphIndex(model);
                sizes = new TensorSizes(model, null);
                constants = model.constants.Select((c, i) => (c.index, i)).ToDictionary(p => p.index, p => p.i);
                order = model.layers.Select((l, i) => (l, i)).ToDictionary(p => p.l, p => p.i);
            }

            // Follow tensor edges. The importer can schedule unrelated branches between two products.
            private bool Op<T>(int tensor, out int a, out int b) where T : Layer {
                a = b = -1;
                if (graph.Producer(tensor) is not T layer || layer.inputs.Length != 2 || layer.outputs.Length != 1)
                    return false;
                current.Nodes.Add(layer);
                a = layer.inputs[0];
                b = layer.inputs[1];
                return true;
            }

            private bool Scalar(int t, int value) =>
                graph.TryGetInts(t, out var data) && data.Length == 1 && data[0] == value;

            private bool Select(int tensor, int part, out int pair) {
                pair = -1;
                if (graph.Producer(tensor) is not L.Select select || select.inputs.Length != 3 ||
                    !Scalar(select.inputs[1], 2) || !Scalar(select.inputs[2], part))
                    return false;
                current.Nodes.Add(select);
                pair = select.inputs[0];
                return true;
            }

            private bool Matrix(int tensor, string key) {
                int n = current.Size, k = n / 2 + 1;
                int rows = key[0] == 'i' ? k : n, cols = key[0] == 'w' ? k : n;
                if (!constants.TryGetValue(tensor, out int index))
                    return false;
                var c = model.constants[index];
                if (c.dataType != DataType.Float || c.shape != new TensorShape(rows, cols))
                    return false;
                if (!reference.TryGetValue((n, key), out var basis)) {
                    basis = new float[rows * cols];
                    for (int y = 0; y < rows; y++) {
                        double scale = (key[0] == 'i' && y > 0 && y < n / 2 ? 2 : 1) / Math.Sqrt(n);
                        for (int x = 0; x < cols; x++) {
                            double angle = 2 * Math.PI * y * x / n;
                            basis[y * cols + x] = (float)(scale * (key[1] == 'c' ? Math.Cos(angle) : -Math.Sin(angle)));
                        }
                    }
                    reference.Add((n, key), basis);
                }
                if (c.array.Array != null)
                    return Equal(c.AsSpan<float>(), basis);
                if (read == null)
                    return false;
                var bytes = read(index);
                return Equal(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(bytes.AsSpan()), basis);
            }

            private static bool Equal(ReadOnlySpan<float> a, float[] b) {
                if (a.Length != b.Length)
                    return false;
                for (int i = 0; i < b.Length; i++)
                    if (!(Math.Abs(a[i] - b[i]) <= 1e-12f))
                        return false;
                return true;
            }

            private bool Shape(int tensor, int rank) {
                if (!graph.TryGetInts(tensor, out var s) || s.Length != rank || s[0] != 1 ||
                    s[1] <= 0 || (rank == 4 ? s[1] % 2 != 0 : s[2] != 2))
                    return false;
                current.Channels = rank == 4 ? s[1] / 2 : s[1];
                current.Size = s[rank - 2];
                return current.Channels <= 65535 && current.Size is 32 or 64 && s[rank - 1] == current.Size / 2 + 1;
            }

            private bool Forward(int end) {
                return Op<L.Reshape>(end, out int packed, out int shape) && Shape(shape, 4) &&
                    Op<L.Concat>(packed, out int re, out int im) && ((L.Concat)graph.Producer(packed)).axis == 2 &&
                    Op<L.Unsqueeze>(re, out int real, out int a) && Scalar(a, 2) &&
                    Op<L.Unsqueeze>(im, out int imag, out int b) && Scalar(b, 2) &&
                    Op<L.Sub>(real, out int cr, out int si) && Op<L.Add>(imag, out int sr, out int ci) &&
                    Op<L.MatMul>(cr, out int hc, out int wr) && Op<L.MatMul>(si, out int hs, out int wi) &&
                    Op<L.MatMul>(sr, out int hs2, out int wr2) && Op<L.MatMul>(ci, out int hc2, out int wi2) &&
                    hc == hc2 && hs == hs2 && wr == wr2 && wi == wi2 &&
                    Op<L.MatMul>(wr, out current.Source, out int wc) && Op<L.MatMul>(wi, out int x, out int ws) &&
                    x == current.Source && Matrix(hc, "hc") && Matrix(hs, "hs") && Matrix(wc, "wc") && Matrix(ws, "ws");
            }

            private bool Inverse(int end) {
                return Op<L.Add>(end, out int u, out int v) &&
                    Op<L.MatMul>(u, out int rh, out int ic) && Op<L.MatMul>(v, out int ih, out int isine) &&
                    Op<L.Add>(rh, out int cr, out int si) && Op<L.Sub>(ih, out int ci, out int sr) &&
                    Op<L.MatMul>(cr, out int hc, out int r) && Op<L.MatMul>(si, out int hs, out int i) &&
                    Op<L.MatMul>(ci, out int hc2, out int i2) && Op<L.MatMul>(sr, out int hs2, out int r2) &&
                    hc == hc2 && hs == hs2 && r == r2 && i == i2 &&
                    Select(r, 0, out int pair) && Select(i, 1, out int pair2) && pair == pair2 &&
                    Op<L.Reshape>(pair, out current.Source, out int shape) && Shape(shape, 5) &&
                    Matrix(hc, "hc") && Matrix(hs, "hs") && Matrix(ic, "ic") && Matrix(isine, "is");
            }

            public bool TryMatch(Layer end, out Region region) {
                current = region = new Region { Inverse = end is L.Add };
                int output = end.outputs[0];
                if (!(current.Inverse ? Inverse(output) : Forward(output)) || current.Nodes.Count != 12)
                    return false;
                foreach (var layer in current.Nodes) {
                    if (!order.ContainsKey(layer))
                        return false;
                    int t = layer.outputs[0];
                    if (t != output && (graph.IsOutput(t) || graph.Readers(t).Any(p => !current.Nodes.Contains(p.layer))))
                        return false;
                }
                int n = current.Size, c = current.Channels;
                var real = new TensorShape(1, c, n, n);
                var packed = new TensorShape(1, 2 * c, n, n / 2 + 1);
                if (sizes.DataTypeOf(current.Source) != DataType.Float ||
                    (sizes.TryGetShape(current.Source, out var x) && x != (current.Inverse ? packed : real)) ||
                    !sizes.TryGetShape(output, out var y) || y != (current.Inverse ? real : packed))
                    return false;
                current.Ordered = current.Nodes.OrderBy(l => order[l]).ToArray();
                return true;
            }
        }

        private sealed class FourierLayer : Layer {
            private static readonly ProfilerMarker Marker = new("Fourier2D");
            private static readonly int X = Shader.PropertyToID("Xptr"), O = Shader.PropertyToID("Optr");
            private readonly ComputeFunction kernel;
            private readonly Region region;
            private readonly int firstCpu;

            public FourierLayer(Region region, int output, ComputeFunction kernel)
                : base(new[] { output }, Inputs(region, out int firstCpu)) {
                this.region = region;
                this.kernel = kernel;
                this.firstCpu = firstCpu;
            }

            // Keep the original constants available for CPU execution.
            private static int[] Inputs(Region r, out int firstCpu) {
                var ids = new List<int> { r.Source };
                var cpu = new HashSet<int>();
                var produced = new HashSet<int>(r.Nodes.Select(l => l.outputs[0]));
                foreach (var l in r.Ordered)
                    for (int i = 0; i < l.inputs.Length; i++) {
                        int t = l.inputs[i];
                        if (l.IsInputCPURead(i)) cpu.Add(t);
                        else if (!produced.Contains(t) && !ids.Contains(t)) ids.Add(t);
                    }
                firstCpu = ids.Count;
                ids.AddRange(cpu.OrderBy(t => t));
                return ids.ToArray();
            }

            public override ProfilerMarker profilerMarker => Marker;
            public override string opName => "Fourier2D";
            internal override string category => "Custom";
            internal override int OutputCount => 1;
            internal override bool IsInputCPURead(int i) => i >= firstCpu;
            internal override string[] GetInputNames() => inputs.Select(t => "input" + t).ToArray();
            internal override string[] GetOutputNames() => new[] { "output" };
            internal override void SerializeFields(FlatBufferBuilder b, List<Offset<EValue>> v) =>
                throw new NotSupportedException("Save the original model before Fourier.Apply.");
            internal override void InferPartial(PartialInferenceContext ctx) {
                foreach (var l in region.Ordered) l.InferPartial(ctx);
            }
            internal override void Execute(ExecutionContext ctx) {
                // Shape inference loses some spatial dimensions after a Pad. Check the actual tensor before scheduling.
                int n = region.Size, c = region.Channels;
                var real = new TensorShape(1, c, n, n);
                var packed = new TensorShape(1, c * 2, n, n / 2 + 1);
                var x = (Tensor<float>)ctx.storage.GetTensor(inputs[0]);
                bool fits = x.shape == (region.Inverse ? packed : real);
                if (ctx.backend is not GPUComputeBackend gpu || kernel == null || !fits) {
                    if (!fits && ctx.backend is GPUComputeBackend) ShapeFallbacks++;
                    foreach (var l in region.Ordered) l.Execute(ctx);
                    foreach (var l in region.Ordered)
                        if (l.outputs[0] != outputs[0]) {
                            ctx.storage.Dispose(ctx.storage.GetTensor(l.outputs[0]));
                            ctx.storage.Store(l.outputs[0], null);
                        }
                    return;
                }
                var shape = region.Inverse ? real : packed;
                var y = (Tensor<float>)ctx.storage.AllocateTensorAndStore(outputs[0], shape, DataType.Float, BackendType.GPUCompute);
                var cb = gpu.GetCommandBuffer();
                cb.SetTensorAsBuffer(kernel, X, ComputeTensorData.Pin(x));
                cb.SetTensorAsBuffer(kernel, O, ComputeTensorData.Pin(y));
                cb.Dispatch(kernel, c * (n == 32 ? 128 : 256), 1, 1);
            }
        }
    }
}
