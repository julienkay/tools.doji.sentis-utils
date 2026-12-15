using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using Doji.AI.Fusion;
using Doji.Gguf;
using Unity.InferenceEngine;
using UnityEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Crisp.CensusProbe {

    /// <summary>
    /// E2E_MODE crispfull: one whole Crisp upscale (512 x 512 color image to 2048 x 2048, Real-ESRGAN General x4v3,
    /// defaults: tiles of 256 with 16 overlap, clamped edges, fidelity lock of 6 iterations) three ways: Crisp's own
    /// pipeline (TextureUpscale.Run on GpuImageOps), the model alone on the 4 tiles, and the whole upscale as one
    /// FunctionalGraph (pack, the network on each tile, unpack, fidelity lock, Finish), unfused and compiled.
    /// </summary>
    internal static class CrispFull {

        private static readonly string Gguf = ProbePaths.Hub("models--julienkay--Real-ESRGAN-gguf/snapshots/3b43f510667a1c79bccfd05aefb7277cfee743f2/realesr-general-x4v3-Q8_0.gguf");
        private const int Low = 512, Scale = 4, High = Low * Scale, Tile = 256, Overlap = 16, In = Tile + 2 * Overlap, Iterations = 6;
        private const int Runs = 7;
        private static readonly bool NoLock = Environment.GetEnvironmentVariable("E2E_NO_LOCK") == "1";
        private static Action<string> s_Log;

        private static FunctionalTensor Ints(int count, Func<int, int> value) =>
            F.Constant(new Tensor<int>(new TensorShape(count), Enumerable.Range(0, count).Select(value).ToArray()));

        private static FunctionalTensor Floats(TensorShape shape, Func<int, float> value) =>
            F.Constant(new Tensor<float>(shape, Enumerable.Range(0, shape.length).Select(value).ToArray()));

        private static int Clamp(int i, int size) => i < 0 ? 0 : i >= size ? size - 1 : i;

        /// <summary>SRVGGNetCompact, as GgufConvNetworks.Srvgg builds it.</summary>
        private static FunctionalTensor Srvgg(GgufConvWeights w, FunctionalTensor x, int convs, int scale) {
            var h = x;
            int layer = 0;
            for (int i = 0; i <= convs; i++) {
                h = w.Conv(h, $"body.{layer++}");
                h = F.PRelu(h, w.Channels($"body.{layer++}.weight"));
            }
            h = w.Conv(h, $"body.{layer}");
            h = h.PixelShuffle(scale);
            return h + F.Interpolate(x, scaleFactor: new float[] { scale, scale });
        }

        /// <summary>The whole upscale of a 512 x 512 RGBA image with constant alpha, as one graph.</summary>
        public static ModelFile WholeGraph(bool batched) {
            var file = GgufFile.Open(Gguf);
            var graph = new FunctionalGraph();
            var w = new GgufConvWeights(file, graph);
            int convs = file.GetValue<int>("srvggnet.num_conv");
            int scale = file.GetValue<int>("srvggnet.upscale");
            var low = graph.AddInput<float>(new TensorShape(Low, Low, 4), "low");
            int tiles = Low / Tile;
            var packed = new List<FunctionalTensor>();
            for (int ty = 0; ty < tiles; ty++) {
                for (int tx = 0; tx < tiles; tx++) {
                    int x0 = tx * Tile, y0 = ty * Tile;
                    // PackTile: rows bottom-up to top-down, clamped context, RGB, planar.
                    var t = low.IndexSelect(0, Ints(In, r => Clamp(y0 - Overlap + (In - 1 - r), Low)));
                    t = t.IndexSelect(1, Ints(In, c => Clamp(x0 - Overlap + c, Low)));
                    t = t.Narrow(2, 0, 3).Permute(new[] { 2, 0, 1 }).Reshape(new[] { 1, 3, In, In });
                    packed.Add(t);
                }
            }
            var outputs = new List<FunctionalTensor>();
            if (batched) {
                var result = Srvgg(w, F.Concat(packed.ToArray(), 0), convs, scale);
                for (int k = 0; k < packed.Count; k++) {
                    outputs.Add(result.Narrow(0, k, 1));
                }
            } else {
                foreach (var t in packed) {
                    outputs.Add(Srvgg(w, t, convs, scale));
                }
            }
            int outSize = In * Scale, region = Tile * Scale, skip = Overlap * Scale;
            var rows = new List<FunctionalTensor>();
            for (int ty = 0; ty < tiles; ty++) {
                var cols = new List<FunctionalTensor>();
                for (int tx = 0; tx < tiles; tx++) {
                    // UnpackTile: the kept center, rows top-down to bottom-up, channels last.
                    var r = outputs[ty * tiles + tx].Narrow(3, skip, region);
                    r = r.IndexSelect(2, Ints(region, j => outSize - 1 - skip - j));
                    cols.Add(r.Reshape(new[] { 3, region, region }).Permute(new[] { 1, 2, 0 }));
                }
                rows.Add(F.Concat(cols.ToArray(), 1));
            }
            var high = F.Concat(rows.ToArray(), 0);
            var lowRgb = low.Narrow(2, 0, 3);
            for (int i = 0; i < (NoLock || s_NoLockOverride ? 0 : Iterations); i++) {
                high = Iteration(high, lowRgb, 3);
            }
            // Finish: clamp; alpha is the constant alpha of the source.
            var alpha = Floats(new TensorShape(High, High, 1), _ => 1f);
            graph.AddOutput(F.Concat(new[] { F.Clamp(high, 0f, 1f), alpha }, 2), "pixels");
            return w.Compile();
        }

        /// <summary>One fidelity lock iteration over <paramref name="c"/> channels, as CrispGpuGraphs.Iteration.</summary>
        private static FunctionalTensor Iteration(FunctionalTensor high, FunctionalTensor low, int c) {
            var mean = F.ReduceMean(high.Reshape(new[] { Low, Scale, Low, Scale, c }), new[] { 1, 3 }, keepdim: false);
            var residual = low - mean;
            float[] weights = ImageBackend.GaussianKernel(1f);
            int radius = weights.Length / 2;
            FunctionalTensor rowsBlur = null;
            for (int k = -radius; k <= radius; k++) {
                int kk = k;
                var term = residual.IndexSelect(1, Ints(Low, x => Clamp(x + kk, Low))) * weights[k + radius];
                rowsBlur = rowsBlur == null ? term : rowsBlur + term;
            }
            FunctionalTensor blur = null;
            for (int k = -radius; k <= radius; k++) {
                int kk = k;
                var term = rowsBlur.IndexSelect(0, Ints(Low, y => Clamp(y + kk, Low))) * weights[k + radius];
                blur = blur == null ? term : blur + term;
            }
            static int Floor(int i) => (int)Math.Floor((i + 0.5f) / Scale - 0.5f);
            static float Frac(int i) {
                float s = (i + 0.5f) / Scale - 0.5f;
                return s - (int)Math.Floor(s);
            }
            var r0 = blur.IndexSelect(0, Ints(High, y => Clamp(Floor(y), Low)));
            var r1 = blur.IndexSelect(0, Ints(High, y => Clamp(Floor(y) + 1, Low)));
            var x0 = Ints(High, x => Clamp(Floor(x), Low));
            var x1 = Ints(High, x => Clamp(Floor(x) + 1, Low));
            var fx = Floats(new TensorShape(1, High, 1), Frac);
            var fy = Floats(new TensorShape(High, 1, 1), Frac);
            var a0 = r0.IndexSelect(1, x0);
            var a = a0 + (r0.IndexSelect(1, x1) - a0) * fx;
            var b0 = r1.IndexSelect(1, x0);
            var b = b0 + (r1.IndexSelect(1, x1) - b0) * fx;
            return high + (a + (b - a) * fy);
        }

        /// <summary>Crisp's network, compiled: GgufConvModel with ElementwiseFusion applied for tiles of 288.</summary>
        private sealed class FusedTileModel : ITileUpscaler, IDisposable {

            private readonly ModelFile _file;
            private readonly TileWorker _worker;

            public FusedTileModel(bool fused) {
                _file = NetworkFile(out int scale);
                Scale = scale;
                if (fused) {
                    _file.EditModel(m => ElementwiseFusion.Apply(m, TileShapes));
                }
                _worker = new TileWorker(_file.CreateWorker(BackendType.GPUCompute));
            }

            public int Scale { get; }

            public BackendType BackendType => BackendType.GPUCompute;

            public Tensor<float> GetInput(int width, int height) => _worker.GetInput(width, height, "fused");

            public Tensor<float> RunInput() => _worker.RunInput("fused");

            public void Dispose() {
                _worker.Dispose();
                _file.Dispose();
            }
        }

        private static readonly Dictionary<string, TensorShape> TileShapes = new() { { "input", new TensorShape(1, 3, In, In) } };

        /// <summary>Crisp's own network graph, as GgufConvModel builds it.</summary>
        private static ModelFile NetworkFile(out int scale) => GgufConvNetworks.Build(GgufFile.Open(Gguf), out scale);

        /// <summary>The keys of Crisp's network compiled for tiles of 288.</summary>
        public static ICollection<string> NetworkKeys() {
            ICollection<string> keys = null;
            using var file = NetworkFile(out _);
            file.EditModel(m => keys = FusionCodegen.Keys(m, TileShapes));
            return keys;
        }

        public static IEnumerable<ModelFile> Graphs() {
            yield return WholeGraph(false);
            yield return WholeGraph(true);
        }

        private static ImageBuffer Source() {
            var image = new ImageBuffer(Low, Low, false);
            var random = new System.Random(5);
            // A smooth image with some noise, so the network sees structure.
            for (int y = 0; y < Low; y++) {
                for (int x = 0; x < Low; x++) {
                    int i = (y * Low + x) * 4;
                    image.Pixels[i] = 0.5f + 0.4f * Mathf.Sin(x * 0.05f) + 0.05f * (float)random.NextDouble();
                    image.Pixels[i + 1] = 0.5f + 0.4f * Mathf.Cos(y * 0.07f) + 0.05f * (float)random.NextDouble();
                    image.Pixels[i + 2] = 0.5f + 0.3f * Mathf.Sin((x + y) * 0.03f) + 0.05f * (float)random.NextDouble();
                    image.Pixels[i + 3] = 1f;
                }
            }
            return image;
        }

        private static double Median(List<double> v) {
            v.Sort();
            return v[v.Count / 2];
        }

        private static void Sync(Tensor t) {
            var one = new float[1];
            ComputeTensorData.Pin(t).buffer.GetData(one, 0, 0, 1);
        }

        /// <summary>Crisp's model against the graph's network on one tile, packed by Crisp and in the graph.</summary>
        public static void CheckModel(Action<string> log) {
            var source = Source();
            using var model = new GgufConvModel(Gguf);
            var ops = new GpuImageOps();
            using var low = ops.CreateTensor(new TensorShape(Low, Low, 4));
            ComputeTensorData.Pin(low).buffer.SetData(source.Pixels);
            var input = model.GetInput(In, In);
            ops.PackTile(low, input, 256, 0, Overlap, new[] { 0, 1, 2 }, EdgeMode.Clamp);
            var packedByCrisp = new float[input.shape.length];
            ComputeTensorData.Pin(input).buffer.GetData(packedByCrisp);
            var outCrisp = model.RunInput();
            var a = new float[outCrisp.shape.length];
            ComputeTensorData.Pin(outCrisp).buffer.GetData(a);

            // The network alone, on Crisp's packed tile.
            var file = GgufFile.Open(Gguf);
            var g1 = new FunctionalGraph();
            var w1 = new GgufConvWeights(file, g1);
            var x1 = g1.AddInput<float>(new TensorShape(1, 3, In, In), "input");
            g1.AddOutput(Srvgg(w1, x1, file.GetValue<int>("srvggnet.num_conv"), 4), "output");
            using (var mf = w1.Compile())
            using (var wk = mf.CreateWorker(BackendType.GPUCompute))
            using (var t = new Tensor<float>(new TensorShape(1, 3, In, In), packedByCrisp)) {
                wk.Schedule(t);
                var b = new float[a.Length];
                ComputeTensorData.Pin(wk.PeekOutput()).buffer.GetData(b);
                log($"CHECK network on crisp's tile: max diff {a.Zip(b, (p, q) => Math.Abs(p - q)).Max()}");
            }

            // Pack in the graph, then the network.
            var g2 = new FunctionalGraph();
            var w2 = new GgufConvWeights(file, g2);
            var l2 = g2.AddInput<float>(new TensorShape(Low, Low, 4), "low");
            int x0 = 256, y0 = 0;
            var tt = l2.IndexSelect(0, Ints(In, r => Clamp(y0 - Overlap + (In - 1 - r), Low)));
            tt = tt.IndexSelect(1, Ints(In, c => Clamp(x0 - Overlap + c, Low)));
            tt = tt.Narrow(2, 0, 3).Permute(new[] { 2, 0, 1 }).Reshape(new[] { 1, 3, In, In });
            g2.AddOutput(tt, "packed");
            g2.AddOutput(Srvgg(w2, tt, file.GetValue<int>("srvggnet.num_conv"), 4), "output");
            using (var mf = w2.Compile())
            using (var wk = mf.CreateWorker(BackendType.GPUCompute))
            using (var t = new Tensor<float>(new TensorShape(Low, Low, 4), source.Pixels)) {
                wk.Schedule(t);
                var p = new float[packedByCrisp.Length];
                ComputeTensorData.Pin(wk.PeekOutput(0)).buffer.GetData(p);
                var b = new float[a.Length];
                ComputeTensorData.Pin(wk.PeekOutput(1)).buffer.GetData(b);
                log($"CHECK graph pack vs crisp pack: max diff {packedByCrisp.Zip(p, (u, v) => Math.Abs(u - v)).Max()}; network after graph pack: max diff {a.Zip(b, (u, v) => Math.Abs(u - v)).Max()}");
            }
            // The tile (x0 256, y0 0) unpacked by hand from Crisp's model output, against Crisp's pipeline and the graph,
            // both without the fidelity lock.
            float Expected(int j, int i, int c) => a[c * (In * 4) * (In * 4) + (In * 4 - 1 - 64 - j) * (In * 4) + 64 + i];
            var crispOut = TextureUpscale.Run(source, model, null, new UpscaleOptions { FidelityLock = false }).Pixels;
            float[] graphOut;
            using (var whole = WholeGraphNoLock())
            using (var wk = CreateWorkerAfterLargeTranspose(whole))
            using (var t = new Tensor<float>(new TensorShape(Low, Low, 4), source.Pixels)) {
                wk.Schedule(t);
                graphOut = new float[High * High * 4];
                ComputeTensorData.Pin(wk.PeekOutput()).buffer.GetData(graphOut);
            }
            float dc = 0, dg = 0;
            for (int j = 0; j < 1024; j++) {
                for (int i = 0; i < 1024; i++) {
                    for (int c = 0; c < 3; c++) {
                        float e = Math.Clamp(Expected(j, i, c), 0f, 1f);
                        int k = (j * High + 1024 + i) * 4 + c;
                        dc = Math.Max(dc, Math.Abs(crispOut[k] - e));
                        dg = Math.Max(dg, Math.Abs(graphOut[k] - e));
                    }
                }
            }
            log($"CHECK tile (256, 0) unpacked by hand: crisp pipeline max diff {dc}, graph max diff {dg}");
            ops.Dispose();
        }

        private static ModelFile WholeGraphNoLock() {
            s_NoLockOverride = true;
            try {
                return WholeGraph(false);
            } finally {
                s_NoLockOverride = false;
            }
        }

        private static bool s_NoLockOverride;

        private static Worker CreateWorkerAfterLargeTranspose(ModelFile file) {
            file.UseLargeTranspose();
            return file.CreateWorker(BackendType.GPUCompute);
        }

        public static void Run(Action<string> log) {
            s_Log = log;
            string api = SystemInfo.graphicsDeviceType.ToString();
            var source = Source();
            var options = new UpscaleOptions { FidelityLock = !NoLock };

            // 1. Crisp's own pipeline.
            float[] crisp;
            using (var model = new GgufConvModel(Gguf)) {
                TextureUpscale.Run(source, model, null, options);
                var times = new List<double>();
                ImageBuffer result = null;
                for (int r = 0; r < Runs; r++) {
                    var sw = Stopwatch.StartNew();
                    result = TextureUpscale.Run(source, model, null, options);
                    times.Add(sw.Elapsed.TotalMilliseconds);
                }
                crisp = result.Pixels;
                s_Log($"FULL {api} crisp TextureUpscale.Run (upload, 4 tiles, lock, finish, download): {Median(times):F2} ms [{string.Join(", ", times.Select(t => t.ToString("F1")))}] backend {TextureUpscale.LastBackend}");

                // 2. The model alone on 4 tiles.
                var input = model.GetInput(In, In);
                var values = new float[input.shape.length];
                for (int i = 0; i < values.Length; i++) {
                    values[i] = 0.5f;
                }
                ComputeTensorData.Pin(input).buffer.SetData(values);
                times.Clear();
                for (int r = 0; r <= Runs; r++) {
                    var sw = Stopwatch.StartNew();
                    Tensor output = null;
                    for (int t = 0; t < 4; t++) {
                        output = model.RunInput();
                    }
                    Sync(output);
                    if (r > 0) {
                        times.Add(sw.Elapsed.TotalMilliseconds);
                    }
                }
                s_Log($"FULL {api} model alone, 4 tiles of {In}: {Median(times):F2} ms");
            }

            // 2b. Crisp's pipeline with its network compiled (the image operations as they are).
            using (var model = new FusedTileModel(true)) {
                FusionKernels.ResetCounters();
                var result = TextureUpscale.Run(source, model, null, options);
                var times = new List<double>();
                for (int r = 0; r < Runs; r++) {
                    var sw = Stopwatch.StartNew();
                    result = TextureUpscale.Run(source, model, null, options);
                    times.Add(sw.Elapsed.TotalMilliseconds);
                }
                float diff = 0;
                for (int i = 0; i < crisp.Length; i++) {
                    diff = Math.Max(diff, Math.Abs(result.Pixels[i] - crisp[i]));
                }
                s_Log($"FULL {api} crisp with compiled network: {Median(times):F2} ms [{string.Join(", ", times.Select(t => t.ToString("F1")))}], fallbacks {FusionKernels.Fallbacks}, max diff vs crisp {diff}");
                foreach (string key in FusionKernels.MissingKeys) {
                    s_Log($"FULL missing key {key}");
                }
                var input = model.GetInput(In, In);
                var values = Enumerable.Repeat(0.5f, input.shape.length).ToArray();
                ComputeTensorData.Pin(input).buffer.SetData(values);
                times.Clear();
                for (int r = 0; r <= Runs; r++) {
                    var sw = Stopwatch.StartNew();
                    Tensor output = null;
                    for (int t = 0; t < 4; t++) {
                        output = model.RunInput();
                    }
                    Sync(output);
                    if (r > 0) {
                        times.Add(sw.Elapsed.TotalMilliseconds);
                    }
                }
                s_Log($"FULL {api} compiled network alone, 4 tiles of {In}: {Median(times):F2} ms");
            }

            // 3. The whole upscale as one graph.
            using var low = new Tensor<float>(new TensorShape(Low, Low, 4), source.Pixels);
            bool skipUnfused = Environment.GetEnvironmentVariable("E2E_SKIP_UNFUSED") == "1";
            foreach (bool batched in new[] { false, true }) {
                foreach (bool fused in skipUnfused ? new[] { true } : new[] { false, true }) {
                    string label = $"{(batched ? "batched" : "4 tiles")} {(fused ? "compiled" : "unfused")}";
                    using var file = WholeGraph(batched);
                    int before = 0, after = 0, groups = 0;
                    file.EditModel(m => {
                        before = m.layers.Count;
                        if (fused) {
                            groups = ElementwiseFusion.Apply(m, new Dictionary<string, TensorShape>());
                        }
                        after = m.layers.Count;
                    });
                    int transposes = file.UseLargeTranspose();
                    FusionKernels.ResetCounters();
                    using var worker = file.CreateWorker(BackendType.GPUCompute);
                    var times = new List<double>();
                    var ends = new List<double>();
                    var pixels = new float[High * High * 4];
                    for (int r = 0; r <= Runs; r++) {
                        // As Crisp: upload, run, download.
                        var sw = Stopwatch.StartNew();
                        ComputeTensorData.Pin(low).buffer.SetData(source.Pixels);
                        worker.SetInput("low", low);
                        worker.Schedule();
                        var o = worker.PeekOutput();
                        Sync(o);
                        double gpu = sw.Elapsed.TotalMilliseconds;
                        ComputeTensorData.Pin(o).buffer.GetData(pixels, 0, 0, pixels.Length);
                        if (r > 0) {
                            times.Add(gpu);
                            ends.Add(sw.Elapsed.TotalMilliseconds);
                        }
                    }
                    float diff = 0;
                    int worst = 0;
                    double sum = 0;
                    var quadrant = new double[4];
                    for (int i = 0; i < pixels.Length; i++) {
                        float d = Math.Abs(pixels[i] - crisp[i]);
                        sum += d;
                        int px = i / 4 % High, py = i / 4 / High;
                        quadrant[(py >= High / 2 ? 2 : 0) + (px >= High / 2 ? 1 : 0)] += d;
                        if (d > diff) {
                            diff = d;
                            worst = i;
                        }
                    }
                    foreach (int xs in new[] { 200, 1100 }) {
                        var shifts = new List<string>();
                        for (int dy = -8; dy <= 8; dy += 4) {
                            for (int dx = -68; dx <= 68; dx += 4) {
                                double e = 0;
                                for (int y = 300; y < 700; y += 3) {
                                    for (int x = xs; x < xs + 700; x += 3) {
                                        int a = ((y + dy) * High + x + dx) * 4, b = (y * High + x) * 4;
                                        e += Math.Abs(pixels[a] - crisp[b]) + Math.Abs(pixels[a + 1] - crisp[b + 1]);
                                    }
                                }
                                shifts.Add($"{dx},{dy}:{e:F0}");
                            }
                        }
                        s_Log($"FULL shifts x {xs}: best " + string.Join(" ", shifts.OrderBy(t => double.Parse(t.Split(':')[1])).Take(3)) + " zero " + shifts.First(t => t.StartsWith("0,0:")));
                    }
                    s_Log($"FULL {api} diff {label}: mean {sum / pixels.Length:E2}, quadrants {string.Join(", ", quadrant.Select(q => (q / (pixels.Length / 4)).ToString("E2")))}, worst at x {worst / 4 % High} y {worst / 4 / High} c {worst % 4}: graph {pixels[worst]} crisp {crisp[worst]}");
                    s_Log($"FULL {api} graph {label}: {Median(ends):F2} ms with upload and download, {Median(times):F2} ms to the result on the GPU; layers {before} -> {after} ({groups} fused, {transposes} large transposes), fallbacks {FusionKernels.Fallbacks}, max diff vs crisp {diff}");
                    foreach (string key in FusionKernels.MissingKeys) {
                        s_Log($"FULL missing key {key}");
                    }
                    if (fused && !batched) {
                        Profile(worker, low, file);
                    }
                }
            }
        }

        /// <summary>The GPU time of the layers by type: layer by layer, a sync after each, less the cost of a sync.</summary>
        private static void Profile(Worker worker, Tensor low, ModelFile file) {
            var types = new List<string>();
            file.EditModel(m => types.AddRange(m.layers.Select(l => l.GetType().Name)));
            using var dummy = new ComputeBuffer(1, 4);
            var one = new float[1];
            var syncs = new List<double>();
            for (int i = 0; i < 20; i++) {
                var sw = Stopwatch.StartNew();
                dummy.GetData(one);
                syncs.Add(sw.Elapsed.TotalMilliseconds);
            }
            double sync = Median(syncs);
            var times = new List<double>[types.Count];
            for (int r = 0; r < 5; r++) {
                worker.SetInput("low", low);
                var it = worker.ScheduleIterable();
                dummy.GetData(one);
                int layer = 0;
                while (true) {
                    var sw = Stopwatch.StartNew();
                    if (!it.MoveNext()) {
                        break;
                    }
                    dummy.GetData(one);
                    if (r > 0 && layer < times.Length) {
                        (times[layer] ??= new List<double>()).Add(sw.Elapsed.TotalMilliseconds - sync);
                    }
                    layer++;
                }
            }
            var byType = new Dictionary<string, (double ms, int n)>();
            for (int l = 0; l < times.Length; l++) {
                if (times[l] == null) {
                    continue;
                }
                double t = Math.Max(0, Median(times[l]));
                byType.TryGetValue(types[l], out var e);
                byType[types[l]] = (e.ms + t, e.n + 1);
            }
            foreach (var kv in byType.OrderByDescending(k => k.Value.ms)) {
                s_Log($"FULL prof {kv.Key} x{kv.Value.n}: {kv.Value.ms:F2} ms");
            }
            s_Log($"FULL prof total {byType.Values.Sum(v => v.ms):F2} ms (sync {sync:F3} ms subtracted per layer)");
        }
    }
}
