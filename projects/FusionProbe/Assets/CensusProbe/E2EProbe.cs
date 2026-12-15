using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Doji.AI.Fusion;
using Doji.Gguf;
using Doji.Safetensors;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Rendering;
using Debug = UnityEngine.Debug;

namespace Doji.AI.Crisp.CensusProbe {

    /// <summary>
    /// Phase 6 of the op-fusion compiler: the SeedVR2 7B DiT at 2048 px, end to end.
    /// E2E_MODE gen: writes the fused kernels both compiled variants need into Assets/CensusProbe/Generated.
    /// E2E_MODE diag: logs what the rewrite leaves unfused.
    /// E2E_MODE run: E2E_VARIANT hand | unfused | compiled-unfused | compiled-hand; E2E_RUNS timed runs after one
    /// warm-up run; writes the output to E2E_OUT/&lt;variant&gt;.bin and logs "E2E" lines.
    /// </summary>
    public static class E2EProbe {

        private static readonly string Gguf = ProbePaths.Hub("models--AInVFX--SeedVR2_comfyUI/snapshots/d815ba1097e3bb6afb121f961545782ae0bbdaa8/seedvr2_ema_7b-Q4_K_M.gguf");
        private const int TextTokens = 58;
        private const int Latent = 2048 / SeedVR2Vae.Scale;

        public static void Run() {
            int exit = 0;
            try {
                string mode = Environment.GetEnvironmentVariable("E2E_MODE") ?? "run";
                if (mode == "gen") {
                    Generate();
                } else if (mode == "diag") {
                    Diagnose();
                } else if (mode == "crisp") {
                    CrispOps();
                } else if (mode == "gbug") {
                    GatherBug.Run(Log);
                } else if (mode == "crispmodel") {
                    CrispFull.CheckModel(Log);
                } else if (mode == "crispfull") {
                    CrispFull.Run(Log);
                } else if (mode == "gpupipe") {
                    GpuPipeline.Run(Log);
                } else if (mode == "gpuhand") {
                    RunGpuHand();
                } else if (mode == "box") {
                    BoxBench();
                } else if (mode == "gn-gen") {
                    GroupNormGenerate();
                } else if (mode == "gn") {
                    GroupNormBench();
                } else if (mode == "vae-gen") {
                    VaeGenerate();
                } else if (mode == "vae") {
                    RunVae(Environment.GetEnvironmentVariable("E2E_VARIANT") ?? "hand");
                } else {
                    RunVariant(Environment.GetEnvironmentVariable("E2E_VARIANT") ?? "hand");
                }
            } catch (Exception e) {
                Debug.LogException(e);
                exit = 1;
            }
            UnityEditor.EditorApplication.Exit(exit);
        }

        private static void Log(string message) => Debug.Log($"E2E {DateTime.Now:HH:mm:ss} {message}");

        private static Dictionary<string, TensorShape> Shapes() => new() {
            ["vid"] = new TensorShape(Latent * Latent, SeedVR2Dit.InChannels),
            ["txt"] = new TensorShape(TextTokens, SeedVR2Dit.TextChannels),
        };

        private static ModelFile Build(GgufFile gguf, bool unfused) =>
            unfused ? SeedVR2DitUnfused.Build(gguf, Latent, Latent) : SeedVR2Dit.Build(gguf, Latent, Latent);

        private static void Generate() {
            var keys = new SortedSet<string>(StringComparer.Ordinal);
            bool skipDit = Environment.GetEnvironmentVariable("E2E_SKIP_DIT") == "1";
            var gguf = skipDit ? null : GgufFile.Open(Gguf);
            foreach (bool unfused in skipDit ? new bool[0] : new[] { true, false }) {
                using var file = Build(gguf, unfused);
                file.EditModel(model => {
                    var k = FusionCodegen.Keys(model, Shapes());
                    Log($"{(unfused ? "unfused" : "hand")}: {model.layers.Count} layers, {k.Count} keys");
                    keys.UnionWith(k);
                });
            }
            foreach (var (name, build, count) in CrispImageOpsGraphs.All()) {
                if (count == 0) {
                    continue;
                }
                var k = FusionCodegen.Keys(build(), new Dictionary<string, TensorShape>());
                Log($"{name}: {k.Count} keys");
                keys.UnionWith(k);
            }
            foreach (var (name, build) in CrispGpuGraphs.All()) {
                var k = FusionCodegen.Keys(build(), new Dictionary<string, TensorShape>());
                Log($"{name}: {k.Count} keys");
                keys.UnionWith(k);
                ElementwiseFusion.Apply(build(), new Dictionary<string, TensorShape>());
                foreach (var kv in ElementwiseFusion.LastSkipped) {
                    Log($"  skipped {kv.Value}x {kv.Key}");
                }
            }
            var networkKeys = CrispFull.NetworkKeys();
            Log($"crisp network: {networkKeys.Count} keys");
            keys.UnionWith(networkKeys);
            foreach (var file in CrispFull.Graphs()) {
                using (file) {
                    file.EditModel(model => {
                        var k = FusionCodegen.Keys(model, new Dictionary<string, TensorShape>());
                        Log($"crisp full graph: {model.layers.Count} layers, {k.Count} keys");
                        keys.UnionWith(k);
                    });
                }
            }
            string extra = ProbePaths.ExtraKeys;
            if (extra != null && System.IO.File.Exists(extra)) {
                foreach (string line in System.IO.File.ReadAllLines(extra)) {
                    if (line.Trim().Length > 0) {
                        keys.Add(line.Trim());
                    }
                }
            }
            bool changed = FusionCodegen.Write(keys, "SeedVR2E2E", "Assets/CensusProbe/Generated", "Doji.AI.Crisp.CensusProbe");
            Log($"{keys.Count} keys written, changed {changed}");
        }

        private static void Diagnose() {
            var gguf = GgufFile.Open(Gguf);
            foreach (bool unfused in new[] { true, false }) {
                using var file = Build(gguf, unfused);
                string name = unfused ? "unfused" : "hand";
                file.EditModel(model => {
                    int before = model.layers.Count;
                    int fused = ElementwiseFusion.Apply(model, Shapes());
                    Log($"DIAG {name}: {before} -> {model.layers.Count} layers, {fused} fused");
                    foreach (var (reason, n) in ElementwiseFusion.LastSkipped.OrderByDescending(p => p.Value)) {
                        Log($"DIAG {name} skipped x{n}: {reason}");
                    }
                    var types = model.layers.Where(l => l.GetType().Name != "FusedElementwise").GroupBy(l => l.GetType().Name)
                        .OrderByDescending(g => g.Count()).Take(25).Select(g => $"{g.Key} {g.Count()}");
                    Log($"DIAG {name} unfused layer types: {string.Join(", ", types)}");
                });
            }
        }

        private static readonly string VaePath = ProbePaths.Hub("models--numz--SeedVR2_comfyUI/snapshots/09ced71023636e9bc8cdf9cdecfb2625d1e691e8/ema_vae_fp16.safetensors");

        private static Dictionary<string, TensorShape> VaeShapes() => new() {
            ["latent"] = new TensorShape(1, SeedVR2Vae.LatentChannels, 64, 64),
        };

        private static ModelFile BuildDecoder(SafetensorsFile vae, bool chain) {
            SeedVR2Vae.FusedGroupNorm = !chain;
            var decoder = SeedVR2Vae.BuildDecoder(vae);
            SeedVR2Vae.FusedGroupNorm = true;
            decoder.SliceAttention();
            return decoder;
        }

        private static void VaeGenerate() {
            var vae = SafetensorsFile.Open(VaePath);
            var keys = new SortedSet<string>(StringComparer.Ordinal);
            foreach (bool chain in new[] { true, false }) {
                using var file = BuildDecoder(vae, chain);
                file.EditModel(model => {
                    var k = FusionCodegen.Keys(model, VaeShapes());
                    Log($"{(chain ? "chain" : "hand")}: {model.layers.Count} layers, {k.Count} keys");
                    keys.UnionWith(k);
                });
            }
            bool changed = FusionCodegen.Write(keys, "SeedVR2VaeE2E", "Assets/CensusProbe/Generated", "Doji.AI.Crisp.CensusProbe");
            Log($"{keys.Count} keys written, changed {changed}");
        }

        /// <summary>The VAE decoder on one 64 x 64 latent tile: hand | chain | compiled-chain | compiled-hand.</summary>
        private static void RunVae(string variant) {
            int runs = int.TryParse(Environment.GetEnvironmentVariable("E2E_RUNS"), out int r) ? r : 5;
            string outDir = Environment.GetEnvironmentVariable("E2E_OUT") ?? ".";
            var vae = SafetensorsFile.Open(VaePath);
            bool chain = variant is "chain" or "compiled-chain";
            using var file = BuildDecoder(vae, chain);
            int before = 0, after = 0, groups = 0;
            file.EditModel(model => {
                before = model.layers.Count;
                if (variant.StartsWith("compiled")) {
                    groups = ElementwiseFusion.Apply(model, VaeShapes());
                    foreach (var (reason, n) in ElementwiseFusion.LastSkipped.OrderByDescending(p => p.Value)) {
                        Log($"VAE skipped x{n}: {reason}");
                    }
                }
                after = model.layers.Count;
            });
            Log($"VAE {variant}: layers {before} -> {after}, fused layers {groups}");
            var random = new System.Random(7);
            var shape = VaeShapes()["latent"];
            using var latent = new Tensor<float>(shape, Enumerable.Range(0, shape.length).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray());
            using var worker = file.CreateWorker(BackendType.GPUCompute);
            float[] values = null;
            var times = new List<double>();
            FusionKernels.ResetCounters();
            for (int i = 0; i <= runs; i++) {
                worker.SetInput("latent", latent);
                var sw = Stopwatch.StartNew();
                worker.Schedule();
                var output = worker.PeekOutput() as Tensor<float>;
                values ??= new float[output.shape.length];
                ComputeTensorData.Pin(output).buffer.GetData(values, 0, 0, values.Length);
                if (i > 0) {
                    times.Add(sw.Elapsed.TotalMilliseconds);
                }
            }
            times.Sort();
            Log($"RESULT VAE {variant}: layers {after}, median {times[times.Count / 2]:F1} ms, min {times[0]:F1} ms, fallbacks {FusionKernels.Fallbacks}, missing {FusionKernels.MissingKeys.Count}");
            foreach (var (reason, n) in FusionKernels.FallbackReasons.OrderByDescending(p => p.Value)) {
                Log($"fallback x{n}: {reason}");
            }
            Directory.CreateDirectory(outDir);
            var bytes = new byte[values.Length * 4];
            Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
            File.WriteAllBytes(Path.Combine(outDir, "vae-" + variant + ".bin"), bytes);
        }

        private static readonly TensorShape[] GnShapes = {
            new(1, 512, 64, 64), new(1, 512, 128, 128), new(1, 256, 256, 256), new(1, 128, 512, 512),
        };

        /// <summary>One GroupNorm with SiLU, of a or of a + b: hand (Fused.GroupNorm) or the op chain.</summary>
        private static Model GnModel(TensorShape shape, bool chain, bool sum) {
            var graph = new FunctionalGraph();
            var a = graph.AddInput<float>(DynamicTensorShape.DynamicOfRank(4), "a");
            var b = graph.AddInput<float>(DynamicTensorShape.DynamicOfRank(4), "b");
            int c = shape[1];
            var random = new System.Random(c);
            var scale = Functional.Constant(new Tensor<float>(new TensorShape(c), Enumerable.Range(0, c).Select(_ => (float)random.NextDouble() + 0.5f).ToArray()));
            var bias = Functional.Constant(new Tensor<float>(new TensorShape(c), Enumerable.Range(0, c).Select(_ => (float)random.NextDouble() - 0.5f).ToArray()));
            var x = sum ? a + b : a;
            FunctionalTensor y;
            if (chain) {
                var ones = Functional.Constant(new Tensor<float>(new TensorShape(32), Enumerable.Repeat(1f, 32).ToArray()));
                var zeros = Functional.Constant(new Tensor<float>(new TensorShape(32), new float[32]));
                y = Functional.InstanceNorm(x.Reshape(new[] { 1, 32, -1 }), ones, zeros, 1e-6f).ReshapeLike(x) * scale.Reshape(new[] { 1, c, 1, 1 }) + bias.Reshape(new[] { 1, c, 1, 1 });
                y = y * Functional.Sigmoid(y);
            } else {
                y = Fused.GroupNorm(x, scale, bias, 32, 1e-6f, true);
            }
            return sum ? graph.Compile(y) : graph.Compile(y, b);
        }

        private static Dictionary<string, TensorShape> GnInputs(TensorShape shape) => new() { ["a"] = shape, ["b"] = shape };

        private static void GroupNormGenerate() {
            var keys = new SortedSet<string>(StringComparer.Ordinal);
            foreach (var shape in GnShapes) {
                foreach (bool sum in new[] { false, true }) {
                    keys.UnionWith(FusionCodegen.Keys(GnModel(shape, true, sum), GnInputs(shape)));
                }
            }
            bool changed = FusionCodegen.Write(keys, "GroupNormBench", "Assets/CensusProbe/Generated", "Doji.AI.Crisp.CensusProbe");
            Log($"{keys.Count} keys written, changed {changed}");
        }

        private static void GroupNormBench() {
            const int runs = 9;
            foreach (var shape in GnShapes) {
                var random = new System.Random(1);
                float[] Noise() => Enumerable.Range(0, shape.length).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
                using var a = new Tensor<float>(shape, Noise());
                using var b = new Tensor<float>(shape, Noise());
                foreach (bool sum in new[] { false, true }) {
                    var line = new List<string>();
                    float[] reference = null;
                    foreach (string variant in new[] { "hand", "chain", "compiled" }) {
                        var model = GnModel(shape, variant != "hand", sum);
                        int fused = variant == "compiled" ? ElementwiseFusion.Apply(model, GnInputs(shape)) : 0;
                        using var worker = new Worker(model, BackendType.GPUCompute);
                        var values = new float[shape.length];
                        var times = new List<double>();
                        FusionKernels.ResetCounters();
                        for (int i = 0; i <= runs; i++) {
                            worker.SetInput("a", a);
                            worker.SetInput("b", b);
                            var sw = Stopwatch.StartNew();
                            for (int k = 0; k < 20; k++) {
                                worker.Schedule();
                            }
                            ComputeTensorData.Pin(worker.PeekOutput(model.outputs[0].name) as Tensor<float>).buffer.GetData(values, 0, 0, 1);
                            if (i > 0) {
                                times.Add(sw.Elapsed.TotalMilliseconds / 20);
                            }
                        }
                        ComputeTensorData.Pin(worker.PeekOutput(model.outputs[0].name) as Tensor<float>).buffer.GetData(values, 0, 0, values.Length);
                        reference ??= values;
                        float diff = reference.Zip(values, (p, q) => Math.Abs(p - q)).Max();
                        line.Add($"{variant} {Median(times):F2} ms ({model.layers.Count} layers, {fused} fused, fallbacks {FusionKernels.Fallbacks}, diff {diff:G2})");
                    }
                    Log($"GN {shape} {(sum ? "a+b" : "x")}: {string.Join(" | ", line)}");
                }
            }
        }

        /// <summary>Crisp's difference band (box downsample) on GPUCompute and CPU: unfused against compiled.</summary>
        private static void BoxBench() {
            var all = CrispImageOpsGraphs.All().ToList();
            all.Insert(0, ("mean only (32 low rows)", () => CrispImageOpsGraphs.MeanOnly(32), 0));
            string only = Environment.GetEnvironmentVariable("E2E_BOX_ONLY");
            if (!string.IsNullOrEmpty(only)) {
                all = all.Where(g => g.Item1.Contains(only)).ToList();
            }
            var random = new System.Random(3);
            foreach (var (name, build, _) in all)
            foreach (var backend in new[] { BackendType.GPUCompute, BackendType.CPU }) {
                var unfused = build();
                var fused = build();
                int groups = ElementwiseFusion.Apply(fused, new Dictionary<string, TensorShape>());
                var inputs = unfused.inputs.Select(input => {
                    var shape = input.shape.ToTensorShape();
                    return new Tensor<float>(shape, Enumerable.Range(0, shape.length).Select(_ => (float)random.NextDouble()).ToArray());
                }).ToArray();
                using var wu = new Worker(unfused, backend);
                using var wf = new Worker(fused, backend);
                FusionKernels.ResetCounters();
                double Time(Worker w, Model m) {
                    var times = new List<double>();
                    for (int i = 0; i <= 9; i++) {
                        var sw = Stopwatch.StartNew();
                        for (int r = 0; r < 10; r++) {
                            for (int k = 0; k < inputs.Length; k++) {
                                w.SetInput(m.inputs[k].name, inputs[k]);
                            }
                            w.Schedule();
                        }
                        var o = w.PeekOutput() as Tensor<float>;
                        if (backend == BackendType.CPU) {
                            CPUTensorData.Pin(o).CompleteAllPendingOperations();
                        } else {
                            var one = new float[1];
                            ComputeTensorData.Pin(o).buffer.GetData(one, 0, 0, 1);
                        }
                        if (i > 0) {
                            times.Add(sw.Elapsed.TotalMilliseconds / 10);
                        }
                    }
                    return Median(times);
                }
                double u = Time(wu, unfused), f = Time(wf, fused);
                var a = (wu.PeekOutput() as Tensor<float>).DownloadToArray();
                var b = (wf.PeekOutput() as Tensor<float>).DownloadToArray();
                float diff = a.Zip(b, (x, y) => Math.Abs(x - y)).Max();
                using (var wr = new Worker(build(), BackendType.CPU)) {
                    for (int k = 0; k < inputs.Length; k++) {
                        wr.SetInput(unfused.inputs[k].name, inputs[k]);
                    }
                    wr.Schedule();
                    var r = (wr.PeekOutput() as Tensor<float>).DownloadToArray();
                    Log($"BOX ref {name} {backend}: unfused vs cpu {a.Zip(r, (x, y) => Math.Abs(x - y)).Max()}, fused vs cpu {b.Zip(r, (x, y) => Math.Abs(x - y)).Max()}");
                    if (backend == BackendType.CPU) {
                        var once = build();
                        ElementwiseFusion.Apply(once, new Dictionary<string, TensorShape>());
                        using var w1 = new Worker(once, BackendType.CPU);
                        for (int k = 0; k < inputs.Length; k++) {
                            w1.SetInput(once.inputs[k].name, inputs[k]);
                        }
                        w1.Schedule();
                        var c1 = (w1.PeekOutput() as Tensor<float>).DownloadToArray();
                        int bad = 0, first = -1;
                        for (int i = 0; i < r.Length; i++) {
                            if (Math.Abs(c1[i] - r[i]) > 1e-4f) { bad++; if (first < 0) first = i; }
                        }
                        Log($"BOX once {name}: fused vs cpu {c1.Zip(r, (x, y) => Math.Abs(x - y)).Max()}, bad {bad} of {r.Length}, first {first}");
                    }
                }
                Log($"BOX {name} {backend}: layers {unfused.layers.Count} -> {fused.layers.Count} ({groups} fused), unfused {u:F3} ms, compiled {f:F3} ms, fallbacks {FusionKernels.Fallbacks}, max diff {diff}");
                foreach (var t in inputs) {
                    t.Dispose();
                }
            }
        }

        private static double Median(List<double> values) {
            values.Sort();
            return values[values.Count / 2];
        }

        private static double TimeWorker(Worker worker, Model model, Tensor<float>[] inputs, int runs) {
            var times = new List<double>();
            for (int i = 0; i <= runs; i++) {
                for (int k = 0; k < inputs.Length; k++) {
                    worker.SetInput(model.inputs[k].name, inputs[k]);
                }
                var sw = Stopwatch.StartNew();
                worker.Schedule();
                var output = worker.PeekOutput() as Tensor<float>;
                CPUTensorData.Pin(output).CompleteAllPendingOperations();
                if (i > 0) {
                    times.Add(sw.Elapsed.TotalMilliseconds);
                }
            }
            return Median(times);
        }

        /// <summary>
        /// Crisp's CPU image operations for one 512 to 2048 px upscale: the hand-written Burst jobs (Crisp 41d3b74)
        /// against the op graphs of c13b47d unfused, compiled with generated kernels, and in the interpreter.
        /// </summary>
        private static void CrispOps() {
            const int runs = 5;
            var random = new System.Random(3);
            double unfusedTotal = 0, compiledTotal = 0, interpretedTotal = 0;
            foreach (var (name, build, count) in CrispImageOpsGraphs.All()) {
                if (count == 0) {
                    continue;
                }
                var unfused = build();
                var fused = build();
                int groups = ElementwiseFusion.Apply(fused, new Dictionary<string, TensorShape>());
                var inputs = unfused.inputs.Select(input => {
                    var shape = input.shape.ToTensorShape();
                    return new Tensor<float>(shape, Enumerable.Range(0, shape.length).Select(_ => (float)random.NextDouble()).ToArray());
                }).ToArray();
                using var wu = new Worker(unfused, BackendType.CPU);
                using var wf = new Worker(fused, BackendType.CPU);
                FusionKernels.ResetCounters();
                double u = TimeWorker(wu, unfused, inputs, runs);
                double f = TimeWorker(wf, fused, inputs, runs);
                int fallbacks = FusionKernels.Fallbacks;
                foreach (var (reason, n) in FusionKernels.FallbackReasons) {
                    Log($"CRISP {name} fallback x{n}: {reason}");
                }
                FusionKernels.PreferInterpreter = true;
                double it = TimeWorker(wf, fused, inputs, runs);
                FusionKernels.PreferInterpreter = false;
                var a = (wu.PeekOutput() as Tensor<float>).DownloadToArray();
                var b = (wf.PeekOutput() as Tensor<float>).DownloadToArray();
                float diff = a.Zip(b, (x, y) => Math.Abs(x - y)).Max();
                foreach (var t in inputs) {
                    t.Dispose();
                }
                unfusedTotal += u * count;
                compiledTotal += f * count;
                interpretedTotal += it * count;
                Log($"CRISP {name}: x{count}, layers {unfused.layers.Count} -> {fused.layers.Count} ({groups} fused), " +
                    $"unfused {u:F2} ms, compiled {f:F2} ms, interpreter {it:F2} ms, fallbacks {fallbacks}, max diff {diff}");
            }
            Log($"CRISP graphs, whole upscale: unfused {unfusedTotal:F0} ms, compiled {compiledTotal:F0} ms, interpreter {interpretedTotal:F0} ms");

            // The hand-written jobs on the same upscale: 4 tiles of 256 with 16 overlap, 6 iterations, smoothing 1.
            var ops = new CpuImageOps();
            using var low = ops.CreateTensor(new TensorShape(512, 512, 4));
            using var high = ops.CreateTensor(new TensorShape(2048, 2048, 4));
            using var tile = ops.CreateTensor(new TensorShape(1, 3, 288, 288));
            using var result = ops.CreateTensor(new TensorShape(1, 3, 1152, 1152));
            var channels = new[] { 0, 1, 2 };
            var hand = new List<double>();
            for (int i = 0; i <= runs; i++) {
                var sw = Stopwatch.StartNew();
                for (int t = 0; t < 4; t++) {
                    int x0 = t % 2 * 256, y0 = t / 2 * 256;
                    ops.PackTile(low, tile, x0, y0, 16, channels, EdgeMode.Clamp);
                    ops.UnpackTile(result, 4, high, x0, y0, 16, x0 * 4, y0 * 4, 1024, 1024, channels, true);
                }
                ops.BackProject(high, low, 4, EdgeMode.Clamp, 6, 1f, new[] { true, true, true, true });
                ops.Finish(high, false);
                if (i > 0) {
                    hand.Add(sw.Elapsed.TotalMilliseconds);
                }
            }
            Log($"CRISP hand-written Burst jobs, whole upscale: {Median(hand):F0} ms");
        }

        /// <summary>Crisp's hand-written compute shaders (GpuImageOps) on the same upscale as the crisp mode's CPU jobs.</summary>
        private static void RunGpuHand() {
            int runs = 10;
            var ops = new GpuImageOps();
            using var low = ops.CreateTensor(new TensorShape(512, 512, 4));
            using var high = ops.CreateTensor(new TensorShape(2048, 2048, 4));
            using var tile = ops.CreateTensor(new TensorShape(1, 3, 288, 288));
            using var result = ops.CreateTensor(new TensorShape(1, 3, 1152, 1152));
            var channels = new[] { 0, 1, 2 };
            var one = new float[1];
            var times = new List<double>();
            for (int i = 0; i <= runs; i++) {
                ComputeTensorData.Pin(high).buffer.GetData(one, 0, 0, 1);
                var sw = Stopwatch.StartNew();
                for (int t = 0; t < 4; t++) {
                    int x0 = t % 2 * 256, y0 = t / 2 * 256;
                    ops.PackTile(low, tile, x0, y0, 16, channels, EdgeMode.Clamp);
                    ops.UnpackTile(result, 4, high, x0, y0, 16, x0 * 4, y0 * 4, 1024, 1024, channels, true);
                }
                ops.BackProject(high, low, 4, EdgeMode.Clamp, 6, 1f, new[] { true, true, true, true });
                ops.Finish(high, false);
                ComputeTensorData.Pin(high).buffer.GetData(one, 0, 0, 1);
                if (i > 0) {
                    times.Add(sw.Elapsed.TotalMilliseconds);
                }
            }
            times.Sort();
            Log($"CRISP hand-written compute shaders ({SystemInfo.graphicsDeviceType}), whole upscale: median {Median(times):F1} ms, min {times[0]:F1}, max {times[times.Count - 1]:F1}");
        }

        private static void RunVariant(string variant) {
            int runs = int.TryParse(Environment.GetEnvironmentVariable("E2E_RUNS"), out int r) ? r : 3;
            string outDir = Environment.GetEnvironmentVariable("E2E_OUT") ?? ".";
            var gguf = GgufFile.Open(Gguf);
            bool unfused = variant is "unfused" or "compiled-unfused";
            bool compiled = variant.StartsWith("compiled");
            using var file = Build(gguf, unfused);
            int before = 0, after = 0, groups = 0;
            file.EditModel(model => {
                before = model.layers.Count;
                if (compiled) {
                    groups = ElementwiseFusion.Apply(model, Shapes());
                }
                after = model.layers.Count;
            });
            Log($"{variant}: layers {before} -> {after}, fused layers {groups}");

            var random = new System.Random(5);
            float[] Noise(int n) => Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            var shapes = Shapes();
            using var vid = new Tensor<float>(shapes["vid"], Noise(shapes["vid"].length));
            using var txt = new Tensor<float>(shapes["txt"], Noise(shapes["txt"].length));

            var sw = Stopwatch.StartNew();
            using var worker = file.CreateWorker(BackendType.GPUCompute);
            Log($"worker {sw.Elapsed.TotalSeconds:F1} s");
            var commands = new CommandBuffer { name = "E2E" };
            float[] values = null;
            var times = new List<double>();
            FusionKernels.ResetCounters();
            for (int i = 0; i <= runs; i++) {
                worker.SetInput("vid", vid);
                worker.SetInput("txt", txt);
                sw.Restart();
                int layers = 0;
                var parts = commands.ScheduleInParts(worker, () => ++layers % 32 == 0);
                while (parts.MoveNext()) {
                }
                var output = worker.PeekOutput("out") as Tensor<float>;
                values ??= new float[output.shape.length];
                ComputeTensorData.Pin(output).buffer.GetData(values, 0, 0, values.Length);
                double s = sw.Elapsed.TotalSeconds;
                Log($"{variant} run {i}: {s:F2} s{(i == 0 ? " (warm-up)" : "")}");
                if (i > 0) {
                    times.Add(s);
                }
            }
            commands.Release();
            times.Sort();
            Log($"RESULT {variant}: layers {after}, median {times[times.Count / 2]:F2} s, min {times[0]:F2} s, fallbacks {FusionKernels.Fallbacks}, " +
                $"missing {FusionKernels.MissingKeys.Count}");
            foreach (var (reason, n) in FusionKernels.FallbackReasons.OrderByDescending(p => p.Value)) {
                Log($"fallback x{n}: {reason}");
            }
            foreach (var key in FusionKernels.MissingKeys.Take(5)) {
                Log($"missing key {key}");
            }
            Directory.CreateDirectory(outDir);
            var bytes = new byte[values.Length * 4];
            Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
            File.WriteAllBytes(Path.Combine(outDir, variant + ".bin"), bytes);
        }
    }
}
