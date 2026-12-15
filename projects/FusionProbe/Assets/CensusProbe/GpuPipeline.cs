using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using Doji.AI.Fusion;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Crisp.CensusProbe {

    /// <summary>
    /// E2E_MODE gpupipe: Crisp's GPU image pipeline (BackProject 6 iterations + Finish, 512 to 2048 px), hand-written
    /// GpuImageOps against compiled graphs, each timed as a whole with one sync at the end, and the CPU time to submit
    /// it measured apart. Also the CPU-shaped band graphs run back to back, and PackTile/UnpackTile.
    /// </summary>
    internal static class GpuPipeline {

        private static Action<string> s_Log;
        private const int Runs = 10;

        private static float[] Random(int count, int seed) {
            var r = new System.Random(seed);
            var v = new float[count];
            for (int i = 0; i < count; i++) {
                v[i] = (float)r.NextDouble();
            }
            return v;
        }

        private static void Sync(Tensor t) {
            var one = new float[1];
            ComputeTensorData.Pin(t).buffer.GetData(one, 0, 0, 1);
        }

        private static float[] Read(Tensor t) {
            var v = new float[t.shape.length];
            ComputeTensorData.Pin(t).buffer.GetData(v, 0, 0, v.Length);
            return v;
        }

        private static float MaxDiff(float[] a, float[] b) {
            float m = 0;
            for (int i = 0; i < a.Length; i++) {
                float d = Math.Abs(a[i] - b[i]);
                if (d > m || float.IsNaN(d)) {
                    m = d;
                }
            }
            return m;
        }

        /// <summary>Median wall time and median submit time (before the sync) of <paramref name="run"/>.</summary>
        private static (double wall, double submit) Time(Action prepare, Func<Tensor> run) {
            var walls = new List<double>();
            var submits = new List<double>();
            for (int i = 0; i <= Runs; i++) {
                prepare?.Invoke();
                var sw = Stopwatch.StartNew();
                var last = run();
                double submit = sw.Elapsed.TotalMilliseconds;
                Sync(last);
                if (i > 0) {
                    walls.Add(sw.Elapsed.TotalMilliseconds);
                    submits.Add(submit);
                }
            }
            walls.Sort();
            submits.Sort();
            return (walls[walls.Count / 2], submits[submits.Count / 2]);
        }

        /// <summary>The GPU time of each layer: run layer by layer, with a sync after each, less the cost of a sync.</summary>
        private static void Profile(Worker worker, Model model, Tensor high, Tensor low) {
            using var dummy = new ComputeBuffer(1, 4);
            var one = new float[1];
            var syncs = new List<double>();
            for (int i = 0; i < 20; i++) {
                var sw = Stopwatch.StartNew();
                dummy.GetData(one);
                syncs.Add(sw.Elapsed.TotalMilliseconds);
            }
            syncs.Sort();
            double sync = syncs[syncs.Count / 2];
            var times = new List<double>[model.layers.Count];
            for (int r = 0; r < 7; r++) {
                worker.SetInput("high", high);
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
            double total = 0;
            for (int l = 0; l < times.Length; l++) {
                if (times[l] == null) {
                    continue;
                }
                times[l].Sort();
                double t = times[l][times[l].Count / 2];
                total += t;
                if (l < 8 || l >= times.Length - 3) {
                    string text = model.layers[l].ToString().Replace("\n", " ");
                    s_Log($"GPUPIPE prof {l} {t:F3} ms {text.Substring(0, Math.Min(text.Length, 400))}");
                }
            }
            s_Log($"GPUPIPE prof total {total:F2} ms (sync {sync:F3} ms subtracted per layer)");
        }

        public static void Run(Action<string> log) {
            s_Log = log;
            var highValues = Random(CrispGpuGraphs.High * CrispGpuGraphs.High * 4, 1);
            var lowValues = Random(CrispGpuGraphs.Low * CrispGpuGraphs.Low * 4, 2);
            var highShape = new TensorShape(CrispGpuGraphs.High, CrispGpuGraphs.High, 4);
            var lowShape = new TensorShape(CrispGpuGraphs.Low, CrispGpuGraphs.Low, 4);

            // Hand-written: GpuImageOps.
            var ops = new GpuImageOps();
            using var hHigh = ops.CreateTensor(highShape);
            using var hLow = ops.CreateTensor(lowShape);
            ComputeTensorData.Pin(hLow).buffer.SetData(lowValues);
            void ResetHand() {
                ComputeTensorData.Pin(hHigh).buffer.SetData(highValues);
                Sync(hHigh);
            }
            var all = new[] { true, true, true, true };
            var hand = Time(ResetHand, () => {
                ops.BackProject(hHigh, hLow, 4, EdgeMode.Clamp, CrispGpuGraphs.Iterations, 1f, all);
                ops.Finish(hHigh, false);
                return hHigh;
            });
            var handOut = Read(hHigh);
            s_Log($"GPUPIPE {SystemInfo.graphicsDeviceType} hand BackProject+Finish: {hand.wall:F2} ms (submit {hand.submit:F2} ms), 97 dispatches");

            using var low = new Tensor<float>(lowShape, lowValues);
            using var high = new Tensor<float>(highShape, highValues);

            var variants = Environment.GetEnvironmentVariable("E2E_SKIP_UNFUSED") == "1" ? new[] { true } : new[] { false, true };
            foreach (bool fused in variants) {
                string label = fused ? "compiled" : "unfused";
                // One graph per iteration, ping-pong between two workers, then Finish.
                var mA = CrispGpuGraphs.IterationModel();
                var mB = CrispGpuGraphs.IterationModel();
                var mF = CrispGpuGraphs.FinishModel();
                int layers = mA.layers.Count;
                if (fused) {
                    ElementwiseFusion.Apply(mA, new Dictionary<string, TensorShape>());
                    ElementwiseFusion.Apply(mB, new Dictionary<string, TensorShape>());
                    ElementwiseFusion.Apply(mF, new Dictionary<string, TensorShape>());
                }
                FusionKernels.ResetCounters();
                using (var wA = new Worker(mA, BackendType.GPUCompute))
                using (var wB = new Worker(mB, BackendType.GPUCompute))
                using (var wF = new Worker(mF, BackendType.GPUCompute)) {
                    var t = Time(null, () => {
                        Tensor current = high;
                        for (int i = 0; i < CrispGpuGraphs.Iterations; i++) {
                            var w = i % 2 == 0 ? wA : wB;
                            w.SetInput("high", current);
                            w.SetInput("low", low);
                            w.Schedule();
                            current = w.PeekOutput();
                        }
                        wF.SetInput("high", current);
                        wF.Schedule();
                        return wF.PeekOutput();
                    });
                    var o = Read(wF.PeekOutput());
                    s_Log($"GPUPIPE {SystemInfo.graphicsDeviceType} {label} per iteration: {t.wall:F2} ms (submit {t.submit:F2} ms), layers {layers} -> {mA.layers.Count} per iteration, fallbacks {FusionKernels.Fallbacks}, max diff vs hand {MaxDiff(o, handOut)}");
                }
                // The whole BackProject and Finish as one graph.
                var mW = CrispGpuGraphs.WholeModel();
                int wl = mW.layers.Count;
                if (fused) {
                    ElementwiseFusion.Apply(mW, new Dictionary<string, TensorShape>());
                }
                FusionKernels.ResetCounters();
                using (var wW = new Worker(mW, BackendType.GPUCompute)) {
                    var t = Time(null, () => {
                        wW.SetInput("high", high);
                        wW.SetInput("low", low);
                        wW.Schedule();
                        return wW.PeekOutput();
                    });
                    var o = Read(wW.PeekOutput());
                    s_Log($"GPUPIPE {SystemInfo.graphicsDeviceType} {label} whole graph: {t.wall:F2} ms (submit {t.submit:F2} ms), layers {wl} -> {mW.layers.Count}, fallbacks {FusionKernels.Fallbacks}, max diff vs hand {MaxDiff(o, handOut)}");
                    if (fused) {
                        s_Log("GPUPIPE layers " + string.Join(" ", mW.layers.GroupBy(l => l.GetType().Name).Select(g => $"{g.Key}x{g.Count()}")));
                        Profile(wW, mW, high, low);
                        var consts = mW.constants.ToDictionary(c => c.index);
                        var producers = new Dictionary<int, Layer>();
                        foreach (var l in mW.layers) foreach (int o2 in l.outputs) if (o2 >= 0) producers[o2] = l;
                        int readers(int t) => mW.layers.Count(l => l.inputs.Contains(t));
                        foreach (var l in mW.layers.Where(x => x.GetType().Name == "Gather")) {
                            string src = producers.TryGetValue(l.inputs[0], out var p) ? p.GetType().Name : "input/const";
                            string idx = consts.TryGetValue(l.inputs[1], out var c) ? c.shape.ToString() : "?";
                            s_Log($"GPUPIPE gather axis {l.GetType().GetField("axis", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic)?.GetValue(l)} indices {idx} from {src} (readers of data {readers(l.inputs[0])}, of output {readers(l.outputs[0])})");
                        }
                    }
                }
            }

            // The CPU-shaped band graphs, compiled, back to back with one sync (the box mode synced every 10 runs).
            {
                var graphs = CrispImageOpsGraphs.All().Where(g => g.count > 0).Select(g => {
                    var m = g.model();
                    ElementwiseFusion.Apply(m, new Dictionary<string, TensorShape>());
                    var w = new Worker(m, BackendType.GPUCompute);
                    var inputs = m.inputs.Select(input => {
                        var shape = input.shape.ToTensorShape();
                        return new Tensor<float>(shape, Random(shape.length, 3));
                    }).ToArray();
                    return (g.name, g.count, m, w, inputs);
                }).ToList();
                int runs = graphs.Sum(g => g.count);
                var t = Time(null, () => {
                    Tensor last = null;
                    foreach (var g in graphs) {
                        for (int r = 0; r < g.count; r++) {
                            for (int k = 0; k < g.inputs.Length; k++) {
                                g.w.SetInput(g.m.inputs[k].name, g.inputs[k]);
                            }
                            g.w.Schedule();
                            last = g.w.PeekOutput();
                        }
                    }
                    return last;
                });
                s_Log($"GPUPIPE {SystemInfo.graphicsDeviceType} compiled band graphs, whole upscale back to back: {t.wall:F2} ms (submit {t.submit:F2} ms), {runs} graph runs");
                foreach (var g in graphs) {
                    var tg = Time(null, () => {
                        for (int r = 0; r < g.count; r++) {
                            for (int k = 0; k < g.inputs.Length; k++) {
                                g.w.SetInput(g.m.inputs[k].name, g.inputs[k]);
                            }
                            g.w.Schedule();
                        }
                        return g.w.PeekOutput();
                    });
                    s_Log($"GPUPIPE {SystemInfo.graphicsDeviceType}   {g.name} x{g.count}: {tg.wall:F2} ms (submit {tg.submit:F2} ms)");
                    g.w.Dispose();
                    foreach (var x in g.inputs) {
                        x.Dispose();
                    }
                }
            }

            // PackTile and UnpackTile, 4 tiles: hand against the compiled graphs.
            {
                using var tile = ops.CreateTensor(new TensorShape(1, 3, 288, 288));
                using var result = ops.CreateTensor(new TensorShape(1, 3, 1152, 1152));
                var channels = new[] { 0, 1, 2 };
                var th = Time(null, () => {
                    for (int t = 0; t < 4; t++) {
                        int x0 = t % 2 * 256, y0 = t / 2 * 256;
                        ops.PackTile(hLow, tile, x0, y0, 16, channels, EdgeMode.Clamp);
                        ops.UnpackTile(result, 4, hHigh, x0, y0, 16, x0 * 4, y0 * 4, 1024, 1024, channels, true);
                    }
                    return hHigh;
                });
                s_Log($"GPUPIPE {SystemInfo.graphicsDeviceType} hand PackTile+UnpackTile x4: {th.wall:F2} ms (submit {th.submit:F2} ms)");
            }
            ops.Dispose();
        }
    }
}
