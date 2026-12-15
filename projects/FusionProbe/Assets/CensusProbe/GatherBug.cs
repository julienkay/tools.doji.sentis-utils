using System;
using System.Linq;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Crisp.CensusProbe {

    /// <summary>Variants of Crisp's UnpackTile graph, GPUCompute against CPU, to find where IE's GPU result differs.</summary>
    internal static class GatherBug {

        private static FunctionalTensor Ints(int count, Func<int, int> value) =>
            F.Constant(new Tensor<int>(new TensorShape(count), Enumerable.Range(0, count).Select(value).ToArray()));

        public static void Run(Action<string> log) {
            foreach (int n in new[] { 64, 256, 512, 1024 }) {
                Tail(log, $"transpose (3,{n},{n}) 120", n, x => x.Permute(new[] { 1, 2, 0 }));
                Tail(log, $"clip+transpose (3,{n},{n})", n, x => F.Clamp(x, 0f, 1f).Permute(new[] { 1, 2, 0 }));
                Tail(log, $"clip (3,{n},{n})", n, x => F.Clamp(x, 0f, 1f));
            }
            Tail(log, "transpose (3,1024,1024) 201", 1024, x => x.Permute(new[] { 2, 0, 1 }));
            Tail(log, "transpose (3,1024,1024) 021", 1024, x => x.Permute(new[] { 0, 2, 1 }));
        }

        private static void Tail(Action<string> log, string name, int n, Func<FunctionalTensor, FunctionalTensor> f) {
            var graph = new FunctionalGraph();
            var shape = new TensorShape(3, n, n);
            var input = graph.AddInput<float>(shape, "x");
            graph.AddOutput(f(input), "out");
            var model = graph.Compile();
            var random = new System.Random(3);
            using var x = new Tensor<float>(shape, Enumerable.Range(0, shape.length).Select(_ => (float)random.NextDouble()).ToArray());
            float[] Run(BackendType backend) {
                using var w = new Worker(model, backend);
                w.SetInput("x", x);
                w.Schedule();
                return (w.PeekOutput() as Tensor<float>).DownloadToArray();
            }
            var cpu = Run(BackendType.CPU);
            var gpu = Run(BackendType.GPUCompute);
            int bad = 0, first = -1;
            for (int i = 0; i < cpu.Length; i++) {
                if (Math.Abs(cpu[i] - gpu[i]) > 1e-6f) {
                    bad++;
                    if (first < 0) {
                        first = i;
                    }
                }
            }
            string layers = string.Join(" ", model.layers.Select(l => l.opName));
            log($"GBUG {name}: layers [{layers}], {cpu.Length} values, {bad} differ, first at {first}");
        }

        private static void Check(Action<string> log, string name, int outSize, int region, int start, bool narrow, bool rest, bool gather = true) {
            var graph = new FunctionalGraph();
            var input = graph.AddInput<float>(new TensorShape(1, 3, outSize, outSize), "result");
            var t = narrow ? input.Narrow(3, start, region) : input;
            if (gather) {
                t = t.IndexSelect(2, Ints(region, i => outSize - 1 - (start + i)));
            }
            if (rest) {
                t = F.Clamp(t, 0f, 1f).Reshape(new[] { 3, region, narrow ? region : outSize }).Permute(new[] { 1, 2, 0 });
            }
            graph.AddOutput(t, "out");
            var model = graph.Compile();
            var random = new System.Random(3);
            var shape = new TensorShape(1, 3, outSize, outSize);
            using var x = new Tensor<float>(shape, Enumerable.Range(0, shape.length).Select(_ => (float)random.NextDouble()).ToArray());
            float[] Run(BackendType backend) {
                using var w = new Worker(model, backend);
                w.SetInput("result", x);
                w.Schedule();
                var o = w.PeekOutput() as Tensor<float>;
                return o.DownloadToArray();
            }
            var cpu = Run(BackendType.CPU);
            var gpu = Run(BackendType.GPUCompute);
            int bad = 0, first = -1;
            for (int i = 0; i < cpu.Length; i++) {
                if (Math.Abs(cpu[i] - gpu[i]) > 1e-6f) {
                    bad++;
                    if (first < 0) {
                        first = i;
                    }
                }
            }
            string layers = string.Join(" ", model.layers.Select(l => l.opName));
            log($"GBUG {name}: layers [{layers}], {cpu.Length} values, {bad} differ, first at {first}");
            if (first >= 0) {
                // Where the GPU value comes from in the input, if it appears there.
                var data = x.DownloadToArray();
                int src = Array.IndexOf(data, gpu[first]);
                log($"GBUG {name}: cpu {cpu[first]} gpu {gpu[first]}, gpu value at input index {src}");
            }
        }
    }
}
