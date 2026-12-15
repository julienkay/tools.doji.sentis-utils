using System.Diagnostics;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine.Rendering;
using Debug = UnityEngine.Debug;
using Random = System.Random;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// The time of <see cref="Attention.ScaledDotProductAttention"/> with many queries (the flash kernel), at the
    /// shape of a diffusion transformer's self attention: the 4096 tokens of the BLIP-3D sparse structure flow, 12
    /// heads of 128, the CFG pair as a batch of 2. Logs the median of several runs and the TFLOPS (4 n² d per head).
    /// </summary>
    public class FlashAttentionBenchmark {

        [Explicit("Benchmark")]
        [TestCase(2, 12, 4096, 128)]
        [TestCase(1, 24, 1024, 64)]
        public void ScaledDotProductAttention_Time(int batch, int heads, int tokens, int size) {
            var shape = new TensorShape(batch, heads, tokens, size);
            var graph = new FunctionalGraph();
            var q = graph.AddInput<float>(shape);
            var k = graph.AddInput<float>(shape);
            var v = graph.AddInput<float>(shape);
            var model = graph.Compile(Attention.ScaledDotProductAttention(q, k, v, null, 1f / UnityEngine.Mathf.Sqrt(size), true));
            using var worker = new Worker(model, BackendType.GPUCompute);
            using var tq = new Tensor<float>(shape, Values(shape.length, 1));
            using var tk = new Tensor<float>(shape, Values(shape.length, 2));
            using var tv = new Tensor<float>(shape, Values(shape.length, 3));
            using var fence = new UnityEngine.ComputeBuffer(1, 4);
            var times = new double[7];
            for (int run = -2; run < times.Length; run++) {
                var watch = Stopwatch.StartNew();
                worker.Schedule(tq, tk, tv);
                AsyncGPUReadback.Request(fence).WaitForCompletion();
                if (run >= 0) {
                    times[run] = watch.Elapsed.TotalMilliseconds;
                }
            }
            double median = times.OrderBy(t => t).ElementAt(times.Length / 2);
            double flops = 4.0 * batch * heads * tokens * (double)tokens * size;
            Debug.Log($"Flash attention ({batch}, {heads}, {tokens}, {size}) on {UnityEngine.SystemInfo.graphicsDeviceType}: " +
                $"{median:F2} ms, {flops / median / 1e9:F2} TFLOPS");
        }

        private static float[] Values(int count, int seed) {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => (float)random.NextDouble() * 2 - 1).ToArray();
        }
    }
}
