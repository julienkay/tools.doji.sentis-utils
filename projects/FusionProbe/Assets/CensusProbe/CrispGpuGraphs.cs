using System;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Crisp.CensusProbe {

    /// <summary>
    /// Crisp's GPU image operations (GpuImageOps, CrispImageOps.compute) as functional graphs over whole images, all
    /// four channels at once, with the shader's math: the fidelity lock's box mean, 7-tap Gaussian with clamped edges,
    /// and bilinear upsampling with pixel centers aligned. The shader runs one channel per dispatch; the channels are
    /// independent, so one graph over all four gives the same values. Case: 512 x 512 RGBA to 2048 x 2048, 6
    /// iterations, smoothing 1, clamped edges, all channels locked.
    /// </summary>
    internal static class CrispGpuGraphs {

        public const int C = 4, Low = 512, Factor = 4, High = Low * Factor, Iterations = 6;

        private static FunctionalTensor Ints(int count, Func<int, int> value) =>
            F.Constant(new Tensor<int>(new TensorShape(count), Enumerable.Range(0, count).Select(value).ToArray()));

        private static FunctionalTensor Floats(TensorShape shape, Func<int, float> value) =>
            F.Constant(new Tensor<float>(shape, Enumerable.Range(0, shape.length).Select(value).ToArray()));

        private static int Clamp(int i, int size) => i < 0 ? 0 : i >= size ? size - 1 : i;

        /// <summary>One fidelity lock iteration: high + upsample(blur(low - boxmean(high))).</summary>
        public static FunctionalTensor Iteration(FunctionalTensor high, FunctionalTensor low) {
            var mean = F.ReduceMean(high.Reshape(new[] { Low, Factor, Low, Factor, C }), new[] { 1, 3 }, keepdim: false);
            var residual = low - mean;
            float[] weights = Doji.AI.Crisp.ImageBackend.GaussianKernel(1f);
            int radius = weights.Length / 2;
            FunctionalTensor rows = null;
            for (int k = -radius; k <= radius; k++) {
                int kk = k;
                var term = residual.IndexSelect(1, Ints(Low, x => Clamp(x + kk, Low))) * weights[k + radius];
                rows = rows == null ? term : rows + term;
            }
            FunctionalTensor cols = null;
            for (int k = -radius; k <= radius; k++) {
                int kk = k;
                var term = rows.IndexSelect(0, Ints(Low, y => Clamp(y + kk, Low))) * weights[k + radius];
                cols = cols == null ? term : cols + term;
            }
            // Bilinear, pixel centers aligned, as UpsampleAdd.
            static int Floor(int i) => (int)Math.Floor((i + 0.5f) / Factor - 0.5f);
            static float Frac(int i) {
                float s = (i + 0.5f) / Factor - 0.5f;
                return s - (int)Math.Floor(s);
            }
            var r0 = cols.IndexSelect(0, Ints(High, y => Clamp(Floor(y), Low)));
            var r1 = cols.IndexSelect(0, Ints(High, y => Clamp(Floor(y) + 1, Low)));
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

        /// <summary>One iteration as a graph.</summary>
        public static Model IterationModel() {
            var graph = new FunctionalGraph();
            var high = graph.AddInput<float>(new TensorShape(High, High, C), "high");
            var low = graph.AddInput<float>(new TensorShape(Low, Low, C), "low");
            graph.AddOutput(Iteration(high, low), "high");
            return graph.Compile();
        }

        /// <summary>Finish for a color image: clamp to [0, 1].</summary>
        public static Model FinishModel() {
            var graph = new FunctionalGraph();
            var high = graph.AddInput<float>(new TensorShape(High, High, C), "high");
            graph.AddOutput(F.Clamp(high, 0f, 1f), "pixels");
            return graph.Compile();
        }

        /// <summary>BackProject (all iterations) and Finish as one graph.</summary>
        public static Model WholeModel() {
            var graph = new FunctionalGraph();
            var high = graph.AddInput<float>(new TensorShape(High, High, C), "high");
            var low = graph.AddInput<float>(new TensorShape(Low, Low, C), "low");
            var h = high;
            for (int i = 0; i < Iterations; i++) {
                h = Iteration(h, low);
            }
            graph.AddOutput(F.Clamp(h, 0f, 1f), "pixels");
            return graph.Compile();
        }

        public static IEnumerable<(string name, Func<Model> model)> All() {
            yield return ("gpu iteration", IterationModel);
            yield return ("gpu finish", FinishModel);
            yield return ("gpu whole", WholeModel);
        }
    }
}
