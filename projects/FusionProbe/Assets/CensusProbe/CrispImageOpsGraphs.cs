using System;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Crisp.CensusProbe {

    /// <summary>
    /// The CPU image operations of Crisp at commit c13b47d (CpuImageOps, before the Burst rewrite 41d3b74), as
    /// functional graphs of one band each, with the same operator chains. c13b47d ran them eagerly through
    /// sentis-utils' Ops, one Inference Engine operator per call; WriteSlice into the target is the graph output here.
    /// Case: a 512 x 512 RGBA image upscaled 4x to 2048 x 2048 with the defaults of UpscaleOptions at c13b47d
    /// (tiles of 256 with 16 overlap, fidelity lock 6 iterations, smoothing 1: a 7-tap Gaussian).
    /// </summary>
    internal static class CrispImageOpsGraphs {

        private const int C = 4;
        private const int Low = 512, Factor = 4, High = Low * Factor;
        private const int BandElements = 1 << 20;
        private const int Iterations = 6;
        private static int Band(int rowElements) => Math.Max(1, BandElements / Math.Max(1, rowElements));

        /// <summary>Each graph with the number of times one upscale runs it.</summary>
        public static IEnumerable<(string name, Func<Model> model, int count)> All() {
            int tiles = (Low / 256) * (Low / 256);
            yield return ("PackTile (288 x 288 tile)", () => PackTile(), tiles);
            yield return ("UnpackTile (1024 x 1024 region)", () => UnpackTile(), tiles);
            int diffBand = Band(Factor * High * C);
            yield return ($"BackProject: difference ({diffBand} low rows)", () => Difference(diffBand), Low / diffBand * Iterations);
            int blurBand = Band((Low + 6) * C);
            yield return ($"BackProject: blur ({blurBand} rows)", () => Blur(blurBand), (Low + blurBand - 1) / blurBand * Iterations);
            int upBand = Band(High * C);
            yield return ($"BackProject: upsample rows ({upBand} rows)", () => UpsampleRows(upBand), Low / upBand * Iterations);
            yield return ($"BackProject: upsample columns ({upBand} rows)", () => UpsampleColumns(upBand), High / upBand * Iterations);
            yield return ($"Finish, color ({upBand} rows)", () => Finish(upBand, false), High / upBand);
            yield return ($"Finish, normal map ({upBand} rows)", () => Finish(upBand, true), 0);
        }

        private static FunctionalTensor Ints(int count, Func<int, int> value) =>
            F.Constant(new Tensor<int>(new TensorShape(count), Enumerable.Range(0, count).Select(value).ToArray()));

        private static FunctionalTensor Floats(TensorShape shape, float value) =>
            F.Constant(new Tensor<float>(shape, Enumerable.Repeat(value, shape.length).ToArray()));

        private static Model PackTile() {
            var graph = new FunctionalGraph();
            var image = graph.AddInput<float>(new TensorShape(Low, Low, C), "image");
            const int size = 256 + 32;
            var t = image.IndexSelect(0, Ints(size, i => Math.Min(Low - 1, i)));
            t = t.IndexSelect(1, Ints(size, i => Math.Min(Low - 1, i)));
            t = t.IndexSelect(2, Ints(3, i => i));
            t = t.Permute(new[] { 2, 0, 1 }).Reshape(new[] { 1, 3, size, size });
            graph.AddOutput(t, "tile");
            return graph.Compile();
        }

        private static Model UnpackTile() {
            var graph = new FunctionalGraph();
            int outSize = (256 + 32) * Factor, region = 256 * Factor;
            var result = graph.AddInput<float>(new TensorShape(1, 3, outSize, outSize), "result");
            var t = result.Narrow(3, 64, region);
            t = t.IndexSelect(2, Ints(region, i => outSize - 1 - (64 + i)));
            t = F.Clamp(t, 0f, 1f);
            t = t.Reshape(new[] { 3, region, region }).Permute(new[] { 1, 2, 0 });
            graph.AddOutput(t, "region");
            return graph.Compile();
        }

        private static FunctionalTensor BoxDown(FunctionalTensor image, int rows) {
            var block = image.Narrow(0, 0, rows * Factor).Reshape(new[] { rows, Factor, Low, Factor, C });
            return F.ReduceMean(block, new[] { 1, 3 }, keepdim: false);
        }

        /// <summary>The box downsample of the difference band alone.</summary>
        public static Model MeanOnly(int rows) {
            var graph = new FunctionalGraph();
            var high = graph.AddInput<float>(new TensorShape(High, High, C), "high");
            graph.AddOutput(BoxDown(high, rows) * 1f, "mean");
            return graph.Compile();
        }

        private static Model Difference(int rows) {
            var graph = new FunctionalGraph();
            var low = graph.AddInput<float>(new TensorShape(Low, Low, C), "low");
            var high = graph.AddInput<float>(new TensorShape(High, High, C), "high");
            var mask = Floats(new TensorShape(1, 1, C), 1f);
            var difference = low.Narrow(0, 0, rows) - BoxDown(high, rows);
            graph.AddOutput(difference * mask, "residual");
            return graph.Compile();
        }

        private static FunctionalTensor WeightedSum(FunctionalTensor block, float[] kernel, int axis, int length) {
            FunctionalTensor sum = null;
            for (int k = 0; k < kernel.Length; k++) {
                var term = block.Narrow(axis, k, length) * kernel[k];
                sum = sum == null ? term : sum + term;
            }
            return sum;
        }

        private static Model Blur(int rows) {
            var kernel = new[] { 0.004f, 0.054f, 0.242f, 0.399f, 0.242f, 0.054f, 0.004f };
            int radius = 3;
            var graph = new FunctionalGraph();
            var source = graph.AddInput<float>(new TensorShape(Low, Low, C), "source");
            var block = source.IndexSelect(0, Ints(rows + 2 * radius, i => Math.Clamp(i - radius, 0, Low - 1)))
                .IndexSelect(1, Ints(Low + 2 * radius, i => Math.Clamp(i - radius, 0, Low - 1)));
            var horizontal = WeightedSum(block, kernel, 1, Low);
            var vertical = WeightedSum(horizontal, kernel, 0, rows);
            graph.AddOutput(vertical, "blurred");
            return graph.Compile();
        }

        private static Model UpsampleRows(int rows) {
            var graph = new FunctionalGraph();
            var residual = graph.AddInput<float>(new TensorShape(Low, Low, C), "residual");
            var fx = Floats(new TensorShape(1, High, 1), 0.375f);
            var source = residual.Narrow(0, 0, rows);
            var left = source.IndexSelect(1, Ints(High, i => i / Factor));
            var right = source.IndexSelect(1, Ints(High, i => Math.Min(Low - 1, i / Factor + 1)));
            graph.AddOutput(left + (right - left) * fx, "wide");
            return graph.Compile();
        }

        private static Model UpsampleColumns(int rows) {
            var graph = new FunctionalGraph();
            var wide = graph.AddInput<float>(new TensorShape(Low, High, C), "wide");
            var high = graph.AddInput<float>(new TensorShape(High, High, C), "high");
            var a = wide.IndexSelect(0, Ints(rows, i => i / Factor));
            var b = wide.IndexSelect(0, Ints(rows, i => Math.Min(Low - 1, i / Factor + 1)));
            var weight = Floats(new TensorShape(rows, 1, 1), 0.375f);
            var value = a + (b - a) * weight;
            graph.AddOutput(high.Narrow(0, 0, rows) + value, "sum");
            return graph.Compile();
        }

        private static Model Finish(int rows, bool normalMap) {
            var graph = new FunctionalGraph();
            var image = graph.AddInput<float>(new TensorShape(High, High, C), "image");
            var pixels = F.Clamp(image.Narrow(0, 0, rows), 0f, 1f);
            if (normalMap) {
                var n = pixels.Narrow(2, 0, 3) * 2f - 1f;
                n = F.Max(n, F.Constant(new Tensor<float>(new TensorShape(1, 1, 3), new[] { -1f, -1f, 0f })));
                var length = F.Sqrt(F.ReduceSum(n * n, new[] { 2 }, keepdim: true));
                var tiny = F.Less(length, Floats(new TensorShape(1, 1, 1), 1e-6f));
                var unit = F.Where(tiny, F.Constant(new Tensor<float>(new TensorShape(1, 1, 3), new[] { 0f, 0f, 1f })), n / length);
                // WriteSlice of the normals into channels 0 to 2 of the pixels.
                pixels = F.Concat(new[] { unit * 0.5f + 0.5f, pixels.Narrow(2, 3, 1) }, 2);
            }
            graph.AddOutput(pixels, "pixels");
            return graph.Compile();
        }
    }
}
