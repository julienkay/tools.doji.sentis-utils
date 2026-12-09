using System;
using NUnit.Framework;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// <see cref="NarrowConv"/> on the GPU against the Conv of Inference Engine on the CPU.
    /// </summary>
    public class NarrowConvTest {

        [TearDown]
        public void Collect() {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
        }

        private static float[] Values(int count, int seed) {
            var values = new float[count];
            for (int i = 0; i < count; i++) {
                values[i] = ((i + seed) * 7919 % 1000) * 0.002f - 1f;
            }
            return values;
        }

        private static FunctionalTensor Conv(FunctionalTensor x, TensorShape weight, bool bias, int stride, int padding, int dilation) {
            var w = F.Constant(new Tensor<float>(weight, Values(weight.length, 1)));
            var b = bias ? F.Constant(new Tensor<float>(new TensorShape(weight[0]), Values(weight[0], 2))) : null;
            return weight.rank == 3 ? F.Conv1D(x, w, b, stride, padding, dilation) : F.Conv2D(x, w, b, stride, padding, dilation);
        }

        private static Model Build(TensorShape input, TensorShape weight, bool bias, int stride, int padding, int dilation, bool relu) {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var y = Conv(x, weight, bias, stride, padding, dilation);
            return graph.Compile(relu ? F.Relu(y) : y);
        }

        private static float[] Run(Model model, TensorShape input, BackendType backend) {
            using var worker = new Worker(model, backend);
            using var x = new Tensor<float>(input, Values(input.length, 3));
            worker.Schedule(x);
            var output = worker.PeekOutput() as Tensor<float>;
            if (output.dataOnBackend is ComputeTensorData gpu) {
                var values = new float[output.shape.length];
                gpu.buffer.GetData(values, 0, 0, values.Length);
                return values;
            }
            return output.DownloadToArray();
        }

        /// <summary>The sums have up to a few thousand terms in another order, so the error scales with the value.</summary>
        private static void AssertClose(float[] expected, float[] actual) {
            Assert.That(actual.Length, Is.EqualTo(expected.Length));
            float largest = 0;
            int at = 0;
            for (int i = 0; i < expected.Length; i++) {
                float error = Math.Abs(expected[i] - actual[i]) / Math.Max(1f, Math.Abs(expected[i]));
                if (error > largest) {
                    largest = error;
                    at = i;
                }
            }
            Assert.That(largest, Is.LessThan(1e-4f), $"largest error at {at}: expected {expected[at]}, got {actual[at]}");
        }

        private static readonly (string name, TensorShape input, TensorShape weight, bool bias, int stride, int padding, int dilation, bool relu)[] Cases = {
            ("128 to 3, 3 x 3, two weight chunks", new TensorShape(1, 128, 70, 90), new TensorShape(3, 128, 3, 3), true, 1, 1, 1, false),
            ("64 to 1, stride 2, dilation 2", new TensorShape(1, 64, 37, 53), new TensorShape(1, 64, 3, 3), true, 2, 2, 2, false),
            ("5 to 4, 5 x 5, no bias, relu", new TensorShape(1, 5, 33, 31), new TensorShape(4, 5, 5, 5), false, 1, 2, 1, true),
            ("16 to 2, 1 x 1", new TensorShape(1, 16, 20, 130), new TensorShape(2, 16, 1, 1), true, 1, 0, 1, false),
            ("40 to 3, 7 x 7, two weight chunks", new TensorShape(1, 40, 24, 24), new TensorShape(3, 40, 7, 7), true, 1, 3, 1, false),
            ("batch 2, no padding", new TensorShape(2, 8, 17, 66), new TensorShape(3, 8, 3, 3), true, 1, 0, 1, true),
            ("1D 32 to 3, kernel 7", new TensorShape(1, 32, 300), new TensorShape(3, 32, 7), true, 1, 3, 1, false),
            ("dilation 40, too large a tile: tiled kernel", new TensorShape(1, 4, 100, 100), new TensorShape(3, 4, 3, 3), true, 1, 40, 40, false),
            ("1D 4 to 1, 3000 long", new TensorShape(1, 4, 3000), new TensorShape(1, 4, 5), false, 1, 2, 1, true),
            ("64 to 32, 3 x 3, tiled", new TensorShape(1, 64, 50, 70), new TensorShape(32, 64, 3, 3), true, 1, 1, 1, false),
            ("20 to 7, stride 2, tiled", new TensorShape(1, 20, 41, 39), new TensorShape(7, 20, 3, 3), true, 2, 1, 1, true),
            ("3 to 16, 5 x 5, no bias, tiled", new TensorShape(1, 3, 30, 45), new TensorShape(16, 3, 5, 5), false, 1, 2, 1, false),
            ("192 to 32, 1 x 3, tiled", new TensorShape(1, 192, 24, 40), new TensorShape(32, 192, 1, 3), true, 1, 0, 1, false),
            ("batch 2, 8 to 24, dilation 2, tiled", new TensorShape(2, 8, 33, 35), new TensorShape(24, 8, 3, 3), true, 1, 2, 2, true),
            ("1D 32 to 32, kernel 7, tiled", new TensorShape(1, 32, 500), new TensorShape(32, 32, 7), true, 1, 3, 1, false),
            ("1D stride 3", new TensorShape(2, 6, 100), new TensorShape(2, 6, 4), true, 3, 1, 1, false),
        };

        private static string[] CaseNames() => Array.ConvertAll(Cases, c => c.name);

        [Test]
        public void NarrowConv_MatchesConv([ValueSource(nameof(CaseNames))] string name) {
            var c = Array.Find(Cases, x => x.name == name);
            var model = Build(c.input, c.weight, c.bias, c.stride, c.padding, c.dilation, c.relu);
            var expected = Run(model, c.input, BackendType.CPU);
            Assert.That(NarrowConv.Apply(model), Is.EqualTo(1));
            AssertClose(expected, Run(model, c.input, BackendType.GPUCompute));
            AssertClose(expected, Run(model, c.input, BackendType.CPU));
        }

        /// <summary>Above the dispatch limit of Inference Engine's Conv (4194240 output positions).</summary>
        [Test]
        public void NarrowConv_AboveDispatchLimit_MatchesConv() {
            var input = new TensorShape(1, 4, 2049, 2049);
            var model = Build(input, new TensorShape(3, 4, 3, 3), true, 1, 1, 1, false);
            var expected = Run(model, input, BackendType.CPU);
            Assert.That(NarrowConv.Apply(model), Is.EqualTo(1));
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
        }

        /// <summary>The tiled kernel above the dispatch limit of Inference Engine's Conv.</summary>
        [Test]
        public void NarrowConv_Tiled_AboveDispatchLimit_MatchesConv() {
            var input = new TensorShape(1, 4, 2049, 2049);
            var model = Build(input, new TensorShape(32, 4, 3, 3), true, 1, 1, 1, false);
            var expected = Run(model, input, BackendType.CPU);
            Assert.That(NarrowConv.Apply(model), Is.EqualTo(1));
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
        }

        [Test]
        public void Apply_ReplacesOnlyNarrowConvs() {
            var input = new TensorShape(1, 3, 16, 16);
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var wide = Conv(x, new TensorShape(40, 3, 3, 3), true, 1, 1, 1);
            var grouped = F.Conv2D(wide, F.Constant(new Tensor<float>(new TensorShape(4, 20, 3, 3), Values(720, 4))), null, 1, 1, 1, 2);
            var narrow = Conv(grouped, new TensorShape(3, 4, 3, 3), true, 1, 1, 1);
            var pointwise = Conv(narrow, new TensorShape(8, 3, 1, 1), true, 1, 0, 1);
            var model = graph.Compile(pointwise);
            var expected = Run(model, input, BackendType.CPU);
            Assert.That(NarrowConv.Apply(model), Is.EqualTo(1));
            Assert.That(NarrowConv.Apply(model), Is.EqualTo(0), "a second call finds nothing to replace");
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
        }

        [Test]
        public void Optimize_WithNarrowAndLargeConv_ReplacesTheNarrowConv() {
            var input = new TensorShape(1, 32, 40, 40);
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var model = graph.Compile(Conv(Conv(x, new TensorShape(48, 32, 3, 3), true, 1, 1, 1), new TensorShape(3, 48, 3, 3), true, 1, 1, 1));
            var expected = Run(model, input, BackendType.CPU);
            var result = new ModelOptimizations { NarrowConv = true, LargeConv = true }.Apply(model);
            Assert.That(result.NarrowConvs, Is.EqualTo(1));
            Assert.That(result.Convs, Is.EqualTo(1));
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
        }

        [Test]
        public void Apply_AfterLargeConv_ReplacesTheSplitDispatchConv() {
            var input = new TensorShape(1, 8, 20, 20);
            var model = Build(input, new TensorShape(2, 8, 3, 3), true, 1, 1, 1, false);
            var expected = Run(model, input, BackendType.CPU);
            Assert.That(LargeConv.Apply(model), Is.EqualTo(1));
            Assert.That(NarrowConv.Apply(model), Is.EqualTo(1));
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
        }
    }
}
