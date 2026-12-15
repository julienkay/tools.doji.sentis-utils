using System;
using NUnit.Framework;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// <see cref="SubPixelConvTranspose"/> against the ConvTranspose of Inference Engine on the CPU.
    /// </summary>
    public class SubPixelConvTransposeTest {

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

        private static void AssertClose(float[] expected, float[] actual) {
            Assert.That(actual.Length, Is.EqualTo(expected.Length));
            for (int i = 0; i < expected.Length; i++) {
                Assert.That(actual[i], Is.EqualTo(expected[i]).Within(1e-4f + 1e-4f * Math.Abs(expected[i])), $"at {i}");
            }
        }

        /// <summary>Kernel, stride, padding, output padding: the decoder of Big-LaMa (3, 2, 1, 1), and other upsamplings.</summary>
        [TestCase(3, 2, 1, 1, true)]
        [TestCase(4, 2, 1, 0, true)]
        [TestCase(2, 2, 0, 0, false)]
        [TestCase(3, 3, 0, 0, true)]
        [TestCase(5, 2, 2, 1, true)]
        public void Apply_MatchesConvTranspose(int kernel, int stride, int padding, int outputPadding, bool bias) {
            var input = new TensorShape(1, 24, 9, 11);
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var w = F.Constant(new Tensor<float>(new TensorShape(24, 16, kernel, kernel), Values(24 * 16 * kernel * kernel, 1)));
            var b = bias ? F.Constant(new Tensor<float>(new TensorShape(16), Values(16, 2))) : null;
            var model = graph.Compile(F.Relu(F.ConvTranspose2D(x, w, b, stride, padding, outputPadding)));
            var expected = Run(model, input, BackendType.CPU);
            Assert.That(SubPixelConvTranspose.Apply(model), Is.EqualTo(1));
            Assert.That(model.layers.Exists(l => l.GetType().Name == "ConvTranspose"), Is.False);
            AssertClose(expected, Run(model, input, BackendType.CPU));
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
        }

        /// <summary>Stride 1 and an output size that is not a multiple of the stride stay ConvTranspose.</summary>
        [TestCase(3, 1, 1, 0)]
        [TestCase(3, 2, 1, 0)]
        public void Apply_SkipsOtherConvTransposes(int kernel, int stride, int padding, int outputPadding) {
            var input = new TensorShape(1, 8, 5, 5);
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var w = F.Constant(new Tensor<float>(new TensorShape(8, 8, kernel, kernel), Values(8 * 8 * kernel * kernel, 1)));
            var model = graph.Compile(F.ConvTranspose2D(x, w, null, stride, padding, outputPadding));
            Assert.That(SubPixelConvTranspose.Apply(model), Is.EqualTo(0));
        }
    }
}
