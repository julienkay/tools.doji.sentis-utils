using NUnit.Framework;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Editor.Tests {

    public class FunctionalResizeTest {

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };
        private static readonly string[] Modes = { "nearest", "linear" };

        private static float[] Values(int count) {
            var values = new float[count];
            for (int i = 0; i < count; i++) {
                values[i] = (i * 7919 % 1000) * 0.01f - 5f;
            }
            return values;
        }

        private static float[] Run(Model model, TensorShape shape, BackendType backend) {
            using var worker = new Worker(model, backend);
            using var input = new Tensor<float>(shape, Values(shape.length));
            worker.Schedule(input);
            using var result = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            return result.DownloadToArray();
        }

        private static Model Build(TensorShape shape, bool fast, int[] size, float[] scaleFactor, string mode) {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(shape);
            var y = fast ? FunctionalResize.Interpolate(x, size, scaleFactor, mode) : F.Interpolate(x, size, scaleFactor, mode);
            return graph.Compile(y);
        }

        private static readonly (TensorShape shape, int[] size, float[] scaleFactor)[] Cases = {
            (new TensorShape(1, 3, 5, 7), null, new[] { 2f, 2f }),
            (new TensorShape(2, 4, 6, 5), null, new[] { 3f, 1.5f }),
            (new TensorShape(1, 2, 5, 7), new[] { 12, 9 }, null),
            (new TensorShape(1, 2, 9, 8), new[] { 4, 3 }, null),
            (new TensorShape(1, 3, 6), null, new[] { 2f }),
        };

        [Test]
        public void Interpolate_MatchesInferenceEngine([ValueSource(nameof(Backends))] BackendType backend,
            [ValueSource(nameof(Modes))] string mode, [ValueSource(nameof(Cases))] (TensorShape, int[], float[]) c) {
            var (shape, size, scaleFactor) = c;
            var expected = Run(Build(shape, false, size, scaleFactor, mode), shape, backend);
            Assert.That(Run(Build(shape, true, size, scaleFactor, mode), shape, backend), Is.EqualTo(expected));
        }

        [Test]
        public void UseFastResize_ReplacesResizeAndKeepsOutput([ValueSource(nameof(Modes))] string mode) {
            var shape = new TensorShape(1, 4, 9, 11);
            var expected = Run(Build(shape, false, null, new[] { 2f, 2f }, mode), shape, BackendType.GPUCompute);
            var model = Build(shape, false, null, new[] { 2f, 2f }, mode);
            Assert.That(FunctionalResize.UseFastResize(model), Is.EqualTo(1));
            Assert.That(FunctionalResize.UseFastResize(model), Is.EqualTo(0), "a second call finds nothing to replace");
            Assert.That(Run(model, shape, BackendType.GPUCompute), Is.EqualTo(expected));
        }

        /// <summary>
        /// A large output, over 65535 thread groups of 256 values, so the dispatch uses its second axis.
        /// </summary>
        [Test]
        public void Interpolate_LargeOutput_MatchesInferenceEngine() {
            var shape = new TensorShape(1, 16, 512, 512);
            var expected = Run(Build(shape, false, null, new[] { 2f, 2f }, "nearest"), shape, BackendType.GPUCompute);
            Assert.That(Run(Build(shape, true, null, new[] { 2f, 2f }, "nearest"), shape, BackendType.GPUCompute), Is.EqualTo(expected));
        }
    }
}
