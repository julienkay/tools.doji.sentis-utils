using System.IO;
using NUnit.Framework;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;
using Random = System.Random;

namespace Doji.AI.Editor.Tests {

    public class FusedTest {

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };

        private const float Epsilon = 1e-5f;

        private static float[] Values(int count, int seed) {
            var random = new Random(seed);
            var values = new float[count];
            for (int i = 0; i < count; i++) {
                values[i] = (float)random.NextDouble() * 4 - 2;
            }
            return values;
        }

        private static float[] Download(Worker worker, int output) {
            using var result = (worker.PeekOutput(output) as Tensor<float>).ReadbackAndClone();
            return result.DownloadToArray();
        }

        /// <returns>The sum and the norm.</returns>
        private static (float[], float[]) RunAddRMSNorm(TensorShape shape, bool fused, BackendType backend, string savePath = null) {
            int size = shape[-1];
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(shape);
            var residual = graph.AddInput<float>(shape);
            var scale = graph.AddInput<float>(new TensorShape(size));
            FunctionalTensor sum, normed;
            if (fused) {
                (sum, normed) = Fused.AddRMSNorm(x, residual, scale, Epsilon);
            } else {
                sum = residual + x;
                normed = F.RMSNorm(sum, scale, Epsilon);
            }
            var model = graph.Compile(sum, normed);
            if (savePath != null) {
                ModelWriter.Save(savePath, model);
                model = ModelLoader.Load(savePath);
                Assert.That(model.layers.ConvertAll(l => l.opName), Does.Contain("AddRMSNormalization"));
            }
            using var worker = new Worker(model, backend);
            using var tx = new Tensor<float>(shape, Values(shape.length, 1));
            using var tr = new Tensor<float>(shape, Values(shape.length, 2));
            using var ts = new Tensor<float>(new TensorShape(size), Values(size, 3));
            worker.Schedule(tx, tr, ts);
            return (Download(worker, 0), Download(worker, 1));
        }

        private static readonly TensorShape[] NormShapes = {
            new(1, 1, 2048), new(2, 5, 300), new(3, 64), new(7),
        };

        [Test]
        public void AddRMSNorm_GivesAddAndRMSNorm([ValueSource(nameof(Backends))] BackendType backend, [ValueSource(nameof(NormShapes))] TensorShape shape) {
            var (expectedSum, expectedNorm) = RunAddRMSNorm(shape, false, BackendType.CPU);
            var (sum, norm) = RunAddRMSNorm(shape, true, backend);
            Assert.That(sum, Is.EqualTo(expectedSum));
            Assert.That(norm, Is.EqualTo(expectedNorm).Within(1e-5f));
        }

        [Test]
        public void AddRMSNorm_Save_KeepsTheLayer() {
            string path = Path.Combine(Path.GetTempPath(), "AddRMSNormTest.sentis");
            try {
                var shape = new TensorShape(2, 3, 40);
                var (expectedSum, expectedNorm) = RunAddRMSNorm(shape, false, BackendType.CPU);
                var (sum, norm) = RunAddRMSNorm(shape, true, BackendType.CPU, path);
                Assert.That(sum, Is.EqualTo(expectedSum));
                Assert.That(norm, Is.EqualTo(expectedNorm).Within(1e-5f));
            } finally {
                File.Delete(path);
            }
        }

        private static float[] RunSiluAndMul(TensorShape shape, bool fused, BackendType backend) {
            var graph = new FunctionalGraph();
            var gate = graph.AddInput<float>(shape);
            var up = graph.AddInput<float>(shape);
            var output = fused ? Fused.SiluAndMul(gate, up) : gate * F.Sigmoid(gate) * up;
            var model = graph.Compile(output);
            using var worker = new Worker(model, backend);
            using var tg = new Tensor<float>(shape, Values(shape.length, 4));
            using var tu = new Tensor<float>(shape, Values(shape.length, 5));
            worker.Schedule(tg, tu);
            return Download(worker, 0);
        }

        private static readonly TensorShape[] ElementShapes = {
            new(1, 1, 8192), new(2, 5, 300), new(3),
        };

        [Test]
        public void SiluAndMul_GivesSiluTimesUp([ValueSource(nameof(Backends))] BackendType backend, [ValueSource(nameof(ElementShapes))] TensorShape shape) {
            var expected = RunSiluAndMul(shape, false, BackendType.CPU);
            var output = RunSiluAndMul(shape, true, backend);
            Assert.That(output, Is.EqualTo(expected).Within(1e-5f));
        }
    }
}
