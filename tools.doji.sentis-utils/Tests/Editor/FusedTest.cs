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

        /// <returns>The sum and the modulated norm.</returns>
        private static (float[], float[]) RunGatedAddNorm(TensorShape shape, bool fused, bool layerNorm, BackendType backend) {
            int size = shape[-1];
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(shape);
            var residual = graph.AddInput<float>(shape);
            var vector = new TensorShape(size);
            var gate = graph.AddInput<float>(vector);
            var bias = graph.AddInput<float>(vector);
            var scale = graph.AddInput<float>(vector);
            var shift = graph.AddInput<float>(vector);
            FunctionalTensor sum, normed;
            if (fused) {
                (sum, normed) = layerNorm
                    ? Fused.GatedAddLayerNorm(x, residual, gate, bias, scale, shift, Epsilon)
                    : Fused.GatedAddRMSNorm(x, residual, gate, bias, scale, shift, Epsilon);
            } else {
                sum = residual + gate * (x + bias);
                normed = layerNorm ? F.LayerNorm(sum, scale, shift, Epsilon) : F.RMSNorm(sum, scale, Epsilon) + shift;
            }
            var model = graph.Compile(sum, normed);
            using var worker = new Worker(model, backend);
            using var tx = new Tensor<float>(shape, Values(shape.length, 1));
            using var tr = new Tensor<float>(shape, Values(shape.length, 2));
            using var tg = new Tensor<float>(vector, Values(size, 3));
            using var tb = new Tensor<float>(vector, Values(size, 4));
            using var ts = new Tensor<float>(vector, Values(size, 5));
            using var th = new Tensor<float>(vector, Values(size, 6));
            worker.Schedule(tx, tr, tg, tb, ts, th);
            return (Download(worker, 0), Download(worker, 1));
        }

        [Test]
        public void GatedAddRMSNorm_GivesTheGatedSumAndTheModulatedNorm([ValueSource(nameof(Backends))] BackendType backend,
            [ValueSource(nameof(NormShapes))] TensorShape shape) {
            var (expectedSum, expectedNorm) = RunGatedAddNorm(shape, false, false, BackendType.CPU);
            var (sum, norm) = RunGatedAddNorm(shape, true, false, backend);
            Assert.That(sum, Is.EqualTo(expectedSum).Within(1e-5f));
            Assert.That(norm, Is.EqualTo(expectedNorm).Within(1e-4f));
        }

        [Test]
        public void GatedAddLayerNorm_GivesTheGatedSumAndTheModulatedLayerNorm([ValueSource(nameof(Backends))] BackendType backend,
            [ValueSource(nameof(NormShapes))] TensorShape shape) {
            var (expectedSum, expectedNorm) = RunGatedAddNorm(shape, false, true, BackendType.CPU);
            var (sum, norm) = RunGatedAddNorm(shape, true, true, backend);
            Assert.That(sum, Is.EqualTo(expectedSum).Within(1e-5f));
            Assert.That(norm, Is.EqualTo(expectedNorm).Within(1e-4f));
        }

        private static float[] RunBiasGeluTanh(TensorShape shape, bool fused, BackendType backend) {
            int size = shape[-1];
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(shape);
            var bias = graph.AddInput<float>(new TensorShape(size));
            FunctionalTensor output;
            if (fused) {
                output = Fused.BiasGeluTanh(x, bias);
            } else {
                var v = x + bias;
                output = 0.5f * v * (1f + F.Tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
            }
            using var worker = new Worker(graph.Compile(output), backend);
            // Values up to 20 in size: tanh must stay finite.
            var values = Values(shape.length, 1);
            for (int i = 0; i < values.Length; i++) {
                values[i] *= 10;
            }
            using var tx = new Tensor<float>(shape, values);
            using var tb = new Tensor<float>(new TensorShape(size), Values(size, 2));
            worker.Schedule(tx, tb);
            return Download(worker, 0);
        }

        [Test]
        public void BiasGeluTanh_GivesTheTanhGeluOfTheSum([ValueSource(nameof(Backends))] BackendType backend,
            [ValueSource(nameof(NormShapes))] TensorShape shape) {
            var expected = RunBiasGeluTanh(shape, false, BackendType.CPU);
            var actual = RunBiasGeluTanh(shape, true, backend);
            Assert.That(actual, Is.EqualTo(expected).Within(1e-4f));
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
