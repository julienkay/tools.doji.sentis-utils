using System.IO;
using NUnit.Framework;
using Unity.InferenceEngine;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// <see cref="WorkerUtils.TryReserveOutput"/> and <see cref="WorkerUtils.TryReleaseActivations"/> on a worker of
    /// <see cref="ModelFile.CreateWorker"/>.
    /// </summary>
    public class FittedModelStorageTest {

        private const int Width = 8;

        [Test]
        public void TryReserveOutput_GivesTheOutputABufferOfTheReservedSize() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new DynamicTensorShape(-1, Width));
            var model = graph.Compile(Functional.Concat(new[] { x, x * 2f }, 0));
            string path = Path.Combine(Path.GetTempPath(), "FittedModelStorageTest.sentis");
            ModelWriter.Save(path, model);
            try {
                using var file = ModelFile.Open(path);
                using var worker = file.CreateWorker(BackendType.GPUCompute);
                var data = new float[2 * Width];
                for (int i = 0; i < data.Length; i++) {
                    data[i] = i;
                }
                using var input = new Tensor<float>(new TensorShape(2, Width), data);

                Assert.That(worker.TryReserveOutput(0, new TensorShape(100, Width), DataType.Float), Is.True);
                worker.Schedule(input);
                var output = (Tensor<float>)worker.PeekOutput(0);
                Assert.That(output.shape, Is.EqualTo(new TensorShape(4, Width)));
                Assert.That(output.dataOnBackend.maxCapacity, Is.GreaterThanOrEqualTo(100 * Width));
                using (var cpu = output.ReadbackAndClone()) {
                    Assert.That(cpu[3, Width - 1], Is.EqualTo(2f * (2 * Width - 1)));
                }

                worker.ClearOutputReservation(0);
                worker.Schedule(input);
                Assert.That(worker.PeekOutput(0).dataOnBackend.maxCapacity, Is.LessThan(100 * Width));
            } finally {
                File.Delete(path);
            }
        }

        [Test]
        public void TryReleaseActivations_KeepsTheWeightsAndTheInput() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new DynamicTensorShape(-1, Width));
            var weights = new float[Width * Width];
            for (int i = 0; i < weights.Length; i++) {
                weights[i] = i % 7 - 3;
            }
            var w = Functional.Constant(new Tensor<float>(new TensorShape(Width, Width), weights));
            var model = graph.Compile(Functional.MatMul(x, w) * 2f + 1f);
            string path = Path.Combine(Path.GetTempPath(), "FittedModelStorageReleaseTest.sentis");
            ModelWriter.Save(path, model);
            try {
                using var file = ModelFile.Open(path);
                using var worker = file.CreateWorker(BackendType.GPUCompute);
                var data = new float[3 * Width];
                for (int i = 0; i < data.Length; i++) {
                    data[i] = i * 0.5f;
                }
                using var input = new Tensor<float>(new TensorShape(3, Width), data);
                worker.Schedule(input);
                float[] first;
                using (var cpu = ((Tensor<float>)worker.PeekOutput(0)).ReadbackAndClone()) {
                    first = cpu.DownloadToArray();
                }
                long weightBytes = worker.GetGpuWeightBufferBytes();

                Assert.That(worker.TryReleaseActivations(), Is.True);
                Assert.That(worker.GetGpuWeightBufferBytes(), Is.EqualTo(weightBytes));
                Assert.That(input.dataOnBackend, Is.Not.Null);

                worker.Schedule(input);
                using (var cpu = ((Tensor<float>)worker.PeekOutput(0)).ReadbackAndClone()) {
                    Assert.That(cpu.DownloadToArray(), Is.EqualTo(first));
                }
            } finally {
                File.Delete(path);
            }
        }

        [Test]
        public void TryReleaseActivations_OfWorkerWithoutFittedStorage_IsFalse() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new DynamicTensorShape(-1, Width));
            using var worker = new Worker(graph.Compile(x + 1f), BackendType.GPUCompute);
            Assert.That(worker.TryReleaseActivations(), Is.False);
        }

        /// <summary>A worker with the storage of Inference Engine does not support reservations.</summary>
        [Test]
        public void TryReserveOutput_OfWorkerWithoutFittedStorage_IsFalse() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new DynamicTensorShape(-1, Width));
            using var worker = new Worker(graph.Compile(x + 1f), BackendType.GPUCompute);
            Assert.That(worker.TryReserveOutput(0, new TensorShape(100, Width), DataType.Float), Is.False);
        }
    }
}
