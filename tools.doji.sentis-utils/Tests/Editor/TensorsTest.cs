using NUnit.Framework;
using Unity.InferenceEngine;

namespace Doji.AI.Editor.Tests {

    public class TensorsTest {

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };

        [Test]
        public void Zeros_IsZeros([ValueSource(nameof(Backends))] BackendType backend, [Values(DataType.Float, DataType.Int, DataType.Short)] DataType dataType) {
            var shape = new TensorShape(3, 5, 7);
            using var tensor = Tensors.Zeros(shape, dataType, backend);
            Assert.That(tensor.shape, Is.EqualTo(shape));
            Assert.That(tensor.dataType, Is.EqualTo(dataType));
            Assert.That(tensor.dataOnBackend.backendType, Is.EqualTo(backend));
            switch (tensor) {
                case Tensor<float> f: {
                    using var cpu = f.ReadbackAndClone();
                    Assert.That(cpu.DownloadToArray(), Is.All.EqualTo(0f));
                    break;
                }
                case Tensor<int> i: {
                    using var cpu = i.ReadbackAndClone();
                    Assert.That(cpu.DownloadToArray(), Is.All.EqualTo(0));
                    break;
                }
                case Tensor<short> s: {
                    using var cpu = s.ReadbackAndClone();
                    Assert.That(cpu.DownloadToArray(), Is.All.EqualTo((short)0));
                    break;
                }
            }
        }
    }
}
