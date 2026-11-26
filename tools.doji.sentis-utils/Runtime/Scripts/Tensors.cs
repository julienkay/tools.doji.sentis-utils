using System;
using Unity.InferenceEngine;

namespace Doji.AI {

    /// <summary>
    /// Creates tensors on a device.
    /// </summary>
    public static class Tensors {

        private static GPUComputeBackend s_Gpu;

        /// <summary>
        /// A tensor of zeros on <paramref name="backend"/>, as <c>torch.zeros(shape, device=...)</c>. On the GPU, a
        /// kernel writes the zeros: <c>ComputeTensorData(count, clearOnInit: true)</c> uploads them from RAM with
        /// <c>SetData</c>, whose staging memory the driver frees only some frames later.
        /// </summary>
        /// <param name="dataType"><see cref="DataType.Float"/>, <see cref="DataType.Int"/> or
        /// <see cref="DataType.Short"/>.</param>
        public static Tensor Zeros(TensorShape shape, DataType dataType, BackendType backend) {
            if (dataType != DataType.Float && dataType != DataType.Int && dataType != DataType.Short) {
                throw new ArgumentException($"Zeros does not create {dataType} tensors.", nameof(dataType));
            }
            if (backend == BackendType.CPU) {
                return dataType switch {
                    DataType.Float => new Tensor<float>(shape),
                    DataType.Int => new Tensor<int>(shape),
                    _ => new Tensor<short>(shape),
                };
            }
            if (backend != BackendType.GPUCompute) {
                throw new ArgumentException($"Zeros creates tensors on the CPU and GPUCompute backends, not {backend}.", nameof(backend));
            }
            // The buffer holds 32-bit values: two float16 values each.
            int count = dataType == DataType.Short ? (shape.length + 1) / 2 : shape.length;
            var data = new ComputeTensorData(count);
            if (count > 0) {
                s_Gpu ??= new GPUComputeBackend();
                var words = new Tensor<float>(new TensorShape(count), data);
                s_Gpu.MemClear(words);
                s_Gpu.ExecuteCommandBufferAndClear();
                // The tensor below owns the buffer now.
                words.dataOnBackend = null;
            }
            return dataType switch {
                DataType.Float => new Tensor<float>(shape, data),
                DataType.Int => new Tensor<int>(shape, data),
                _ => new Tensor<short>(shape, data),
            };
        }
    }
}
