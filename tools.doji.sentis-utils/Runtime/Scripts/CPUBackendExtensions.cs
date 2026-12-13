using Unity.Burst;
using Unity.InferenceEngine;
using Unity.Jobs;
using Unity.Mathematics;
using static Unity.InferenceEngine.CPUBackend;
using static Unity.InferenceEngine.CPUTensorData;

namespace Doji.AI {
    internal static class CPUBackendExtensions {
        [BurstCompile(OptimizeFor = OptimizeFor.Performance, FloatMode = FloatMode.Default, FloatPrecision = FloatPrecision.Standard)]
        unsafe struct ClipFloatJob : IJobParallelFor, IJobResourceDeclarationXO {
            public ReadOnlyMemResource X { get; set; }
            float* Xptr => (float*)X.ptr;
            public ReadWriteMemResource O { get; set; }
            float* Optr => (float*)O.ptr;

            public float maxV;
            public float minV;

            public void Execute(int threadIdx) {
                float v = Xptr[threadIdx];
                Optr[threadIdx] = math.min(maxV, math.max(v, minV));
            }
        }

        [BurstCompile(OptimizeFor = OptimizeFor.Performance, FloatMode = FloatMode.Default, FloatPrecision = FloatPrecision.Standard)]
        unsafe struct ClipIntJob : IJobParallelFor, IJobResourceDeclarationXO {
            public ReadOnlyMemResource X { get; set; }
            int* Xptr => (int*)X.ptr;
            public ReadWriteMemResource O { get; set; }
            int* Optr => (int*)O.ptr;

            public int maxV;
            public int minV;

            public void Execute(int threadIdx) {
                int v = Xptr[threadIdx];
                Optr[threadIdx] = math.min(maxV, math.max(v, minV));
            }
        }

        public static void Clip(this CPUBackend backend, Tensor<float> X, Tensor<float> O, float min, float max) {
            var job = new ClipFloatJob();
            job.minV = min;
            job.maxV = max;
            job.ScheduleXO(Pin(X), Pin(O), O.shape.length, 1024);
        }

        public static void Clip(this CPUBackend backend, Tensor<int> X, Tensor<int> O, int min, int max) {
            var job = new ClipIntJob();
            job.minV = min;
            job.maxV = max;
            job.ScheduleXO(Pin(X), Pin(O), O.shape.length, 1024);
        }

        /// <summary>
        /// Copies rows of 32-bit values from X into O. Row i starts at i * rowLength in X, and at the offset that its
        /// index gives with shape and stride in O.
        /// </summary>
        [BurstCompile(OptimizeFor = OptimizeFor.Performance, FloatMode = FloatMode.Default, FloatPrecision = FloatPrecision.Standard)]
        unsafe struct WriteRowsJob : IJobParallelFor, IJobResourceDeclarationXO {
            public ReadOnlyMemResource X { get; set; }
            int* Xptr => (int*)X.ptr;
            public ReadWriteMemResource O { get; set; }
            int* Optr => (int*)O.ptr;

            public int rank;
            public fixed int shape[8];
            public fixed int stride[8];
            public int offset;
            public int rowLength;

            public void Execute(int row) {
                int rest = row, o = offset;
                for (int d = rank - 1; d >= 0; d--) {
                    o += rest % shape[d] * stride[d];
                    rest /= shape[d];
                }
                Unity.Collections.LowLevel.Unsafe.UnsafeUtility.MemCpy(Optr + o, Xptr + (long)row * rowLength, rowLength * sizeof(int));
            }
        }

        /// <summary>
        /// Writes <paramref name="values"/> into a slice of <paramref name="O"/>, in place: the rest of
        /// <paramref name="O"/> keeps its values. <see cref="CPUBackend.SliceSet"/> copies all of the input first.
        /// Supports 32-bit data types and steps of 1.
        /// </summary>
        public static unsafe void SliceSetInPlace(this CPUBackend backend, Tensor values, Tensor O, System.ReadOnlySpan<int> starts,
            System.ReadOnlySpan<int> axes, System.ReadOnlySpan<int> steps) {
            int rank = O.shape.rank;
            if (values.shape.rank != rank) {
                throw new System.ArgumentException($"The values {values.shape} and the target {O.shape} differ in rank.");
            }
            var start = stackalloc int[8];
            for (int i = 0; i < starts.Length; i++) {
                int axis = axes[i] < 0 ? axes[i] + rank : axes[i];
                if (steps[i] != 1) {
                    throw new System.NotSupportedException("SliceSetInPlace supports steps of 1 only.");
                }
                start[axis] = starts[i];
            }
            var stride = stackalloc int[8];
            int offset = 0, size = 1;
            for (int d = rank - 1; d >= 0; d--) {
                stride[d] = size;
                offset += start[d] * size;
                size *= O.shape[d];
            }
            // The axes after `inner` are whole in both tensors, so each value row from `inner` on is contiguous in O.
            int inner = rank - 1, rowLength = values.shape[rank - 1];
            while (inner > 0 && values.shape[inner] == O.shape[inner] && start[inner] == 0) {
                inner--;
                rowLength *= values.shape[inner];
            }
            var job = new WriteRowsJob { rank = inner, offset = offset, rowLength = rowLength };
            for (int d = 0; d < inner; d++) {
                job.shape[d] = values.shape[d];
                job.stride[d] = stride[d];
            }
            job.ScheduleXO(Pin(values), Pin(O), values.shape.length / rowLength, 1);
        }
    }
}
