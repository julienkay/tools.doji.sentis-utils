using Unity.InferenceEngine;
using UnityEngine;
using static Unity.InferenceEngine.ShaderPropertyID;
using static Unity.InferenceEngine.ComputeTensorData;

namespace Doji.AI {
    internal static class GPUComputeBackendExtensions {
        static class ComputeFunctions {
            static ComputeShader k_PointwiseUnaryGen = Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.PointwiseUnary");

            public static ComputeFunction k_ClipFloat = new ComputeFunction(k_PointwiseUnaryGen, "ClipFloat");
            public static ComputeFunction k_ClipInt = new ComputeFunction(k_PointwiseUnaryGen, "ClipInt");
        }

        internal class ShaderPropertyID {
            public static readonly int k_ID__MinValue = Shader.PropertyToID("_MinValue");
        }

        public static void Clip(this GPUComputeBackend backend, Tensor<float> X, Tensor<float> O, float min, float max) {
            var fn = ComputeFunctions.k_ClipFloat;
            var cb = backend.GetCommandBuffer();
            cb.SetComputeFloatParam(fn.shader, k_ID_alpha, min);
            cb.SetComputeFloatParam(fn.shader, k_ID_beta, max);
            cb.SetTensorAsBuffer(fn, k_ID_X_float_ptr, Pin(X));
            cb.SetTensorAsBuffer(fn, k_ID_O_float_ptr, Pin(O));
            cb.UnrolledDispatchFast(fn, O.shape.length);
        }

        /// <summary>
        /// Writes <paramref name="values"/> into a slice of <paramref name="O"/>, in place: the rest of
        /// <paramref name="O"/> keeps its values. <see cref="GPUComputeBackend.SliceSet"/> copies all of the input first.
        /// </summary>
        public static unsafe void SliceSetInPlace(this GPUComputeBackend backend, Tensor values, Tensor O,
            System.ReadOnlySpan<int> starts, System.ReadOnlySpan<int> axes, System.ReadOnlySpan<int> steps) {
            // The kernel and its parameters as in GPUComputeBackend.SliceSet, without the copy of X to O.
            var fn = Unity.InferenceEngine.ComputeFunctions.k_SliceSet;
            var cb = backend.GetCommandBuffer();
            var startsLocal = stackalloc int[8] { 0, 0, 0, 0, 0, 0, 0, 0 };
            var stepsLocal = stackalloc int[8] { 1, 1, 1, 1, 1, 1, 1, 1 };
            for (int i = 0; i < starts.Length; i++) {
                startsLocal[axes[i]] = starts[i];
                stepsLocal[axes[i]] = steps[i];
            }
            int offset = 0, rank = 0, accShape = 1, accStride = 1, totalStride = 1;
            var size = stackalloc int[8] { 0, 0, 0, 0, 0, 0, 0, 0 };
            var stride = stackalloc int[8] { 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int i = values.shape.rank - 1; i >= 0; --i) {
                int currShape = values.shape[i];
                int currStride = totalStride * stepsLocal[i];
                offset += totalStride * startsLocal[i];
                totalStride *= O.shape[i];
                if (currStride == accShape * accStride) {
                    accShape = currShape * accShape;
                    continue;
                }
                size[rank] = accShape;
                stride[rank] = accStride;
                rank++;
                accShape = currShape;
                accStride = currStride;
            }
            size[rank] = accShape;
            stride[rank] = accStride;
            rank++;
            cb.SetInt8(fn, k_ID_stride, stride);
            cb.SetInt8(fn, k_ID_size, size);
            cb.SetComputeIntParam(fn.shader, k_ID_offset, offset);
            cb.SetComputeIntParam(fn.shader, k_ID_rank, rank);
            cb.SetTensorAsBuffer(fn, k_ID_Xptr, Pin(values));
            cb.SetTensorAsBuffer(fn, k_ID_Optr, Pin(O));
            cb.UnrolledDispatch(fn, values.shape.length);
        }

        public static void Clip(this GPUComputeBackend backend, Tensor<int> X, Tensor<int> O, int min, int max) {
            var fn = ComputeFunctions.k_ClipInt;
            var cb = backend.GetCommandBuffer();
            cb.SetComputeIntParam(fn.shader, k_ID_alphai, min);
            cb.SetComputeIntParam(fn.shader, k_ID_betai, max);
            cb.SetTensorAsBuffer(fn, k_ID_X_int_ptr, Pin(X));
            cb.SetTensorAsBuffer(fn, k_ID_O_int_ptr, Pin(O));
            cb.UnrolledDispatchFast(fn, O.shape.length);
        }
    }
}
