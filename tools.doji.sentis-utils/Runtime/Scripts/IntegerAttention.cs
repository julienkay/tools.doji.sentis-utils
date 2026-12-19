using System;
using Unity.InferenceEngine;
using UnityEngine;
using static Unity.InferenceEngine.ComputeTensorData;

namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// The kernels of <see cref="ScaledDotProductAttention"/> that compute with int8 queries, keys and values
    /// (<see cref="Doji.AI.ModelOptimizations.IntegerAttention"/>).
    /// </summary>
    internal static class IntegerAttention {

        /// <summary>The channels of a head that the kernels are written for.</summary>
        public const int Size = 128;
        private const int QueriesPerGroup = 64, QuantizeRowsPerGroup = 4, MaxGroupsPerAxis = 65535;
        private static bool? s_Supported;
        private static ComputeFunction s_QuantizeHeads, s_Attention;
        private static readonly int QID = Shader.PropertyToID("Qptr"), KID = Shader.PropertyToID("Kptr"),
            VID = Shader.PropertyToID("Vptr"), OID = Shader.PropertyToID("Optr"), NqID = Shader.PropertyToID("Nq"),
            NkID = Shader.PropertyToID("Nk"), HeadsID = Shader.PropertyToID("heads"), GroupSizeID = Shader.PropertyToID("groupSize"),
            MergeHeadsID = Shader.PropertyToID("mergeHeads"), ScaleID = Shader.PropertyToID("scale");
        private static readonly int XID = Shader.PropertyToID("Xptr"), QXOutID = Shader.PropertyToID("QXout"),
            RowsID = Shader.PropertyToID("Rows"), GroupsXID = Shader.PropertyToID("GroupsX"),
            QRowsID = Shader.PropertyToID("QRows"), KRowsID = Shader.PropertyToID("KRows"),
            FirstHeadID = Shader.PropertyToID("firstHead");

        /// <summary>
        /// The most pairs of a query and a key in one dispatch, except that a dispatch computes at least one head. An
        /// RTX 3060 computes about 3 x 10^10 pairs per second, and Windows resets the GPU when it works on one submission for
        /// 2 seconds.
        /// </summary>
        internal static long MaxPairsPerDispatch { get; set; } = 2000000000;

        /// <summary>Whether the GPU and the graphics API have integer dot products.</summary>
        public static bool Supported() {
            if (s_Supported is bool known) {
                return known;
            }
            var shader = Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.IntegerAttention");
            bool supported = shader != null && shader.HasKernel("IntegerAttention") && shader.IsSupported(shader.FindKernel("IntegerAttention"));
            if (supported) {
                s_QuantizeHeads = new ComputeFunction(shader, "QuantizeHeads");
                s_Attention = new ComputeFunction(shader, "IntegerAttention");
            }
            s_Supported = supported;
            return supported;
        }

        /// <summary>The attention of float32 queries, keys and values with 128 channels per head, without a mask.</summary>
        public static void Run(ExecutionContext ctx, GPUComputeBackend gpu, Tensor<float> query, Tensor<float> key,
            Tensor<float> value, Tensor<float> output, float scale, bool mergeHeads) {
            TensorShape q = query.shape, k = key.shape;
            var quantizedQuery = QuantizeHeads(ctx, gpu, query);
            var quantizedKey = QuantizeHeads(ctx, gpu, key);
            var quantizedValue = QuantizeHeads(ctx, gpu, value);
            var cb = gpu.GetCommandBuffer();
            var fn = s_Attention;
            int allHeads = q[0] * q[1];
            int headsPerDispatch = (int)Math.Clamp(MaxPairsPerDispatch / Math.Max(1, (long)q[2] * k[2]), 1, allHeads);
            for (int first = 0; first < allHeads; first += headsPerDispatch) {
                int count = Math.Min(headsPerDispatch, allHeads - first);
                if (headsPerDispatch < allHeads) {
                    Doji.AI.WorkerScheduling.SubmitWithinLayer(cb);
                }
                cb.SetComputeIntParam(fn.shader, FirstHeadID, first);
                cb.SetComputeIntParam(fn.shader, NqID, q[2]);
                cb.SetComputeIntParam(fn.shader, NkID, k[2]);
                cb.SetComputeIntParam(fn.shader, HeadsID, q[1]);
                cb.SetComputeIntParam(fn.shader, GroupSizeID, q[1] / k[1]);
                cb.SetComputeIntParam(fn.shader, MergeHeadsID, mergeHeads ? 1 : 0);
                cb.SetComputeIntParam(fn.shader, QRowsID, q[0] * q[1] * q[2]);
                cb.SetComputeIntParam(fn.shader, KRowsID, k[0] * k[1] * k[2]);
                cb.SetComputeFloatParam(fn.shader, ScaleID, scale);
                cb.SetTensorAsBuffer(fn, QID, Pin(quantizedQuery));
                cb.SetTensorAsBuffer(fn, KID, Pin(quantizedKey));
                cb.SetTensorAsBuffer(fn, VID, Pin(quantizedValue));
                cb.SetTensorAsBuffer(fn, OID, Pin(output));
                cb.DispatchCompute(fn.shader, fn.kernelIndex, (q[2] + QueriesPerGroup - 1) / QueriesPerGroup, count, 1);
            }
            ctx.storage.Dispose(quantizedQuery);
            ctx.storage.Dispose(quantizedKey);
            ctx.storage.Dispose(quantizedValue);
        }

        /// <summary>Each row of 128 values as 32 words of int8 values, then the scale of each row.</summary>
        private static Tensor<int> QuantizeHeads(ExecutionContext ctx, GPUComputeBackend gpu, Tensor<float> x) {
            int rows = x.shape.length / Size;
            var quantized = ctx.storage.AllocateTensor(new TensorShape(rows * (Size / 4 + 1)), DataType.Int, BackendType.GPUCompute) as Tensor<int>;
            int groups = (rows + QuantizeRowsPerGroup - 1) / QuantizeRowsPerGroup, groupsX = Math.Min(groups, MaxGroupsPerAxis);
            var cb = gpu.GetCommandBuffer();
            var fn = s_QuantizeHeads;
            cb.SetComputeIntParam(fn.shader, RowsID, rows);
            cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
            cb.SetTensorAsBuffer(fn, XID, Pin(x));
            cb.SetTensorAsBuffer(fn, QXOutID, Pin(quantized));
            cb.DispatchCompute(fn.shader, fn.kernelIndex, groupsX, (groups + groupsX - 1) / groupsX, 1);
            return quantized;
        }
    }
}
