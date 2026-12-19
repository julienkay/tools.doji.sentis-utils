using System;
using Unity.InferenceEngine;
using UnityEngine;
using static Unity.InferenceEngine.ComputeTensorData;

// The layer is in the namespace of the Inference Engine layers: the source generator of Inference Engine then adds it
// to the graph (FunctionalLayer) and to the model loader and writer. Models with it are built in memory; do not save them.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// softmax(scale * query keyᵀ + mask) value, as torch's <c>scaled_dot_product_attention</c> with
    /// <c>enable_gqa=True</c>. The key and the value are not transposed, so a KV cache goes in as it is.
    /// </summary>
    /// <remarks>
    /// query is (batch, heads, queries, size), key (batch, key heads, keys, size) and value (batch, key heads, keys,
    /// value size). heads is a multiple of key heads: query head h reads key head h / (heads / key heads). The
    /// optional mask is added to the scores and broadcasts to (batch, heads, queries, keys). The output is (batch,
    /// heads, queries, value size).
    /// On the GPU, a few queries (decode) run a kernel that splits the keys of each query into blocks, as flash
    /// decoding does. More queries run the flash attention kernel. Neither holds the scores in memory. Other
    /// backends, and a size above 128, compute the scores with MatMul and Softmax.
    /// The key and the value can be float16 (<see cref="DataType.Short"/>), as a float16 KV cache: the kernels read
    /// them as they are, and the other path casts them to float first.
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "query", "key", "value", "mask" })]
    [Outputs(names = new[] { "output" })]
    partial class ScaledDotProductAttention : Layer {

        public float scale;

        /// <summary>
        /// true to write (batch, queries, heads * value size), as transformers' attention output after
        /// <c>transpose(1, 2)</c> and the reshape before <c>o_proj</c>.
        /// </summary>
        public bool mergeHeads;
        internal bool UseSharedQueries { get; set; }
        /// <summary>Whether unmasked attention with 128 channels per head computes its scores on int8 queries and
        /// keys, where the GPU supports it (<see cref="Doji.AI.ModelOptimizations.IntegerAttention"/>).</summary>
        internal bool UseIntegerScores { get; set; }
        private static ComputeFunction s_Flash64;

        /// <summary>The most queries of the kernel for a few queries; more queries use the flash kernel.</summary>
        internal const int SplitMaxQueries = 8;
        private const int MaxSize = 128, Threads = 256, FlashQueries = 64;

        /// <summary>
        /// The flash attention shader for the graphics API. Both shaders have the kernels FlashAttention and
        /// FlashAttentionHalf, with the same parameters, the same tiles and the same output. On Direct3D 12 the kernels
        /// of Compute.Shaders.FlashAttentionPrefetch are faster; on Direct3D 11 those of Compute.Shaders.FlashAttention
        /// are. The other graphics APIs use Compute.Shaders.FlashAttention.
        /// </summary>
        internal static ComputeShader FlashShader => Resources.Load<ComputeShader>(
            SystemInfo.graphicsDeviceType == UnityEngine.Rendering.GraphicsDeviceType.Direct3D12
                ? "ComputeShaders/Compute.Shaders.FlashAttentionPrefetch"
                : "ComputeShaders/Compute.Shaders.FlashAttention");

        private static ComputeFunction s_Split, s_SplitHalf, s_Combine, s_Flash, s_FlashHalf;
        private static readonly int QID = Shader.PropertyToID("Qptr"), KID = Shader.PropertyToID("Kptr"),
            VID = Shader.PropertyToID("Vptr"), MID = Shader.PropertyToID("Mptr"), OID = Shader.PropertyToID("Optr"),
            PartialID = Shader.PropertyToID("Partial"), PartialInID = Shader.PropertyToID("PartialIn"),
            NqID = Shader.PropertyToID("Nq"), NkID = Shader.PropertyToID("Nk"), DID = Shader.PropertyToID("D"),
            DVID = Shader.PropertyToID("DV"), HID = Shader.PropertyToID("H"), HkvID = Shader.PropertyToID("Hkv"),
            SplitsID = Shader.PropertyToID("splits"), ScaleID = Shader.PropertyToID("scale"),
            BiasID = Shader.PropertyToID("bias"), HasMaskID = Shader.PropertyToID("hasMask"),
            MStrideBID = Shader.PropertyToID("mStrideB"), MStrideHID = Shader.PropertyToID("mStrideH"),
            MStrideQID = Shader.PropertyToID("mStrideQ"), MStrideKID = Shader.PropertyToID("mStrideK"),
            MaskBatchStrideID = Shader.PropertyToID("maskBatchStride"), MaskRowStrideID = Shader.PropertyToID("maskRowStride"),
            KeyRowsID = Shader.PropertyToID("keyRows"), HeadsID = Shader.PropertyToID("heads"),
            GroupSizeID = Shader.PropertyToID("groupSize"), MergeHeadsID = Shader.PropertyToID("mergeHeads");

        internal static PartialTensor InferPartial(PartialTensor query, PartialTensor key, PartialTensor value, PartialTensor mask, float scale,
            bool mergeHeads) {
            if (mergeHeads) {
                var merged = DynamicTensorShape.DynamicOfRank(3);
                if (query.shape.hasRank) {
                    merged[0] = query.shape[0];
                    merged[1] = query.shape[2];
                    if (value.shape.hasRank) {
                        merged[2] = query.shape[1] * value.shape[3];
                    }
                }
                return PartialTensor.Create(DataType.Float, merged);
            }
            var shape = DynamicTensorShape.DynamicOfRank(4);
            if (query.shape.hasRank) {
                for (int i = 0; i < 3; i++) {
                    shape[i] = query.shape[i];
                }
            }
            if (value.shape.hasRank) {
                shape[3] = value.shape[3];
            }
            return PartialTensor.Create(DataType.Float, shape);
        }

        internal override void Execute(ExecutionContext ctx) => Run(ctx, inputs, outputs[0], scale, mergeHeads, UseSharedQueries, UseIntegerScores);

        /// <summary>
        /// The attention of the inputs, written to the tensor <paramref name="outputIndex"/>: (batch, heads, queries,
        /// value size), or with <paramref name="mergeHeads"/> (batch, queries, heads * value size).
        /// </summary>
        internal static void Run(ExecutionContext ctx, int[] inputs, int outputIndex, float scale, bool mergeHeads, bool sharedQueries = false,
            bool integerScores = false) {
            var query = ctx.storage.GetTensor(inputs[0]) as Tensor<float>;
            var key = ctx.storage.GetTensor(inputs[1]);
            var value = ctx.storage.GetTensor(inputs[2]);
            var mask = inputs.Length > 3 && inputs[3] != -1 ? ctx.storage.GetTensor(inputs[3]) as Tensor<float> : null;
            TensorShape q = query.shape, k = key.shape, v = value.shape;
            if (q.rank != 4 || k.rank != 4 || v.rank != 4) {
                throw new ArgumentException($"ScaledDotProductAttention needs inputs of rank 4, not query {q}, key {k} and value {v}.");
            }
            int batch = q[0], heads = q[1], queries = q[2], size = q[3], keyHeads = k[1], keys = k[2], valueSize = v[3];
            if (k[0] != batch || k[3] != size || v[0] != batch || v[1] != keyHeads || v[2] != keys || keyHeads == 0 || heads % keyHeads != 0
                || key.dataType != value.dataType || key.dataType != DataType.Float && key.dataType != DataType.Short) {
                throw new ArgumentException($"ScaledDotProductAttention: the inputs do not match: query {q}, key {k} ({key.dataType}), value {v} ({value.dataType}).");
            }
            var outputShape = mergeHeads ? new TensorShape(batch, queries, heads * valueSize) : new TensorShape(batch, heads, queries, valueSize);
            var output = ctx.storage.AllocateTensorAndStore(outputIndex, outputShape,
                DataType.Float, ctx.backend.backendType) as Tensor<float>;
            if (output.shape.HasZeroDims()) {
                return;
            }
            // The mask as (batch, heads, queries, keys), with a stride of 0 on its broadcast axes.
            var maskDims = new[] { 1, 1, 1, 1 };
            var maskStrides = new int[4];
            if (mask != null) {
                TensorShape m = mask.shape;
                if (m.rank > 4) {
                    throw new ArgumentException($"ScaledDotProductAttention needs a mask of rank 4 at most, not {m}.");
                }
                var target = new[] { batch, heads, queries, keys };
                for (int i = 0; i < m.rank; i++) {
                    maskDims[4 - m.rank + i] = m[i];
                }
                int stride = 1;
                for (int i = 3; i >= 0; i--) {
                    if (maskDims[i] != 1 && maskDims[i] != target[i]) {
                        throw new ArgumentException($"ScaledDotProductAttention: the mask {m} does not broadcast to {new TensorShape(target)}.");
                    }
                    maskStrides[i] = maskDims[i] == 1 ? 0 : stride;
                    stride *= maskDims[i];
                }
            }

            // The thread group counts of a dispatch are at most 65535 per axis: Split has one group row per query
            // row of all heads, Flash one per head and one column per 64 queries.
            if (ctx.backend is GPUComputeBackend gpu && size <= MaxSize && valueSize <= MaxSize
                && batch * heads <= 65535 && (queries + FlashQueries - 1) / FlashQueries <= 65535) {
                if (queries <= SplitMaxQueries && batch * heads * queries <= 65535) {
                    Split(ctx, gpu, query, key, value, mask, maskStrides, output, scale, mergeHeads);
                    return;
                }
                if (sharedQueries && mask == null && size == 64 && valueSize == 64 && key.dataType == DataType.Float &&
                    keys >= 32 && SystemInfo.maxComputeWorkGroupSize >= 128 && SystemInfo.graphicsDeviceType is
                        UnityEngine.Rendering.GraphicsDeviceType.Direct3D11 or UnityEngine.Rendering.GraphicsDeviceType.Direct3D12) {
                    var fn = s_Flash64 ??= new ComputeFunction(Resources.Load<ComputeShader>(
                        "ComputeShaders/Compute.Shaders.FlashAttention64"), "FlashAttention64");
                    var cb = gpu.GetCommandBuffer();
                    cb.SetComputeIntParam(fn.shader, NqID, queries);
                    cb.SetComputeIntParam(fn.shader, NkID, keys);
                    cb.SetComputeIntParam(fn.shader, HeadsID, heads);
                    cb.SetComputeIntParam(fn.shader, GroupSizeID, heads / keyHeads);
                    cb.SetComputeIntParam(fn.shader, MergeHeadsID, mergeHeads ? 1 : 0);
                    cb.SetComputeFloatParam(fn.shader, ScaleID, scale);
                    cb.SetTensorAsBuffer(fn, QID, Pin(query));
                    cb.SetTensorAsBuffer(fn, KID, Pin(key));
                    cb.SetTensorAsBuffer(fn, VID, Pin(value));
                    cb.SetTensorAsBuffer(fn, OID, Pin(output));
                    cb.Dispatch(fn, (queries + 63) / 64 * 128, batch * heads, 1);
                    return;
                }
                if (integerScores && mask == null && size == IntegerAttention.Size && valueSize == IntegerAttention.Size
                    && key.dataType == DataType.Float && IntegerAttention.Supported()) {
                    IntegerAttention.Run(ctx, gpu, query, key as Tensor<float>, value as Tensor<float>, output, scale, mergeHeads);
                    return;
                }
                // The flash kernel reads a mask with all keys, the same for all heads or one for each batch and head.
                bool sameForAll = maskStrides[0] == 0 && maskStrides[1] == 0;
                bool each = maskDims[0] == batch && maskDims[1] == heads;
                if (mask == null || maskDims[3] == keys && (sameForAll || each)) {
                    Flash(gpu, query, key, value, mask, sameForAll ? 0 : maskDims[2] * keys, maskStrides[2], output, scale, mergeHeads);
                    return;
                }
            }
            if (!mergeHeads) {
                Compute(ctx, query, key, value, mask, maskDims, output, scale);
                return;
            }
            var separate = ctx.storage.AllocateTensor(new TensorShape(batch, heads, queries, valueSize), DataType.Float, ctx.backend.backendType) as Tensor<float>;
            Compute(ctx, query, key, value, mask, maskDims, separate, scale);
            var merged = ctx.storage.AllocateTensor(new TensorShape(batch, queries, heads, valueSize), DataType.Float, ctx.backend.backendType) as Tensor<float>;
            ctx.backend.Transpose(separate, merged, new[] { 0, 2, 1, 3 });
            ctx.backend.Reshape(merged, output);
            ctx.storage.Dispose(separate);
            ctx.storage.Dispose(merged);
        }

        private static void Split(ExecutionContext ctx, GPUComputeBackend gpu, Tensor<float> query, Tensor key, Tensor value,
            Tensor<float> mask, int[] maskStrides, Tensor<float> output, float scale, bool mergeHeads) {
            TensorShape q = query.shape;
            int rows = q[0] * q[1] * q[2], keys = key.shape[2], valueSize = value.shape[3];
            int splits = (keys + Threads - 1) / Threads;
            var partial = ctx.storage.AllocateTensor(new TensorShape(rows * splits * (valueSize + 2)), DataType.Float, BackendType.GPUCompute) as Tensor<float>;
            var shader = Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.ScaledDotProductAttention");
            s_Split ??= new ComputeFunction(shader, "AttentionSplit");
            s_SplitHalf ??= new ComputeFunction(shader, "AttentionSplitHalf");
            s_Combine ??= new ComputeFunction(shader, "AttentionCombine");
            var cb = gpu.GetCommandBuffer();
            var fn = key.dataType == DataType.Short ? s_SplitHalf : s_Split;
            cb.SetComputeIntParam(fn.shader, NqID, q[2]);
            cb.SetComputeIntParam(fn.shader, NkID, keys);
            cb.SetComputeIntParam(fn.shader, DID, q[3]);
            cb.SetComputeIntParam(fn.shader, DVID, valueSize);
            cb.SetComputeIntParam(fn.shader, HID, q[1]);
            cb.SetComputeIntParam(fn.shader, HkvID, key.shape[1]);
            cb.SetComputeIntParam(fn.shader, SplitsID, splits);
            cb.SetComputeFloatParam(fn.shader, ScaleID, scale);
            cb.SetComputeIntParam(fn.shader, HasMaskID, mask != null ? 1 : 0);
            cb.SetComputeIntParam(fn.shader, MStrideBID, maskStrides[0]);
            cb.SetComputeIntParam(fn.shader, MStrideHID, maskStrides[1]);
            cb.SetComputeIntParam(fn.shader, MStrideQID, maskStrides[2]);
            cb.SetComputeIntParam(fn.shader, MStrideKID, maskStrides[3]);
            cb.SetTensorAsBuffer(fn, QID, Pin(query));
            cb.SetTensorAsBuffer(fn, KID, Pin(key));
            cb.SetTensorAsBuffer(fn, VID, Pin(value));
            // The kernel reads the mask only when there is one, but every buffer must be set.
            cb.SetTensorAsBuffer(fn, MID, Pin(mask ?? query));
            cb.SetTensorAsBuffer(fn, PartialID, Pin(partial));
            cb.Dispatch(fn, splits * Threads, rows, 1);

            cb.SetComputeIntParam(fn.shader, MergeHeadsID, mergeHeads ? 1 : 0);
            fn = s_Combine;
            cb.SetTensorAsBuffer(fn, PartialInID, Pin(partial));
            cb.SetTensorAsBuffer(fn, OID, Pin(output));
            cb.Dispatch(fn, Threads, rows, 1);
            ctx.storage.Dispose(partial);
        }

        private static void Flash(GPUComputeBackend gpu, Tensor<float> query, Tensor key, Tensor value, Tensor<float> mask,
            int maskBatchStride, int maskRowStride, Tensor<float> output, float scale, bool mergeHeads) {
            TensorShape q = query.shape;
            var shader = FlashShader;
            s_Flash ??=new ComputeFunction(shader, "FlashAttention");
            s_FlashHalf ??= new ComputeFunction(shader, "FlashAttentionHalf");
            var fn = key.dataType == DataType.Short ? s_FlashHalf : s_Flash;
            var cb = gpu.GetCommandBuffer();
            cb.SetComputeIntParam(fn.shader, NqID, q[2]);
            cb.SetComputeIntParam(fn.shader, NkID, key.shape[2]);
            cb.SetComputeIntParam(fn.shader, DID, q[3]);
            cb.SetComputeIntParam(fn.shader, DVID, value.shape[3]);
            cb.SetComputeFloatParam(fn.shader, ScaleID, scale);
            cb.SetComputeFloatParam(fn.shader, BiasID, 0);
            cb.SetComputeIntParam(fn.shader, HasMaskID, mask != null ? 1 : 0);
            cb.SetComputeIntParam(fn.shader, MaskBatchStrideID, maskBatchStride);
            cb.SetComputeIntParam(fn.shader, MaskRowStrideID, maskRowStride);
            cb.SetComputeIntParam(fn.shader, KeyRowsID, 1);
            cb.SetComputeIntParam(fn.shader, HeadsID, q[1]);
            cb.SetComputeIntParam(fn.shader, GroupSizeID, q[1] / key.shape[1]);
            cb.SetComputeIntParam(fn.shader, MergeHeadsID, mergeHeads ? 1 : 0);
            cb.SetTensorAsBuffer(fn, QID, Pin(query));
            cb.SetTensorAsBuffer(fn, KID, Pin(key));
            cb.SetTensorAsBuffer(fn, VID, Pin(value));
            cb.SetTensorAsBuffer(fn, MID, Pin(mask ?? query));
            cb.SetTensorAsBuffer(fn, OID, Pin(output));
            cb.Dispatch(fn, (q[2] + FlashQueries - 1) / FlashQueries * Threads, q[0] * q[1], 1);
        }

        /// <summary>
        /// The attention with the operations of the backend: the query heads of each key head as one more axis,
        /// MatMul with the transposed key, scale, mask, Softmax and MatMul with the value.
        /// </summary>
        private static void Compute(ExecutionContext ctx, Tensor<float> query, Tensor key, Tensor value, Tensor<float> mask,
            int[] maskDims, Tensor<float> output, float scale) {
            if (key.dataType == DataType.Short) {
                var floatKey = ctx.storage.AllocateTensor(key.shape, DataType.Float, ctx.backend.backendType) as Tensor<float>;
                var floatValue = ctx.storage.AllocateTensor(value.shape, DataType.Float, ctx.backend.backendType) as Tensor<float>;
                ctx.backend.Cast(key as Tensor<short>, floatKey);
                ctx.backend.Cast(value as Tensor<short>, floatValue);
                Compute(ctx, query, floatKey, floatValue, mask, maskDims, output, scale);
                ctx.storage.Dispose(floatKey);
                ctx.storage.Dispose(floatValue);
                return;
            }
            Compute(ctx, query, key as Tensor<float>, value as Tensor<float>, mask, maskDims, output, scale);
        }

        private static void Compute(ExecutionContext ctx, Tensor<float> query, Tensor<float> key, Tensor<float> value, Tensor<float> mask,
            int[] maskDims, Tensor<float> output, float scale) {
            TensorShape q = query.shape;
            int batch = q[0], heads = q[1], queries = q[2], size = q[3], keyHeads = key.shape[1], keys = key.shape[2];
            int valueSize = value.shape[3], group = heads / keyHeads;
            var backend = ctx.backend;
            Tensor<float> Allocate(TensorShape shape) => ctx.storage.AllocateTensor(shape, DataType.Float, backend.backendType) as Tensor<float>;

            var transposed = Allocate(new TensorShape(batch, keyHeads, size, keys));
            backend.Transpose(key, transposed, new[] { 0, 1, 3, 2 });
            var keys5 = Allocate(new TensorShape(batch, keyHeads, 1, size, keys));
            backend.Reshape(transposed, keys5);
            ctx.storage.Dispose(transposed);
            var query5 = Allocate(new TensorShape(batch, keyHeads, group, queries, size));
            backend.Reshape(query, query5);
            var scores = Allocate(new TensorShape(batch, keyHeads, group, queries, keys));
            backend.MatMul(query5, keys5, scores);
            ctx.storage.Dispose(query5);
            ctx.storage.Dispose(keys5);
            var scaled = Allocate(scores.shape);
            backend.ScalarMad(scores, scaled, scale, 0);
            ctx.storage.Dispose(scores);
            scores = scaled;
            if (mask != null) {
                var mask5 = Allocate(maskDims[1] == 1
                    ? new TensorShape(maskDims[0], 1, 1, maskDims[2], maskDims[3])
                    : new TensorShape(maskDims[0], keyHeads, group, maskDims[2], maskDims[3]));
                backend.Reshape(mask, mask5);
                var masked = Allocate(scores.shape);
                backend.Add(scores, mask5, masked);
                ctx.storage.Dispose(mask5);
                ctx.storage.Dispose(scores);
                scores = masked;
            }
            var probabilities = Allocate(scores.shape);
            backend.Softmax(scores, probabilities, -1);
            ctx.storage.Dispose(scores);
            var value5 = Allocate(new TensorShape(batch, keyHeads, 1, keys, valueSize));
            backend.Reshape(value, value5);
            var output5 = Allocate(new TensorShape(batch, keyHeads, group, queries, valueSize));
            backend.MatMul(probabilities, value5, output5);
            ctx.storage.Dispose(probabilities);
            ctx.storage.Dispose(value5);
            backend.Reshape(output5, output);
            ctx.storage.Dispose(output5);
        }
    }
}

namespace Doji.AI {

    public static partial class Attention {

        /// <summary>
        /// softmax(<paramref name="scale"/> * query keyᵀ + mask) value, as torch's
        /// <c>scaled_dot_product_attention</c> with <c>enable_gqa=True</c>, in one layer. The key and the value are
        /// not transposed, so a KV cache goes in as it is, and on the GPU the scores are never in memory.
        /// Do not save a model with this layer with <c>ModelWriter.Save</c>: the file loads only in a project with the
        /// same version of sentis-utils.
        /// </summary>
        /// <param name="query">(batch, heads, queries, size).</param>
        /// <param name="key">(batch, key heads, keys, size). heads is a multiple of key heads: query head h reads
        /// key head h / (heads / key heads).</param>
        /// <param name="value">(batch, key heads, keys, value size).</param>
        /// <param name="mask">Added to the scores, for example 0 and -1e9. It broadcasts to (batch, heads, queries,
        /// keys). Null for none.</param>
        /// <param name="scale">The factor of the scores, for example 1 / sqrt(size).</param>
        /// <param name="mergeHeads">true to return (batch, queries, heads * value size), as transformers'
        /// attention output after <c>transpose(1, 2)</c> and the reshape before <c>o_proj</c>. The kernels write that
        /// layout directly, which saves the two layers of the transpose and the reshape.</param>
        /// <returns>(batch, heads, queries, value size), or with <paramref name="mergeHeads"/> (batch, queries, heads *
        /// value size).</returns>
        public static FunctionalTensor ScaledDotProductAttention(FunctionalTensor query, FunctionalTensor key, FunctionalTensor value,
            FunctionalTensor mask, float scale, bool mergeHeads = false) {
            return FunctionalLayer.ScaledDotProductAttention(query, key, value, mask, scale, mergeHeads);
        }
    }
}
