using System;
using Unity.InferenceEngine;

namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// Writes the keys or values of new tokens into a KV cache, as <c>update</c> of transformers' cache layers: at the
    /// end of the cache, as <c>DynamicLayer</c> does with <c>torch.cat</c>, or at their positions in a cache of fixed
    /// length, as <c>StaticLayer</c> does with <c>index_copy_</c>.
    /// </summary>
    /// <remarks>
    /// past is (batch, heads, length, size), states (batch, heads, tokens, size) and cachePosition the positions of
    /// the tokens, consecutive (tokens values). With the first position equal to length, the output is (batch,
    /// heads, length + tokens, size): past, then states. With all positions below length, the output is past with
    /// the states at their positions, (batch, heads, length, size). When this layer is the last reader of past and
    /// the storage owns it (an input given with <c>WorkerUtils.TryGiveInput</c>, or a tensor of the model), the
    /// output is past itself, written in place, so the cache is not copied.
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "past", "states", "cachePosition" }, inputCPURead = new[] { 2 })]
    [Outputs(names = new[] { "output" })]
    partial class CacheUpdate : Layer {

        internal static PartialTensor InferPartial(PartialTensor past, PartialTensor states, PartialTensor cachePosition) {
            var shape = DynamicTensorShape.DynamicOfRank(4);
            if (past.shape.hasRank) {
                shape[0] = past.shape[0];
                shape[1] = past.shape[1];
                shape[3] = past.shape[3];
            }
            return PartialTensor.Create(past.dataType, shape);
        }

        internal override void Execute(ExecutionContext ctx) {
            var past = ctx.storage.GetTensor(inputs[0]);
            var states = ctx.storage.GetTensor(inputs[1]);
            TensorShape p = past.shape, s = states.shape;
            if (p.rank != 4 || s.rank != 4 || p[0] != s[0] || p[1] != s[1] || p[3] != s[3] || past.dataType != states.dataType) {
                throw new ArgumentException($"CacheUpdate: the states {s} ({states.dataType}) do not fit the cache {p} ({past.dataType}).");
            }
            int length = p[2], tokens = s[2], size = p[3], rows = p[0] * p[1];
            int position = tokens == 0 ? length : ctx.storage.GetInt(inputs[2], length);
            var backend = ctx.backend;

            if (position == length) {
                var output = ctx.storage.AllocateTensorAndStore(outputs[0], new TensorShape(p[0], p[1], length + tokens, size),
                    past.dataType, backend.backendType);
                if (output.shape.HasZeroDims()) {
                    return;
                }
                if (length > 0) {
                    backend.MemCopyStride(past, output, length * size, (length + tokens) * size, length * size, rows, 0, 0);
                }
                if (tokens > 0) {
                    backend.MemCopyStride(states, output, tokens * size, (length + tokens) * size, tokens * size, rows, 0, length * size);
                }
                return;
            }
            if (position < 0 || position + tokens > length) {
                throw new ArgumentOutOfRangeException(nameof(position),
                    $"CacheUpdate: tokens at positions {position} to {position + tokens - 1} do not fit a cache of {length} positions.");
            }
            Tensor target;
            if (ctx.storage is Doji.AI.FittedModelStorage fitted && fitted.TryMoveToOutput(inputs[0], outputs[0])) {
                target = past;
            } else {
                target = ctx.storage.AllocateTensorAndStore(outputs[0], p, past.dataType, backend.backendType);
                backend.MemCopy(past, target);
            }
            backend.MemCopyStride(states, target, tokens * size, length * size, tokens * size, rows, 0, position * size);
        }
    }
}

namespace Doji.AI {

    public static partial class Attention {

        /// <summary>
        /// The keys or values of a layer after new tokens, as <c>update</c> of transformers' cache layers. With
        /// <paramref name="cachePosition"/> starting at the length of <paramref name="past"/>, the states go after it,
        /// as <c>torch.cat</c> in <c>DynamicLayer</c>. With positions inside <paramref name="past"/>, they go at
        /// those positions, as <c>index_copy_</c> in <c>StaticLayer</c>, and the output is <paramref name="past"/>
        /// itself, written in place, when the worker owns it (<see cref="WorkerUtils.TryGiveInput"/>).
        /// </summary>
        /// <param name="past">(batch, heads, length, size), the cache before the new tokens.</param>
        /// <param name="states">(batch, heads, tokens, size), of the data type of <paramref name="past"/>.</param>
        /// <param name="cachePosition">The positions of the new tokens in the cache, consecutive, as transformers'
        /// <c>cache_position</c>. The layer reads the first one on the CPU.</param>
        public static FunctionalTensor UpdateCache(FunctionalTensor past, FunctionalTensor states, FunctionalTensor cachePosition) {
            return FunctionalLayer.CacheUpdate(past, states, cachePosition);
        }
    }
}
