using System;
using System.Collections.Generic;
using Unity.InferenceEngine;
using Layers = Unity.InferenceEngine.Layers;
using UnityEngine;
using static Unity.InferenceEngine.ComputeTensorData;

namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// Writes the keys or values of new tokens into a KV cache, as <c>update</c> of transformers' cache layers: at the
    /// end of the cache, as <c>DynamicLayer</c> does with <c>torch.cat</c>, or at their positions in a cache of fixed
    /// length, as <c>StaticLayer</c> does with <c>index_copy_</c>.
    /// </summary>
    /// <remarks>
    /// past is (batch, heads, length, size), states (batch, heads, tokens, size), or (batch, tokens, heads * size)
    /// with the heads merged as a projection gives them, and cachePosition the positions of
    /// the tokens, consecutive (tokens values). With the first position equal to length, the output is (batch,
    /// heads, length + tokens, size): past, then states. With all positions below length, the output is past with
    /// the states at their positions, (batch, heads, length, size). When this layer is the last reader of past and
    /// the storage owns it (an input given with <c>WorkerUtils.TryGiveInput</c>, or a tensor of the model), the
    /// output is past itself, written in place, so the cache is not copied.
    /// A float16 cache (<see cref="DataType.Short"/>) takes float states and stores them as float16, on the GPU, with
    /// an even size.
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

        private static ComputeFunction s_CopyWords, s_WriteHalf, s_WriteMerged, s_WriteMergedHalf;
        private static readonly int TokensID = Shader.PropertyToID("Tokens"), HeadsID = Shader.PropertyToID("Heads");
        private static readonly int SrcID = Shader.PropertyToID("Src"), StatesID = Shader.PropertyToID("States"),
            DstID = Shader.PropertyToID("Dst"), LengthID = Shader.PropertyToID("Length"),
            SrcStrideID = Shader.PropertyToID("SrcStride"), DstStrideID = Shader.PropertyToID("DstStride"),
            DstOffsetID = Shader.PropertyToID("DstOffset");
        private const int Threads = 256;

        internal override void Execute(ExecutionContext ctx) {
            var past = ctx.storage.GetTensor(inputs[0]);
            var states = ctx.storage.GetTensor(inputs[1]);
            TensorShape p = past.shape, s = states.shape;
            bool half = past.dataType == DataType.Short;
            // States of rank 3 have the heads merged: (batch, tokens, heads * size).
            bool merged = s.rank == 3;
            bool fits = p.rank == 4 && p[0] == s[0] && (merged ? s[2] == p[1] * p[3] : s.rank == 4 && p[1] == s[1] && p[3] == s[3]);
            if (!fits || past.dataType != (half ? DataType.Short : states.dataType) || half && states.dataType != DataType.Float) {
                throw new ArgumentException($"CacheUpdate: the states {s} ({states.dataType}) do not fit the cache {p} ({past.dataType}).");
            }
            int length = p[2], tokens = merged ? s[1] : s[2], size = p[3], rows = p[0] * p[1], heads = p[1];
            var gpu = ctx.backend as GPUComputeBackend;
            if (half && (gpu == null || size % 2 != 0)) {
                throw new NotSupportedException($"CacheUpdate writes a float16 cache on the GPU backend with an even size, not {ctx.backend.backendType} and {size}.");
            }
            int position = tokens == 0 ? length : ctx.storage.GetInt(inputs[2], length);
            var backend = ctx.backend;

            // Copies rows of past and writes rows of the states, in elements: a float16 cache counts in words of two.
            void CopyPast(Tensor dst, int srcStride, int dstStride, int count, int rowCount, int dstOffset) {
                if (!half) {
                    backend.MemCopyStride(past, dst, srcStride, dstStride, count, rowCount, 0, dstOffset);
                    return;
                }
                s_CopyWords ??= new ComputeFunction(LoadShader(), "CopyWords");
                Dispatch(gpu, s_CopyWords, SrcID, past, dst, srcStride / 2, dstStride / 2, count / 2, rowCount, dstOffset / 2);
            }
            void WriteStates(Tensor dst, int dstStride, int dstOffset) {
                if (merged && gpu != null) {
                    s_WriteMerged ??= new ComputeFunction(LoadShader(), "WriteMerged");
                    s_WriteMergedHalf ??= new ComputeFunction(LoadShader(), "WriteMergedHalf");
                    int words = half ? size / 2 : size;
                    var fn = half ? s_WriteMergedHalf : s_WriteMerged;
                    var cb = gpu.GetCommandBuffer();
                    cb.SetComputeIntParam(fn.shader, LengthID, words);
                    cb.SetComputeIntParam(fn.shader, DstStrideID, half ? dstStride / 2 : dstStride);
                    cb.SetComputeIntParam(fn.shader, DstOffsetID, half ? dstOffset / 2 : dstOffset);
                    cb.SetComputeIntParam(fn.shader, TokensID, tokens);
                    cb.SetComputeIntParam(fn.shader, HeadsID, heads);
                    cb.SetTensorAsBuffer(fn, StatesID, Pin(states));
                    cb.SetTensorAsBuffer(fn, DstID, Pin(dst));
                    cb.Dispatch(fn, (words + Threads - 1) / Threads * Threads, tokens, rows);
                    return;
                }
                if (merged) {
                    // One copy of the tokens of each row of the cache: a row reads every heads-th size of the states.
                    for (int row = 0; row < rows; row++) {
                        int b = row / heads, h = row % heads;
                        backend.MemCopyStride(states, dst, heads * size, size, size, tokens, (b * tokens * heads + h) * size, row * dstStride + dstOffset);
                    }
                    return;
                }
                if (!half) {
                    backend.MemCopyStride(states, dst, tokens * size, dstStride, tokens * size, rows, 0, dstOffset);
                    return;
                }
                s_WriteHalf ??= new ComputeFunction(LoadShader(), "WriteHalf");
                Dispatch(gpu, s_WriteHalf, StatesID, states, dst, 0, dstStride / 2, tokens * size / 2, rows, dstOffset / 2);
            }

            if (position == length) {
                var output = ctx.storage.AllocateTensorAndStore(outputs[0], new TensorShape(p[0], p[1], length + tokens, size),
                    past.dataType, backend.backendType);
                if (output.shape.HasZeroDims()) {
                    return;
                }
                if (length > 0) {
                    CopyPast(output, length * size, (length + tokens) * size, length * size, rows, 0);
                }
                if (tokens > 0) {
                    WriteStates(output, (length + tokens) * size, length * size);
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
                CopyPast(target, p.length, p.length, p.length, 1, 0);
            }
            WriteStates(target, length * size, position * size);
        }

        private static ComputeShader LoadShader() => Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.CacheUpdate");

        private static void Dispatch(GPUComputeBackend gpu, ComputeFunction fn, int sourceID, Tensor source, Tensor dst,
            int srcStride, int dstStride, int words, int rowCount, int dstOffset) {
            var cb = gpu.GetCommandBuffer();
            cb.SetComputeIntParam(fn.shader, LengthID, words);
            cb.SetComputeIntParam(fn.shader, SrcStrideID, srcStride);
            cb.SetComputeIntParam(fn.shader, DstStrideID, dstStride);
            cb.SetComputeIntParam(fn.shader, DstOffsetID, dstOffset);
            cb.SetTensorAsBuffer(fn, sourceID, Pin(source));
            cb.SetTensorAsBuffer(fn, DstID, Pin(dst));
            cb.Dispatch(fn, (words + Threads - 1) / Threads * Threads, rowCount, 1);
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
        /// Do not save a model with this layer with <c>ModelWriter.Save</c>: the file loads only in a project with the
        /// same version of sentis-utils.
        /// </summary>
        /// <param name="past">(batch, heads, length, size), the cache before the new tokens.</param>
        /// <param name="states">(batch, heads, tokens, size), of the data type of <paramref name="past"/>. Or
        /// (batch, tokens, heads * size), the output of the key or value projection before <c>view</c> and
        /// <c>transpose(1, 2)</c>: the layer then writes each head to its row of the cache, which saves the reshape
        /// and the transpose layers.</param>
        /// <param name="cachePosition">The positions of the new tokens in the cache, consecutive, as transformers'
        /// <c>cache_position</c>. The layer reads the first one on the CPU.</param>
        public static FunctionalTensor UpdateCache(FunctionalTensor past, FunctionalTensor states, FunctionalTensor cachePosition) {
            return FunctionalLayer.CacheUpdate(past, states, cachePosition);
        }

        /// <summary>
        /// Replaces the Concat that appends new states to each named cache input of <paramref name="model"/>, on
        /// axis 2 of (batch, heads, length, size), with <see cref="UpdateCache"/>, and adds the int input
        /// <paramref name="cachePositionInput"/> of shape (tokens) that it reads: the positions of the new tokens,
        /// as transformers' <c>cache_position</c>. With positions after the cache, the model computes what it
        /// computed before. With positions inside a cache of fixed length, it writes the cache in place. A cache
        /// input that another layer also reads stays as it is. Create the workers of the model after this.
        /// </summary>
        /// <returns>The number of replaced Concats. With none, the model gets no new input.</returns>
        /// <exception cref="ArgumentException">The model already has an input named
        /// <paramref name="cachePositionInput"/>.</exception>
        public static int UseUpdateCache(Model model, ICollection<string> pastInputs, string cachePositionInput) {
            if (model.inputs.Exists(i => i.name == cachePositionInput)) {
                throw new ArgumentException($"The model already has an input named '{cachePositionInput}'.", nameof(cachePositionInput));
            }
            var graph = new GraphIndex(model);
            var concats = new List<Layer>();
            foreach (var input in model.inputs) {
                if (!pastInputs.Contains(input.name) || input.shape.hasRank && input.shape.rank != 4 ||
                    graph.Readers(input.index).Count != 1 || graph.IsOutput(input.index) ||
                    graph.Readers(input.index)[0] is not (Layers.Concat concat, 0) ||
                    concat.inputs.Length != 2 || concat.axis != 2 && concat.axis != -2) {
                    continue;
                }
                concats.Add(concat);
            }
            if (concats.Count == 0) {
                return 0;
            }
            int position = GraphIndex.AddInput(model, cachePositionInput, DataType.Int, new DynamicTensorShape(-1));
            for (int i = 0; i < model.layers.Count; i++) {
                if (concats.Contains(model.layers[i])) {
                    var concat = model.layers[i];
                    model.layers[i] = new Layers.CacheUpdate { outputs = new[] { concat.outputs[0] }, inputs = new[] { concat.inputs[0], concat.inputs[1], position } };
                }
            }
            return concats.Count;
        }
    }
}
