using System;
using Unity.InferenceEngine;
using UnityEngine;
using static Unity.InferenceEngine.ComputeTensorData;

// The layer is in the namespace of the Inference Engine layers: the source generator of Inference Engine then adds it
// to the graph (FunctionalLayer) and to the model loader and writer. Models with it are built in memory; do not save them.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// The rotary position embedding of a query or a key, as <c>apply_rotary_pos_emb</c> of transformers, together
    /// with the transpose from (batch, tokens, heads, head size) to (batch, heads, tokens, head size) before it. One
    /// layer does what otherwise takes about ten (transpose, slices, negation, concat, multiplications, addition).
    /// </summary>
    /// <remarks>
    /// x is (batch, tokens, heads, head size). cos and sin are (..., tokens, rotary size), shared by all batches, or
    /// with batch * tokens rows, one set per batch. The first rotary size values of each head are rotated, the others
    /// stay as they are (partial rotary embedding). With <see cref="interleaved"/> false, value d is paired with value
    /// d + rotary size / 2, as <c>rotate_half</c> of transformers. With <see cref="interleaved"/> true, value 2j is
    /// paired with value 2j + 1, as GPT-J and llama.cpp's <c>rope</c> on GGUF Llama weights. Each value d of the
    /// rotated part is <c>x[d] * cos[d] + turned[d] * sin[d]</c>, where turned is (-second, first) of its pair.
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "x", "cos", "sin" })]
    [Outputs(names = new[] { "output" })]
    partial class Rotary : Layer {

        public bool interleaved;

        private const int Threads = 64;

        private static ComputeFunction s_Function;
        private static readonly int XID = Shader.PropertyToID("Xptr"), CosID = Shader.PropertyToID("Cosptr"),
            SinID = Shader.PropertyToID("Sinptr"), OID = Shader.PropertyToID("Optr"), TID = Shader.PropertyToID("T"),
            HID = Shader.PropertyToID("H"), DID = Shader.PropertyToID("D"), RID = Shader.PropertyToID("R"),
            CosBatchStrideID = Shader.PropertyToID("CosBatchStride"), InterleavedID = Shader.PropertyToID("Interleaved");

        internal static PartialTensor InferPartial(PartialTensor x, PartialTensor cos, PartialTensor sin, bool interleaved) {
            var shape = DynamicTensorShape.DynamicOfRank(4);
            if (x.shape.hasRank) {
                shape[0] = x.shape[0];
                shape[1] = x.shape[2];
                shape[2] = x.shape[1];
                shape[3] = x.shape[3];
            }
            return PartialTensor.Create(DataType.Float, shape);
        }

        internal override void Execute(ExecutionContext ctx) {
            var x = ctx.storage.GetTensor(inputs[0]) as Tensor<float>;
            var cos = ctx.storage.GetTensor(inputs[1]) as Tensor<float>;
            var sin = ctx.storage.GetTensor(inputs[2]) as Tensor<float>;
            if (x == null || cos == null || sin == null) {
                throw new ArgumentException("Rotary needs float inputs.");
            }
            TensorShape s = x.shape;
            if (s.rank != 4 || cos.shape.rank < 1 || cos.shape != sin.shape) {
                throw new ArgumentException($"Rotary needs x of rank 4 and cos and sin of the same shape, not x {s}, cos {cos.shape} and sin {sin.shape}.");
            }
            int batch = s[0], tokens = s[1], heads = s[2], size = s[3], rotary = cos.shape[-1];
            int cosRows = rotary == 0 ? 0 : cos.shape.length / rotary;
            if (rotary % 2 != 0 || rotary > size || cosRows != tokens && cosRows != batch * tokens) {
                throw new ArgumentException($"Rotary: cos and sin {cos.shape} do not fit x {s}: they need (..., {tokens}, an even size up to {size}), " +
                    $"or {batch * tokens} rows.");
            }
            int cosBatchStride = cosRows == tokens ? 0 : tokens * rotary;
            var output = ctx.storage.AllocateTensorAndStore(outputs[0], new TensorShape(batch, heads, tokens, size), DataType.Float,
                ctx.backend.backendType) as Tensor<float>;
            if (output.shape.HasZeroDims()) {
                return;
            }
            if (ctx.backend is GPUComputeBackend gpu) {
                s_Function ??= new ComputeFunction(Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.Rotary"), "Rotary");
                var fn = s_Function;
                var cb = gpu.GetCommandBuffer();
                cb.SetComputeIntParam(fn.shader, TID, tokens);
                cb.SetComputeIntParam(fn.shader, HID, heads);
                cb.SetComputeIntParam(fn.shader, DID, size);
                cb.SetComputeIntParam(fn.shader, RID, rotary);
                cb.SetComputeIntParam(fn.shader, CosBatchStrideID, cosBatchStride);
                cb.SetComputeIntParam(fn.shader, InterleavedID, interleaved ? 1 : 0);
                cb.SetTensorAsBuffer(fn, XID, Pin(x));
                cb.SetTensorAsBuffer(fn, CosID, Pin(cos));
                cb.SetTensorAsBuffer(fn, SinID, Pin(sin));
                cb.SetTensorAsBuffer(fn, OID, Pin(output));
                cb.Dispatch(fn, (size + Threads - 1) / Threads * Threads, tokens, batch * heads);
                return;
            }
            if (ctx.backend is CPUBackend) {
                ExecuteOnCpu(x, cos, sin, output, batch, tokens, heads, size, rotary, cosBatchStride);
                return;
            }
            throw new NotSupportedException($"Rotary does not support the {ctx.backend.backendType} backend.");
        }

        private unsafe void ExecuteOnCpu(Tensor<float> x, Tensor<float> cos, Tensor<float> sin, Tensor<float> output,
            int batch, int tokens, int heads, int size, int rotary, int cosBatchStride) {
            float* Data(Tensor<float> tensor) {
                var data = CPUTensorData.Pin(tensor);
                data.CompleteAllPendingOperations();
                return (float*)data.rawPtr;
            }
            float* xp = Data(x), c = Data(cos), sn = Data(sin), o = Data(output);
            int half = rotary / 2;
            for (int b = 0; b < batch; b++) {
                for (int t = 0; t < tokens; t++) {
                    float* ct = c + b * cosBatchStride + t * rotary, st = sn + b * cosBatchStride + t * rotary;
                    for (int h = 0; h < heads; h++) {
                        float* src = xp + ((b * tokens + t) * heads + h) * size;
                        float* dst = o + ((b * heads + h) * tokens + t) * size;
                        for (int d = 0; d < rotary; d++) {
                            float turned = interleaved
                                ? (d % 2 == 0 ? -src[d + 1] : src[d - 1])
                                : (d < half ? -src[d + half] : src[d - half]);
                            dst[d] = src[d] * ct[d] + turned * st[d];
                        }
                        for (int d = rotary; d < size; d++) {
                            dst[d] = src[d];
                        }
                    }
                }
            }
        }
    }
}

namespace Doji.AI {

    public static partial class Attention {

        /// <summary>
        /// Transposes a query or a key from (batch, tokens, heads, head size) to (batch, heads, tokens, head size) and
        /// applies the rotary position embedding, as transformers' <c>q.transpose(1, 2)</c> and then
        /// <c>apply_rotary_pos_emb</c>, in one layer. The <c>rotary</c> kernel of the Hugging Face kernels hub does the
        /// same fusion. Do not save a model with this layer with <c>ModelWriter.Save</c>: the file loads only in a project with the
        /// same version of sentis-utils.
        /// </summary>
        /// <param name="x">(batch, tokens, heads, head size), float.</param>
        /// <param name="cos">(..., tokens, rotary size), the cosine of each position and value, as transformers'
        /// rotary embedding returns it. Rotary size is even and at most the head size; the values after it are not
        /// rotated. With batch * tokens rows, each batch has its own.</param>
        /// <param name="sin">The sine, the shape of <paramref name="cos"/>.</param>
        /// <param name="interleaved">false to pair value d with value d + rotary size / 2, as <c>rotate_half</c> of
        /// transformers. true to pair neighbor values 2j and 2j + 1, as GPT-J and llama.cpp.</param>
        /// <returns>(batch, heads, tokens, head size).</returns>
        public static FunctionalTensor ApplyRotaryPosEmb(FunctionalTensor x, FunctionalTensor cos, FunctionalTensor sin, bool interleaved = false) {
            return FunctionalLayer.Rotary(x, cos, sin, interleaved);
        }
    }
}
