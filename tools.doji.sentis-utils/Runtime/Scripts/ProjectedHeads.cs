using System;
using Unity.InferenceEngine;
using UnityEngine;
using static Unity.InferenceEngine.ComputeTensorData;

// The layer is in the namespace of the Inference Engine layers: the source generator of Inference Engine then adds it
// to the graph (FunctionalLayer) and to the model loader and writer. Models with it are built in memory; do not save them.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// The queries, keys or values of attention from a joint linear projection, ready for
    /// <see cref="ScaledDotProductAttention"/>: the bias, the split, the QK RMSNorm, the rotary embedding and the
    /// transpose in one layer.
    /// </summary>
    /// <remarks>
    /// input is (batch, tokens, parts * heads * size) and bias the size of its last axis. The output is part
    /// <see cref="part"/> as (batch, heads, tokens, size). With scale (heads, size), each head becomes
    /// <c>scale * x / sqrt(mean(x^2) + epsilon)</c>. With cos and sin (tokens, size), it is then rotated in neighbor
    /// pairs, as <see cref="Rotary"/> with interleaved pairs.
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input", "bias", "scale", "cos", "sin" })]
    [Outputs(names = new[] { "output" })]
    partial class ProjectedHeads : Layer {

        public int part;
        public int parts;
        public int heads;
        public float epsilon;

        private const int MaxSize = 128, GroupsX = 32768, Threads = 64;

        private static ComputeFunction s_Function;
        private static readonly int XID = Shader.PropertyToID("Xptr"), BID = Shader.PropertyToID("Bptr"), SID = Shader.PropertyToID("Sptr"),
            CosID = Shader.PropertyToID("Cosptr"), SinID = Shader.PropertyToID("Sinptr"), OID = Shader.PropertyToID("Optr"),
            TID = Shader.PropertyToID("T"), HID = Shader.PropertyToID("H"), DID = Shader.PropertyToID("D"), PartsID = Shader.PropertyToID("Parts"),
            PartID = Shader.PropertyToID("Part"), RowsID = Shader.PropertyToID("Rows"), GroupsXID = Shader.PropertyToID("GroupsX"),
            HasNormID = Shader.PropertyToID("HasNorm"), HasRotaryID = Shader.PropertyToID("HasRotary"), EpsilonID = Shader.PropertyToID("Epsilon");

        internal static PartialTensor InferPartial(PartialTensor input, PartialTensor bias, PartialTensor scale, PartialTensor cos,
            PartialTensor sin, int part, int parts, int heads, float epsilon) {
            var shape = DynamicTensorShape.DynamicOfRank(4);
            shape[1] = DynamicTensorDim.Int(heads);
            if (input.shape.hasRank) {
                shape[0] = input.shape[0];
                shape[2] = input.shape[1];
                if (input.shape[2].isValue) {
                    shape[3] = DynamicTensorDim.Int(input.shape[2].value / (parts * heads));
                }
            }
            return PartialTensor.Create(DataType.Float, shape);
        }

        internal override void Execute(ExecutionContext ctx) {
            Tensor<float> Input(int i) => i < inputs.Length && inputs[i] != -1 ? ctx.storage.GetTensor(inputs[i]) as Tensor<float> : null;
            Tensor<float> x = Input(0), bias = Input(1), scale = Input(2), cos = Input(3), sin = Input(4);
            if (x == null || bias == null || x.shape.rank != 3) {
                throw new ArgumentException("ProjectedHeads needs a float input of rank 3 and a bias.");
            }
            int batch = x.shape[0], tokens = x.shape[1], channels = x.shape[2], size = channels / (parts * heads);
            if (size * parts * heads != channels || size % 2 != 0 || size > MaxSize || bias.shape.length != channels || part < 0 || part >= parts) {
                throw new ArgumentException($"ProjectedHeads: part {part} of {parts} with {heads} heads does not fit the input {x.shape} " +
                    $"and the bias {bias.shape}. The size of a head is even and at most {MaxSize}.");
            }
            if (scale != null && scale.shape.length != heads * size || (cos == null) != (sin == null) ||
                cos != null && (cos.shape.length != tokens * size || sin.shape != cos.shape)) {
                throw new ArgumentException($"ProjectedHeads needs a scale of ({heads}, {size}), and cos and sin of ({tokens}, {size}).");
            }
            var output = ctx.storage.AllocateTensorAndStore(outputs[0], new TensorShape(batch, heads, tokens, size), DataType.Float,
                ctx.backend.backendType) as Tensor<float>;
            if (output.shape.HasZeroDims()) {
                return;
            }
            if (ctx.backend is GPUComputeBackend gpu) {
                s_Function ??= new ComputeFunction(Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.ProjectedHeads"), "ProjectedHeads");
                var fn = s_Function;
                int rows = batch * tokens * heads, groupsX = Math.Min(rows, GroupsX);
                var cb = gpu.GetCommandBuffer();
                cb.SetComputeIntParam(fn.shader, TID, tokens);
                cb.SetComputeIntParam(fn.shader, HID, heads);
                cb.SetComputeIntParam(fn.shader, DID, size);
                cb.SetComputeIntParam(fn.shader, PartsID, parts);
                cb.SetComputeIntParam(fn.shader, PartID, part);
                cb.SetComputeIntParam(fn.shader, RowsID, rows);
                cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
                cb.SetComputeIntParam(fn.shader, HasNormID, scale != null ? 1 : 0);
                cb.SetComputeIntParam(fn.shader, HasRotaryID, cos != null ? 1 : 0);
                cb.SetComputeFloatParam(fn.shader, EpsilonID, epsilon);
                cb.SetTensorAsBuffer(fn, XID, Pin(x));
                cb.SetTensorAsBuffer(fn, BID, Pin(bias));
                // The kernel reads these only when they are there, but every buffer must be set.
                cb.SetTensorAsBuffer(fn, SID, Pin(scale ?? bias));
                cb.SetTensorAsBuffer(fn, CosID, Pin(cos ?? bias));
                cb.SetTensorAsBuffer(fn, SinID, Pin(sin ?? bias));
                cb.SetTensorAsBuffer(fn, OID, Pin(output));
                cb.Dispatch(fn, groupsX * Threads, (rows + groupsX - 1) / groupsX, 1);
                return;
            }
            if (ctx.backend is CPUBackend) {
                ExecuteOnCpu(x, bias, scale, cos, sin, output, batch, tokens, size);
                return;
            }
            throw new NotSupportedException($"ProjectedHeads does not support the {ctx.backend.backendType} backend.");
        }

        private unsafe void ExecuteOnCpu(Tensor<float> x, Tensor<float> bias, Tensor<float> scale, Tensor<float> cos, Tensor<float> sin,
            Tensor<float> output, int batch, int tokens, int size) {
            float* xp = Doji.AI.Fused.Data(x), bp = Doji.AI.Fused.Data(bias), o = Doji.AI.Fused.Data(output);
            float* sp = scale != null ? Doji.AI.Fused.Data(scale) : null;
            float* cp = cos != null ? Doji.AI.Fused.Data(cos) : null, np = sin != null ? Doji.AI.Fused.Data(sin) : null;
            int stride = parts * heads * size;
            for (int b = 0; b < batch; b++) {
                for (int t = 0; t < tokens; t++) {
                    for (int h = 0; h < heads; h++) {
                        int c = (part * heads + h) * size;
                        float* src = xp + (b * tokens + t) * stride + c, dst = o + ((b * heads + h) * tokens + t) * size;
                        float squares = 0;
                        for (int d = 0; d < size; d++) {
                            dst[d] = src[d] + bp[c + d];
                            squares += dst[d] * dst[d];
                        }
                        if (sp != null) {
                            float root = MathF.Sqrt(squares / size + epsilon);
                            for (int d = 0; d < size; d++) {
                                dst[d] = dst[d] / root * sp[h * size + d];
                            }
                        }
                        if (cp != null) {
                            float* ct = cp + t * size, st = np + t * size;
                            for (int d = 0; d < size; d += 2) {
                                float first = dst[d], second = dst[d + 1];
                                dst[d] = first * ct[d] - second * st[d];
                                dst[d + 1] = second * ct[d + 1] + first * st[d + 1];
                            }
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
        /// The queries, keys or values of a joint projection such as <c>to_qkv</c>, as (batch, heads, tokens, head size):
        /// the bias of the projection, the split into parts and heads, and optionally the QK RMSNorm and the rotary
        /// embedding, in one layer. Do not save a model with this layer with <c>ModelWriter.Save</c>: the file loads only
        /// in a project with the same version of sentis-utils.
        /// </summary>
        /// <param name="projection">(batch, tokens, parts * heads * head size), the product with the weight, before the
        /// bias. The head size is even and at most 128.</param>
        /// <param name="bias">The bias of the projection, (parts * heads * head size).</param>
        /// <param name="part">Which part to return, for example 0 for the queries of a projection of three parts.</param>
        /// <param name="scale">The weight of the RMSNorm of each head, (heads, head size), or null for no norm.</param>
        /// <param name="cos">(tokens, head size), the cosine for each value, with neighbor pairs (2j, 2j + 1) as
        /// <see cref="ApplyRotaryPosEmb"/> with interleaved pairs, or null for no rotary embedding.</param>
        /// <param name="sin">The sine, the shape of <paramref name="cos"/>.</param>
        /// <param name="epsilon">The epsilon of the RMSNorm.</param>
        public static FunctionalTensor ProjectedHeads(FunctionalTensor projection, FunctionalTensor bias, int part, int parts, int heads,
            FunctionalTensor scale = null, FunctionalTensor cos = null, FunctionalTensor sin = null, float epsilon = 1e-12f) {
            return FunctionalLayer.ProjectedHeads(projection, bias, scale, cos, sin, part, parts, heads, epsilon);
        }
    }
}
