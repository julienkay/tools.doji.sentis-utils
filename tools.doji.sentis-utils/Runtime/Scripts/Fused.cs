using System;
using Unity.InferenceEngine;
using UnityEngine;
using static Unity.InferenceEngine.ComputeTensorData;

// The layers are in the namespace of the Inference Engine layers: the source generator of Inference Engine then adds
// them to the graph (FunctionalLayer) and to the model loader and writer. Models with them are built in memory; do
// not save them.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// The residual addition before an RMSNorm and the RMSNorm in one layer, as <c>fused_add_rms_norm</c> of vLLM and
    /// the RMSNorm kernels of the Hugging Face kernels hub.
    /// </summary>
    /// <remarks>
    /// input, residual and the outputs have the same shape; scale is (size of the last axis). The first output is
    /// <c>residual + input</c>, the residual stream after the sublayer. The second is the RMSNorm of it, as the
    /// RMSNormalization layer of Inference Engine computes it: <c>scale * sum / sqrt(mean(sum^2) + epsilon)</c> over
    /// the last axis. One layer and one GPU dispatch do what otherwise takes an Add and an RMSNormalization (three
    /// dispatches for a hidden size above 256).
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input", "residual", "scale" })]
    [Outputs(names = new[] { "sum", "output" })]
    partial class AddRMSNormalization : Layer {

        public float epsilon;

        private const int Threads = 256;
        // Rows per row of thread groups: a dispatch has at most 65535 groups on each axis.
        private const int GroupsX = 32768;

        private static ComputeFunction s_Function;
        private static readonly int XID = Shader.PropertyToID("Xptr"), RID = Shader.PropertyToID("Rptr"),
            SID = Shader.PropertyToID("Sptr"), SumID = Shader.PropertyToID("SumPtr"), OID = Shader.PropertyToID("Optr"),
            RowsID = Shader.PropertyToID("Rows"), DID = Shader.PropertyToID("D"), GroupsXID = Shader.PropertyToID("GroupsX"),
            EpsilonID = Shader.PropertyToID("Epsilon");

        internal override int OutputCount => 2;

        internal static PartialTensor[] InferPartial(PartialTensor input, PartialTensor residual, PartialTensor scale, float epsilon) {
            var shape = DynamicTensorShape.DynamicRank;
            if (input.shape.hasRank) {
                shape = new DynamicTensorShape(input.shape);
            } else if (residual.shape.hasRank) {
                shape = new DynamicTensorShape(residual.shape);
            }
            return new[] { PartialTensor.Create(DataType.Float, shape), PartialTensor.Create(DataType.Float, shape) };
        }

        internal override void Execute(ExecutionContext ctx) {
            var x = ctx.storage.GetTensor(inputs[0]) as Tensor<float>;
            var residual = ctx.storage.GetTensor(inputs[1]) as Tensor<float>;
            var scale = ctx.storage.GetTensor(inputs[2]) as Tensor<float>;
            if (x == null || residual == null || scale == null) {
                throw new ArgumentException("AddRMSNormalization needs float inputs.");
            }
            TensorShape s = x.shape;
            if (s.rank < 1 || residual.shape != s || scale.shape.rank != 1 || scale.shape[0] != s[-1]) {
                throw new ArgumentException($"AddRMSNormalization needs input and residual of the same shape and a scale of the last axis, " +
                    $"not input {s}, residual {residual.shape} and scale {scale.shape}.");
            }
            var backendType = ctx.backend.backendType;
            var sum = ctx.storage.AllocateTensorAndStore(outputs[0], s, DataType.Float, backendType) as Tensor<float>;
            var output = ctx.storage.AllocateTensorAndStore(outputs[1], s, DataType.Float, backendType) as Tensor<float>;
            if (s.HasZeroDims()) {
                return;
            }
            int size = s[-1], rows = s.length / size;
            if (ctx.backend is GPUComputeBackend gpu) {
                s_Function ??= new ComputeFunction(Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.Fused"), "AddRMSNorm");
                var fn = s_Function;
                int groupsX = Math.Min(rows, GroupsX);
                var cb = gpu.GetCommandBuffer();
                cb.SetComputeIntParam(fn.shader, RowsID, rows);
                cb.SetComputeIntParam(fn.shader, DID, size);
                cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
                cb.SetComputeFloatParam(fn.shader, EpsilonID, epsilon);
                cb.SetTensorAsBuffer(fn, XID, Pin(x));
                cb.SetTensorAsBuffer(fn, RID, Pin(residual));
                cb.SetTensorAsBuffer(fn, SID, Pin(scale));
                cb.SetTensorAsBuffer(fn, SumID, Pin(sum));
                cb.SetTensorAsBuffer(fn, OID, Pin(output));
                cb.Dispatch(fn, groupsX * Threads, (rows + groupsX - 1) / groupsX, 1);
                return;
            }
            if (ctx.backend is CPUBackend) {
                ExecuteOnCpu(x, residual, scale, sum, output, rows, size);
                return;
            }
            throw new NotSupportedException($"AddRMSNormalization does not support the {backendType} backend.");
        }

        private unsafe void ExecuteOnCpu(Tensor<float> x, Tensor<float> residual, Tensor<float> scale, Tensor<float> sum,
            Tensor<float> output, int rows, int size) {
            float* xp = Doji.AI.Fused.Data(x), r = Doji.AI.Fused.Data(residual), sc = Doji.AI.Fused.Data(scale), sp = Doji.AI.Fused.Data(sum), o = Doji.AI.Fused.Data(output);
            for (int row = 0; row < rows; row++) {
                int start = row * size;
                float squares = 0;
                for (int d = 0; d < size; d++) {
                    float v = r[start + d] + xp[start + d];
                    sp[start + d] = v;
                    squares += v * v;
                }
                float root = MathF.Sqrt(squares / size + epsilon);
                for (int d = 0; d < size; d++) {
                    o[start + d] = sc[d] * (sp[start + d] / root);
                }
            }
        }
    }

    /// <summary>
    /// The SiLU of a gate times an up projection in one layer, as <c>act_fn(gate_proj(x)) * up_proj(x)</c> of the MLP
    /// of Llama in transformers, and the <c>silu_and_mul</c> kernel of the Hugging Face kernels hub and of vLLM.
    /// </summary>
    /// <remarks>
    /// gate and up have the same shape, which is the shape of the output: <c>gate * sigmoid(gate) * up</c>. One layer
    /// does what otherwise takes a Swish (or a Sigmoid and a Mul) and a Mul.
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "gate", "up" })]
    [Outputs(names = new[] { "output" })]
    partial class SiluAndMul : Layer {

        private const int Threads = 256;
        private const int GroupsX = 32768;

        private static ComputeFunction s_Function;
        private static readonly int XID = Shader.PropertyToID("Xptr"), UID = Shader.PropertyToID("Uptr"),
            OID = Shader.PropertyToID("Optr"), LengthID = Shader.PropertyToID("Length"), GroupsXID = Shader.PropertyToID("GroupsX");

        internal static PartialTensor InferPartial(PartialTensor gate, PartialTensor up) {
            var shape = gate.shape.hasRank ? new DynamicTensorShape(gate.shape) : up.shape.hasRank ? new DynamicTensorShape(up.shape) : DynamicTensorShape.DynamicRank;
            return PartialTensor.Create(DataType.Float, shape);
        }

        internal override void Execute(ExecutionContext ctx) {
            var gate = ctx.storage.GetTensor(inputs[0]) as Tensor<float>;
            var up = ctx.storage.GetTensor(inputs[1]) as Tensor<float>;
            if (gate == null || up == null) {
                throw new ArgumentException("SiluAndMul needs float inputs.");
            }
            if (gate.shape != up.shape) {
                throw new ArgumentException($"SiluAndMul needs gate and up of the same shape, not {gate.shape} and {up.shape}.");
            }
            var backendType = ctx.backend.backendType;
            var output = ctx.storage.AllocateTensorAndStore(outputs[0], gate.shape, DataType.Float, backendType) as Tensor<float>;
            int length = gate.shape.length;
            if (length == 0) {
                return;
            }
            if (ctx.backend is GPUComputeBackend gpu) {
                s_Function ??= new ComputeFunction(Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.Fused"), "SiluAndMul");
                var fn = s_Function;
                int groups = (length + Threads - 1) / Threads;
                int groupsX = Math.Min(groups, GroupsX);
                var cb = gpu.GetCommandBuffer();
                cb.SetComputeIntParam(fn.shader, LengthID, length);
                cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
                cb.SetTensorAsBuffer(fn, XID, Pin(gate));
                cb.SetTensorAsBuffer(fn, UID, Pin(up));
                cb.SetTensorAsBuffer(fn, OID, Pin(output));
                cb.Dispatch(fn, groupsX * Threads, (groups + groupsX - 1) / groupsX, 1);
                return;
            }
            if (ctx.backend is CPUBackend) {
                ExecuteOnCpu(gate, up, output, length);
                return;
            }
            throw new NotSupportedException($"SiluAndMul does not support the {backendType} backend.");
        }

        private static unsafe void ExecuteOnCpu(Tensor<float> gate, Tensor<float> up, Tensor<float> output, int length) {
            float* g = Doji.AI.Fused.Data(gate), u = Doji.AI.Fused.Data(up), o = Doji.AI.Fused.Data(output);
            for (int i = 0; i < length; i++) {
                o[i] = g[i] / (1f + MathF.Exp(-g[i])) * u[i];
            }
        }
    }
}

namespace Doji.AI {

    /// <summary>
    /// Layers that do the work of several layers of a transformer block in one, for models built with the functional
    /// API of Inference Engine. Each saves layers and GPU dispatches, which is most of the time of a decode step of a
    /// small model. Do not save a model with these layers with <c>ModelWriter.Save</c>: the file loads only in a
    /// project with the same version of sentis-utils.
    /// </summary>
    public static class Fused {

        /// <summary>
        /// Adds <paramref name="input"/> to <paramref name="residual"/> and applies an RMSNorm to the sum, as
        /// <c>hidden_states = residual + hidden_states</c> and the RMSNorm after it in a decoder layer of transformers,
        /// in one layer. The sum equals <c>residual + input</c>, and the norm equals <c>Functional.RMSNorm</c> of it.
        /// </summary>
        /// <param name="input">The output of a sublayer, float.</param>
        /// <param name="residual">The residual stream, the shape of <paramref name="input"/>.</param>
        /// <param name="scale">The weight of the norm, (size of the last axis).</param>
        /// <param name="epsilon">The epsilon of the norm.</param>
        /// <returns>The sum, the new residual stream, and the RMSNorm of it.</returns>
        public static (FunctionalTensor sum, FunctionalTensor normed) AddRMSNorm(FunctionalTensor input, FunctionalTensor residual,
            FunctionalTensor scale, float epsilon) {
            var outputs = FunctionalLayer.AddRMSNormalization(input, residual, scale, epsilon);
            return (outputs[0], outputs[1]);
        }

        /// <summary>
        /// Returns <c>silu(gate) * up</c>, as the MLP of Llama in transformers computes
        /// <c>act_fn(gate_proj(x)) * up_proj(x)</c>, in one layer.
        /// </summary>
        /// <param name="gate">The gate, float.</param>
        /// <param name="up">The up projection, the shape of <paramref name="gate"/>.</param>
        public static FunctionalTensor SiluAndMul(FunctionalTensor gate, FunctionalTensor up) {
            return FunctionalLayer.SiluAndMul(gate, up);
        }

        internal static unsafe float* Data(Tensor<float> tensor) {
            var data = CPUTensorData.Pin(tensor);
            data.CompleteAllPendingOperations();
            return (float*)data.rawPtr;
        }
    }
}
