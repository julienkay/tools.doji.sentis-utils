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

    /// <summary>
    /// The gated residual addition of an adaLN-Zero block (DiT, MMDiT), and the RMSNorm or LayerNorm with the
    /// modulation of the next sublayer, in one layer.
    /// </summary>
    /// <remarks>
    /// The first output is <c>residual + gate * (input + bias)</c>, the residual stream after the sublayer. The second
    /// is <c>scale * sum / sqrt(mean(sum^2) + epsilon) + shift</c> over the last axis, or with <see cref="layerNorm"/>
    /// <c>scale * (sum - mean) / sqrt(variance + epsilon) + shift</c>, as Inference Engine's LayerNormalization. gate,
    /// bias, scale and shift have the size of the last axis. One layer and one GPU dispatch do what otherwise takes an
    /// Add, a Mul, an Add, a norm (several dispatches for a hidden size above 256), a Mul and an Add.
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input", "residual", "gate", "bias", "scale", "shift" })]
    [Outputs(names = new[] { "sum", "output" })]
    partial class GatedAddRMSNormalization : Layer {

        public float epsilon;
        /// <summary>Whether the norm is a LayerNorm (the mean subtracted), not an RMSNorm.</summary>
        public bool layerNorm;

        private const int Threads = 256;
        private const int GroupsX = 32768;

        private static ComputeFunction s_Function, s_LayerNormFunction;
        private static readonly int XID = Shader.PropertyToID("Xptr"), RID = Shader.PropertyToID("Rptr"),
            GID = Shader.PropertyToID("Gptr"), BID = Shader.PropertyToID("Bptr"), SID = Shader.PropertyToID("Sptr"),
            HID = Shader.PropertyToID("Hptr"), SumID = Shader.PropertyToID("SumPtr"), OID = Shader.PropertyToID("Optr"),
            RowsID = Shader.PropertyToID("Rows"), DID = Shader.PropertyToID("D"), GroupsXID = Shader.PropertyToID("GroupsX"),
            EpsilonID = Shader.PropertyToID("Epsilon");

        internal override int OutputCount => 2;

        internal static PartialTensor[] InferPartial(PartialTensor input, PartialTensor residual, PartialTensor gate, PartialTensor bias,
            PartialTensor scale, PartialTensor shift, float epsilon, bool layerNorm) {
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
            var gate = ctx.storage.GetTensor(inputs[2]) as Tensor<float>;
            var bias = ctx.storage.GetTensor(inputs[3]) as Tensor<float>;
            var scale = ctx.storage.GetTensor(inputs[4]) as Tensor<float>;
            var shift = ctx.storage.GetTensor(inputs[5]) as Tensor<float>;
            if (x == null || residual == null || gate == null || bias == null || scale == null || shift == null) {
                throw new ArgumentException("GatedAddRMSNormalization needs float inputs.");
            }
            TensorShape s = x.shape;
            bool vectors = s.rank >= 1 && gate.shape.length == s[-1] && bias.shape.length == s[-1] && scale.shape.length == s[-1] &&
                shift.shape.length == s[-1];
            if (s.rank < 1 || residual.shape != s || !vectors) {
                throw new ArgumentException($"GatedAddRMSNormalization needs input and residual of the same shape, and a gate, bias, " +
                    $"scale and shift of the size of the last axis, not input {s}, residual {residual.shape}, gate {gate.shape}, " +
                    $"bias {bias.shape}, scale {scale.shape} and shift {shift.shape}.");
            }
            var backendType = ctx.backend.backendType;
            var sum = ctx.storage.AllocateTensorAndStore(outputs[0], s, DataType.Float, backendType) as Tensor<float>;
            var output = ctx.storage.AllocateTensorAndStore(outputs[1], s, DataType.Float, backendType) as Tensor<float>;
            if (s.HasZeroDims()) {
                return;
            }
            int size = s[-1], rows = s.length / size;
            if (ctx.backend is GPUComputeBackend gpu) {
                ComputeFunction fn;
                if (layerNorm) {
                    fn = s_LayerNormFunction ??= new ComputeFunction(Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.Fused"), "GatedAddLayerNorm");
                } else {
                    fn = s_Function ??= new ComputeFunction(Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.Fused"), "GatedAddRMSNorm");
                }
                int groupsX = Math.Min(rows, GroupsX);
                var cb = gpu.GetCommandBuffer();
                cb.SetComputeIntParam(fn.shader, RowsID, rows);
                cb.SetComputeIntParam(fn.shader, DID, size);
                cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
                cb.SetComputeFloatParam(fn.shader, EpsilonID, epsilon);
                cb.SetTensorAsBuffer(fn, XID, Pin(x));
                cb.SetTensorAsBuffer(fn, RID, Pin(residual));
                cb.SetTensorAsBuffer(fn, GID, Pin(gate));
                cb.SetTensorAsBuffer(fn, BID, Pin(bias));
                cb.SetTensorAsBuffer(fn, SID, Pin(scale));
                cb.SetTensorAsBuffer(fn, HID, Pin(shift));
                cb.SetTensorAsBuffer(fn, SumID, Pin(sum));
                cb.SetTensorAsBuffer(fn, OID, Pin(output));
                cb.Dispatch(fn, groupsX * Threads, (rows + groupsX - 1) / groupsX, 1);
                return;
            }
            if (ctx.backend is CPUBackend) {
                ExecuteOnCpu(x, residual, gate, bias, scale, shift, sum, output, rows, size);
                return;
            }
            throw new NotSupportedException($"GatedAddRMSNormalization does not support the {backendType} backend.");
        }

        private unsafe void ExecuteOnCpu(Tensor<float> x, Tensor<float> residual, Tensor<float> gate, Tensor<float> bias, Tensor<float> scale,
            Tensor<float> shift, Tensor<float> sum, Tensor<float> output, int rows, int size) {
            float* xp = Doji.AI.Fused.Data(x), r = Doji.AI.Fused.Data(residual), g = Doji.AI.Fused.Data(gate), b = Doji.AI.Fused.Data(bias);
            float* sc = Doji.AI.Fused.Data(scale), h = Doji.AI.Fused.Data(shift), sp = Doji.AI.Fused.Data(sum), o = Doji.AI.Fused.Data(output);
            for (int row = 0; row < rows; row++) {
                int start = row * size;
                float mean = 0;
                for (int d = 0; d < size; d++) {
                    float v = r[start + d] + g[d] * (xp[start + d] + b[d]);
                    sp[start + d] = v;
                    mean += v;
                }
                mean = layerNorm ? mean / size : 0;
                float squares = 0;
                for (int d = 0; d < size; d++) {
                    float v = sp[start + d] - mean;
                    squares += v * v;
                }
                float inv = 1f / MathF.Sqrt(squares / size + epsilon);
                for (int d = 0; d < size; d++) {
                    o[start + d] = sc[d] * ((sp[start + d] - mean) * inv) + h[d];
                }
            }
        }
    }

    /// <summary>
    /// The bias of a linear layer and the GELU with the tanh approximation after it in one layer, as
    /// <c>gelu(approximate="tanh")</c> of PyTorch and the <c>gelu_tanh_and_mul</c> family of kernels of vLLM.
    /// </summary>
    /// <remarks>
    /// <c>0.5 v (1 + tanh(sqrt(2 / pi) (v + 0.044715 v^3)))</c> with <c>v = input + bias</c>; bias has the size of the
    /// last axis. One layer does what otherwise takes an Add and about eight elementwise layers.
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input", "bias" })]
    [Outputs(names = new[] { "output" })]
    partial class BiasGeluTanh : Layer {

        private const int Threads = 256;
        private const int GroupsX = 32768;

        private static ComputeFunction s_Function;
        private static readonly int XID = Shader.PropertyToID("Xptr"), BID = Shader.PropertyToID("Bptr"),
            OID = Shader.PropertyToID("Optr"), LengthID = Shader.PropertyToID("Length"), DID = Shader.PropertyToID("D"),
            GroupsXID = Shader.PropertyToID("GroupsX");

        internal static PartialTensor InferPartial(PartialTensor input, PartialTensor bias) {
            var shape = input.shape.hasRank ? new DynamicTensorShape(input.shape) : DynamicTensorShape.DynamicRank;
            return PartialTensor.Create(DataType.Float, shape);
        }

        internal override void Execute(ExecutionContext ctx) {
            var x = ctx.storage.GetTensor(inputs[0]) as Tensor<float>;
            var bias = ctx.storage.GetTensor(inputs[1]) as Tensor<float>;
            if (x == null || bias == null) {
                throw new ArgumentException("BiasGeluTanh needs float inputs.");
            }
            if (x.shape.rank < 1 || bias.shape.length != x.shape[-1]) {
                throw new ArgumentException($"BiasGeluTanh needs a bias of the size of the last axis, not input {x.shape} and bias {bias.shape}.");
            }
            var backendType = ctx.backend.backendType;
            var output = ctx.storage.AllocateTensorAndStore(outputs[0], x.shape, DataType.Float, backendType) as Tensor<float>;
            int length = x.shape.length, size = x.shape[-1];
            if (length == 0) {
                return;
            }
            if (ctx.backend is GPUComputeBackend gpu) {
                s_Function ??= new ComputeFunction(Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.Fused"), "BiasGeluTanh");
                var fn = s_Function;
                int groups = (length + Threads - 1) / Threads;
                int groupsX = Math.Min(groups, GroupsX);
                var cb = gpu.GetCommandBuffer();
                cb.SetComputeIntParam(fn.shader, LengthID, length);
                cb.SetComputeIntParam(fn.shader, DID, size);
                cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
                cb.SetTensorAsBuffer(fn, XID, Pin(x));
                cb.SetTensorAsBuffer(fn, BID, Pin(bias));
                cb.SetTensorAsBuffer(fn, OID, Pin(output));
                cb.Dispatch(fn, groupsX * Threads, (groups + groupsX - 1) / groupsX, 1);
                return;
            }
            if (ctx.backend is CPUBackend) {
                ExecuteOnCpu(x, bias, output, length, size);
                return;
            }
            throw new NotSupportedException($"BiasGeluTanh does not support the {backendType} backend.");
        }

        private static unsafe void ExecuteOnCpu(Tensor<float> x, Tensor<float> bias, Tensor<float> output, int length, int size) {
            float* xp = Doji.AI.Fused.Data(x), b = Doji.AI.Fused.Data(bias), o = Doji.AI.Fused.Data(output);
            for (int i = 0; i < length; i++) {
                float v = xp[i] + b[i % size];
                o[i] = 0.5f * v * (1f + MathF.Tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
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

        /// <summary>
        /// The gated residual addition of an adaLN-Zero block (the DiT of diffusion transformers) and the modulated
        /// RMSNorm of the next sublayer in one layer: <c>sum = residual + gate * (input + bias)</c>, and
        /// <c>RMSNorm(sum) * scale + shift</c>.
        /// </summary>
        /// <param name="input">The output of a sublayer before its bias, float.</param>
        /// <param name="residual">The residual stream, the shape of <paramref name="input"/>.</param>
        /// <param name="gate">The gate, (size of the last axis).</param>
        /// <param name="bias">The bias of the sublayer's last linear layer, (size of the last axis).</param>
        /// <param name="scale">The scale of the norm, (size of the last axis).</param>
        /// <param name="shift">The shift after the norm, (size of the last axis).</param>
        /// <param name="epsilon">The epsilon of the norm.</param>
        /// <returns>The sum, the new residual stream, and the modulated RMSNorm of it.</returns>
        public static (FunctionalTensor sum, FunctionalTensor normed) GatedAddRMSNorm(FunctionalTensor input, FunctionalTensor residual,
            FunctionalTensor gate, FunctionalTensor bias, FunctionalTensor scale, FunctionalTensor shift, float epsilon) {
            var outputs = FunctionalLayer.GatedAddRMSNormalization(input, residual, gate, bias, scale, shift, epsilon, false);
            return (outputs[0], outputs[1]);
        }

        /// <summary>
        /// The gated residual addition of an adaLN-Zero block and the modulated LayerNorm of the next sublayer in one
        /// layer, as <see cref="GatedAddRMSNorm"/> with a LayerNorm: <c>sum = residual + gate * (input + bias)</c>, and
        /// <c>LayerNorm(sum) * scale + shift</c>. The blocks of TRELLIS.2 and DiT use a LayerNorm without affine
        /// parameters and the modulation <c>norm(x) * (1 + scale) + shift</c>: pass <c>1 + scale</c> as
        /// <paramref name="scale"/>.
        /// </summary>
        /// <param name="input">The output of a sublayer before its bias, float.</param>
        /// <param name="residual">The residual stream, the shape of <paramref name="input"/>.</param>
        /// <param name="gate">The gate, (size of the last axis).</param>
        /// <param name="bias">The bias of the sublayer's last linear layer, (size of the last axis).</param>
        /// <param name="scale">The scale of the norm, (size of the last axis).</param>
        /// <param name="shift">The shift after the norm, (size of the last axis).</param>
        /// <param name="epsilon">The epsilon of the norm.</param>
        /// <returns>The sum, the new residual stream, and the modulated LayerNorm of it.</returns>
        public static (FunctionalTensor sum, FunctionalTensor normed) GatedAddLayerNorm(FunctionalTensor input, FunctionalTensor residual,
            FunctionalTensor gate, FunctionalTensor bias, FunctionalTensor scale, FunctionalTensor shift, float epsilon) {
            var outputs = FunctionalLayer.GatedAddRMSNormalization(input, residual, gate, bias, scale, shift, epsilon, true);
            return (outputs[0], outputs[1]);
        }

        /// <summary>
        /// Returns <c>gelu(input + bias)</c> with the tanh approximation, as <c>gelu(approximate="tanh")</c> of PyTorch
        /// after a linear layer, in one layer. <c>Functional.Gelu</c> is the exact (erf) form.
        /// </summary>
        /// <param name="input">The output of a linear layer before its bias, float.</param>
        /// <param name="bias">The bias, (size of the last axis).</param>
        public static FunctionalTensor BiasGeluTanh(FunctionalTensor input, FunctionalTensor bias) {
            return FunctionalLayer.BiasGeluTanh(input, bias);
        }

        /// <summary>
        /// <c>nn.GroupNorm</c> of <paramref name="groups"/> groups, optionally followed by SiLU, in one layer, as the
        /// norms of the resnet blocks of diffusion VAEs and UNets: each group of channels is normalized by its mean and
        /// variance over its channels and all positions, then scaled and shifted per channel.
        /// </summary>
        /// <param name="input">(N, C, ...), float; C a multiple of <paramref name="groups"/>.</param>
        /// <param name="scale">The weight of the norm, (C).</param>
        /// <param name="bias">The bias of the norm, (C).</param>
        /// <param name="silu">Apply <c>x * sigmoid(x)</c> to the result.</param>
        public static FunctionalTensor GroupNorm(FunctionalTensor input, FunctionalTensor scale, FunctionalTensor bias, int groups,
            float epsilon, bool silu = false) {
            return FunctionalLayer.FusedGroupNormalization(input, scale, bias, groups, epsilon, silu);
        }

        internal static unsafe float* Data(Tensor<float> tensor) {
            var data = CPUTensorData.Pin(tensor);
            data.CompleteAllPendingOperations();
            return (float*)data.rawPtr;
        }
    }
}
