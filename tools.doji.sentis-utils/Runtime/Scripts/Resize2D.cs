using System;
using Unity.InferenceEngine;
using UnityEngine;
using static Unity.InferenceEngine.ComputeTensorData;

// In the namespace of the Inference Engine layers, as the layers of Fused.cs: the source generator of Inference Engine
// then adds the layer to the graph (FunctionalLayer). Do not save models with it.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// The Resize layer of Inference Engine, with a faster GPU kernel for the 2D case.
    /// </summary>
    /// <remarks>
    /// On the GPU, Inference Engine resizes a 4D tensor with thread groups of 1 x 8 x 8 over (N C, H, W): the 32
    /// threads of a warp write 8 rows of 4 values, 8 pieces of 16 bytes. It reaches about a fifth of the memory
    /// bandwidth. This layer gives each thread one output value, in output order, and spreads its thread groups over
    /// two axes. Same modes, same math and same output as Resize. Other ranks, a resize of the batch or channel axis, and
    /// the CPU backend run Inference Engine's Resize.
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input", "scalesOrSizes" }, inputCPURead = new[] { 1 })]
    [Outputs(names = new[] { "output" })]
    partial class Resize2D : Layer {

        public ScaleMode scaleMode;
        public CoordTransformMode coordTransformMode;
        public InterpolationMode mode;
        public NearestMode nearestMode;
        public int[] axes;

        private const int Threads = 256;
        private const int GroupsX = 32768;

        private static ComputeFunction s_Floor, s_Ceil, s_Linear;
        private static readonly int XID = Shader.PropertyToID("Xptr"), OID = Shader.PropertyToID("Optr"),
            LengthID = Shader.PropertyToID("Length"), GroupsXID = Shader.PropertyToID("GroupsX"),
            InHeightID = Shader.PropertyToID("InHeight"), InWidthID = Shader.PropertyToID("InWidth"),
            OutHeightID = Shader.PropertyToID("OutHeight"), OutWidthID = Shader.PropertyToID("OutWidth"),
            ScaleID = Shader.PropertyToID("Scale"), BiasID = Shader.PropertyToID("Bias");

        internal static PartialTensor InferPartial(PartialTensor input, PartialTensor scalesOrSizes, ScaleMode scaleMode,
            CoordTransformMode coordTransformMode, InterpolationMode mode, NearestMode nearestMode, int[] axes) {
            return Resize.InferPartial(input, scalesOrSizes, scaleMode, coordTransformMode, mode, nearestMode, axes);
        }

        internal override void Execute(ExecutionContext ctx) {
            // The scales as in Resize.Execute.
            var X = ctx.storage.GetTensor(inputs[0]) as Tensor<float>;
            Span<float> s = stackalloc float[X.shape.rank];
            for (int i = 0; i < s.Length; i++) {
                s[i] = 1f;
            }
            if (scaleMode == ScaleMode.Sizes) {
                var sizes = ctx.storage.GetInts(inputs[1]);
                for (int i = 0; i < (axes?.Length ?? X.shape.rank); i++) {
                    int axis = axes != null ? X.shape.Axis(axes[i]) : i;
                    s[axis] = sizes[i] / (float)X.shape[axis];
                }
            } else {
                var scales = ctx.storage.GetFloats(inputs[1]);
                for (int i = 0; i < (axes?.Length ?? X.shape.rank); i++) {
                    int axis = axes != null ? X.shape.Axis(axes[i]) : i;
                    s[axis] = scales[i];
                }
            }
            var O = ctx.storage.AllocateTensorAndStore(outputs[0], ShapeInference.Resize(X.shape, s), DataType.Float, ctx.backend.backendType) as Tensor<float>;
            if (O.shape.HasZeroDims()) {
                return;
            }
            if (ctx.backend is not GPUComputeBackend gpu || X.shape.rank != 4 || s[0] != 1f || s[1] != 1f) {
                ctx.backend.Resize(X, O, s, mode, nearestMode, coordTransformMode);
                return;
            }

            var scale = Vector2.zero;
            var bias = Vector2.zero;
            for (int i = 0; i < 2; i++) {
                OpsUtils.GetScaleAndBias(X.shape[2 + i], O.shape[2 + i], s[2 + i], coordTransformMode, mode, nearestMode,
                    out float outputScale, out float outputBias);
                scale[i] = outputScale;
                bias[i] = outputBias;
            }
            var fn = Function(mode, nearestMode);
            int length = O.shape.length;
            int groups = (length + Threads - 1) / Threads;
            int groupsX = Math.Min(groups, GroupsX);
            var cb = gpu.GetCommandBuffer();
            cb.SetComputeIntParam(fn.shader, LengthID, length);
            cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
            cb.SetComputeIntParam(fn.shader, InHeightID, X.shape[2]);
            cb.SetComputeIntParam(fn.shader, InWidthID, X.shape[3]);
            cb.SetComputeIntParam(fn.shader, OutHeightID, O.shape[2]);
            cb.SetComputeIntParam(fn.shader, OutWidthID, O.shape[3]);
            cb.SetComputeVectorParam(fn.shader, ScaleID, scale);
            cb.SetComputeVectorParam(fn.shader, BiasID, bias);
            cb.SetTensorAsBuffer(fn, XID, Pin(X));
            cb.SetTensorAsBuffer(fn, OID, Pin(O));
            cb.Dispatch(fn, groupsX * Threads, (groups + groupsX - 1) / groupsX, 1);
        }

        /// <summary>
        /// The kernel for the mode, as Inference Engine picks it in GPUComputeBackend.Upsample2D.
        /// </summary>
        private static ComputeFunction Function(InterpolationMode mode, NearestMode nearestMode) {
            const string path = "ComputeShaders/Compute.Shaders.Resize2D";
            if (mode != InterpolationMode.Nearest) {
                return s_Linear ??= new ComputeFunction(Resources.Load<ComputeShader>(path), "Resize2D_Linear");
            }
            switch (nearestMode) {
                case NearestMode.RoundPreferFloor:
                case NearestMode.Ceil:
                    return s_Ceil ??= new ComputeFunction(Resources.Load<ComputeShader>(path), "Resize2D_Nearest_Ceil");
                case NearestMode.RoundPreferCeil:
                case NearestMode.Floor:
                    return s_Floor ??= new ComputeFunction(Resources.Load<ComputeShader>(path), "Resize2D_Nearest_Floor");
                default:
                    throw new NotImplementedException($"Resize2D: nearest mode {nearestMode}.");
            }
        }
    }
}
