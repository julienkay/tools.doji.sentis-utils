using System;
using Unity.InferenceEngine;
using UnityEngine;
using static Unity.InferenceEngine.ComputeTensorData;

namespace Doji.AI {

    /// <summary>
    /// Lets the Transpose layers of a model run on the GPU at any size.
    /// </summary>
    /// <remarks>
    /// On the GPU, Inference Engine runs a Transpose that swaps two blocks of axes (for example an image from channels
    /// first to channels last) with its Transpose2D kernel: one thread group per 16 x 16 tile, dispatched without a
    /// split. Above 65535 groups on one axis, a block of more than 1048560 values (an image of 1024 x 1024 or more),
    /// the dispatch does not run: Unity logs only a warning ("Exceeded safe compute dispatch group count limit per
    /// dimension") and the output is wrong. <see cref="Apply"/> replaces each Transpose with
    /// <c>SplitDispatchTranspose</c>, which runs a copy of that kernel in several dispatches above the limit, and the
    /// Transpose of Inference Engine below it and on the CPU.
    /// </remarks>
    public static class LargeTranspose {

        /// <summary>
        /// Replaces each Transpose of <paramref name="model"/> with a layer that splits its GPU dispatch. Apply it
        /// before a worker is created, and after <see cref="FusedElementwise"/>, which fuses only Inference Engine's
        /// Transpose. Do not save the model with <c>ModelWriter</c>.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public static int Apply(Model model) {
            int count = 0;
            for (int i = 0; i < model.layers.Count; i++) {
                if (model.layers[i] is Unity.InferenceEngine.Layers.Transpose transpose) {
                    model.layers[i] = new Unity.InferenceEngine.Layers.SplitDispatchTranspose(transpose.permutations) {
                        inputs = transpose.inputs,
                        outputs = transpose.outputs,
                    };
                    count++;
                }
            }
            return count;
        }
    }
}

// In the namespace of the Inference Engine layers, as the layers of Fused.cs: the source generator of Inference Engine
// then adds the layer to the graph (FunctionalLayer). Do not save models with it.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// The Transpose layer of Inference Engine, with the GPU dispatch of its 2D path split when it would exceed 65535
    /// thread groups on one axis (see <see cref="Doji.AI.LargeTranspose"/>). Otherwise, it runs Transpose unchanged.
    /// </summary>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input" })]
    [Outputs(names = new[] { "output" })]
    partial class SplitDispatchTranspose : Layer {

        public int[] permutations;

        private const int Block = 16;
        private const int MaxGroups = 65535;

        private static ComputeFunction s_Function;
        private static readonly int XID = Shader.PropertyToID("Xptr"), OID = Shader.PropertyToID("Optr"),
            WidthID = Shader.PropertyToID("X_width"), HeightID = Shader.PropertyToID("X_height"),
            OffsetID = Shader.PropertyToID("GroupOffset");

        internal static PartialTensor InferPartial(PartialTensor input, int[] permutations) {
            return Transpose.InferPartial(input, permutations);
        }

        internal override void Execute(ExecutionContext ctx) {
            var X = ctx.storage.GetTensor(inputs[0]);
            var shape = permutations == null ? X.shape.Transpose() : X.shape.Transpose(permutations);
            var O = ctx.storage.AllocateTensorAndStore(outputs[0], shape, X.dataType, ctx.backend.backendType);
            if (O.shape.HasZeroDims()) {
                return;
            }
            // As Transpose.Execute of Inference Engine; no permutations reverses the axes.
            int[] perm = permutations;
            if (perm == null) {
                perm = new int[X.shape.rank];
                for (int i = 0; i < perm.Length; i++) {
                    perm[i] = perm.Length - 1 - i;
                }
            }
            if (ctx.backend is GPUComputeBackend gpu &&
                ShapeInference.IsTranspose2D(X.shape, perm, out int height, out int width) &&
                width > 1 && height > 1 && Math.Max(width, height) > MaxGroups * Block) {
                Transpose2D(gpu, X, O, width, height);
            } else {
                ctx.backend.Transpose(X, O, perm);
            }
        }

        /// <summary>Inference Engine's Transpose2D of a (height, width) block, in dispatches of at most 65535 groups per axis.</summary>
        private static void Transpose2D(GPUComputeBackend gpu, Tensor X, Tensor O, int width, int height) {
            s_Function ??= new ComputeFunction(Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.LargeTranspose"), "Transpose2D");
            var fn = s_Function;
            var cb = gpu.GetCommandBuffer();
            cb.SetComputeIntParam(fn.shader, WidthID, width);
            cb.SetComputeIntParam(fn.shader, HeightID, height);
            cb.SetTensorAsBuffer(fn, XID, Pin(X));
            cb.SetTensorAsBuffer(fn, OID, Pin(O));
            int groupsX = (width + Block - 1) / Block, groupsY = (height + Block - 1) / Block;
            for (int y = 0; y < groupsY; y += MaxGroups) {
                for (int x = 0; x < groupsX; x += MaxGroups) {
                    int nx = Math.Min(MaxGroups, groupsX - x), ny = Math.Min(MaxGroups, groupsY - y);
                    cb.SetComputeIntParams(fn.shader, OffsetID, x, y);
                    cb.Dispatch(fn, nx * Block, ny * Block, 1);
                }
            }
        }
    }
}
