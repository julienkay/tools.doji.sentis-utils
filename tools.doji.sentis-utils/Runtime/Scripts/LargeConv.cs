using System;
using Unity.InferenceEngine;

namespace Doji.AI {

    /// <summary>
    /// Lets the Conv and ConvTranspose layers of a model run on the GPU at any output size.
    /// </summary>
    /// <remarks>
    /// On the GPU, Inference Engine dispatches a Conv or ConvTranspose with one thread group per 64 output positions on
    /// one axis (16 threads of 4 positions). A dispatch has at most 65535 groups per axis, so a layer with more than
    /// 4194240 output positions (2048 x 2048 in 2D) does not run: Unity logs "Thread group count is above the maximum
    /// allowed limit" and the output is wrong. The last convolutions of a VAE decoder or an upscaler reach that size.
    /// <see cref="Apply"/> replaces each Conv with <c>SplitDispatchConv</c> and each ConvTranspose with
    /// <c>SplitDispatchConvTranspose</c>. Above the limit, they run copies of Inference Engine's kernels that take a
    /// thread group offset, in several dispatches. Below it, they run the layer of Inference Engine unchanged.
    /// </remarks>
    public static class LargeConv {

        /// <summary>
        /// Replaces each Conv and ConvTranspose of <paramref name="model"/> with a layer that splits its GPU dispatch.
        /// Apply it before a worker is created. Do not save the model with <c>ModelWriter</c>.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public static int Apply(Model model) {
            int count = 0;
            for (int i = 0; i < model.layers.Count; i++) {
                switch (model.layers[i]) {
                    case Unity.InferenceEngine.Layers.Conv conv:
                        model.layers[i] = new Unity.InferenceEngine.Layers.SplitDispatchConv(conv.autoPad, conv.dilations,
                            conv.group, conv.pads, conv.strides, conv.kernelShape, conv.fusedActivation) {
                            inputs = conv.inputs,
                            outputs = conv.outputs,
                        };
                        count++;
                        break;
                    case Unity.InferenceEngine.Layers.ConvTranspose convTranspose:
                        model.layers[i] = new Unity.InferenceEngine.Layers.SplitDispatchConvTranspose(convTranspose.autoPad,
                            convTranspose.dilations, convTranspose.group, convTranspose.outputPadding, convTranspose.pads,
                            convTranspose.strides, convTranspose.kernelShape, convTranspose.fusedActivation) {
                            inputs = convTranspose.inputs,
                            outputs = convTranspose.outputs,
                        };
                        count++;
                        break;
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
    /// The Conv layer of Inference Engine, with its GPU dispatch split when it would exceed 65535 thread groups on one
    /// axis (see <see cref="LargeConvKernels"/>).
    /// </summary>
    /// <remarks>
    /// Below the limit, on the CPU, and for a depthwise Conv (its own kernels, dispatched per row), it runs Conv
    /// unchanged.
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "X", "W", "B" })]
    [Outputs(names = new[] { "output" })]
    partial class SplitDispatchConv : Layer {

        public AutoPad autoPad;
        public int[] dilations;
        public int group;
        public int[] pads;
        public int[] strides;
        public int[] kernelShape;
        public FusableActivation fusedActivation;

        internal static PartialTensor InferPartial(PartialTensor X, PartialTensor W, PartialTensor B, AutoPad autoPad,
            int[] dilations, int group, int[] pads, int[] strides, int[] kernelShape, FusableActivation fusedActivation) {
            return Conv.InferPartial(X, W, B, autoPad, dilations, group, pads, strides, kernelShape, fusedActivation);
        }

        internal override void Execute(ExecutionContext ctx) {
            var X = ctx.storage.GetTensor(inputs[0]) as Tensor<float>;
            var W = ctx.storage.GetTensor(inputs[1]) as Tensor<float>;
            var B = ctx.storage.GetTensor(inputs[2]) as Tensor<float>;

            // As Conv.Execute of Inference Engine.
            int numSpatialDims = X.shape.rank - 2;
            Logger.AssertIsTrue(numSpatialDims <= 3, "RankError: incorrect number of spatial dimensions in Conv, expecting at most {0}, got {1}", 3, numSpatialDims);
            var stridesSpan = strides.AsSpan(0, numSpatialDims);
            var padsSpan = pads.AsSpan(0, 2 * numSpatialDims);
            var dilationsSpan = dilations.AsSpan(0, numSpatialDims);
            ShapeInference.UpdatePadForConvAutoPadding(X.shape, W.shape, stridesSpan, dilationsSpan, autoPad, padsSpan);
            var shapeO = ShapeInference.Conv(X.shape, W.shape, group, stridesSpan, padsSpan, dilationsSpan);

            var O = ctx.storage.AllocateTensorAndStore(outputs[0], shapeO, DataType.Float, ctx.backend.backendType) as Tensor<float>;
            if (O.shape.HasZeroDims()) {
                return;
            }

            bool depthwise = X.shape.rank == 4 && W.shape[0] == group && W.shape[1] == 1;
            if (ctx.backend is GPUComputeBackend gpu && !depthwise && LargeConvKernels.ExceedsDispatchLimit(O.shape)) {
                LargeConvKernels.Conv(gpu, X, W, B, O, group, stridesSpan, padsSpan, dilationsSpan, fusedActivation);
            } else {
                ctx.backend.Conv(X, W, B, O, group, stridesSpan, padsSpan, dilationsSpan, fusedActivation);
            }
        }
    }

    /// <summary>
    /// The ConvTranspose layer of Inference Engine, with its GPU dispatch split when it would exceed 65535 thread
    /// groups on one axis (see <see cref="LargeConvKernels"/>). Below the limit and on the CPU, it runs ConvTranspose
    /// unchanged.
    /// </summary>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input", "kernel", "bias" })]
    [Outputs(names = new[] { "output" })]
    partial class SplitDispatchConvTranspose : Layer {

        public AutoPad autoPad;
        public int[] dilations;
        public int group;
        public int[] outputPadding;
        public int[] pads;
        public int[] strides;
        public int[] kernelShape;
        public FusableActivation fusedActivation;

        internal static PartialTensor InferPartial(PartialTensor X, PartialTensor W, PartialTensor B, AutoPad autoPad,
            int[] dilations, int group, int[] outputPadding, int[] pads, int[] strides, int[] kernelShape, FusableActivation fusedActivation) {
            return ConvTranspose.InferPartial(X, W, B, autoPad, dilations, group, outputPadding, pads, strides, kernelShape, fusedActivation);
        }

        internal override void Execute(ExecutionContext ctx) {
            var X = ctx.storage.GetTensor(inputs[0]) as Tensor<float>;
            var W = ctx.storage.GetTensor(inputs[1]) as Tensor<float>;
            var B = ctx.storage.GetTensor(inputs[2]) as Tensor<float>;

            // As ConvTranspose.Execute of Inference Engine.
            int numSpatialDims = X.shape.rank - 2;
            var stridesSpan = strides.AsSpan(0, numSpatialDims);
            var padsSpan = pads.AsSpan(0, 2 * numSpatialDims);
            var dilationsSpan = dilations.AsSpan(0, numSpatialDims);
            var outputPaddingSpan = outputPadding.AsSpan(0, numSpatialDims);
            ShapeInference.UpdatePadForConvTransAutoPadding(X.shape, W.shape, stridesSpan, dilationsSpan, autoPad, outputPaddingSpan, padsSpan);
            var shapeO = ShapeInference.ConvTranspose(X.shape, W.shape, group, stridesSpan, padsSpan, dilationsSpan, outputPaddingSpan);
            var O = ctx.storage.AllocateTensorAndStore(outputs[0], shapeO, DataType.Float, ctx.backend.backendType) as Tensor<float>;
            if (O.shape.HasZeroDims()) {
                return;
            }

            if (ctx.backend is GPUComputeBackend gpu && LargeConvKernels.ExceedsDispatchLimit(O.shape)) {
                LargeConvKernels.ConvTranspose(gpu, X, W, B, O, group, stridesSpan, padsSpan, dilationsSpan, outputPaddingSpan, fusedActivation);
            } else {
                ctx.backend.ConvTranspose(X, W, B, O, group, stridesSpan, padsSpan, dilationsSpan, outputPaddingSpan, fusedActivation);
            }
        }
    }
}
