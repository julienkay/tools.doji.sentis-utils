using System;
using Unity.InferenceEngine;

namespace Doji.AI {

    /// <summary>
    /// Lets the convolutions of a model run on the GPU at any output size.
    /// </summary>
    /// <remarks>
    /// On the GPU, Inference Engine dispatches a Conv with one thread group per 64 output positions on one axis
    /// (16 threads of 4 positions). A dispatch has at most 65535 groups per axis, so a Conv with more than 4194240
    /// output positions (2048 x 2048 in 2D) does not run: Unity logs "Thread group count is above the maximum allowed
    /// limit" and the output is wrong. The last convolutions of a VAE decoder or an upscaler reach
    /// that size. <see cref="Apply"/> replaces each Conv with <c>BandedConv</c>, which runs the Conv of Inference
    /// Engine in bands of output rows when the output is above the limit, and runs it unchanged below.
    /// </remarks>
    public static class LargeConv {

        /// <summary>
        /// Replaces each Conv of <paramref name="model"/> with <c>BandedConv</c>. Apply it
        /// before a worker is created. Do not save the model with <c>ModelWriter</c>.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public static int Apply(Model model) {
            int count = 0;
            for (int i = 0; i < model.layers.Count; i++) {
                if (model.layers[i] is Unity.InferenceEngine.Layers.Conv conv) {
                    model.layers[i] = new Unity.InferenceEngine.Layers.BandedConv(conv.autoPad, conv.dilations, conv.group,
                        conv.pads, conv.strides, conv.kernelShape, conv.fusedActivation) {
                        inputs = conv.inputs,
                        outputs = conv.outputs,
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
    /// The Conv layer of Inference Engine, run in bands of output rows when its GPU dispatch would exceed 65535
    /// thread groups on one axis.
    /// </summary>
    /// <remarks>
    /// Each band slices the input rows it reads (with the rows of its kernel above and below), runs the Conv of
    /// Inference Engine on them with the padding of that band, and copies its rows into the output. The bands split
    /// the first spatial axis: rows in 2D, depth in 3D, the length in 1D. Below the limit, on the CPU, and for a
    /// depthwise Conv (dispatched per row, not per output position), it runs Conv unchanged.
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "X", "W", "B" })]
    [Outputs(names = new[] { "output" })]
    partial class BandedConv : Layer {

        public AutoPad autoPad;
        public int[] dilations;
        public int group;
        public int[] pads;
        public int[] strides;
        public int[] kernelShape;
        public FusableActivation fusedActivation;

        /// <summary>The most output positions per batch and channel of one Conv dispatch: 65535 groups of 64.</summary>
        internal const int MaxPositions = 65535 * 64;

        /// <summary>The most values of one band copy (<c>MemCopyStride</c>): 65535 groups of 1024.</summary>
        internal const int MaxCopyValues = 65535 * 1024;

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
            int rows = O.shape[2];
            int rowLength = O.shape.Length(3);
            if (ctx.backend is not GPUComputeBackend || depthwise || (long)rows * rowLength <= MaxPositions) {
                ctx.backend.Conv(X, W, B, O, group, stridesSpan, padsSpan, dilationsSpan, fusedActivation);
                return;
            }

            long bandValues = (long)O.shape[0] * O.shape[1] * rowLength;
            int maxRows = (int)Math.Min(MaxPositions / rowLength, MaxCopyValues / bandValues);
            if (maxRows < 1) {
                throw new NotSupportedException($"BandedConv: one row of the output {O.shape} is above the GPU dispatch limit, so it cannot be split into bands of rows.");
            }
            int bands = (rows + maxRows - 1) / maxRows;
            int bandRows = (rows + bands - 1) / bands;

            int stride = stridesSpan[0];
            int padBegin = padsSpan[0];
            int kernelExtent = (W.shape[2] - 1) * dilationsSpan[0] + 1;
            int inputRows = X.shape[2];
            Span<int> bandPads = stackalloc int[2 * numSpatialDims];
            padsSpan.CopyTo(bandPads);
            Span<int> starts = stackalloc int[1];
            Span<int> axes = stackalloc int[] { 2 };
            Span<int> steps = stackalloc int[] { 1 };

            for (int first = 0; first < rows; first += bandRows) {
                int count = Math.Min(bandRows, rows - first);
                // The input rows the output rows [first, first + count) read, before padding.
                int begin = first * stride - padBegin;
                int end = (first + count - 1) * stride - padBegin + kernelExtent;
                int sliceBegin = Math.Max(begin, 0);
                int sliceEnd = Math.Min(end, inputRows);
                bandPads[0] = sliceBegin - begin;
                bandPads[numSpatialDims] = end - sliceEnd;

                var shapeX = X.shape;
                shapeX[2] = sliceEnd - sliceBegin;
                var shapeBand = O.shape;
                shapeBand[2] = count;
                var bandX = ctx.storage.AllocateTensor(shapeX, DataType.Float, ctx.backend.backendType) as Tensor<float>;
                var bandO = ctx.storage.AllocateTensor(shapeBand, DataType.Float, ctx.backend.backendType) as Tensor<float>;
                starts[0] = sliceBegin;
                ctx.backend.Slice(X, bandX, starts, axes, steps);
                ctx.backend.Conv(bandX, W, B, bandO, group, stridesSpan, bandPads, dilationsSpan, fusedActivation);
                ctx.backend.SliceSet(bandO, O, 2, first, 1);
                ctx.storage.Dispose(bandX);
                ctx.storage.Dispose(bandO);
            }
        }
    }
}
