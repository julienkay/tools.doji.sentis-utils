using System;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Rendering;
using static Unity.InferenceEngine.ComputeTensorData;

namespace Doji.AI {

    /// <summary>
    /// Runs the 1D and 2D Conv layers with 1 to 4 output channels with a GPU kernel made for them.
    /// </summary>
    /// <remarks>
    /// On the GPU, a thread group of Inference Engine's Conv computes 64 output channels. A Conv with 3 output channels,
    /// such as the last Conv of a VAE decoder or of an upscaler, throws away most of that work, and can take as long as
    /// a Conv with many more output channels. <see cref="Apply"/> replaces each Conv with at most 4 output channels and
    /// one group with <c>NarrowConv</c>. On the GPU it computes all output channels of a position in one thread. It
    /// has no dispatch limit at large sizes. On the CPU, and for a large kernel, stride or dilation, it runs
    /// Inference Engine's Conv.
    /// </remarks>
    public static class NarrowConv {

        /// <summary>The most output channels of a Conv that <see cref="Apply"/> replaces.</summary>
        public const int MaxOutputChannels = 4;

        /// <summary>
        /// Replaces each 1D and 2D Conv of <paramref name="model"/> with 1 to 4 output channels and one group with a
        /// layer that runs a GPU kernel made for them. The Conv layers that <see cref="LargeConv.Apply"/> replaced count
        /// too. Apply it before a worker is created. Do not save the model with <c>ModelWriter</c>.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public static int Apply(Model model) {
            int count = 0;
            for (int i = 0; i < model.layers.Count; i++) {
                switch (model.layers[i]) {
                    case Unity.InferenceEngine.Layers.Conv conv when Fits(model, conv.inputs, conv.group, conv.kernelShape):
                        model.layers[i] = new Unity.InferenceEngine.Layers.NarrowConv(conv.autoPad, conv.dilations,
                            conv.group, conv.pads, conv.strides, conv.kernelShape, conv.fusedActivation) {
                            inputs = conv.inputs,
                            outputs = conv.outputs,
                        };
                        count++;
                        break;
                    case Unity.InferenceEngine.Layers.SplitDispatchConv conv when Fits(model, conv.inputs, conv.group, conv.kernelShape):
                        model.layers[i] = new Unity.InferenceEngine.Layers.NarrowConv(conv.autoPad, conv.dilations,
                            conv.group, conv.pads, conv.strides, conv.kernelShape, conv.fusedActivation) {
                            inputs = conv.inputs,
                            outputs = conv.outputs,
                        };
                        count++;
                        break;
                }
            }
            return count;
        }

        /// <summary>Whether the weights are a constant of rank 3 or 4 with at most 4 output channels, and one group.</summary>
        private static bool Fits(Model model, int[] inputs, int group, int[] kernelShape) {
            if (group != 1 || inputs.Length < 2) {
                return false;
            }
            var shape = ConstantShape(model, inputs[1], 4);
            return shape.HasValue && (shape.Value.rank == 3 || shape.Value.rank == 4) && shape.Value[0] <= MaxOutputChannels;
        }

        /// <summary>The shape of the constant at <paramref name="index"/>, or behind a few Cast layers; null if it is not a constant.</summary>
        private static TensorShape? ConstantShape(Model model, int index, int depth) {
            foreach (var constant in model.constants) {
                if (constant.index == index) {
                    return constant.shape;
                }
            }
            if (depth == 0) {
                return null;
            }
            foreach (var layer in model.layers) {
                if (layer is Unity.InferenceEngine.Layers.Cast && layer.outputs.Length > 0 && layer.outputs[0] == index) {
                    return ConstantShape(model, layer.inputs[0], depth - 1);
                }
            }
            return null;
        }
    }
}

// In the namespace of the Inference Engine layers, as the layers of Fused.cs: the source generator of Inference Engine
// then adds the layer to the graph (FunctionalLayer). Do not save models with it.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// The Conv layer of Inference Engine, with a GPU kernel for 1D and 2D Conv with 1 to 4 output channels and one
    /// group (see <see cref="Doji.AI.NarrowConv"/>).
    /// </summary>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "X", "W", "B" })]
    [Outputs(names = new[] { "output" })]
    partial class NarrowConv : Layer {

        public AutoPad autoPad;
        public int[] dilations;
        public int group;
        public int[] pads;
        public int[] strides;
        public int[] kernelShape;
        public FusableActivation fusedActivation;

        /// <summary>The groupshared floats of the kernel for the input tiles and for the float4 weights.</summary>
        private const int TileValues = 5120, MaxWeights = 256;

        private static ComputeFunction s_Fn2D, s_Fn1D;
        private static LocalKeyword s_UseBias;
        private static readonly int XID = Shader.PropertyToID("Xptr"), WID = Shader.PropertyToID("Wptr"),
            BID = Shader.PropertyToID("Bptr"), OID = Shader.PropertyToID("Optr"),
            InChannelsID = Shader.PropertyToID("InChannels"), InHeightID = Shader.PropertyToID("InHeight"),
            InWidthID = Shader.PropertyToID("InWidth"), OutChannelsID = Shader.PropertyToID("OutChannels"),
            OutHeightID = Shader.PropertyToID("OutHeight"), OutWidthID = Shader.PropertyToID("OutWidth"),
            KernelHeightID = Shader.PropertyToID("KernelHeight"), KernelWidthID = Shader.PropertyToID("KernelWidth"),
            StrideYID = Shader.PropertyToID("StrideY"), StrideXID = Shader.PropertyToID("StrideX"),
            PadYID = Shader.PropertyToID("PadY"), PadXID = Shader.PropertyToID("PadX"),
            DilationYID = Shader.PropertyToID("DilationY"), DilationXID = Shader.PropertyToID("DilationX"),
            ChunkChannelsID = Shader.PropertyToID("ChunkChannels"), TileHeightID = Shader.PropertyToID("TileHeight"),
            TileWidthID = Shader.PropertyToID("TileWidth"), MinValueID = Shader.PropertyToID("MinValue");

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

            // The thread group: 16 x 16 threads of 4 positions in 2D, 256 threads of 4 positions in 1D.
            bool twoD = numSpatialDims == 2;
            int threadsX = twoD ? 16 : 256, threadsY = twoD ? 16 : 1;
            int inHeight = twoD ? X.shape[2] : 1, inWidth = X.shape[-1];
            int outHeight = twoD ? O.shape[2] : 1, outWidth = O.shape[-1];
            int kernelHeight = twoD ? W.shape[2] : 1, kernelWidth = W.shape[-1];
            int strideY = twoD ? stridesSpan[0] : 1, strideX = stridesSpan[numSpatialDims - 1];
            int dilationY = twoD ? dilationsSpan[0] : 1, dilationX = dilationsSpan[numSpatialDims - 1];
            long tileHeight = (threadsY - 1L) * strideY + (kernelHeight - 1L) * dilationY + 1;
            long tileWidth = (4L * threadsX - 1) * strideX + (kernelWidth - 1L) * dilationX + 1;
            long chunk = Math.Min(X.shape[1], Math.Min(TileValues / (tileHeight * tileWidth), MaxWeights / (kernelHeight * kernelWidth)));
            bool fits = group == 1 && numSpatialDims <= 2 && O.shape[1] <= Doji.AI.NarrowConv.MaxOutputChannels && chunk >= 1
                && O.shape[0] <= LargeConvKernels.MaxGroups;
            if (ctx.backend is not GPUComputeBackend gpu || !fits) {
                if (ctx.backend is GPUComputeBackend largeGpu && LargeConvKernels.ExceedsDispatchLimit(O.shape)) {
                    LargeConvKernels.Conv(largeGpu, X, W, B, O, group, stridesSpan, padsSpan, dilationsSpan, fusedActivation);
                } else {
                    ctx.backend.Conv(X, W, B, O, group, stridesSpan, padsSpan, dilationsSpan, fusedActivation);
                }
                return;
            }

            if (s_Fn2D == null) {
                var shader = Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.NarrowConv");
                s_Fn2D = new ComputeFunction(shader, "NarrowConv2D");
                s_Fn1D = new ComputeFunction(shader, "NarrowConv1D");
                s_UseBias = new LocalKeyword(shader, "USEBIAS");
            }
            var fn = twoD ? s_Fn2D : s_Fn1D;
            var cb = gpu.GetCommandBuffer();
            cb.SetTensorAsBuffer(fn, XID, Pin(X));
            cb.SetTensorAsBuffer(fn, WID, Pin(W));
            cb.SetKeyword(fn.shader, s_UseBias, B != null);
            if (B != null) {
                cb.SetTensorAsBuffer(fn, BID, Pin(B));
            }
            cb.SetTensorAsBuffer(fn, OID, Pin(O));
            cb.SetComputeIntParam(fn.shader, InChannelsID, X.shape[1]);
            cb.SetComputeIntParam(fn.shader, InHeightID, inHeight);
            cb.SetComputeIntParam(fn.shader, InWidthID, inWidth);
            cb.SetComputeIntParam(fn.shader, OutChannelsID, O.shape[1]);
            cb.SetComputeIntParam(fn.shader, OutHeightID, outHeight);
            cb.SetComputeIntParam(fn.shader, OutWidthID, outWidth);
            cb.SetComputeIntParam(fn.shader, KernelHeightID, kernelHeight);
            cb.SetComputeIntParam(fn.shader, KernelWidthID, kernelWidth);
            cb.SetComputeIntParam(fn.shader, StrideYID, strideY);
            cb.SetComputeIntParam(fn.shader, StrideXID, strideX);
            cb.SetComputeIntParam(fn.shader, PadYID, twoD ? padsSpan[0] : 0);
            cb.SetComputeIntParam(fn.shader, PadXID, padsSpan[numSpatialDims - 1]);
            cb.SetComputeIntParam(fn.shader, DilationYID, dilationY);
            cb.SetComputeIntParam(fn.shader, DilationXID, dilationX);
            cb.SetComputeIntParam(fn.shader, TileHeightID, (int)tileHeight);
            cb.SetComputeIntParam(fn.shader, TileWidthID, (int)tileWidth);
            cb.SetComputeIntParam(fn.shader, ChunkChannelsID, (int)chunk);
            cb.SetComputeFloatParam(fn.shader, MinValueID, fusedActivation == FusableActivation.Relu ? 0f : float.MinValue);

            int groupsX = ComputeHelper.IDivC(outWidth, 4 * threadsX);
            int groupsY = ComputeHelper.IDivC(outHeight, threadsY);
            if (groupsX > LargeConvKernels.MaxGroups || groupsY > LargeConvKernels.MaxGroups) {
                throw new NotSupportedException($"NarrowConv: an output of {outHeight} x {outWidth} is above the GPU dispatch limit.");
            }
            cb.Dispatch(fn, groupsX * threadsX, groupsY * threadsY, O.shape[0]);
        }
    }
}
