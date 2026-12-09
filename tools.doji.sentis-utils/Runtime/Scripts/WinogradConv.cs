using System;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Rendering;
using static Unity.InferenceEngine.ComputeTensorData;

namespace Doji.AI {

    /// <summary>
    /// Runs the 3 x 3 Conv layers with stride 1 as Winograd F(4 x 4, 3 x 3) on the GPU.
    /// </summary>
    /// <remarks>
    /// Winograd F(4 x 4, 3 x 3) computes a 3 x 3 Conv with 4 times fewer multiplications: it transforms the weights and
    /// tiles of 6 x 6 input values, multiplies them as 36 matrix products over the input channels, and transforms the
    /// products back to tiles of 4 x 4 output values. <see cref="Apply"/> replaces each 2D Conv with a 3 x 3 kernel,
    /// stride 1, dilation 1, one group and at least <see cref="MinChannels"/> input and output channels with
    /// <c>WinogradConv</c>. On the GPU it transforms the weights in each run (no copy of the weights is kept), and
    /// processes the tiles in chunks, so its temporary buffers stay small. On the CPU it runs Inference Engine's Conv.
    /// The output differs from Inference Engine's Conv by rounding: the transforms add a few float32 rounding steps.
    /// </remarks>
    public static class WinogradConv {

        /// <summary>The fewest input and output channels of a Conv that <see cref="Apply"/> replaces.</summary>
        public const int MinChannels = 32;

        /// <summary>
        /// The most bytes of the transformed input and of the products of one chunk of tiles. A larger chunk makes
        /// longer matrix products and fewer dispatches, and takes more GPU memory, which the worker keeps in its pool. Default 64 MiB.
        /// </summary>
        public static long ChunkBytes { get; set; } = 64L << 20;

        /// <summary>
        /// Replaces each 2D Conv of <paramref name="model"/> with a 3 x 3 kernel, stride 1, dilation 1, one group and
        /// at least <see cref="MinChannels"/> input and output channels with a layer that runs Winograd F(4 x 4, 3 x 3)
        /// on the GPU. The Conv layers that <see cref="LargeConv.Apply"/> replaced count too. Apply it before a worker
        /// is created. Do not save the model with <c>ModelWriter</c>.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public static int Apply(Model model) {
            int count = 0;
            for (int i = 0; i < model.layers.Count; i++) {
                switch (model.layers[i]) {
                    case Unity.InferenceEngine.Layers.Conv conv when Fits(model, conv.inputs, conv.group, conv.strides, conv.dilations):
                        model.layers[i] = new Unity.InferenceEngine.Layers.WinogradConv(conv.autoPad, conv.dilations,
                            conv.group, conv.pads, conv.strides, conv.kernelShape, conv.fusedActivation) {
                            inputs = conv.inputs,
                            outputs = conv.outputs,
                        };
                        count++;
                        break;
                    case Unity.InferenceEngine.Layers.SplitDispatchConv conv when Fits(model, conv.inputs, conv.group, conv.strides, conv.dilations):
                        model.layers[i] = new Unity.InferenceEngine.Layers.WinogradConv(conv.autoPad, conv.dilations,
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

        private static bool Fits(Model model, int[] inputs, int group, int[] strides, int[] dilations) {
            if (group != 1 || inputs.Length < 2 || !AllOnes(strides) || !AllOnes(dilations)) {
                return false;
            }
            var shape = NarrowConv.ConstantShape(model, inputs[1], 4);
            return shape.HasValue && shape.Value.rank == 4 && shape.Value[2] == 3 && shape.Value[3] == 3
                && shape.Value[0] >= MinChannels && shape.Value[1] >= MinChannels;
        }

        private static bool AllOnes(int[] values) {
            if (values == null) {
                return true;
            }
            foreach (int v in values) {
                if (v != 1) {
                    return false;
                }
            }
            return true;
        }
    }
}

// In the namespace of the Inference Engine layers, as the layers of Fused.cs: the source generator of Inference Engine
// then adds the layer to the graph (FunctionalLayer). Do not save models with it.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// The Conv layer of Inference Engine, run as Winograd F(4 x 4, 3 x 3) on the GPU for a 2D Conv with a 3 x 3
    /// kernel, stride 1, dilation 1 and one group (see <see cref="Doji.AI.WinogradConv"/>).
    /// </summary>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "X", "W", "B" })]
    [Outputs(names = new[] { "output" })]
    partial class WinogradConv : Layer {

        public AutoPad autoPad;
        public int[] dilations;
        public int group;
        public int[] pads;
        public int[] strides;
        public int[] kernelShape;
        public FusableActivation fusedActivation;

        private const int Threads = 64, MaxGroups = 65535, Coefficients = 36;

        /// <summary>Winograd needs at least one tile of 4 x 4 per 32 channels to be faster than Inference Engine's Conv.</summary>
        private const int TilesPerChannel = 32;
        /// <summary>With Unity's machine learning API: the fewest input and output channels, and tiles times channels.</summary>
        private const int MachineLearningMinChannels = 128, MachineLearningMinWork = 32768;

        private static ComputeFunction s_Weights, s_Input, s_Output;
        private static LocalKeyword s_UseBias;
        private static readonly int XID = Shader.PropertyToID("Xptr"), WID = Shader.PropertyToID("Wptr"),
            BID = Shader.PropertyToID("Bptr"), MID = Shader.PropertyToID("Mptr"), UID = Shader.PropertyToID("Uptr"),
            VID = Shader.PropertyToID("Vptr"), OID = Shader.PropertyToID("Optr"),
            InChannelsID = Shader.PropertyToID("InChannels"), OutChannelsID = Shader.PropertyToID("OutChannels"),
            InHeightID = Shader.PropertyToID("InHeight"), InWidthID = Shader.PropertyToID("InWidth"),
            OutHeightID = Shader.PropertyToID("OutHeight"), OutWidthID = Shader.PropertyToID("OutWidth"),
            PadYID = Shader.PropertyToID("PadY"), PadXID = Shader.PropertyToID("PadX"),
            TilesXID = Shader.PropertyToID("TilesX"), TilesPerImageID = Shader.PropertyToID("TilesPerImage"),
            TileCountID = Shader.PropertyToID("TileCount"), FirstTileID = Shader.PropertyToID("FirstTile"),
            TotalTilesID = Shader.PropertyToID("TotalTiles"), MinValueID = Shader.PropertyToID("MinValue");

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

            bool fits = numSpatialDims == 2 && group == 1 && W.shape[2] == 3 && W.shape[3] == 3
                && stridesSpan[0] == 1 && stridesSpan[1] == 1 && dilationsSpan[0] == 1 && dilationsSpan[1] == 1;
            if (ctx.backend is not GPUComputeBackend gpu || !fits) {
                if (ctx.backend is GPUComputeBackend largeGpu && LargeConvKernels.ExceedsDispatchLimit(O.shape)) {
                    LargeConvKernels.Conv(largeGpu, X, W, B, O, group, stridesSpan, padsSpan, dilationsSpan, fusedActivation);
                } else {
                    ctx.backend.Conv(X, W, B, O, group, stridesSpan, padsSpan, dilationsSpan, fusedActivation);
                }
                return;
            }

            if (s_Weights == null) {
                var shader = Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.WinogradConv");
                s_Weights = new ComputeFunction(shader, "WinogradWeights");
                s_Input = new ComputeFunction(shader, "WinogradInput");
                s_Output = new ComputeFunction(shader, "WinogradOutput");
                s_UseBias = new LocalKeyword(shader, "USEBIAS");
            }

            int inChannels = X.shape[1], outChannels = O.shape[1];
            int tilesY = ComputeHelper.IDivC(O.shape[2], 4), tilesX = ComputeHelper.IDivC(O.shape[3], 4);
            int tilesPerImage = tilesY * tilesX;
            int totalTiles = O.shape[0] * tilesPerImage;
            long bytesPerTile = (long)Coefficients * sizeof(float) * (inChannels + outChannels);
            int chunk = (int)Math.Min(totalTiles, Math.Max(Threads, Doji.AI.WinogradConv.ChunkBytes / bytesPerTile / Threads * Threads));
            // The weight transform in each run costs as much as the products of a few tiles per channel: with few tiles,
            // such as 1280 channels at 16 x 16, Inference Engine's Conv is faster.
            bool enoughTiles = (long)totalTiles * TilesPerChannel >= Math.Max(inChannels, outChannels);
            // Unity's machine learning API runs Inference Engine's Conv about twice as fast: Winograd is faster only with
            // at least 128 channels and enough tiles, such as 640 channels at 32 x 32. Above the dispatch limit, its
            // output is wrong.
            if (LargeConvKernels.UsesMachineLearningConv(ctx.backend, fusedActivation, dilationsSpan) && !LargeConvKernels.ExceedsDispatchLimit(O.shape)) {
                int channels = Math.Min(inChannels, outChannels);
                enoughTiles = channels >= MachineLearningMinChannels && (long)totalTiles * channels >= MachineLearningMinWork;
            }
            if (!enoughTiles || inChannels > MaxGroups || outChannels > MaxGroups || ComputeHelper.IDivC(chunk, Threads) > MaxGroups) {
                ctx.backend.Conv(X, W, B, O, group, stridesSpan, padsSpan, dilationsSpan, fusedActivation);
                return;
            }

            var cb = gpu.GetCommandBuffer();
            var shaderAll = s_Weights.shader;
            cb.SetComputeIntParam(shaderAll, InChannelsID, inChannels);
            cb.SetComputeIntParam(shaderAll, OutChannelsID, outChannels);
            cb.SetComputeIntParam(shaderAll, InHeightID, X.shape[2]);
            cb.SetComputeIntParam(shaderAll, InWidthID, X.shape[3]);
            cb.SetComputeIntParam(shaderAll, OutHeightID, O.shape[2]);
            cb.SetComputeIntParam(shaderAll, OutWidthID, O.shape[3]);
            cb.SetComputeIntParam(shaderAll, PadYID, padsSpan[0]);
            cb.SetComputeIntParam(shaderAll, PadXID, padsSpan[1]);
            cb.SetComputeIntParam(shaderAll, TilesXID, tilesX);
            cb.SetComputeIntParam(shaderAll, TilesPerImageID, tilesPerImage);
            cb.SetComputeIntParam(shaderAll, TotalTilesID, totalTiles);
            cb.SetComputeIntParam(shaderAll, TileCountID, chunk);
            cb.SetComputeFloatParam(shaderAll, MinValueID, fusedActivation == FusableActivation.Relu ? 0f : float.MinValue);

            // U = G g G^T, (36, output channels, input channels).
            var U = ctx.storage.AllocateTensor(new TensorShape(Coefficients, outChannels, inChannels), DataType.Float, BackendType.GPUCompute) as Tensor<float>;
            int pairs = outChannels * inChannels;
            int pairGroups = ComputeHelper.IDivC(pairs, Threads);
            int pairGroupsX = Math.Min(pairGroups, MaxGroups);
            cb.SetTensorAsBuffer(s_Weights, WID, Pin(W));
            cb.SetTensorAsBuffer(s_Weights, UID, Pin(U));
            cb.Dispatch(s_Weights, pairGroupsX * Threads, ComputeHelper.IDivC(pairGroups, pairGroupsX), 1);

            var V = ctx.storage.AllocateTensor(new TensorShape(Coefficients, inChannels, chunk), DataType.Float, BackendType.GPUCompute) as Tensor<float>;
            var M = ctx.storage.AllocateTensor(new TensorShape(Coefficients, outChannels, chunk), DataType.Float, BackendType.GPUCompute) as Tensor<float>;
            cb.SetKeyword(shaderAll, s_UseBias, B != null);
            for (int first = 0; first < totalTiles; first += chunk) {
                cb.SetComputeIntParam(shaderAll, FirstTileID, first);
                cb.SetTensorAsBuffer(s_Input, XID, Pin(X));
                cb.SetTensorAsBuffer(s_Input, VID, Pin(V));
                cb.Dispatch(s_Input, ComputeHelper.IDivC(chunk, Threads) * Threads, inChannels, 1);

                // The 36 products as one batch of the copied 1 x 1 Conv kernel of Inference Engine: as fast as its Conv,
                // about twice as fast as its batched MatMul at these sizes.
                LargeConvKernels.BatchedMatMul(gpu, V, U, M, Coefficients, inChannels, outChannels, chunk);

                cb = gpu.GetCommandBuffer();
                cb.SetComputeIntParam(shaderAll, FirstTileID, first);
                cb.SetTensorAsBuffer(s_Output, MID, Pin(M));
                if (B != null) {
                    cb.SetTensorAsBuffer(s_Output, BID, Pin(B));
                }
                cb.SetTensorAsBuffer(s_Output, OID, Pin(O));
                cb.Dispatch(s_Output, ComputeHelper.IDivC(chunk, Threads) * Threads, outChannels, 1);
            }
            ctx.storage.Dispose(U);
            ctx.storage.Dispose(V);
            ctx.storage.Dispose(M);
        }
    }
}
