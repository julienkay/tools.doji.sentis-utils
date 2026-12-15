using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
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
    /// <c>WinogradConv</c>. On the GPU it transforms the weights in each run (no copy of the weights is kept), unless
    /// <see cref="CacheTransformedWeights"/> gave it a cache, and processes the tiles in chunks, so its temporary buffers
    /// stay small. On the CPU it runs Inference Engine's Conv.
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

        /// <summary>
        /// Gives the <c>WinogradConv</c> layers of <paramref name="model"/> whose weights are a constant a cache of their
        /// transformed weights, in model order, as long as the total stays within <paramref name="budgetBytes"/>. A
        /// cached layer transforms its weights in its first run on the GPU and keeps them in the worker's storage until
        /// the worker is disposed. The transformed weights of a Conv with I input and O output channels take
        /// 36 x O x I floats: 4 times the weights, kept in addition to them.
        /// </summary>
        /// <returns>The bytes of GPU memory that the cached layers take.</returns>
        public static long CacheTransformedWeights(Model model, long budgetBytes) {
            var constants = new Dictionary<int, TensorShape>();
            foreach (var c in model.constants) {
                constants[c.index] = c.shape;
            }
            int next = HalfPrecision.NextIndex(model);
            long total = 0;
            foreach (var layer in model.layers) {
                if (layer is not Unity.InferenceEngine.Layers.WinogradConv winograd || winograd.transformedWeights >= 0
                    || !constants.TryGetValue(winograd.inputs[1], out var shape) || shape.rank != 4) {
                    continue;
                }
                long inChannels = shape[1];
                if (winograd.inputs.Length > 4 && winograd.inputs[4] >= 0) {
                    if (!constants.TryGetValue(winograd.inputs[4], out var second)) {
                        continue;
                    }
                    inChannels += second[1];
                }
                long bytes = 36L * shape[0] * inChannels * sizeof(float);
                if (total + bytes > budgetBytes) {
                    continue;
                }
                winograd.transformedWeights = next++;
                total += bytes;
            }
            return total;
        }

        /// <summary>
        /// Folds each reflect Pad of the height and width whose only readers are <c>WinogradConv</c> layers without
        /// padding of their own into those layers: they read the Pad's input and reflect the coordinates in their input
        /// transform, so the padded tensor is never written. Apply it after <see cref="Apply"/>.
        /// </summary>
        /// <returns>The number of Pad layers removed.</returns>
        public static int FuseReflectPadding(Model model) {
            var readers = new Dictionary<int, List<Layer>>();
            foreach (var layer in model.layers) {
                foreach (int input in layer.inputs) {
                    if (input >= 0) {
                        if (!readers.TryGetValue(input, out var list)) {
                            readers[input] = list = new List<Layer>();
                        }
                        list.Add(layer);
                    }
                }
            }
            var outputs = new HashSet<int>();
            foreach (var output in model.outputs) {
                outputs.Add(output.index);
            }
            var removed = new HashSet<Layer>();
            foreach (var layer in model.layers) {
                if (layer is not Unity.InferenceEngine.Layers.Pad pad || pad.padMode != Unity.InferenceEngine.Layers.PadMode.Reflect
                    || outputs.Contains(pad.outputs[0]) || !readers.TryGetValue(pad.outputs[0], out var padReaders)
                    || !SpatialPads(model, pad, out int[] spatial)) {
                    continue;
                }
                bool all = true;
                foreach (var reader in padReaders) {
                    all &= reader is Unity.InferenceEngine.Layers.WinogradConv w && w.inputs[0] == pad.outputs[0] && !w.reflect
                        && w.autoPad == Unity.InferenceEngine.Layers.AutoPad.NotSet && AllZeros(w.pads)
                        && System.Array.IndexOf(w.inputs, pad.outputs[0], 1) < 0;
                }
                if (!all) {
                    continue;
                }
                foreach (var reader in padReaders) {
                    var w = (Unity.InferenceEngine.Layers.WinogradConv)reader;
                    w.inputs[0] = pad.inputs[0];
                    w.pads = (int[])spatial.Clone();
                    w.reflect = true;
                }
                removed.Add(pad);
            }
            model.layers.RemoveAll(removed.Contains);
            return removed.Count;
        }

        /// <summary>
        /// Folds the Adds that read a <c>WinogradConv</c> into it: the sum of two <c>WinogradConv</c> layers over
        /// different inputs becomes one layer whose matrix products run over the input channels of both (their weights
        /// side by side), and the sum of a <c>WinogradConv</c> and another tensor of the same shape becomes a layer that
        /// adds that tensor in its output transform. Each folded convolution must have no activation, and its output no
        /// other reader. Apply it after <see cref="Apply"/> and <see cref="FuseReflectPadding"/>, and before
        /// <see cref="CacheTransformedWeights"/>.
        /// </summary>
        /// <returns>The number of Add layers removed.</returns>
        public static int FuseOutputs(Model model) {
            var sizes = new Doji.AI.Fusion.TensorSizes(model, null);
            var constants = new Dictionary<int, Constant>();
            foreach (var c in model.constants) {
                constants[c.index] = c;
            }
            var readers = new Dictionary<int, int>();
            foreach (var layer in model.layers) {
                foreach (int input in layer.inputs) {
                    if (input >= 0) {
                        readers[input] = readers.TryGetValue(input, out int n) ? n + 1 : 1;
                    }
                }
            }
            foreach (var output in model.outputs) {
                readers[output.index] = readers.TryGetValue(output.index, out int n) ? n + 2 : 2;
            }
            var producers = new Dictionary<int, Layer>();
            foreach (var layer in model.layers) {
                foreach (int output in layer.outputs) {
                    producers[output] = layer;
                }
            }
            Unity.InferenceEngine.Layers.WinogradConv Single(int tensor) =>
                producers.TryGetValue(tensor, out var l) && l is Unity.InferenceEngine.Layers.WinogradConv w
                && readers.TryGetValue(tensor, out int n) && n == 1 && w.fusedActivation == Unity.InferenceEngine.Layers.FusableActivation.None
                && w.inputs.Length <= 3 && w.transformedWeights < 0 && constants.ContainsKey(w.inputs[1]) ? w : null;
            int Bias(Unity.InferenceEngine.Layers.WinogradConv w) => w.inputs.Length > 2 ? w.inputs[2] : -1;
            // Summing two biases reads them: they must be float constants in memory.
            bool InMemory(int index) => constants.TryGetValue(index, out var c) && c.dataType == DataType.Float && c.array.Array != null;
            int next = HalfPrecision.NextIndex(model);
            var removed = new HashSet<Layer>();
            int count = 0;
            for (int i = 0; i < model.layers.Count; i++) {
                if (model.layers[i] is not Unity.InferenceEngine.Layers.Add add || add.inputs.Length != 2) {
                    continue;
                }
                var a = Single(add.inputs[0]);
                var b = add.inputs[1] == add.inputs[0] ? null : Single(add.inputs[1]);
                // The folded layer infers the shape of its first convolution: a broadcast must not be known to change it.
                if (a != null && !sizes.KeepsShape(add.inputs[0], add.inputs[1])) {
                    a = null;
                }
                if (b != null && !sizes.KeepsShape(add.inputs[1], add.inputs[0])) {
                    b = null;
                }
                if (a == null && b == null) {
                    continue;
                }
                if (a != null && b != null && a.reflect == b.reflect && a.autoPad == Unity.InferenceEngine.Layers.AutoPad.NotSet && Same(a.pads, b.pads) && a.autoPad == b.autoPad
                    && constants[a.inputs[1]].shape[0] == constants[b.inputs[1]].shape[0]
                    && (Bias(a) < 0 || InMemory(Bias(a))) && (Bias(b) < 0 || InMemory(Bias(b)))) {
                    int bias = -1;
                    if (Bias(a) >= 0 || Bias(b) >= 0) {
                        int channels = constants[a.inputs[1]].shape[0];
                        var sum = new float[channels];
                        foreach (int index in new[] { Bias(a), Bias(b) }) {
                            if (index >= 0) {
                                var values = constants[index].AsSpan<float>();
                                for (int c = 0; c < channels; c++) {
                                    sum[c] += values[c];
                                }
                            }
                        }
                        bias = next++;
                        model.constants.Add(new Constant(bias, new TensorShape(channels), sum));
                    }
                    model.layers[i] = new Unity.InferenceEngine.Layers.WinogradConv(a.autoPad, a.dilations, a.group, a.pads,
                        a.strides, a.kernelShape, a.fusedActivation) {
                        inputs = new[] { a.inputs[0], a.inputs[1], bias, b.inputs[0], b.inputs[1], -1 },
                        outputs = add.outputs,
                        reflect = a.reflect,
                    };
                    removed.Add(a);
                    removed.Add(b);
                    count++;
                    continue;
                }
                var w = a ?? b;
                if (w == null) {
                    continue;
                }
                int residual = w == a ? add.inputs[1] : add.inputs[0];
                model.layers[i] = new Unity.InferenceEngine.Layers.WinogradConv(w.autoPad, w.dilations, w.group, w.pads,
                    w.strides, w.kernelShape, w.fusedActivation) {
                    inputs = new[] { w.inputs[0], w.inputs[1], Bias(w), -1, -1, residual },
                    outputs = add.outputs,
                    reflect = w.reflect,
                };
                removed.Add(w);
                count++;
            }
            model.layers.RemoveAll(removed.Contains);
            return count;
        }

        private static bool Same(int[] a, int[] b) {
            if (a == null || b == null) {
                return AllZeros(a) && AllZeros(b);
            }
            if (a.Length != b.Length) {
                return false;
            }
            for (int i = 0; i < a.Length; i++) {
                if (a[i] != b[i]) {
                    return false;
                }
            }
            return true;
        }

        /// <summary>The pads of a rank 4 Pad as Conv pads (top, left, bottom, right), if it pads only the height and width.</summary>
        private static bool SpatialPads(Model model, Unity.InferenceEngine.Layers.Pad pad, out int[] spatial) {
            spatial = null;
            int[] pads = ConstantInts(model, pad.inputs[1]);
            if (pads == null) {
                return false;
            }
            var full = new int[8];
            if (pad.inputs.Length > 3 && pad.inputs[3] >= 0) {
                int[] axes = ConstantInts(model, pad.inputs[3]);
                if (axes == null || pads.Length != 2 * axes.Length) {
                    return false;
                }
                for (int i = 0; i < axes.Length; i++) {
                    int axis = axes[i] < 0 ? axes[i] + 4 : axes[i];
                    if (axis < 0 || axis > 3) {
                        return false;
                    }
                    full[axis] = pads[i];
                    full[axis + 4] = pads[i + axes.Length];
                }
            } else if (pads.Length == 8) {
                full = pads;
            } else {
                return false;
            }
            if (full[0] != 0 || full[1] != 0 || full[4] != 0 || full[5] != 0) {
                return false;
            }
            for (int i = 0; i < 8; i++) {
                if (full[i] < 0) {
                    return false;
                }
            }
            spatial = new[] { full[2], full[3], full[6], full[7] };
            return true;
        }

        private static int[] ConstantInts(Model model, int index) {
            if (index < 0) {
                return null;
            }
            foreach (var c in model.constants) {
                if (c.index == index) {
                    if (c.dataType != DataType.Int || c.shape.rank != 1 || c.array.Array == null) {
                        return null;
                    }
                    return c.AsSpan<int>().ToArray();
                }
            }
            return null;
        }

        private static bool AllZeros(int[] values) {
            if (values == null) {
                return true;
            }
            foreach (int v in values) {
                if (v != 0) {
                    return false;
                }
            }
            return true;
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

        /// <summary>
        /// The tensor index at which the worker's storage keeps the transformed weights, or -1 to transform them in each
        /// run. No layer reads it, so the storage keeps the tensor until it is disposed (see
        /// <see cref="Doji.AI.WinogradConv.CacheTransformedWeights"/>).
        /// </summary>
        internal int transformedWeights = -1;

        /// <summary>
        /// Whether <see cref="pads"/> reflect the input instead of padding it with zeros (a reflect Pad folded into the
        /// layer by <see cref="Doji.AI.WinogradConv.FuseReflectPadding"/>).
        /// </summary>
        internal bool reflect;

        /// <summary>The storages that hold this layer's transformed weights.</summary>
        private readonly ConditionalWeakTable<IModelStorage, object> m_Transformed = new ConditionalWeakTable<IModelStorage, object>();

        private const int Threads = 64, MaxGroups = 65535, Coefficients = 36;

        /// <summary>Winograd needs at least one tile of 4 x 4 per 32 channels to be faster than Inference Engine's Conv.</summary>
        private const int TilesPerChannel = 32;
        /// <summary>With Unity's machine learning API: the fewest input and output channels, and tiles times channels.</summary>
        private const int MachineLearningMinChannels = 128, MachineLearningMinWork = 32768;

        private static ComputeFunction s_Weights, s_Input, s_Output;
        private static LocalKeyword s_UseBias, s_Reflect, s_Residual;
        private static readonly int XID = Shader.PropertyToID("Xptr"), WID = Shader.PropertyToID("Wptr"),
            BID = Shader.PropertyToID("Bptr"), MID = Shader.PropertyToID("Mptr"), UID = Shader.PropertyToID("Uptr"),
            VID = Shader.PropertyToID("Vptr"), OID = Shader.PropertyToID("Optr"), RID = Shader.PropertyToID("Rptr"),
            WeightChannelsID = Shader.PropertyToID("WeightChannels"), WeightOffsetID = Shader.PropertyToID("WeightOffset"),
            SourceChannelsID = Shader.PropertyToID("SourceChannels"), ChannelOffsetID = Shader.PropertyToID("ChannelOffset"),
            InChannelsID = Shader.PropertyToID("InChannels"), OutChannelsID = Shader.PropertyToID("OutChannels"),
            InHeightID = Shader.PropertyToID("InHeight"), InWidthID = Shader.PropertyToID("InWidth"),
            OutHeightID = Shader.PropertyToID("OutHeight"), OutWidthID = Shader.PropertyToID("OutWidth"),
            PadYID = Shader.PropertyToID("PadY"), PadXID = Shader.PropertyToID("PadX"),
            PadEndYID = Shader.PropertyToID("PadEndY"), PadEndXID = Shader.PropertyToID("PadEndX"),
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
            var B = ctx.storage.GetTensor(Input(2)) as Tensor<float>;
            // A second convolution summed into the output, over another input, and a tensor added to the output.
            var X2 = ctx.storage.GetTensor(Input(3)) as Tensor<float>;
            var W2 = ctx.storage.GetTensor(Input(4)) as Tensor<float>;
            var R = ctx.storage.GetTensor(Input(5)) as Tensor<float>;

            // As Conv.Execute of Inference Engine.
            int numSpatialDims = X.shape.rank - 2;
            Logger.AssertIsTrue(numSpatialDims <= 3, "RankError: incorrect number of spatial dimensions in Conv, expecting at most {0}, got {1}", 3, numSpatialDims);
            var stridesSpan = strides.AsSpan(0, numSpatialDims);
            var padsSpan = pads.AsSpan(0, 2 * numSpatialDims);
            var dilationsSpan = dilations.AsSpan(0, numSpatialDims);
            ShapeInference.UpdatePadForConvAutoPadding(X.shape, W.shape, stridesSpan, dilationsSpan, autoPad, padsSpan);
            var shapeO = ShapeInference.Conv(X.shape, W.shape, group, stridesSpan, padsSpan, dilationsSpan);
            // The folded Add broadcasts: when the shapes differ, the fallback adds the parts as Inference Engine does.
            var shapeO2 = X2 != null ? ShapeInference.Conv(X2.shape, W2.shape, group, stridesSpan, padsSpan, dilationsSpan) : shapeO;
            var shapeAll = shapeO.Broadcast(shapeO2);
            if (R != null) {
                shapeAll = shapeAll.Broadcast(R.shape);
            }
            bool sameShapes = shapeAll == shapeO && shapeO2 == shapeO && (R == null || R.shape == shapeO);

            var O = ctx.storage.AllocateTensorAndStore(outputs[0], shapeAll, DataType.Float, ctx.backend.backendType) as Tensor<float>;
            if (O.shape.HasZeroDims()) {
                return;
            }

            bool fits = sameShapes && numSpatialDims == 2 && group == 1 && W.shape[2] == 3 && W.shape[3] == 3
                && stridesSpan[0] == 1 && stridesSpan[1] == 1 && dilationsSpan[0] == 1 && dilationsSpan[1] == 1
                && (X2 == null || (X2.shape[0] == X.shape[0] && X2.shape[2] == X.shape[2] && X2.shape[3] == X.shape[3]
                    && W2.shape[0] == W.shape[0] && W2.shape[2] == 3 && W2.shape[3] == 3));
            if (ctx.backend is not GPUComputeBackend gpu || !fits) {
                Fallback(ctx, X, W, B, X2, W2, R, O, shapeO, shapeO2, stridesSpan, padsSpan, dilationsSpan);
                return;
            }

            if (s_Weights == null) {
                var shader = Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.WinogradConv");
                s_Weights = new ComputeFunction(shader, "WinogradWeights");
                s_Input = new ComputeFunction(shader, "WinogradInput");
                s_Output = new ComputeFunction(shader, "WinogradOutput");
                s_UseBias = new LocalKeyword(shader, "USEBIAS");
                s_Reflect = new LocalKeyword(shader, "REFLECT");
                s_Residual = new LocalKeyword(shader, "RESIDUAL");
            }

            int firstChannels = X.shape[1], inChannels = firstChannels + (X2 != null ? X2.shape[1] : 0), outChannels = O.shape[1];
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
                Fallback(ctx, X, W, B, X2, W2, R, O, shapeO, shapeO2, stridesSpan, padsSpan, dilationsSpan);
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
            cb.SetComputeIntParam(shaderAll, PadEndYID, padsSpan[2]);
            cb.SetComputeIntParam(shaderAll, PadEndXID, padsSpan[3]);
            cb.SetComputeIntParam(shaderAll, TilesXID, tilesX);
            cb.SetComputeIntParam(shaderAll, TilesPerImageID, tilesPerImage);
            cb.SetComputeIntParam(shaderAll, TotalTilesID, totalTiles);
            cb.SetComputeIntParam(shaderAll, TileCountID, chunk);
            cb.SetComputeFloatParam(shaderAll, MinValueID, fusedActivation == FusableActivation.Relu ? 0f : float.MinValue);

            // U = G g G^T, (36, output channels, input channels).
            Tensor<float> U;
            bool cached = transformedWeights >= 0;
            if (cached && m_Transformed.TryGetValue(ctx.storage, out _)) {
                U = ctx.storage.GetTensor(transformedWeights) as Tensor<float>;
            } else {
                var shapeU = new TensorShape(Coefficients, outChannels, inChannels);
                // A cache takes a buffer of its own size, outside the pool, which the storage disposes with the worker.
                U = cached ? new Tensor<float>(shapeU, new ComputeTensorData(shapeU.length))
                    : ctx.storage.AllocateTensor(shapeU, DataType.Float, BackendType.GPUCompute) as Tensor<float>;
                // The weights of the second convolution go after the first's, along the input channels.
                foreach (var (weights, channels, offset) in new[] { (W, firstChannels, 0), (W2, inChannels - firstChannels, firstChannels) }) {
                    if (channels == 0) {
                        continue;
                    }
                    int pairs = outChannels * channels;
                    int pairGroups = ComputeHelper.IDivC(pairs, Threads);
                    int pairGroupsX = Math.Min(pairGroups, MaxGroups);
                    cb.SetComputeIntParam(shaderAll, WeightChannelsID, channels);
                    cb.SetComputeIntParam(shaderAll, WeightOffsetID, offset);
                    cb.SetTensorAsBuffer(s_Weights, WID, Pin(weights));
                    cb.SetTensorAsBuffer(s_Weights, UID, Pin(U));
                    cb.Dispatch(s_Weights, pairGroupsX * Threads, ComputeHelper.IDivC(pairGroups, pairGroupsX), 1);
                }
                if (cached) {
                    ctx.storage.Store(transformedWeights, U);
                    m_Transformed.Add(ctx.storage, null);
                }
            }

            var V = ctx.storage.AllocateTensor(new TensorShape(Coefficients, inChannels, chunk), DataType.Float, BackendType.GPUCompute) as Tensor<float>;
            var M = ctx.storage.AllocateTensor(new TensorShape(Coefficients, outChannels, chunk), DataType.Float, BackendType.GPUCompute) as Tensor<float>;
            cb.SetKeyword(shaderAll, s_UseBias, B != null);
            cb.SetKeyword(shaderAll, s_Reflect, reflect);
            cb.SetKeyword(shaderAll, s_Residual, R != null);
            for (int first = 0; first < totalTiles; first += chunk) {
                cb.SetComputeIntParam(shaderAll, FirstTileID, first);
                foreach (var (source, channels, offset) in new[] { (X, firstChannels, 0), (X2, inChannels - firstChannels, firstChannels) }) {
                    if (channels == 0) {
                        continue;
                    }
                    cb.SetComputeIntParam(shaderAll, SourceChannelsID, channels);
                    cb.SetComputeIntParam(shaderAll, ChannelOffsetID, offset);
                    cb.SetTensorAsBuffer(s_Input, XID, Pin(source));
                    cb.SetTensorAsBuffer(s_Input, VID, Pin(V));
                    cb.Dispatch(s_Input, ComputeHelper.IDivC(chunk, Threads) * Threads, channels, 1);
                }

                // The 36 products as one batch of the copied 1 x 1 Conv kernel of Inference Engine: as fast as its Conv,
                // about twice as fast as its batched MatMul at these sizes.
                LargeConvKernels.BatchedMatMul(gpu, V, U, M, Coefficients, inChannels, outChannels, chunk);

                cb = gpu.GetCommandBuffer();
                cb.SetComputeIntParam(shaderAll, FirstTileID, first);
                cb.SetTensorAsBuffer(s_Output, MID, Pin(M));
                if (B != null) {
                    cb.SetTensorAsBuffer(s_Output, BID, Pin(B));
                }
                if (R != null) {
                    cb.SetTensorAsBuffer(s_Output, RID, Pin(R));
                }
                cb.SetTensorAsBuffer(s_Output, OID, Pin(O));
                cb.Dispatch(s_Output, ComputeHelper.IDivC(chunk, Threads) * Threads, outChannels, 1);
            }
            if (!cached) {
                ctx.storage.Dispose(U);
            }
            ctx.storage.Dispose(V);
            ctx.storage.Dispose(M);
        }

        private int Input(int i) => i < inputs.Length ? inputs[i] : -1;

        /// <summary>
        /// Inference Engine's Conv for each convolution, summed, plus the residual: in temporary tensors, so that no
        /// kernel reads and writes the same buffer.
        /// </summary>
        private void Fallback(ExecutionContext ctx, Tensor<float> X, Tensor<float> W, Tensor<float> B, Tensor<float> X2,
            Tensor<float> W2, Tensor<float> R, Tensor<float> O, TensorShape shapeO, TensorShape shapeO2,
            Span<int> stridesSpan, Span<int> padsSpan, Span<int> dilationsSpan) {
            if (X2 == null && R == null) {
                RunConv(ctx, X, W, B, O, stridesSpan, padsSpan, dilationsSpan);
                return;
            }
            var first = ctx.storage.AllocateTensor(shapeO, DataType.Float, ctx.backend.backendType) as Tensor<float>;
            RunConv(ctx, X, W, B, first, stridesSpan, padsSpan, dilationsSpan);
            var sum = first;
            if (X2 != null) {
                var second = ctx.storage.AllocateTensor(shapeO2, DataType.Float, ctx.backend.backendType) as Tensor<float>;
                RunConv(ctx, X2, W2, null, second, stridesSpan, padsSpan, dilationsSpan);
                sum = R == null ? O : ctx.storage.AllocateTensor(shapeO.Broadcast(shapeO2), DataType.Float, ctx.backend.backendType) as Tensor<float>;
                ctx.backend.Add(first, second, sum);
                ctx.storage.Dispose(second);
            }
            if (R != null) {
                ctx.backend.Add(sum, R, O);
            }
            if (sum != first && sum != O) {
                ctx.storage.Dispose(sum);
            }
            ctx.storage.Dispose(first);
        }

        /// <summary>Inference Engine's Conv, after a reflect pad of the input if <see cref="reflect"/>.</summary>
        private void RunConv(ExecutionContext ctx, Tensor<float> X, Tensor<float> W, Tensor<float> B, Tensor<float> O,
            Span<int> stridesSpan, Span<int> padsSpan, Span<int> dilationsSpan) {
            Tensor<float> padded = null;
            if (reflect) {
                var full = new int[8];
                full[2] = padsSpan[0];
                full[3] = padsSpan[1];
                full[6] = padsSpan[2];
                full[7] = padsSpan[3];
                padded = ctx.storage.AllocateTensor(X.shape.Pad(full), DataType.Float, ctx.backend.backendType) as Tensor<float>;
                ctx.backend.Pad(X, padded, full, PadMode.Reflect, 0);
                X = padded;
                padsSpan = new int[4];
            }
            if (ctx.backend is GPUComputeBackend largeGpu && LargeConvKernels.ExceedsDispatchLimit(O.shape)) {
                LargeConvKernels.Conv(largeGpu, X, W, B, O, group, stridesSpan, padsSpan, dilationsSpan, fusedActivation);
            } else {
                ctx.backend.Conv(X, W, B, O, group, stridesSpan, padsSpan, dilationsSpan, fusedActivation);
            }
            if (padded != null) {
                ctx.storage.Dispose(padded);
            }
        }
    }
}
