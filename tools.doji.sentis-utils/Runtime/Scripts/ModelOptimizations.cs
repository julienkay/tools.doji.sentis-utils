using System.Collections.Generic;
using Unity.InferenceEngine;

namespace Doji.AI {

    /// <summary>How <see cref="ModelOptimizations"/> runs the attention of a model.</summary>
    public enum AttentionMode {
        /// <summary>Keep the attention layers of the model.</summary>
        Keep,
        /// <summary><see cref="Attention.UseScaledDotProductAttention"/>: one layer per attention, fast with a KV cache.</summary>
        ScaledDotProduct,
        /// <summary><see cref="Attention.UseFlashAttention"/>: one flash attention kernel, for many queries.</summary>
        Flash,
        /// <summary><see cref="Attention.Slice"/>: a few queries at a time, at most <see cref="ModelOptimizations.SliceBytes"/> of scores.</summary>
        Slice,
    }

    /// <summary>
    /// The graph edits of sentis-utils to apply to a model, in the order that lets each one find its pattern. Set the
    /// ones you want, then call <see cref="Apply"/> or <see cref="ModelFile.Optimize"/> before you create the workers.
    /// </summary>
    /// <remarks>
    /// The order: attention, <see cref="Attention.UseUpdateCache"/>, <see cref="HalfPrecision.Apply"/>,
    /// <see cref="FunctionalResize.UseFastResize"/>, the Fourier pass (<see cref="FourierShader"/>), <see cref="Doji.AI.SubPixelConvTranspose.Apply"/>, <see cref="Doji.AI.WinogradConv.Apply"/>,
    /// <see cref="Doji.AI.WinogradConv.FuseReflectPadding"/>, <see cref="Doji.AI.WinogradConv.FuseOutputs"/>,
    /// <see cref="Doji.AI.WinogradConv.CacheTransformedWeights"/>, <see cref="Doji.AI.NarrowConv.Apply"/>, <see cref="Doji.AI.LargeConv.Apply"/>, <see cref="Doji.AI.LargeTranspose.Apply"/>, <see cref="Doji.AI.RadixTopK.Apply"/>, <see cref="Doji.AI.ZeroCopyReshape.Apply"/>. UpdateCache looks
    /// for a Concat that reads a cache input, and HalfPrecision puts a cast between the two, so UpdateCache goes first.
    /// Do not save the model afterwards with <c>ModelWriter.Save</c>.
    /// </remarks>
    public sealed class ModelOptimizations {

        /// <summary>How to run the attention. Default: <see cref="AttentionMode.Keep"/>.</summary>
        public AttentionMode Attention { get; set; } = AttentionMode.Keep;

        /// <summary>The bytes of scores per slice, for <see cref="AttentionMode.Slice"/>.</summary>
        public long SliceBytes { get; set; } = Doji.AI.Attention.DefaultSliceBytes;

        /// <summary>The cache inputs for <see cref="Doji.AI.Attention.UseUpdateCache"/>; null for none.</summary>
        public ICollection<string> CachePastInputs { get; set; }

        /// <summary>The name of the cache position input that <see cref="Doji.AI.Attention.UseUpdateCache"/> adds.</summary>
        public string CachePositionInput { get; set; }

        /// <summary>The inputs that <see cref="HalfPrecision.Apply"/> makes float16; null for none.</summary>
        public ICollection<string> HalfInputs { get; set; }

        /// <summary>The outputs that <see cref="HalfPrecision.Apply"/> makes float16; null for none.</summary>
        public ICollection<string> HalfOutputs { get; set; }

        /// <summary>Replace the Resize layers with the faster GPU kernel of <see cref="FunctionalResize"/>.</summary>
        public bool FastResize { get; set; }

        /// <summary>Rewrite the strided ConvTranspose layers as a Conv and a DepthToSpace (<see cref="Doji.AI.SubPixelConvTranspose"/>).</summary>
        public bool SubPixelConvTranspose { get; set; }

        /// <summary>Run the 3 x 3 Conv layers with stride 1 and at least 32 input and output channels as Winograd F(4 x 4, 3 x 3) (<see cref="Doji.AI.WinogradConv"/>).</summary>
        public bool WinogradConv { get; set; }

        /// <summary>Generated shader for verified orthonormal 2D real Fourier transforms. Null disables the pass.</summary>
        public UnityEngine.ComputeShader FourierShader { get; set; }

        /// <summary>
        /// The most bytes of GPU memory that the Winograd convolutions may keep their transformed weights in, so that
        /// they transform them once instead of in each run (<see cref="Doji.AI.WinogradConv.CacheTransformedWeights"/>).
        /// 0, the default, keeps none: the transformed weights take 4 times the memory of the weights, in addition to them.
        /// </summary>
        public long TransformedWeightCacheBytes { get; set; }

        /// <summary>
        /// Fold the reflect Pads that only Winograd convolutions read into them (<see cref="Doji.AI.WinogradConv.FuseReflectPadding"/>).
        /// Needs <see cref="WinogradConv"/>.
        /// </summary>
        public bool FuseConvolutionPadding { get; set; }

        /// <summary>
        /// Fold the Adds that read a Winograd convolution into it: two summed convolutions become one over the input
        /// channels of both, and another added tensor is added in the output transform (<see cref="Doji.AI.WinogradConv.FuseOutputs"/>).
        /// Needs <see cref="WinogradConv"/>.
        /// </summary>
        public bool FuseConvolutionOutputs { get; set; }

        /// <summary>Run the Conv layers with 1 to 32 output channels with GPU kernels made for them (<see cref="Doji.AI.NarrowConv"/>).</summary>
        public bool NarrowConv { get; set; }

        /// <summary>Let the Conv and ConvTranspose layers run on the GPU at any output size (<see cref="Doji.AI.LargeConv"/>).</summary>
        public bool LargeConv { get; set; }

        /// <summary>Let the Transpose layers run on the GPU at any size (<see cref="Doji.AI.LargeTranspose"/>).</summary>
        public bool LargeTranspose { get; set; }

        /// <summary>Run the TopK layers with a parallel GPU kernel (<see cref="Doji.AI.RadixTopK"/>).</summary>
        public bool RadixTopK { get; set; }

        /// <summary>Let Reshape, Flatten, Squeeze, Unsqueeze and Identity skip their GPU copy (<see cref="Doji.AI.ZeroCopyReshape"/>).</summary>
        public bool ZeroCopyReshape { get; set; }

        /// <summary>Use the shared query tile for unmasked, float32 attention with 64 channels per head.</summary>
        public bool FlashAttention64 { get; set; }

        /// <summary>
        /// Compute unmasked, float32 attention with 128 channels per head from int8 queries, keys and values, where the
        /// GPU has integer dot products (Direct3D 12, Vulkan). The output differs slightly from that of float32 attention.
        /// </summary>
        public bool IntegerAttention { get; set; }

        /// <summary>Applies the chosen edits to <paramref name="model"/> in their order.</summary>
        /// <returns>What each edit changed.</returns>
        public ModelOptimizationResult Apply(Model model) => Apply(model, null);

        internal ModelOptimizationResult Apply(Model model, System.Func<int, byte[]> readWeight) {
            var result = new ModelOptimizationResult {
                Attentions = Attention switch {
                    AttentionMode.ScaledDotProduct => Doji.AI.Attention.UseScaledDotProductAttention(model),
                    AttentionMode.Flash => Doji.AI.Attention.UseFlashAttention(model),
                    AttentionMode.Slice => Doji.AI.Attention.Slice(model, SliceBytes),
                    _ => 0,
                },
            };
            if (CachePastInputs != null && CachePastInputs.Count > 0) {
                result.CacheUpdates = Doji.AI.Attention.UseUpdateCache(model, CachePastInputs, CachePositionInput);
            }
            if (HalfInputs != null || HalfOutputs != null) {
                result.HalfPrecision = HalfPrecision.Apply(model, HalfInputs ?? new string[0], HalfOutputs ?? new string[0]);
            }
            if (FastResize) {
                result.Resizes = FunctionalResize.UseFastResize(model);
            }
            if (FourierShader != null) {
                result.FourierTransforms = Fusion.Fourier.Rewrite(model, FourierShader, null, readWeight);
            }
            if (SubPixelConvTranspose) {
                result.ConvTransposes = Doji.AI.SubPixelConvTranspose.Apply(model);
            }
            if (WinogradConv) {
                result.WinogradConvs = Doji.AI.WinogradConv.Apply(model);
            }
            if (FuseConvolutionPadding) {
                result.ConvolutionPads = Doji.AI.WinogradConv.FuseReflectPadding(model);
            }
            if (FuseConvolutionOutputs) {
                result.ConvolutionOutputs = Doji.AI.WinogradConv.FuseOutputs(model);
            }
            if (TransformedWeightCacheBytes > 0) {
                result.TransformedWeightBytes = Doji.AI.WinogradConv.CacheTransformedWeights(model, TransformedWeightCacheBytes);
            }
            if (NarrowConv) {
                result.NarrowConvs = Doji.AI.NarrowConv.Apply(model);
            }
            if (LargeConv) {
                result.Convs = Doji.AI.LargeConv.Apply(model);
            }
            if (FlashAttention64) {
                foreach (var layer in model.layers)
                    if (layer is Unity.InferenceEngine.Layers.ScaledDotProductAttention attention)
                        attention.UseSharedQueries = true;
            }
            if (IntegerAttention) {
                foreach (var layer in model.layers) {
                    if (layer is Unity.InferenceEngine.Layers.ScaledDotProductAttention attention) {
                        attention.UseIntegerScores = true;
                    }
                }
            }
            if (LargeTranspose) {
                result.Transposes = Doji.AI.LargeTranspose.Apply(model);
            }
            if (RadixTopK) {
                result.TopKs = Doji.AI.RadixTopK.Apply(model);
            }
            if (ZeroCopyReshape) {
                result.ZeroCopyViews = Doji.AI.ZeroCopyReshape.Apply(model);
            }
            return result;
        }
    }

    /// <summary>What <see cref="ModelOptimizations.Apply"/> changed: the count that each edit returned.</summary>
    public struct ModelOptimizationResult {
        /// <summary>Replaced or sliced attentions.</summary>
        public int Attentions;
        /// <summary>Concats of a cache input replaced with UpdateCache.</summary>
        public int CacheUpdates;
        /// <summary>Inputs and outputs made float16.</summary>
        public int HalfPrecision;
        /// <summary>Resize layers replaced.</summary>
        public int Resizes;
        /// <summary>Reshape, Flatten, Squeeze, Unsqueeze and Identity layers replaced.</summary>
        public int ZeroCopyViews;
        /// <summary>Conv and ConvTranspose layers replaced.</summary>
        public int Convs;
        /// <summary>Conv layers with 1 to 32 output channels replaced.</summary>
        public int NarrowConvs;
        /// <summary>ConvTranspose layers rewritten as a Conv and a DepthToSpace.</summary>
        public int ConvTransposes;
        /// <summary>3 x 3 Conv layers replaced with Winograd.</summary>
        public int WinogradConvs;
        /// <summary>Pad layers folded into the convolutions that read them.</summary>
        public int ConvolutionPads;
        /// <summary>Add layers folded into the convolutions that they read.</summary>
        public int ConvolutionOutputs;
        /// <summary>The bytes of GPU memory that the cached transformed weights of the Winograd convolutions take.</summary>
        public long TransformedWeightBytes;
        /// <summary>Number of forward and inverse Fourier transforms replaced.</summary>
        public int FourierTransforms;
        /// <summary>Transpose layers replaced.</summary>
        public int Transposes;
        /// <summary>TopK layers replaced.</summary>
        public int TopKs;

        public override string ToString() =>
            $"attentions {Attentions}, cache updates {CacheUpdates}, half precision {HalfPrecision}, resizes {Resizes}, fourier transforms {FourierTransforms}, conv transposes {ConvTransposes}, winograd convs {WinogradConvs}, convolution pads {ConvolutionPads}, convolution outputs {ConvolutionOutputs}, transformed weight bytes {TransformedWeightBytes}, narrow convs {NarrowConvs}, convs {Convs}, transposes {Transposes}, topks {TopKs}, zero-copy views {ZeroCopyViews}";
    }
}
