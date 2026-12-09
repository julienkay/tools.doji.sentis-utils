using Unity.InferenceEngine;

namespace Doji.AI {

    public static class FunctionalReshape {

        /// <summary>
        /// Reshapes <paramref name="input"/> to the shape of <paramref name="like"/> at run time, as
        /// <c>input.reshape(like.shape)</c> in torch. <see cref="Functional.Reshape"/> takes the shape as numbers, so it
        /// can infer only one dimension, for example to undo a flatten of two dimensions whose sizes the graph does not
        /// know.
        /// </summary>
        public static FunctionalTensor ReshapeLike(this FunctionalTensor input, FunctionalTensor like) {
            return FunctionalLayer.Reshape(input, FunctionalLayer.Shape(like, 0, TensorShape.maxRank), false);
        }

        /// <summary>
        /// Rearranges (*, C r², H, W) to (*, C, H r, W r) as torch's <c>pixel_shuffle</c> does: channel
        /// c r² + dy r + dx goes to pixel (dy, dx) of channel c. <see cref="Functional.PixelShuffle"/> uses the other
        /// order of ONNX DepthToSpace (channel (dy r + dx) C + c), which gives the same result only for C = 1.
        /// </summary>
        /// <remarks>Works for outputs of any size, as <see cref="DepthToSpace(FunctionalTensor, int)"/>.</remarks>
        public static FunctionalTensor PixelShuffle(this FunctionalTensor input, int upscaleFactor) {
            return FunctionalLayer.LargeDepthToSpace(input, upscaleFactor, Unity.InferenceEngine.Layers.DepthToSpaceMode.ColumnRowDepth);
        }

        /// <summary>
        /// Rearranges (N, C r², H, W) to (N, C, H r, W r) as <see cref="Functional.PixelShuffle"/> does, in the order of
        /// the ONNX DepthToSpace operator (mode DCR): channel (dy r + dx) C + c goes to pixel (dy, dx) of channel c.
        /// </summary>
        /// <remarks>
        /// Use it in place of <see cref="Functional.PixelShuffle"/>: on the GPU, that one gives a wrong output above
        /// 524280 output pixels (for example 768 x 768), because its dispatch exceeds 65535 thread groups on one axis
        /// and does not run. This one works for outputs of any size.
        /// </remarks>
        public static FunctionalTensor DepthToSpace(this FunctionalTensor input, int blocksize) {
            return FunctionalLayer.LargeDepthToSpace(input, blocksize, Unity.InferenceEngine.Layers.DepthToSpaceMode.DepthColumnRow);
        }
    }
}
