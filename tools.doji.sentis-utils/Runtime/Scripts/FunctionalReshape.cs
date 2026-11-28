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
        public static FunctionalTensor PixelShuffle(this FunctionalTensor input, int upscaleFactor) {
            return FunctionalLayer.DepthToSpace(input, upscaleFactor, Unity.InferenceEngine.Layers.DepthToSpaceMode.ColumnRowDepth);
        }
    }
}
