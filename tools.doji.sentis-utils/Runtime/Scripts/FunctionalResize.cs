using System;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI {

    /// <summary>
    /// A faster resize of 4D tensors on <see cref="BackendType.GPUCompute"/>, as <see cref="Functional.Interpolate"/>
    /// with the same output.
    /// </summary>
    public static class FunctionalResize {

        /// <summary>
        /// Resizes the spatial axes of <paramref name="input"/> as <see cref="Functional.Interpolate"/> does, with the same
        /// output. On <see cref="BackendType.GPUCompute"/>, a 4D input (N, C, H, W) runs a kernel that writes the output
        /// in order, so that the threads of a warp write neighboring values. It is faster than the kernel of Inference
        /// Engine, which writes rows of 4 values.
        /// </summary>
        /// <param name="input">The input tensor.</param>
        /// <param name="size">The optional output size of the spatial axes.</param>
        /// <param name="scaleFactor">The optional scale factors of the spatial axes.</param>
        /// <param name="mode"><c>nearest</c> or <c>linear</c> (<c>bicubic</c> maps to <c>linear</c>, as in Inference Engine).</param>
        public static FunctionalTensor Interpolate(FunctionalTensor input, int[] size = null, float[] scaleFactor = null, string mode = "nearest") {
            input = input.Float();
            var interpolationMode = mode switch {
                "nearest" => Unity.InferenceEngine.Layers.InterpolationMode.Nearest,
                "linear" => Unity.InferenceEngine.Layers.InterpolationMode.Linear,
                "bicubic" => Unity.InferenceEngine.Layers.InterpolationMode.Linear,
                _ => throw new ArgumentOutOfRangeException(nameof(mode), mode, null)
            };
            int numAxes = size?.Length ?? scaleFactor.Length;
            var axes = new int[numAxes];
            for (int i = 0; i < numAxes; i++) {
                axes[i] = 2 + i;
            }
            return size != null
                ? FunctionalLayer.Resize2D(input, F.Constant(size), Unity.InferenceEngine.Layers.ScaleMode.Sizes,
                    Unity.InferenceEngine.Layers.CoordTransformMode.PytorchHalfPixel, interpolationMode,
                    Unity.InferenceEngine.Layers.NearestMode.RoundPreferFloor, axes)
                : FunctionalLayer.Resize2D(input, F.Constant(scaleFactor), Unity.InferenceEngine.Layers.ScaleMode.Scales,
                    Unity.InferenceEngine.Layers.CoordTransformMode.PytorchHalfPixel, interpolationMode,
                    Unity.InferenceEngine.Layers.NearestMode.RoundPreferFloor, axes);
        }

        /// <summary>
        /// Replaces each Resize layer of <paramref name="model"/> with one that runs the faster kernel of
        /// <see cref="Interpolate"/> on 4D inputs, for a model loaded from a file. Same output. Do not save the model
        /// afterwards with <c>ModelWriter.Save</c>.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public static int UseFastResize(Model model) {
            int count = 0;
            for (int i = 0; i < model.layers.Count; i++) {
                if (model.layers[i] is Unity.InferenceEngine.Layers.Resize resize) {
                    model.layers[i] = new Unity.InferenceEngine.Layers.Resize2D(resize.scaleMode, resize.coordTransformMode,
                        resize.mode, resize.nearestMode, resize.axes) {
                        inputs = resize.inputs,
                        outputs = resize.outputs,
                    };
                    count++;
                }
            }
            return count;
        }
    }
}
