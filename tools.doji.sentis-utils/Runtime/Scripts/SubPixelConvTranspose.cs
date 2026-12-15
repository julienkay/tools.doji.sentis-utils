using System;
using System.Collections.Generic;
using Unity.InferenceEngine;

namespace Doji.AI {

    /// <summary>
    /// Rewrites strided 2D ConvTranspose layers as a Conv followed by DepthToSpace (sub-pixel convolution).
    /// </summary>
    /// <remarks>
    /// A ConvTranspose with stride s computes each of the s x s output phases (the outputs at y = s m + by,
    /// x = s n + bx) as a small Conv of its input: only the kernel taps whose offsets fall on that phase contribute.
    /// <see cref="Apply"/> puts the s x s phases side by side as output channels of one Conv over the input, with the
    /// taps of each phase at their offsets and zeros elsewhere, and a DepthToSpace (CRD) interleaves them into the
    /// output. Inference Engine's ConvTranspose on the GPU is much slower than its Conv: in Big-LaMa at 512 x 512 its 3
    /// decoder ConvTransposes took as long as its 108 3 x 3 convolutions. The rewrite reads the weights, so they must be
    /// in memory when it runs. The output differs from Inference Engine's ConvTranspose by the order of the sums.
    /// </remarks>
    public static class SubPixelConvTranspose {

        /// <summary>
        /// Replaces each 2D ConvTranspose of <paramref name="model"/> with a stride above 1, dilation 1, one group, no
        /// auto padding and constant weights in memory, whose output size is a multiple of the stride for any input
        /// size, with a Conv and a DepthToSpace. Apply it before <see cref="WinogradConv.Apply"/> and
        /// <see cref="LargeConv.Apply"/>.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public static int Apply(Model model) {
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
            int next = HalfPrecision.NextIndex(model);
            int count = 0;
            for (int i = 0; i < model.layers.Count; i++) {
                if (model.layers[i] is not Unity.InferenceEngine.Layers.ConvTranspose t || !Plan(t, constants, out var plan)) {
                    continue;
                }
                var w = constants[t.inputs[1]];
                int inChannels = w.shape[0], outChannels = w.shape[1];
                int s0 = plan.Stride[0], s1 = plan.Stride[1], phases = s0 * s1;
                int k0 = plan.Taps[0], k1 = plan.Taps[1], kh = w.shape[2], kw = w.shape[3];
                var source = w.AsSpan<float>();
                var weights = new float[outChannels * phases * inChannels * k0 * k1];
                for (int c = 0; c < outChannels; c++) {
                    for (int by = 0; by < s0; by++) {
                        for (int bx = 0; bx < s1; bx++) {
                            int o = c * phases + by * s1 + bx;
                            for (int ky = 0; ky < kh; ky++) {
                                if (!plan.Tap(0, by, ky, out int ty)) {
                                    continue;
                                }
                                for (int kx = 0; kx < kw; kx++) {
                                    if (!plan.Tap(1, bx, kx, out int tx)) {
                                        continue;
                                    }
                                    for (int ci = 0; ci < inChannels; ci++) {
                                        weights[((o * inChannels + ci) * k0 + ty) * k1 + tx] =
                                            source[((ci * outChannels + c) * kh + ky) * kw + kx];
                                    }
                                }
                            }
                        }
                    }
                }
                int weightIndex = next++;
                model.constants.Add(new Constant(weightIndex, new TensorShape(outChannels * phases, inChannels, k0, k1), weights));
                int biasIndex = -1;
                if (t.inputs.Length > 2 && t.inputs[2] >= 0) {
                    var b = constants[t.inputs[2]].AsSpan<float>();
                    var bias = new float[outChannels * phases];
                    for (int c = 0; c < outChannels; c++) {
                        for (int p = 0; p < phases; p++) {
                            bias[c * phases + p] = b[c];
                        }
                    }
                    biasIndex = next++;
                    model.constants.Add(new Constant(biasIndex, new TensorShape(outChannels * phases), bias));
                }
                int convOutput = next++;
                var conv = new Unity.InferenceEngine.Layers.Conv(Unity.InferenceEngine.Layers.AutoPad.NotSet, new[] { 1, 1 }, 1,
                    plan.Pads, new[] { 1, 1 }, new[] { k0, k1 }, t.fusedActivation) {
                    inputs = new[] { t.inputs[0], weightIndex, biasIndex },
                    outputs = new[] { convOutput },
                };
                var shuffle = new Unity.InferenceEngine.Layers.DepthToSpace(s0, Unity.InferenceEngine.Layers.DepthToSpaceMode.ColumnRowDepth) {
                    inputs = new[] { convOutput },
                    outputs = t.outputs,
                };
                model.layers[i] = conv;
                model.layers.Insert(i + 1, shuffle);
                i++;
                foreach (int old in new[] { t.inputs[1], t.inputs.Length > 2 ? t.inputs[2] : -1 }) {
                    if (old >= 0 && readers.TryGetValue(old, out int n) && n == 1) {
                        model.constants.RemoveAll(c => c.index == old);
                    }
                }
                count++;
            }
            return count;
        }

        /// <summary>The Conv that computes the phases of a ConvTranspose: its kernel size, its pads, and each tap's place.</summary>
        private sealed class SubPixelPlan {
            public int[] Stride, Taps, Pads, Pad, Min;

            /// <summary>The row of the Conv kernel (on <paramref name="axis"/>) that the ConvTranspose tap k feeds in phase b.</summary>
            public bool Tap(int axis, int b, int k, out int t) {
                int d = b + Pad[axis] - k;
                t = 0;
                if (d % Stride[axis] != 0) {
                    return false;
                }
                t = d / Stride[axis] - Min[axis];
                return true;
            }
        }

        private static bool Plan(Unity.InferenceEngine.Layers.ConvTranspose t, Dictionary<int, Constant> constants, out SubPixelPlan plan) {
            plan = null;
            if (t.group != 1 || t.autoPad != Unity.InferenceEngine.Layers.AutoPad.NotSet || t.inputs.Length < 2
                || !constants.TryGetValue(t.inputs[1], out var w) || w.shape.rank != 4 || w.dataType != DataType.Float || w.array.Array == null
                || (t.kernelShape != null && t.kernelShape.Length != 2) || t.strides == null || t.strides.Length != 2
                || (t.inputs.Length > 2 && t.inputs[2] >= 0 && (!constants.TryGetValue(t.inputs[2], out var b) || b.dataType != DataType.Float || b.array.Array == null))) {
                return false;
            }
            if (t.dilations != null) {
                foreach (int d in t.dilations) {
                    if (d != 1) {
                        return false;
                    }
                }
            }
            if (t.strides[0] != t.strides[1] || t.strides[0] < 2 || (t.kernelShape != null && (w.shape[2] != t.kernelShape[0] || w.shape[3] != t.kernelShape[1]))) {
                return false;
            }
            var p = new SubPixelPlan { Stride = (int[])t.strides.Clone(), Taps = new int[2], Pads = new int[4], Pad = new int[2], Min = new int[2] };
            for (int axis = 0; axis < 2; axis++) {
                int s = t.strides[axis], k = w.shape[2 + axis];
                int begin = t.pads == null ? 0 : t.pads[axis], end = t.pads == null ? 0 : t.pads[axis + 2];
                int outPad = t.outputPadding == null || t.outputPadding.Length < 2 ? 0 : t.outputPadding[axis];
                if (begin != end) {
                    return false;
                }
                // Output size (H - 1) s - 2 p + k + op = s (H + e) for every H only if s divides k + op - 2 p.
                int extra = k + outPad - 2 * begin - s;
                if (extra % s != 0) {
                    return false;
                }
                int e = extra / s;
                // Phase b at output s m + b reads input m + d, d = (b + p - k') / s, for each tap k' that makes d whole.
                int min = int.MaxValue, max = int.MinValue;
                for (int phase = 0; phase < s; phase++) {
                    for (int tap = 0; tap < k; tap++) {
                        int d = phase + begin - tap;
                        if (d % s == 0) {
                            min = Math.Min(min, d / s);
                            max = Math.Max(max, d / s);
                        }
                    }
                }
                if (min == int.MaxValue) {
                    return false;
                }
                int taps = max - min + 1;
                // The Conv's output H + e: pads -min before, and after what makes H + before + after - taps + 1 = H + e.
                int padBefore = -min, padAfter = e - padBefore + taps - 1;
                if (padBefore < 0 || padAfter < 0) {
                    return false;
                }
                p.Taps[axis] = taps;
                p.Pad[axis] = begin;
                p.Min[axis] = min;
                p.Pads[axis] = padBefore;
                p.Pads[axis + 2] = padAfter;
            }
            plan = p;
            return true;
        }
    }
}
