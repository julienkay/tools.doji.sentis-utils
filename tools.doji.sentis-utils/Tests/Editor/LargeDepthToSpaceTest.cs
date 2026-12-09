using NUnit.Framework;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Editor.Tests {

    public class LargeDepthToSpaceTest {

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };

        private enum Op { DepthToSpace, PixelShuffle, InferenceEnginePixelShuffle }

        private static float[] Values(int count) {
            var values = new float[count];
            for (int i = 0; i < count; i++) {
                values[i] = i * 0.5f - 7f;
            }
            return values;
        }

        private static float[] Run(TensorShape shape, int blocksize, Op op, BackendType backend) {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(shape);
            var y = op switch {
                Op.DepthToSpace => x.DepthToSpace(blocksize),
                Op.PixelShuffle => x.PixelShuffle(blocksize),
                _ => F.PixelShuffle(x, blocksize),
            };
            using var worker = new Worker(graph.Compile(y), backend);
            using var input = new Tensor<float>(shape, Values(shape.length));
            worker.Schedule(input);
            using var result = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            return result.DownloadToArray();
        }

        /// <summary>
        /// The rearrangement written out: output (n, c, y r + dy, x r + dx) from input channel (dy r + dx) C + c (ONNX
        /// DCR), or c r² + dy r + dx (torch's pixel_shuffle).
        /// </summary>
        private static float[] Reference(TensorShape shape, int r, bool torchOrder) {
            var input = Values(shape.length);
            int n = shape[0], ci = shape[1], h = shape[2], w = shape[3], co = ci / (r * r);
            var output = new float[shape.length];
            int i = 0;
            for (int b = 0; b < n; b++) {
                for (int c = 0; c < co; c++) {
                    for (int oy = 0; oy < h * r; oy++) {
                        for (int ox = 0; ox < w * r; ox++) {
                            int block = oy % r * r + ox % r;
                            int channel = torchOrder ? c * r * r + block : block * co + c;
                            output[i++] = input[((b * ci + channel) * h + oy / r) * w + ox / r];
                        }
                    }
                }
            }
            return output;
        }

        private static readonly (TensorShape, int)[] SmallCases = {
            (new TensorShape(1, 12, 5, 7), 2), (new TensorShape(2, 18, 3, 4), 3), (new TensorShape(1, 4, 1, 1), 2),
        };

        [Test]
        public void DepthToSpace_MatchesInferenceEnginePixelShuffle([ValueSource(nameof(Backends))] BackendType backend,
            [ValueSource(nameof(SmallCases))] (TensorShape, int) c) {
            var (shape, blocksize) = c;
            var expected = Run(shape, blocksize, Op.InferenceEnginePixelShuffle, BackendType.CPU);
            Assert.That(expected, Is.EqualTo(Reference(shape, blocksize, false)), "Inference Engine's PixelShuffle on the CPU");
            Assert.That(Run(shape, blocksize, Op.DepthToSpace, backend), Is.EqualTo(expected));
        }

        [Test]
        public void PixelShuffle_HasTorchOrder([ValueSource(nameof(Backends))] BackendType backend,
            [ValueSource(nameof(SmallCases))] (TensorShape, int) c) {
            var (shape, blocksize) = c;
            Assert.That(Run(shape, blocksize, Op.PixelShuffle, backend), Is.EqualTo(Reference(shape, blocksize, true)));
        }

        /// <summary>
        /// 1024 x 1024 output pixels. On the GPU, Inference Engine's DepthToSpace dispatches 131072 thread groups on one
        /// axis for this size, and its output is wrong.
        /// </summary>
        [Test]
        public void DepthToSpace_OfLargeOutput_IsRight([Values(false, true)] bool torchOrder) {
            var shape = new TensorShape(1, 8, 512, 512);
            var op = torchOrder ? Op.PixelShuffle : Op.DepthToSpace;
            Assert.That(Run(shape, 2, op, BackendType.GPUCompute), Is.EqualTo(Reference(shape, 2, torchOrder)));
        }

        [Test]
        public void DepthToSpace_OfInts_CopiesTheValues([ValueSource(nameof(Backends))] BackendType backend) {
            var shape = new TensorShape(1, 4, 2, 3);
            var values = new int[shape.length];
            for (int i = 0; i < values.Length; i++) {
                values[i] = i * 1000003 - 5;
            }
            var graph = new FunctionalGraph();
            var x = graph.AddInput<int>(shape);
            using var worker = new Worker(graph.Compile(x.DepthToSpace(2)), backend);
            using var input = new Tensor<int>(shape, values);
            worker.Schedule(input);
            using var result = (worker.PeekOutput() as Tensor<int>).ReadbackAndClone();
            var output = result.DownloadToArray();
            var expected = new int[] {
                values[0], values[6], values[1], values[7], values[2], values[8],
                values[12], values[18], values[13], values[19], values[14], values[20],
                values[3], values[9], values[4], values[10], values[5], values[11],
                values[15], values[21], values[16], values[22], values[17], values[23],
            };
            Assert.That(output, Is.EqualTo(expected));
        }
    }
}
