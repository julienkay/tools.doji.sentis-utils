using System;
using NUnit.Framework;
using Unity.InferenceEngine;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// <see cref="LargeTranspose"/> against the Transpose of Inference Engine on the CPU, which has no dispatch limit.
    /// The large cases swap blocks of more than 1048560 values, the limit of Inference Engine's GPU Transpose2D.
    /// </summary>
    public class LargeTransposeTest {

        private static Model Build(TensorShape input, int[] permutation, DataType type) {
            var graph = new FunctionalGraph();
            var x = type == DataType.Int ? graph.AddInput<int>(input) : graph.AddInput<float>(input);
            return graph.Compile(x.Permute(permutation));
        }

        private static Tensor Input(TensorShape shape, DataType type) {
            if (type == DataType.Int) {
                var ints = new int[shape.length];
                for (int i = 0; i < ints.Length; i++) {
                    ints[i] = i * 31 - 7;
                }
                return new Tensor<int>(shape, ints);
            }
            var floats = new float[shape.length];
            for (int i = 0; i < floats.Length; i++) {
                floats[i] = (i * 7919 % 1000) * 0.002f - 1f;
            }
            return new Tensor<float>(shape, floats);
        }

        /// <summary>The output as 32-bit words, read back from the GPU without a readback request.</summary>
        private static int[] Run(Model model, TensorShape input, DataType type, BackendType backend) {
            using var worker = new Worker(model, backend);
            using var x = Input(input, type);
            worker.Schedule(x);
            var output = worker.PeekOutput();
            var words = new int[output.shape.length];
            if (output.dataOnBackend is ComputeTensorData gpu) {
                gpu.buffer.GetData(words, 0, 0, words.Length);
            } else if (output is Tensor<int> ints) {
                ints.DownloadToArray().CopyTo(words, 0);
            } else {
                var floats = ((Tensor<float>)output).DownloadToArray();
                Buffer.BlockCopy(floats, 0, words, 0, floats.Length * 4);
            }
            return words;
        }

        private static readonly (TensorShape input, int[] permutation, DataType type)[] Cases = {
            // Channels first to channels last of a 1024 x 1024 image: 65536 thread groups along x.
            (new TensorShape(3, 1024, 1024), new[] { 1, 2, 0 }, DataType.Float),
            (new TensorShape(3, 1024, 1024), new[] { 1, 2, 0 }, DataType.Int),
            // Back again: 65536 groups along y.
            (new TensorShape(1024, 1024, 3), new[] { 2, 0, 1 }, DataType.Float),
            // Both axes of the tile not multiples of 16, and a batch axis of 1.
            (new TensorShape(1, 1100007, 5), new[] { 0, 2, 1 }, DataType.Float),
            // Below the limit: the Transpose of Inference Engine.
            (new TensorShape(3, 64, 64), new[] { 1, 2, 0 }, DataType.Float),
            (new TensorShape(2, 3, 4, 5), new[] { 0, 3, 1, 2 }, DataType.Float),
        };

        [Test]
        public void Apply_MatchesTheCpu([ValueSource(nameof(Cases))] (TensorShape, int[], DataType) c) {
            var (input, permutation, type) = c;
            var expected = Run(Build(input, permutation, type), input, type, BackendType.CPU);
            var model = Build(input, permutation, type);
            Assert.That(LargeTranspose.Apply(model), Is.EqualTo(1));
            var actual = Run(model, input, type, BackendType.GPUCompute);
            Assert.That(actual.Length, Is.EqualTo(expected.Length));
            for (int i = 0; i < expected.Length; i++) {
                if (actual[i] != expected[i]) {
                    Assert.Fail($"first difference at {i} of {expected.Length}: expected {expected[i]}, got {actual[i]}");
                }
            }
        }
    }
}
