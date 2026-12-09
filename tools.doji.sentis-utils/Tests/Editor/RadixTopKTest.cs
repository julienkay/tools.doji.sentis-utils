using System;
using NUnit.Framework;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// <see cref="RadixTopK"/> on the GPU against the TopK of Inference Engine on the CPU: the same values and indices.
    /// </summary>
    public class RadixTopKTest {

        [TearDown]
        public void Collect() {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
        }

        private enum Data {
            /// <summary>Uniform values in -1 to 1.</summary>
            Random,
            /// <summary>Few different values: many ties at the k-th value.</summary>
            Ties,
            /// <summary>Mostly zeros (+0 and -0), a few positive values: as a keypoint score map.</summary>
            Sparse,
        }

        private static float[] Values(int count, Data data, int seed) {
            var random = new System.Random(seed);
            var values = new float[count];
            for (int i = 0; i < count; i++) {
                values[i] = data switch {
                    Data.Ties => random.Next(-3, 4) * 0.5f,
                    Data.Sparse => random.Next(0, 25) == 0 ? (float)random.NextDouble() : (random.Next(0, 2) == 0 ? 0f : -0f),
                    _ => (float)(random.NextDouble() * 2 - 1),
                };
            }
            return values;
        }

        private static Model Build(TensorShape shape, int k, int dim, bool largest, DataType dataType) {
            var graph = new FunctionalGraph();
            var x = dataType == DataType.Int ? graph.AddInput<int>(shape) : graph.AddInput<float>(shape);
            var outputs = F.TopK(x, k, dim, largest, true);
            return graph.Compile(outputs[0], outputs[1]);
        }

        private static T[] Read<T>(Tensor tensor) where T : unmanaged {
            if (tensor.dataOnBackend is ComputeTensorData gpu) {
                var values = new T[tensor.shape.length];
                gpu.buffer.GetData(values, 0, 0, values.Length);
                return values;
            }
            return (tensor as Tensor<T>).DownloadToArray();
        }

        private static (float[] values, int[] indices) Run(Model model, TensorShape shape, float[] input, DataType dataType, BackendType backend) {
            using var worker = new Worker(model, backend);
            using Tensor x = dataType == DataType.Int
                ? new Tensor<int>(shape, Array.ConvertAll(input, v => (int)Math.Round(v * 1000)))
                : new Tensor<float>(shape, input);
            worker.Schedule(x);
            var values = worker.PeekOutput(0);
            var indices = worker.PeekOutput(1);
            float[] v = dataType == DataType.Int ? Array.ConvertAll(Read<int>(values), i => (float)i) : Read<float>(values);
            return (v, Read<int>(indices));
        }

        private static void AssertSame((float[] values, int[] indices) expected, (float[] values, int[] indices) actual) {
            Assert.That(actual.indices.Length, Is.EqualTo(expected.indices.Length));
            for (int i = 0; i < expected.indices.Length; i++) {
                if (expected.indices[i] != actual.indices[i] || expected.values[i] != actual.values[i]) {
                    Assert.Fail($"at {i}: expected index {expected.indices[i]} value {expected.values[i]}, got index {actual.indices[i]} value {actual.values[i]}");
                }
            }
        }

        private static readonly (string name, TensorShape shape, int k, int dim, bool largest, Data data, DataType dataType)[] Cases = {
            ("keypoint map 752 x 1024, k 2048", new TensorShape(1, 770048), 2048, -1, true, Data.Sparse, DataType.Float),
            ("random, k 1000", new TensorShape(1, 50000), 1000, -1, true, Data.Random, DataType.Float),
            ("ties, k 1000", new TensorShape(1, 5000), 1000, -1, true, Data.Ties, DataType.Float),
            ("ties, smallest", new TensorShape(2, 5000), 777, -1, false, Data.Ties, DataType.Float),
            ("random, smallest", new TensorShape(3, 4000), 50, 1, false, Data.Random, DataType.Float),
            ("k 1", new TensorShape(4, 3000), 1, -1, true, Data.Random, DataType.Float),
            ("k equals the row", new TensorShape(2, 300), 300, -1, true, Data.Ties, DataType.Float),
            ("inner axis", new TensorShape(3, 1000, 5), 10, 1, true, Data.Ties, DataType.Float),
            ("first axis", new TensorShape(600, 7), 33, 0, false, Data.Random, DataType.Float),
            ("many rows", new TensorShape(5000, 300), 7, -1, true, Data.Ties, DataType.Float),
            ("k 3000, sort in GPU memory", new TensorShape(2, 20000), 3000, -1, true, Data.Ties, DataType.Float),
            ("k 2049, sort in GPU memory", new TensorShape(1, 9000), 2049, -1, false, Data.Random, DataType.Float),
            ("int, ties", new TensorShape(2, 6000), 500, -1, true, Data.Ties, DataType.Int),
            ("int, smallest", new TensorShape(1, 6000), 123, -1, false, Data.Random, DataType.Int),
            ("short row: Inference Engine's TopK", new TensorShape(10, 100), 5, -1, true, Data.Random, DataType.Float),
        };

        private static string[] CaseNames() => Array.ConvertAll(Cases, c => c.name);

        [Test]
        public void RadixTopK_MatchesTopK([ValueSource(nameof(CaseNames))] string name) {
            var c = Array.Find(Cases, x => x.name == name);
            var input = Values(c.shape.length, c.data, 7);
            var model = Build(c.shape, c.k, c.dim, c.largest, c.dataType);
            var expected = Run(model, c.shape, input, c.dataType, BackendType.CPU);
            Assert.That(RadixTopK.Apply(model), Is.EqualTo(1));
            AssertSame(expected, Run(model, c.shape, input, c.dataType, BackendType.GPUCompute));
            AssertSame(expected, Run(model, c.shape, input, c.dataType, BackendType.CPU));
        }

        /// <summary>More rows than thread groups on one axis of a dispatch (65535).</summary>
        [Test]
        public void RadixTopK_AboveDispatchLimit_MatchesTopK() {
            var shape = new TensorShape(70000, 256);
            var input = Values(shape.length, Data.Ties, 11);
            var model = Build(shape, 3, -1, true, DataType.Float);
            var expected = Run(model, shape, input, DataType.Float, BackendType.CPU);
            Assert.That(RadixTopK.Apply(model), Is.EqualTo(1));
            AssertSame(expected, Run(model, shape, input, DataType.Float, BackendType.GPUCompute));
        }
    }
}
