using System.IO;
using NUnit.Framework;
using Unity.InferenceEngine;

namespace Doji.AI.Editor.Tests {

    public class CacheUpdateTest {

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };

        private const int Batch = 2, Heads = 3, Size = 5;

        private static Model CreateModel() {
            var graph = new FunctionalGraph();
            var past = graph.AddInput<float>(new DynamicTensorShape(Batch, Heads, -1, Size));
            var states = graph.AddInput<float>(new DynamicTensorShape(Batch, Heads, -1, Size));
            var position = graph.AddInput<int>(new DynamicTensorShape(-1));
            // The states go through a layer first, as the keys of a model do.
            return graph.Compile(Attention.UpdateCache(past, states * 1f, position));
        }

        private static float[] Values(int length, float offset) {
            var values = new float[Batch * Heads * length * Size];
            for (int i = 0; i < values.Length; i++) {
                values[i] = offset + i;
            }
            return values;
        }

        /// <summary>The cache with the states at <paramref name="position"/>, row by row.</summary>
        private static float[] Expected(float[] past, int length, float[] states, int tokens, int position) {
            int outLength = System.Math.Max(length, position + tokens);
            var expected = new float[Batch * Heads * outLength * Size];
            for (int r = 0; r < Batch * Heads; r++) {
                for (int t = 0; t < outLength; t++) {
                    for (int c = 0; c < Size; c++) {
                        expected[(r * outLength + t) * Size + c] = t >= position && t < position + tokens
                            ? states[(r * tokens + t - position) * Size + c]
                            : past[(r * length + t) * Size + c];
                    }
                }
            }
            return expected;
        }

        private static int[] Positions(int position, int tokens) {
            var positions = new int[tokens];
            for (int i = 0; i < tokens; i++) {
                positions[i] = position + i;
            }
            return positions;
        }

        /// <summary>Positions from the end of the cache on append the states, as <c>torch.cat</c>.</summary>
        [Test]
        public void Update_AtTheEnd_AppendsTheStates([ValueSource(nameof(Backends))] BackendType backend, [Values(0, 4)] int length) {
            using var worker = new Worker(CreateModel(), backend);
            float[] pastValues = Values(length, 0), stateValues = Values(2, 1000);
            using var past = new Tensor<float>(new TensorShape(Batch, Heads, length, Size), pastValues);
            using var states = new Tensor<float>(new TensorShape(Batch, Heads, 2, Size), stateValues);
            using var position = new Tensor<int>(new TensorShape(2), Positions(length, 2));
            worker.Schedule(past, states, position);
            using var output = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            Assert.That(output.shape, Is.EqualTo(new TensorShape(Batch, Heads, length + 2, Size)));
            Assert.That(output.DownloadToArray(), Is.EqualTo(Expected(pastValues, length, stateValues, 2, length)));
        }

        /// <summary>Positions inside the cache write the states there, as <c>index_copy_</c>.</summary>
        [Test]
        public void Update_InsideTheCache_WritesTheStatesAtTheirPositions([ValueSource(nameof(Backends))] BackendType backend) {
            using var worker = new Worker(CreateModel(), backend);
            float[] pastValues = Values(6, 0), stateValues = Values(2, 1000);
            using var past = new Tensor<float>(new TensorShape(Batch, Heads, 6, Size), pastValues);
            using var states = new Tensor<float>(new TensorShape(Batch, Heads, 2, Size), stateValues);
            using var position = new Tensor<int>(new TensorShape(2), Positions(3, 2));
            worker.Schedule(past, states, position);
            using var output = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            Assert.That(output.DownloadToArray(), Is.EqualTo(Expected(pastValues, 6, stateValues, 2, 3)));
            // The worker does not own the input, so the input stays as it was.
            using var input = past.ReadbackAndClone();
            Assert.That(input.DownloadToArray(), Is.EqualTo(pastValues));
        }

        /// <summary>
        /// A cache given to a worker of <see cref="ModelFile.CreateWorker"/> is the output, written in place, step
        /// after step.
        /// </summary>
        [TestCaseSource(nameof(Backends))]
        public void Update_OfAGivenCache_WritesInPlace(BackendType backend) {
            string path = Path.Combine(Path.GetTempPath(), "CacheUpdateTest.sentis");
            ModelWriter.Save(path, CreateModel());
            try {
                using var file = ModelFile.Open(path);
                using var worker = file.CreateWorker(backend);
                float[] expected = new float[Batch * Heads * 6 * Size];
                Tensor cache = new Tensor<float>(new TensorShape(Batch, Heads, 6, Size), (float[])expected.Clone());
                try {
                    for (int step = 0; step < 3; step++) {
                        float[] stateValues = Values(2, 1000 * (step + 1));
                        using var states = new Tensor<float>(new TensorShape(Batch, Heads, 2, Size), stateValues);
                        using var position = new Tensor<int>(new TensorShape(2), Positions(2 * step, 2));
                        Assert.That(worker.TryGiveInput(0, cache), Is.True);
                        worker.SetInput(1, states);
                        worker.SetInput(2, position);
                        worker.Schedule();
                        var output = worker.TakeOutput(0);
                        Assert.That(output, Is.SameAs(cache));
                        cache = output;
                        expected = Expected(expected, 6, stateValues, 2, 2 * step);
                        using var cpu = (cache as Tensor<float>).ReadbackAndClone();
                        Assert.That(cpu.DownloadToArray(), Is.EqualTo(expected));
                    }
                } finally {
                    cache.Dispose();
                }
            } finally {
                File.Delete(path);
            }
        }

        /// <summary>(batch, heads, tokens, size) values as (batch, tokens, heads * size), as a projection gives them.</summary>
        private static float[] Merge(float[] values, int tokens) {
            var merged = new float[values.Length];
            for (int b = 0; b < Batch; b++) {
                for (int h = 0; h < Heads; h++) {
                    for (int t = 0; t < tokens; t++) {
                        System.Array.Copy(values, ((b * Heads + h) * tokens + t) * Size, merged, ((b * tokens + t) * Heads + h) * Size, Size);
                    }
                }
            }
            return merged;
        }

        /// <summary>States with the heads merged go to the same places as (batch, heads, tokens, size) states.</summary>
        [Test]
        public void Update_WithMergedHeads_WritesEachHeadToItsRow([ValueSource(nameof(Backends))] BackendType backend,
            [Values(0, 2, 4)] int position) {
            var graph = new FunctionalGraph();
            var pastInput = graph.AddInput<float>(new DynamicTensorShape(Batch, Heads, -1, Size));
            var statesInput = graph.AddInput<float>(new DynamicTensorShape(Batch, -1, Heads * Size));
            var positionInput = graph.AddInput<int>(new DynamicTensorShape(-1));
            using var worker = new Worker(graph.Compile(Attention.UpdateCache(pastInput, statesInput * 1f, positionInput)), backend);
            const int length = 4, tokens = 2;
            float[] pastValues = Values(length, 0), stateValues = Values(tokens, 1000);
            using var past = new Tensor<float>(new TensorShape(Batch, Heads, length, Size), pastValues);
            using var states = new Tensor<float>(new TensorShape(Batch, tokens, Heads * Size), Merge(stateValues, tokens));
            using var positions = new Tensor<int>(new TensorShape(tokens), Positions(position, tokens));
            worker.Schedule(past, states, positions);
            using var output = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            Assert.That(output.DownloadToArray(), Is.EqualTo(Expected(pastValues, length, stateValues, tokens, position)));
        }

        [Test]
        public void Update_PastTheEnd_Throws() {
            using var worker = new Worker(CreateModel(), BackendType.CPU);
            using var past = new Tensor<float>(new TensorShape(Batch, Heads, 3, Size));
            using var states = new Tensor<float>(new TensorShape(Batch, Heads, 2, Size));
            using var position = new Tensor<int>(new TensorShape(2), Positions(2, 2));
            Assert.That(() => worker.Schedule(past, states, position), Throws.InstanceOf<System.ArgumentOutOfRangeException>());
        }
    }
}
