using System;
using System.IO;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;
using Random = System.Random;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// A float16 KV cache (<see cref="HalfPrecision.Apply"/>) that goes through <see cref="Attention.UpdateCache"/>
    /// into <see cref="Attention.ScaledDotProductAttention"/> without casts, as a float16 model keeps its cache.
    /// </summary>
    public class HalfCacheTest {

        private const int KeyHeads = 2, Heads = 4;
        private const float Scale = 0.25f;

        private static ModelFile Open(string path, int size, bool merged) {
            var graph = new FunctionalGraph();
            var past = graph.AddInput<float>(new DynamicTensorShape(1, KeyHeads, -1, size), "past");
            var states = graph.AddInput<float>(merged ? new DynamicTensorShape(1, -1, KeyHeads * size) : new DynamicTensorShape(1, KeyHeads, -1, size), "states");
            var position = graph.AddInput<int>(new DynamicTensorShape(-1), "cache_position");
            var query = graph.AddInput<float>(new DynamicTensorShape(1, Heads, -1, size), "query");
            var cache = Attention.UpdateCache(past, states * 1f, position);
            // With merged states, the attention merges the heads too, as the graphs of the GGUF models do.
            var output = Attention.ScaledDotProductAttention(query, cache, cache, null, Scale, merged);
            var model = graph.Compile(cache, output);
            ModelWriter.Save(path, model);
            var file = ModelFile.Open(path);
            Assert.That(file.UseHalfPrecision(new[] { "past" }, new[] { file.Outputs[0].name }), Is.EqualTo(2));
            return file;
        }

        private static float[] Values(int count, int seed) {
            var random = new Random(seed);
            var values = new float[count];
            for (int i = 0; i < values.Length; i++) {
                values[i] = (float)random.NextDouble() * 2 - 1;
            }
            return values;
        }

        private static float Round(float x) => Mathf.HalfToFloat(Mathf.FloatToHalf(x));

        private static short[] ToHalf(float[] values) => Array.ConvertAll(values, x => (short)Mathf.FloatToHalf(x));

        /// <summary>The attention of each query head over all positions of the cache, in double.</summary>
        private static float[] Attend(float[] query, int queries, float[] cache, int length, int size) {
            var output = new float[Heads * queries * size];
            var p = new double[length];
            for (int h = 0; h < Heads; h++) {
                int kh = h / (Heads / KeyHeads);
                for (int i = 0; i < queries; i++) {
                    double max = double.MinValue;
                    for (int j = 0; j < length; j++) {
                        double dot = 0;
                        for (int d = 0; d < size; d++) {
                            dot += query[(h * queries + i) * size + d] * cache[(kh * length + j) * size + d];
                        }
                        p[j] = dot * Scale;
                        max = Math.Max(max, p[j]);
                    }
                    double sum = 0;
                    for (int j = 0; j < length; j++) {
                        p[j] = Math.Exp(p[j] - max);
                        sum += p[j];
                    }
                    for (int c = 0; c < size; c++) {
                        double acc = 0;
                        for (int j = 0; j < length; j++) {
                            acc += p[j] * cache[(kh * length + j) * size + c];
                        }
                        output[(h * queries + i) * size + c] = (float)(acc / sum);
                    }
                }
            }
            return output;
        }

        /// <summary>
        /// The new rows go into the float16 cache, after it (dynamic) or in place (static), and the attention reads
        /// the float16 cache: with the kernel for a few queries, the flash kernel, and MatMul for a size above 128.
        /// </summary>
        [Test]
        public void Run_WritesAndReadsTheFloat16Cache([Values] bool inPlace, [Values(1, 70)] int queries, [Values(16, 160)] int size,
            [Values] bool merged) {
            string path = Path.Combine(Path.GetTempPath(), "HalfCacheTest.sentis");
            try {
                using var file = Open(path, size, merged);
                Assert.That(file.Inputs[0].dataType, Is.EqualTo(DataType.Short));
                using var worker = file.CreateWorker(BackendType.GPUCompute);
                int length = inPlace ? 300 : 297, tokens = 3, position = 297;
                int outLength = inPlace ? length : length + tokens;
                float[] pastValues = Array.ConvertAll(Values(KeyHeads * length * size, 1), Round);
                float[] stateValues = Values(KeyHeads * tokens * size, 2);
                float[] queryValues = Values(Heads * queries * size, 3);
                var expected = new float[KeyHeads * outLength * size];
                for (int r = 0; r < KeyHeads; r++) {
                    for (int t = 0; t < outLength; t++) {
                        for (int c = 0; c < size; c++) {
                            expected[(r * outLength + t) * size + c] = t >= position
                                ? Round(stateValues[(r * tokens + t - position) * size + c])
                                : pastValues[(r * length + t) * size + c];
                        }
                    }
                }

                Tensor past = new Tensor<short>(new TensorShape(1, KeyHeads, length, size), ToHalf(pastValues));
                // Merged: the states as (1, tokens, heads * size), as the value projection gives them.
                var mergedValues = new float[stateValues.Length];
                for (int r = 0; r < KeyHeads; r++) {
                    for (int t = 0; t < tokens; t++) {
                        Array.Copy(stateValues, (r * tokens + t) * size, mergedValues, (t * KeyHeads + r) * size, size);
                    }
                }
                using var states = merged
                    ? new Tensor<float>(new TensorShape(1, tokens, KeyHeads * size), mergedValues)
                    : new Tensor<float>(new TensorShape(1, KeyHeads, tokens, size), stateValues);
                using var cachePosition = new Tensor<int>(new TensorShape(tokens), new[] { position, position + 1, position + 2 });
                using var query = new Tensor<float>(new TensorShape(1, Heads, queries, size), queryValues);
                Assert.That(worker.TryGiveInput(0, past), Is.True);
                worker.SetInput(1, states);
                worker.SetInput(2, cachePosition);
                worker.SetInput(3, query);
                worker.Schedule();
                using var cache = worker.TakeOutput(0);
                Assert.That(cache.dataType, Is.EqualTo(DataType.Short));
                Assert.That(cache.shape, Is.EqualTo(new TensorShape(1, KeyHeads, outLength, size)));
                if (inPlace) {
                    // No cast: the given cache is the output.
                    Assert.That(cache, Is.SameAs(past));
                }
                using (var cpu = (cache as Tensor<short>).ReadbackAndClone()) {
                    float[] actual = Array.ConvertAll(cpu.DownloadToArray(), x => Mathf.HalfToFloat((ushort)x));
                    Assert.That(actual, Is.EqualTo(expected));
                }
                using var output = (worker.PeekOutput(1) as Tensor<float>).ReadbackAndClone();
                float[] attended = Attend(queryValues, queries, expected, outLength, size);
                if (merged) {
                    // (1, queries, heads * size).
                    var mergedOutput = new float[attended.Length];
                    for (int h = 0; h < Heads; h++) {
                        for (int i = 0; i < queries; i++) {
                            Array.Copy(attended, (h * queries + i) * size, mergedOutput, (i * Heads + h) * size, size);
                        }
                    }
                    attended = mergedOutput;
                }
                Assert.That(output.DownloadToArray(), Is.EqualTo(attended).Within(1e-4f));
            } finally {
                File.Delete(path);
            }
        }
    }
}
