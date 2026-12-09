using System;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using Random = System.Random;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// <see cref="Attention.UseScaledDotProductAttention"/> and <see cref="Attention.UseUpdateCache"/> on attention
    /// as an export of transformers writes it.
    /// </summary>
    public class AttentionFusionTest {

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };

        private const int Heads = 4, KeyHeads = 2, Queries = 3, Keys = 6, Size = 8;
        private const float Scale = 0.35f;

        /// <summary>
        /// The eager attention of transformers: <c>repeat_kv</c> of the key and the value (Unsqueeze, Expand, Reshape),
        /// MatMul with the transposed key, a scale, the mask, Softmax and MatMul with the value.
        /// </summary>
        private static Model EagerAttention(bool repeat) {
            var graph = new FunctionalGraph();
            int keyHeads = repeat ? KeyHeads : Heads;
            var query = graph.AddInput<float>(new DynamicTensorShape(1, Heads, Queries, Size), "query");
            var key = graph.AddInput<float>(new DynamicTensorShape(1, keyHeads, Keys, Size), "key");
            var value = graph.AddInput<float>(new DynamicTensorShape(1, keyHeads, Keys, Size), "value");
            var mask = graph.AddInput<float>(new DynamicTensorShape(1, 1, Queries, Keys), "mask");
            FunctionalTensor RepeatKv(FunctionalTensor x) => repeat
                ? x.Unsqueeze(2).BroadcastTo(new[] { 1, KeyHeads, Heads / KeyHeads, Keys, Size }).Reshape(new[] { 1, Heads, Keys, Size })
                : x;
            // The key and the value go through a layer first, as in a model.
            var scores = Functional.MatMul(query, RepeatKv(key * 1f).Transpose(2, 3)) * Scale + mask;
            var output = Functional.MatMul(Functional.Softmax(scores, -1), RepeatKv(value * 1f));
            return graph.Compile(output);
        }

        private static Tensor<float> Values(TensorShape shape, int seed, float low = -1, float high = 1) {
            var random = new Random(seed);
            var values = new float[shape.length];
            for (int i = 0; i < values.Length; i++) {
                values[i] = low + (float)random.NextDouble() * (high - low);
            }
            return new Tensor<float>(shape, values);
        }

        private static float[] Run(Model model, BackendType backend, bool repeat) {
            int keyHeads = repeat ? KeyHeads : Heads;
            using var worker = new Worker(model, backend);
            using var query = Values(new TensorShape(1, Heads, Queries, Size), 1);
            using var key = Values(new TensorShape(1, keyHeads, Keys, Size), 2);
            using var value = Values(new TensorShape(1, keyHeads, Keys, Size), 3);
            // A causal mask: query i sees the keys up to Keys - Queries + i.
            var maskValues = new float[Queries * Keys];
            for (int i = 0; i < Queries; i++) {
                for (int j = 0; j < Keys; j++) {
                    maskValues[i * Keys + j] = j <= Keys - Queries + i ? 0 : float.MinValue;
                }
            }
            using var mask = new Tensor<float>(new TensorShape(1, 1, Queries, Keys), maskValues);
            worker.Schedule(query, key, value, mask);
            using var output = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            return output.DownloadToArray();
        }

        /// <summary>
        /// The eager attention becomes one ScaledDotProductAttention layer, which reads the key and the value before
        /// repeat_kv, and gives the same result.
        /// </summary>
        [Test]
        public void UseScaledDotProductAttention_ReplacesTheEagerAttention([ValueSource(nameof(Backends))] BackendType backend, [Values] bool repeat) {
            float[] expected = Run(EagerAttention(repeat), backend, repeat);
            var model = EagerAttention(repeat);
            string before = string.Join(" | ", model.layers);
            Assert.That(Attention.UseScaledDotProductAttention(model), Is.EqualTo(1), before);
            var names = model.layers.Select(l => l.GetType().Name).ToArray();
            Assert.That(names.Count(n => n == "ScaledDotProductAttention"), Is.EqualTo(1));
            Assert.That(names.Intersect(new[] { "Softmax", "Expand", "Transpose", "MatMul" }), Is.Empty, "the layers of the eager attention are removed");
            Assert.That(Run(model, backend, repeat), Is.EqualTo(expected).Within(1e-5f));
        }

        /// <summary>
        /// ZeroCopyReshape before the fusion: the fusion finds repeat_kv in the ZeroCopyView layers as it finds it in
        /// the Reshape and Unsqueeze layers, so the order of the two edits does not matter.
        /// </summary>
        [Test]
        public void UseScaledDotProductAttention_AfterZeroCopyReshape_ReplacesTheEagerAttention([ValueSource(nameof(Backends))] BackendType backend) {
            float[] expected = Run(EagerAttention(true), backend, true);
            var model = EagerAttention(true);
            Assert.That(ZeroCopyReshape.Apply(model), Is.GreaterThan(0));
            Assert.That(Attention.UseScaledDotProductAttention(model), Is.EqualTo(1));
            var names = model.layers.Select(l => l.GetType().Name).ToArray();
            Assert.That(names.Intersect(new[] { "Softmax", "Expand", "Transpose", "MatMul" }), Is.Empty, "repeat_kv went into the layer");
            Assert.That(Run(model, backend, true), Is.EqualTo(expected).Within(1e-5f));
        }

        /// <summary>
        /// ModelOptimizations applies UpdateCache before HalfPrecision. In the other order, the cast that
        /// HalfPrecision puts after the cache input hides the Concat, and UpdateCache finds nothing.
        /// </summary>
        [Test]
        public void ModelOptimizations_AppliesUpdateCacheBeforeHalfPrecision() {
            var cache = new[] { "past_key_values.0.key" };
            var model = ConcatCache();
            var result = new ModelOptimizations {
                CachePastInputs = cache, CachePositionInput = "cache_position", HalfInputs = cache,
            }.Apply(model);
            Assert.That(result.CacheUpdates, Is.EqualTo(1), result.ToString());
            Assert.That(result.HalfPrecision, Is.EqualTo(1), result.ToString());

            var reversed = ConcatCache();
            Assert.That(HalfPrecision.Apply(reversed, cache, new string[0]), Is.EqualTo(1));
            Assert.That(Attention.UseUpdateCache(reversed, cache, "cache_position"), Is.EqualTo(0), "the reason for the order");
        }

        private static Model ConcatCache() {
            var graph = new FunctionalGraph();
            var past = graph.AddInput<float>(new DynamicTensorShape(1, KeyHeads, -1, Size), "past_key_values.0.key");
            var states = graph.AddInput<float>(new DynamicTensorShape(1, KeyHeads, -1, Size), "states");
            return graph.Compile(Functional.Concat(new[] { past, states * 1f }, -2));
        }

        /// <summary>
        /// The Concat of the cache becomes UpdateCache with a new input: positions after the cache append as the
        /// Concat did, positions inside a cache of fixed length write there.
        /// </summary>
        [Test]
        public void UseUpdateCache_ReplacesTheConcat([ValueSource(nameof(Backends))] BackendType backend) {
            var model = ConcatCache();
            Assert.That(Attention.UseUpdateCache(model, new[] { "past_key_values.0.key" }, "cache_position"), Is.EqualTo(1));
            Assert.That(model.inputs.Select(i => i.name), Is.EqualTo(new[] { "past_key_values.0.key", "states", "cache_position" }));
            Assert.That(model.layers.Select(l => l.GetType().Name), Has.None.EqualTo("Concat"));

            using var worker = new Worker(model, backend);
            using var states = Values(new TensorShape(1, KeyHeads, 2, Size), 2);
            float[] stateValues = states.DownloadToArray();
            foreach (var (length, position) in new[] { (5, 5), (8, 3) }) {
                using var past = Values(new TensorShape(1, KeyHeads, length, Size), 1);
                float[] pastValues = past.DownloadToArray();
                using var positions = new Tensor<int>(new TensorShape(2), new[] { position, position + 1 });
                worker.Schedule(past, states, positions);
                using var output = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
                int outLength = Math.Max(length, position + 2);
                Assert.That(output.shape, Is.EqualTo(new TensorShape(1, KeyHeads, outLength, Size)));
                var expected = new float[KeyHeads * outLength * Size];
                for (int h = 0; h < KeyHeads; h++) {
                    for (int t = 0; t < outLength; t++) {
                        for (int c = 0; c < Size; c++) {
                            expected[(h * outLength + t) * Size + c] = t >= position && t < position + 2
                                ? stateValues[(h * 2 + t - position) * Size + c]
                                : pastValues[(h * length + t) * Size + c];
                        }
                    }
                }
                Assert.That(output.DownloadToArray(), Is.EqualTo(expected));
            }
        }

        /// <summary>A cache input that another layer reads too stays a Concat, and the model gets no new input.</summary>
        [Test]
        public void UseUpdateCache_CacheWithOtherReaders_StaysAsItIs() {
            var graph = new FunctionalGraph();
            var past = graph.AddInput<float>(new DynamicTensorShape(1, KeyHeads, -1, Size), "past_key_values.0.key");
            var states = graph.AddInput<float>(new DynamicTensorShape(1, KeyHeads, -1, Size), "states");
            var model = graph.Compile(Functional.Concat(new[] { past, states * 1f }, -2), past * 2f);
            Assert.That(Attention.UseUpdateCache(model, new[] { "past_key_values.0.key" }, "cache_position"), Is.EqualTo(0));
            Assert.That(model.inputs.Count, Is.EqualTo(2));
        }
    }
}
