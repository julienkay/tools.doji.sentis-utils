using System;
using System.IO;
using NUnit.Framework;
using Unity.InferenceEngine;
using Random = System.Random;

namespace Doji.AI.Editor.Tests {

    public class ScaledDotProductAttentionTest {

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };

        private const int Batch = 2, Heads = 4, KeyHeads = 2;
        private const float Scale = 0.25f;

        /// <summary>The shapes of the mask: none, the same for all, one for each batch, one for each batch and head.</summary>
        public enum MaskKind { None, Shared, PerBatch, PerHead }

        private sealed class Case {
            public int queries, keys, size, valueSize;
            public MaskKind maskKind;
            public bool mergeHeads;
            public float[] q, k, v, mask;

            public Case(int queries, int keys, int size, int valueSize, MaskKind maskKind) {
                this.queries = queries;
                this.keys = keys;
                this.size = size;
                this.valueSize = valueSize;
                this.maskKind = maskKind;
                q = Values(Batch * Heads * queries * size, 1);
                k = Values(Batch * KeyHeads * keys * size, 2);
                v = Values(Batch * KeyHeads * keys * valueSize, 3);
                if (maskKind != MaskKind.None) {
                    var shape = MaskShape;
                    var random = new Random(4);
                    mask = new float[shape.length];
                    for (int i = 0; i < mask.Length; i++) {
                        // Key 0 stays visible, so that no row is masked completely.
                        mask[i] = i % keys != 0 && random.NextDouble() < 0.3 ? -1e9f : 0;
                    }
                }
            }

            public TensorShape QueryShape => new(Batch, Heads, queries, size);
            public TensorShape KeyShape => new(Batch, KeyHeads, keys, size);
            public TensorShape ValueShape => new(Batch, KeyHeads, keys, valueSize);

            public TensorShape MaskShape => maskKind switch {
                MaskKind.Shared => new TensorShape(queries, keys),
                MaskKind.PerBatch => new TensorShape(Batch, 1, 1, keys),
                _ => new TensorShape(Batch, Heads, queries, keys),
            };

            private int MaskIndex(int b, int h, int i, int j) => maskKind switch {
                MaskKind.Shared => i * keys + j,
                MaskKind.PerBatch => b * keys + j,
                _ => ((b * Heads + h) * queries + i) * keys + j,
            };

            public Model CreateModel() {
                var graph = new FunctionalGraph();
                var query = graph.AddInput<float>(QueryShape);
                var key = graph.AddInput<float>(KeyShape);
                var value = graph.AddInput<float>(ValueShape);
                var maskInput = maskKind == MaskKind.None ? null : graph.AddInput<float>(MaskShape);
                return graph.Compile(Attention.ScaledDotProductAttention(query, key, value, maskInput, Scale, mergeHeads));
            }

            /// <summary>The attention in double, one query head after the other.</summary>
            public float[] Expected() {
                var output = new float[Batch * Heads * queries * valueSize];
                var scores = new double[keys];
                for (int b = 0; b < Batch; b++) {
                    for (int h = 0; h < Heads; h++) {
                        int kh = h / (Heads / KeyHeads);
                        for (int i = 0; i < queries; i++) {
                            double max = double.MinValue;
                            for (int j = 0; j < keys; j++) {
                                double dot = 0;
                                for (int d = 0; d < size; d++) {
                                    dot += q[((b * Heads + h) * queries + i) * size + d] * k[((b * KeyHeads + kh) * keys + j) * size + d];
                                }
                                scores[j] = dot * Scale + (mask != null ? mask[MaskIndex(b, h, i, j)] : 0);
                                max = Math.Max(max, scores[j]);
                            }
                            double sum = 0;
                            for (int j = 0; j < keys; j++) {
                                scores[j] = Math.Exp(scores[j] - max);
                                sum += scores[j];
                            }
                            for (int c = 0; c < valueSize; c++) {
                                double acc = 0;
                                for (int j = 0; j < keys; j++) {
                                    acc += scores[j] * v[((b * KeyHeads + kh) * keys + j) * valueSize + c];
                                }
                                output[((b * Heads + h) * queries + i) * valueSize + c] = (float)(acc / sum);
                            }
                        }
                    }
                }
                return output;
            }

            public float[] Run(Model model, BackendType backend) {
                using var worker = new Worker(model, backend);
                using var tq = new Tensor<float>(QueryShape, q);
                using var tk = new Tensor<float>(KeyShape, k);
                using var tv = new Tensor<float>(ValueShape, v);
                using var tm = mask != null ? new Tensor<float>(MaskShape, mask) : null;
                if (tm != null) {
                    worker.Schedule(tq, tk, tv, tm);
                } else {
                    worker.Schedule(tq, tk, tv);
                }
                using var output = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
                Assert.That(output.shape, Is.EqualTo(mergeHeads ? new TensorShape(Batch, queries, Heads * valueSize)
                    : new TensorShape(Batch, Heads, queries, valueSize)));
                return output.DownloadToArray();
            }

            /// <summary><see cref="Expected"/>, as (batch, queries, heads * value size) with <see cref="mergeHeads"/>.</summary>
            public float[] ExpectedOutput() {
                var output = Expected();
                if (!mergeHeads) {
                    return output;
                }
                var merged = new float[output.Length];
                for (int b = 0; b < Batch; b++) {
                    for (int h = 0; h < Heads; h++) {
                        for (int i = 0; i < queries; i++) {
                            Array.Copy(output, ((b * Heads + h) * queries + i) * valueSize, merged, ((b * queries + i) * Heads + h) * valueSize, valueSize);
                        }
                    }
                }
                return merged;
            }
        }

        private static float[] Values(int count, int seed) {
            var random = new Random(seed);
            var values = new float[count];
            for (int i = 0; i < count; i++) {
                values[i] = (float)random.NextDouble() * 2 - 1;
            }
            return values;
        }

        /// <summary>
        /// One and a few queries run the kernel that splits the keys on the GPU, with one split and with several. 70
        /// queries run the flash kernel, or MatMul and Softmax for a mask that it does not read.
        /// </summary>
        [Test]
        public void Run_GivesTheAttention([ValueSource(nameof(Backends))] BackendType backend, [Values(1, 3, 70)] int queries,
            [Values(5, 600)] int keys, [Values] MaskKind mask) {
            var test = new Case(queries, keys, 16, 24, mask);
            Assert.That(test.Run(test.CreateModel(), backend), Is.EqualTo(test.Expected()).Within(1e-4f));
        }

        /// <summary>
        /// More than 65535 query rows of all heads (2 x 4 x 8200) run the flash kernel, as a 1024 x 1024 image of a
        /// diffusion transformer with 24 heads does.
        /// </summary>
        [Test]
        public void Run_GivesTheAttentionForManyQueries([ValueSource(nameof(Backends))] BackendType backend) {
            var test = new Case(8200, 40, 8, 8, MaskKind.None);
            Assert.That(test.Run(test.CreateModel(), backend), Is.EqualTo(test.Expected()).Within(1e-4f));
        }

        /// <summary>A size above the largest of the kernels uses MatMul and Softmax.</summary>
        [Test]
        public void Run_GivesTheAttentionForALargeSize([ValueSource(nameof(Backends))] BackendType backend) {
            var test = new Case(2, 40, 160, 136, MaskKind.Shared);
            Assert.That(test.Run(test.CreateModel(), backend), Is.EqualTo(test.Expected()).Within(1e-4f));
        }

        /// <summary>
        /// With the heads merged, each kernel and the MatMul path write (batch, queries, heads * value size).
        /// </summary>
        [Test]
        public void Run_MergesTheHeads([ValueSource(nameof(Backends))] BackendType backend, [Values(1, 3, 70)] int queries,
            [Values(5, 600)] int keys, [Values(MaskKind.None, MaskKind.PerBatch)] MaskKind mask) {
            var test = new Case(queries, keys, 16, 24, mask) { mergeHeads = true };
            Assert.That(test.Run(test.CreateModel(), backend), Is.EqualTo(test.ExpectedOutput()).Within(1e-4f));
        }

        [Test]
        public void Run_MergesTheHeadsForALargeSize([ValueSource(nameof(Backends))] BackendType backend) {
            var test = new Case(2, 40, 160, 136, MaskKind.Shared) { mergeHeads = true };
            Assert.That(test.Run(test.CreateModel(), backend), Is.EqualTo(test.ExpectedOutput()).Within(1e-4f));
        }

        [Test]
        public void Save_KeepsTheMergeHeadsLayer() {
            string path = Path.Combine(Path.GetTempPath(), "ScaledDotProductAttentionMergeHeadsTest.sentis");
            try {
                var test = new Case(3, 20, 8, 8, MaskKind.Shared) { mergeHeads = true };
                ModelWriter.Save(path, test.CreateModel());
                Model loaded = ModelLoader.Load(path);
                Assert.That(loaded.layers.ConvertAll(l => l.opName), Does.Contain("ScaledDotProductAttentionMergeHeads"));
                Assert.That(test.Run(loaded, BackendType.GPUCompute), Is.EqualTo(test.ExpectedOutput()).Within(1e-4f));
            } finally {
                File.Delete(path);
            }
        }

        [Test]
        public void Save_KeepsTheLayer() {
            string path = Path.Combine(Path.GetTempPath(), "ScaledDotProductAttentionTest.sentis");
            try {
                var test = new Case(3, 20, 8, 8, MaskKind.Shared);
                ModelWriter.Save(path, test.CreateModel());
                Model loaded = ModelLoader.Load(path);
                Assert.That(loaded.layers.ConvertAll(l => l.opName), Does.Contain("ScaledDotProductAttention"));
                Assert.That(test.Run(loaded, BackendType.CPU), Is.EqualTo(test.Expected()).Within(1e-4f));
            } finally {
                File.Delete(path);
            }
        }
    }
}
