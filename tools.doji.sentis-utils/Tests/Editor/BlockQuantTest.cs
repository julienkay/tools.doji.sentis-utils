using System;
using System.IO;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;
using Random = System.Random;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// Compares BlockQuantMatMul and BlockQuantGather with the dequantization of ggml (ggml-quants.c), written out
    /// again here.
    /// </summary>
    public class BlockQuantTest {

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };
        private static readonly BlockQuantFormat[] Formats = {
            BlockQuantFormat.Q8_0, BlockQuantFormat.Q4_K, BlockQuantFormat.Q6_K, BlockQuantFormat.Q5_K, BlockQuantFormat.F16,
            BlockQuantFormat.Q4_0, BlockQuantFormat.Q4_1, BlockQuantFormat.Q5_0, BlockQuantFormat.Q5_1, BlockQuantFormat.Q2_K,
            BlockQuantFormat.Q3_K, BlockQuantFormat.IQ4_NL, BlockQuantFormat.IQ4_XS,
        };

        // 37 rows: not a multiple of the 4 rows of a GPU thread group.
        private const int N = 37;

        /// <summary>
        /// Random ggml blocks. The first block of each row has a subnormal float16 scale. F16: random values, the first
        /// of each row subnormal.
        /// </summary>
        private static byte[] Blocks(BlockQuantFormat format, int k, int n, int seed) {
            var random = new Random(seed);
            if (format == BlockQuantFormat.F16) {
                var halves = new byte[n * k * 2];
                for (int i = 0; i < n * k; i++) {
                    SetHalf(halves, i * 2, i % k == 0 ? -3e-6f : (float)random.NextDouble() * 2 - 1);
                }
                return halves;
            }
            int blockBytes = BlockQuant.GgmlBlockBytes(format), blocks = n * k / BlockQuant.BlockSize(format);
            var bytes = new byte[blocks * blockBytes];
            random.NextBytes(bytes);
            for (int b = 0; b < blocks; b++) {
                int o = b * blockBytes;
                bool subnormal = b % (k / BlockQuant.BlockSize(format)) == 0;
                float scale = subnormal ? 3e-6f : 0.002f + 0.01f * (float)random.NextDouble();
                switch (format) {
                    case BlockQuantFormat.Q8_0:
                        SetHalf(bytes, o, scale);
                        break;
                    case BlockQuantFormat.Q4_K:
                    case BlockQuantFormat.Q5_K:
                        SetHalf(bytes, o, scale);
                        SetHalf(bytes, o + 2, scale * 0.5f);
                        break;
                    case BlockQuantFormat.Q6_K:
                        SetHalf(bytes, o + 208, scale * (random.Next(2) == 0 ? 1 : -1));
                        break;
                    case BlockQuantFormat.Q4_0:
                    case BlockQuantFormat.Q5_0:
                    case BlockQuantFormat.IQ4_NL:
                    case BlockQuantFormat.IQ4_XS:
                        SetHalf(bytes, o, scale);
                        break;
                    case BlockQuantFormat.Q4_1:
                    case BlockQuantFormat.Q5_1:
                        SetHalf(bytes, o, scale);
                        SetHalf(bytes, o + 2, -scale * 8);
                        break;
                    case BlockQuantFormat.Q2_K:
                        SetHalf(bytes, o + 80, scale);
                        SetHalf(bytes, o + 82, scale * 0.5f);
                        break;
                    case BlockQuantFormat.Q3_K:
                        SetHalf(bytes, o + 108, scale);
                        break;
                }
            }
            return bytes;
        }

        private static void SetHalf(byte[] bytes, int offset, float value) {
            ushort h = Mathf.FloatToHalf(value);
            bytes[offset] = (byte)h;
            bytes[offset + 1] = (byte)(h >> 8);
        }

        private static float Half(byte[] bytes, int offset) => Mathf.HalfToFloat((ushort)(bytes[offset] | (bytes[offset + 1] << 8)));

        /// <summary>The values of a ggml tensor, as the dequantize_row_* functions of ggml-quants.c write them.</summary>
        private static float[] Dequantize(BlockQuantFormat format, byte[] q, int count) {
            var y = new float[count];
            switch (format) {
                case BlockQuantFormat.F16:
                    for (int i = 0; i < count; i++) {
                        y[i] = Half(q, i * 2);
                    }
                    break;
                case BlockQuantFormat.Q8_0:
                    for (int b = 0; b < count / 32; b++) {
                        float d = Half(q, b * 34);
                        for (int i = 0; i < 32; i++) {
                            y[b * 32 + i] = d * (sbyte)q[b * 34 + 2 + i];
                        }
                    }
                    break;
                case BlockQuantFormat.Q4_K:
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 144;
                        float d = Half(q, o), dmin = Half(q, o + 2);
                        int qs = o + 16, s = 0;
                        for (int j = 0; j < 256; j += 64) {
                            ScaleMinK4(s, q, o + 4, out int sc, out int m);
                            float d1 = d * sc, m1 = dmin * m;
                            ScaleMinK4(s + 1, q, o + 4, out sc, out m);
                            float d2 = d * sc, m2 = dmin * m;
                            for (int l = 0; l < 32; l++) {
                                y[b * 256 + j + l] = d1 * (q[qs + l] & 0xF) - m1;
                            }
                            for (int l = 0; l < 32; l++) {
                                y[b * 256 + j + 32 + l] = d2 * (q[qs + l] >> 4) - m2;
                            }
                            qs += 32;
                            s += 2;
                        }
                    }
                    break;
                case BlockQuantFormat.Q5_K:
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 176;
                        float d = Half(q, o), dmin = Half(q, o + 2);
                        int qh = o + 16, ql = o + 48, s = 0, u1 = 1, u2 = 2;
                        for (int j = 0; j < 256; j += 64) {
                            ScaleMinK4(s, q, o + 4, out int sc, out int m);
                            float d1 = d * sc, m1 = dmin * m;
                            ScaleMinK4(s + 1, q, o + 4, out sc, out m);
                            float d2 = d * sc, m2 = dmin * m;
                            for (int l = 0; l < 32; l++) {
                                y[b * 256 + j + l] = d1 * ((q[ql + l] & 0xF) + ((q[qh + l] & u1) != 0 ? 16 : 0)) - m1;
                            }
                            for (int l = 0; l < 32; l++) {
                                y[b * 256 + j + 32 + l] = d2 * ((q[ql + l] >> 4) + ((q[qh + l] & u2) != 0 ? 16 : 0)) - m2;
                            }
                            ql += 32;
                            s += 2;
                            u1 <<= 2;
                            u2 <<= 2;
                        }
                    }
                    break;
                case BlockQuantFormat.Q6_K:
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 210;
                        float d = Half(q, o + 208);
                        int ql = o, qh = o + 128, sc = o + 192, yi = b * 256;
                        for (int n = 0; n < 256; n += 128) {
                            for (int l = 0; l < 32; l++) {
                                int s = l / 16;
                                int q1 = ((q[ql + l] & 0xF) | ((q[qh + l] >> 0 & 3) << 4)) - 32;
                                int q2 = ((q[ql + l + 32] & 0xF) | ((q[qh + l] >> 2 & 3) << 4)) - 32;
                                int q3 = ((q[ql + l] >> 4) | ((q[qh + l] >> 4 & 3) << 4)) - 32;
                                int q4 = ((q[ql + l + 32] >> 4) | ((q[qh + l] >> 6 & 3) << 4)) - 32;
                                y[yi + l] = d * (sbyte)q[sc + s] * q1;
                                y[yi + l + 32] = d * (sbyte)q[sc + s + 2] * q2;
                                y[yi + l + 64] = d * (sbyte)q[sc + s + 4] * q3;
                                y[yi + l + 96] = d * (sbyte)q[sc + s + 6] * q4;
                            }
                            yi += 128;
                            ql += 64;
                            qh += 32;
                            sc += 8;
                        }
                    }
                    break;
                case BlockQuantFormat.Q4_0:
                case BlockQuantFormat.Q4_1:
                case BlockQuantFormat.Q5_0:
                case BlockQuantFormat.Q5_1: {
                    // dequantize_row_q4_0, _q4_1, _q5_0 and _q5_1.
                    bool hasMin = format == BlockQuantFormat.Q4_1 || format == BlockQuantFormat.Q5_1;
                    bool hasHigh = format == BlockQuantFormat.Q5_0 || format == BlockQuantFormat.Q5_1;
                    int bytes = BlockQuant.GgmlBlockBytes(format);
                    for (int b = 0; b < count / 32; b++) {
                        int o = b * bytes;
                        float d = Half(q, o);
                        float m = hasMin ? Half(q, o + 2) : 0;
                        int qhAt = o + (hasMin ? 4 : 2);
                        uint qh = hasHigh ? BitConverter.ToUInt32(q, qhAt) : 0;
                        int qs = qhAt + (hasHigh ? 4 : 0);
                        int offset = hasMin ? 0 : hasHigh ? 16 : 8;
                        for (int j = 0; j < 16; j++) {
                            int x0 = (q[qs + j] & 0xF) | (int)(((qh >> j) << 4) & 0x10);
                            int x1 = (q[qs + j] >> 4) | (int)((qh >> (j + 12)) & 0x10);
                            y[b * 32 + j] = (x0 - offset) * d + m;
                            y[b * 32 + j + 16] = (x1 - offset) * d + m;
                        }
                    }
                    break;
                }
                case BlockQuantFormat.Q2_K:
                    // dequantize_row_q2_K: scales[16], qs[64], d, dmin.
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 84, qs = o + 16, yi = b * 256, s = 0;
                        float d = Half(q, o + 80), min = Half(q, o + 82);
                        for (int n = 0; n < 256; n += 128) {
                            for (int shift = 0; shift < 8; shift += 2) {
                                int sc = q[o + s++];
                                for (int l = 0; l < 16; l++) {
                                    y[yi++] = d * (sc & 0xF) * ((q[qs + l] >> shift) & 3) - min * (sc >> 4);
                                }
                                sc = q[o + s++];
                                for (int l = 0; l < 16; l++) {
                                    y[yi++] = d * (sc & 0xF) * ((q[qs + l + 16] >> shift) & 3) - min * (sc >> 4);
                                }
                            }
                            qs += 32;
                        }
                    }
                    break;
                case BlockQuantFormat.Q3_K:
                    // dequantize_row_q3_K: hmask[32], qs[64], scales[12], d.
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 110, hm = o, qs = o + 32, yi = b * 256, s = 0, mask = 1;
                        float d = Half(q, o + 108);
                        var scales = new int[16];
                        uint a0 = BitConverter.ToUInt32(q, o + 96), a1 = BitConverter.ToUInt32(q, o + 100), tmp = BitConverter.ToUInt32(q, o + 104);
                        uint[] aux = {
                            (a0 & 0x0f0f0f0f) | (((tmp >> 0) & 0x03030303) << 4),
                            (a1 & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4),
                            ((a0 >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4),
                            ((a1 >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4),
                        };
                        for (int i = 0; i < 16; i++) {
                            scales[i] = (sbyte)(byte)(aux[i / 4] >> (8 * (i % 4)));
                        }
                        for (int n = 0; n < 256; n += 128) {
                            for (int shift = 0; shift < 8; shift += 2) {
                                float dl = d * (scales[s++] - 32);
                                for (int l = 0; l < 16; l++) {
                                    y[yi++] = dl * (((q[qs + l] >> shift) & 3) - ((q[hm + l] & mask) != 0 ? 0 : 4));
                                }
                                dl = d * (scales[s++] - 32);
                                for (int l = 0; l < 16; l++) {
                                    y[yi++] = dl * (((q[qs + l + 16] >> shift) & 3) - ((q[hm + l + 16] & mask) != 0 ? 0 : 4));
                                }
                                mask <<= 1;
                            }
                            qs += 32;
                        }
                    }
                    break;
                case BlockQuantFormat.IQ4_NL:
                    // dequantize_row_iq4_nl: d, qs[16].
                    for (int b = 0; b < count / 32; b++) {
                        int o = b * 18;
                        float d = Half(q, o);
                        for (int j = 0; j < 16; j++) {
                            y[b * 32 + j] = d * IQ4Values[q[o + 2 + j] & 0xF];
                            y[b * 32 + j + 16] = d * IQ4Values[q[o + 2 + j] >> 4];
                        }
                    }
                    break;
                case BlockQuantFormat.IQ4_XS:
                    // dequantize_row_iq4_xs: d, scales_h, scales_l[4], qs[128].
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 136, qs = o + 8;
                        float d = Half(q, o);
                        int scalesH = q[o + 2] | (q[o + 3] << 8);
                        for (int ib = 0; ib < 8; ib++, qs += 16) {
                            int ls = ((q[o + 4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scalesH >> (2 * ib)) & 3) << 4);
                            float dl = d * (ls - 32);
                            for (int j = 0; j < 16; j++) {
                                y[b * 256 + ib * 32 + j] = dl * IQ4Values[q[qs + j] & 0xF];
                                y[b * 256 + ib * 32 + j + 16] = dl * IQ4Values[q[qs + j] >> 4];
                            }
                        }
                    }
                    break;
            }
            return y;
        }

        // kvalues_iq4nl of ggml-common.h.
        private static readonly int[] IQ4Values = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

        private static void ScaleMinK4(int j, byte[] q, int o, out int d, out int m) {
            if (j < 4) {
                d = q[o + j] & 63;
                m = q[o + j + 4] & 63;
            } else {
                d = (q[o + j + 4] & 0xF) | ((q[o + j - 4] >> 6) << 4);
                m = (q[o + j + 4] >> 4) | ((q[o + j] >> 6) << 4);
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

        // 4352 values: more than the 4096 that the one-row GPU kernels keep in groupshared memory.
        [Test]
        public void MatMul_GivesTheProductWithTheDequantizedWeight([ValueSource(nameof(Backends))] BackendType backend,
            [ValueSource(nameof(Formats))] BlockQuantFormat format, [Values(1, 5, 70)] int m, [Values(512, 4352)] int k) {
            byte[] blocks = Blocks(format, k, N, 1);
            float[] w = Dequantize(format, blocks, k * N);
            float[] x = Values(m * k, 2);

            var graph = new FunctionalGraph();
            var input = graph.AddInput<float>(new DynamicTensorShape(-1, k));
            var weight = graph.AddInput<int>(BlockQuant.PackedShape(format, k, N));
            var model = graph.Compile(BlockQuant.MatMul(input, weight, format, k, N));

            using var worker = new Worker(model, backend);
            using var tx = new Tensor<float>(new TensorShape(m, k), x);
            using var tw = new Tensor<int>(BlockQuant.PackedShape(format, k, N), BlockQuant.Pack(format, blocks, k, N));
            worker.Schedule(tx, tw);
            using var output = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            Assert.That(output.shape, Is.EqualTo(new TensorShape(m, N)));
            float[] actual = output.DownloadToArray();
            for (int i = 0; i < m; i++) {
                for (int n = 0; n < N; n++) {
                    double expected = 0, magnitude = 0;
                    for (int c = 0; c < k; c++) {
                        expected += (double)x[i * k + c] * w[n * k + c];
                        magnitude += Math.Abs((double)x[i * k + c] * w[n * k + c]);
                    }
                    Assert.That(actual[i * N + n], Is.EqualTo(expected).Within(1e-5 * magnitude + 1e-7), $"row {i}, output {n}");
                }
            }
        }

        [Test]
        public void Gather_GivesTheDequantizedRows([ValueSource(nameof(Backends))] BackendType backend,
            [ValueSource(nameof(Formats))] BlockQuantFormat format) {
            const int k = 512;
            byte[] blocks = Blocks(format, k, N, 3);
            float[] w = Dequantize(format, blocks, k * N);
            int[] indices = { 0, 36, 5, 5, -1, 17 };

            var graph = new FunctionalGraph();
            var weight = graph.AddInput<int>(BlockQuant.PackedShape(format, k, N));
            var ids = graph.AddInput<int>(new DynamicTensorShape(2, -1));
            var model = graph.Compile(BlockQuant.Gather(weight, ids, format, k, N));

            using var worker = new Worker(model, backend);
            using var tw = new Tensor<int>(BlockQuant.PackedShape(format, k, N), BlockQuant.Pack(format, blocks, k, N));
            using var ti = new Tensor<int>(new TensorShape(2, 3), indices);
            worker.Schedule(tw, ti);
            using var output = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            Assert.That(output.shape, Is.EqualTo(new TensorShape(2, 3, k)));
            float[] actual = output.DownloadToArray();
            for (int i = 0; i < indices.Length; i++) {
                int row = indices[i] < 0 ? indices[i] + N : indices[i];
                var expected = new float[k];
                Array.Copy(w, row * k, expected, 0, k);
                var got = new float[k];
                Array.Copy(actual, i * k, got, 0, k);
                Assert.That(got, Is.EqualTo(expected).Within(1e-6f), $"index {indices[i]}");
            }
        }

        [Test]
        public void PackedByteCount_IsAWholeNumberOfInts() {
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.Q8_0, 32, 1), Is.EqualTo(36));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.Q8_0, 64, 1), Is.EqualTo(68));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.Q4_K, 256, 3), Is.EqualTo(3 * 144));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.Q6_K, 512, 3), Is.EqualTo(6 * 212));
            Assert.That(BlockQuant.Fits(BlockQuantFormat.Q4_K, 32), Is.False);
            Assert.That(BlockQuant.Fits(BlockQuantFormat.Q8_0, 32), Is.True);
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.F16, 6, 3), Is.EqualTo(36));
            Assert.That(BlockQuant.Fits(BlockQuantFormat.F16, 6), Is.True);
            Assert.That(BlockQuant.Fits(BlockQuantFormat.F16, 7), Is.False);
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.Q4_0, 32, 1), Is.EqualTo(20));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.Q4_0, 64, 1), Is.EqualTo(36));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.Q5_0, 32, 1), Is.EqualTo(24));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.Q4_1, 64, 3), Is.EqualTo(6 * 20));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.Q2_K, 256, 3), Is.EqualTo(3 * 84));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.Q3_K, 512, 3), Is.EqualTo(6 * 112));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.IQ4_NL, 32, 1), Is.EqualTo(20));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.IQ4_XS, 256, 3), Is.EqualTo(3 * 136));
            Assert.Throws<ArgumentException>(() => BlockQuant.Pack(BlockQuantFormat.Q8_0, new byte[33], 32, 1));
        }

        [Test]
        public void Save_KeepsTheLayers() {
            const int k = 256, n = 5;
            var format = BlockQuantFormat.Q6_K;
            byte[] blocks = Blocks(format, k, n, 4);
            float[] w = Dequantize(format, blocks, k * n);
            var graph = new FunctionalGraph();
            var ids = graph.AddInput<int>(new DynamicTensorShape(1, -1));
            var weight = graph.AddInput<int>(BlockQuant.PackedShape(format, k, n));
            var hidden = BlockQuant.Gather(weight, ids, format, k, n);
            var model = graph.Compile(BlockQuant.MatMul(hidden, weight, format, k, n));
            string path = Path.Combine(Path.GetTempPath(), "BlockQuantTest.sentis");
            try {
                ModelWriter.Save(path, model);
                Model loaded = ModelLoader.Load(path);
                Assert.That(loaded.layers.ConvertAll(l => l.opName), Does.Contain("BlockQuantMatMul").And.Contain("BlockQuantGather"));
                using var worker = new Worker(loaded, BackendType.CPU);
                using var ti = new Tensor<int>(new TensorShape(1, 1), new[] { 3 });
                using var tw = new Tensor<int>(BlockQuant.PackedShape(format, k, n), BlockQuant.Pack(format, blocks, k, n));
                worker.Schedule(ti, tw);
                using var output = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
                float[] actual = output.DownloadToArray();
                for (int r = 0; r < n; r++) {
                    double expected = 0;
                    for (int c = 0; c < k; c++) {
                        expected += (double)w[3 * k + c] * w[r * k + c];
                    }
                    Assert.That(actual[r], Is.EqualTo(expected).Within(1e-4 * Math.Abs(expected) + 1e-6), $"output {r}");
                }
            } finally {
                File.Delete(path);
            }
        }
    }
}
