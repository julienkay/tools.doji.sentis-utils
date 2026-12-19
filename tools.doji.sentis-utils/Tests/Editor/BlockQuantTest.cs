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
            BlockQuantFormat.Q3_K, BlockQuantFormat.IQ4_NL, BlockQuantFormat.IQ4_XS, BlockQuantFormat.IQ2_XXS,
            BlockQuantFormat.IQ2_XS, BlockQuantFormat.IQ2_S, BlockQuantFormat.IQ3_XXS, BlockQuantFormat.IQ3_S, BlockQuantFormat.IQ1_S,
            BlockQuantFormat.IQ1_M, BlockQuantFormat.MXFP4, BlockQuantFormat.TQ1_0, BlockQuantFormat.TQ2_0,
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
                    case BlockQuantFormat.IQ2_XXS:
                    case BlockQuantFormat.IQ2_XS:
                    case BlockQuantFormat.IQ2_S:
                    case BlockQuantFormat.IQ3_XXS:
                    case BlockQuantFormat.IQ3_S:
                    case BlockQuantFormat.IQ1_S:
                        SetHalf(bytes, o, scale);
                        break;
                    case BlockQuantFormat.IQ1_M: {
                        // The float16 scale in the top 4 bits of the 4 uint16 scales.
                        ushort h = (ushort)Mathf.FloatToHalf(scale);
                        for (int i = 0; i < 4; i++) {
                            bytes[o + 49 + 2 * i] = (byte)((bytes[o + 49 + 2 * i] & 0x0F) | (((h >> (4 * i)) & 0xF) << 4));
                        }
                        break;
                    }
                    case BlockQuantFormat.MXFP4:
                        // The E8M0 exponent: the subnormal scale 2^-127 in the first block of a row, else 2^-10 .. 2^-1.
                        bytes[o] = (byte)(subnormal ? 1 : 118 + random.Next(10));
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
                    case BlockQuantFormat.TQ1_0:
                        SetHalf(bytes, o + 52, scale);
                        break;
                    case BlockQuantFormat.TQ2_0:
                        SetHalf(bytes, o + 64, scale);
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
                case BlockQuantFormat.TQ1_0:
                    // dequantize_row_tq1_0: qs[48] (5 trits per byte), qh[4] (4 trits per byte), d.
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 54;
                        float d = Half(q, o + 52);
                        int pow3 = 1;
                        for (int n = 0; n < 5; n++, pow3 *= 3) {
                            for (int m = 0; m < 32; m++) {
                                y[b * 256 + n * 32 + m] = d * TernaryTrit(q[o + m], pow3);
                            }
                            for (int m = 0; m < 16; m++) {
                                y[b * 256 + 160 + n * 16 + m] = d * TernaryTrit(q[o + 32 + m], pow3);
                            }
                            if (n < 4) {
                                for (int m = 0; m < 4; m++) {
                                    y[b * 256 + 240 + n * 4 + m] = d * TernaryTrit(q[o + 48 + m], pow3);
                                }
                            }
                        }
                    }
                    break;
                case BlockQuantFormat.TQ2_0:
                    // dequantize_row_tq2_0: qs[64], d.
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 66;
                        float d = Half(q, o + 64);
                        for (int j = 0; j < 2; j++) {
                            for (int l = 0; l < 4; l++) {
                                for (int m = 0; m < 32; m++) {
                                    y[b * 256 + j * 128 + l * 32 + m] = d * (((q[o + j * 32 + m] >> (2 * l)) & 3) - 1);
                                }
                            }
                        }
                    }
                    break;
                case BlockQuantFormat.MXFP4:
                    // dequantize_row_mxfp4: e (E8M0), qs[16]; the values of kvalues_mxfp4 times ggml_e8m0_to_fp32_half(e).
                    for (int b = 0; b < count / 32; b++) {
                        int o = b * 17, e = q[o];
                        float d = BitConverter.Int32BitsToSingle(e < 2 ? 0x00200000 << e : (e - 1) << 23);
                        for (int j = 0; j < 16; j++) {
                            y[b * 32 + j] = d * MXFP4Values[q[o + 1 + j] & 0xF];
                            y[b * 32 + j + 16] = d * MXFP4Values[q[o + 1 + j] >> 4];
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
                case BlockQuantFormat.IQ2_XXS:
                    // dequantize_row_iq2_xxs: d, qs[64] as 8 pairs of words: 4 grid indices, then 4 sign indices and a scale.
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 66;
                        float d = Half(q, o);
                        for (int ib = 0; ib < 8; ib++) {
                            uint g = BitConverter.ToUInt32(q, o + 2 + 8 * ib), aux = BitConverter.ToUInt32(q, o + 6 + 8 * ib);
                            float db = d * (0.5f + (aux >> 28)) * 0.25f;
                            for (int l = 0; l < 4; l++) {
                                int entry = GridEntry(IQGridsReference.IQ2XXS, (int)((g >> (8 * l)) & 0xFF));
                                int signs = KSigns((int)((aux >> (7 * l)) & 127));
                                for (int j = 0; j < 8; j++) {
                                    y[b * 256 + ib * 32 + l * 8 + j] = db * IQ2Map[(entry >> (2 * j)) & 3] * Sign(signs, j);
                                }
                            }
                        }
                    }
                    break;
                case BlockQuantFormat.IQ2_XS:
                    // dequantize_row_iq2_xs: d, qs[32] (9-bit grid index, 7-bit sign index), scales[8].
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 74;
                        float d = Half(q, o);
                        for (int e = 0; e < 32; e++) {
                            int qs = q[o + 2 + 2 * e] | (q[o + 3 + 2 * e] << 8), s = e / 2;
                            float db = d * (0.5f + ((q[o + 66 + s / 2] >> (4 * (s & 1))) & 0xF)) * 0.25f;
                            int entry = GridEntry(IQGridsReference.IQ2XS, qs & 511), signs = KSigns(qs >> 9);
                            for (int j = 0; j < 8; j++) {
                                y[b * 256 + e * 8 + j] = db * IQ2Map[(entry >> (2 * j)) & 3] * Sign(signs, j);
                            }
                        }
                    }
                    break;
                case BlockQuantFormat.IQ2_S:
                    // dequantize_row_iq2_s: d, qs[32], signs[32], qh[8], scales[8].
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 82;
                        float d = Half(q, o);
                        for (int e = 0; e < 32; e++) {
                            int s = e / 2;
                            float db = d * (0.5f + ((q[o + 74 + s / 2] >> (4 * (s & 1))) & 0xF)) * 0.25f;
                            int index = q[o + 2 + e] | (((q[o + 66 + e / 4] >> (2 * (e % 4))) & 3) << 8);
                            int entry = GridEntry(IQGridsReference.IQ2S, index);
                            for (int j = 0; j < 8; j++) {
                                y[b * 256 + e * 8 + j] = db * IQ2Map[(entry >> (2 * j)) & 3] * Sign(q[o + 34 + e], j);
                            }
                        }
                    }
                    break;
                case BlockQuantFormat.IQ3_XXS:
                    // dequantize_row_iq3_xxs: d, qs[64] (grid indices), 8 words of 4 sign indices and a scale.
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 98;
                        float d = Half(q, o);
                        for (int ib = 0; ib < 8; ib++) {
                            uint aux = BitConverter.ToUInt32(q, o + 66 + 4 * ib);
                            float db = d * (0.5f + (aux >> 28)) * 0.5f;
                            for (int l = 0; l < 4; l++) {
                                int signs = KSigns((int)((aux >> (7 * l)) & 127));
                                for (int h = 0; h < 2; h++) {
                                    int entry = GridEntry(IQGridsReference.IQ3XXS, q[o + 2 + ib * 8 + l * 2 + h]);
                                    for (int j = 0; j < 4; j++) {
                                        y[b * 256 + ib * 32 + l * 8 + h * 4 + j] = db * IQ3XXSMap[(entry >> (4 * j)) & 0xF] * Sign(signs, h * 4 + j);
                                    }
                                }
                            }
                        }
                    }
                    break;
                case BlockQuantFormat.IQ3_S:
                    // dequantize_row_iq3_s: d, qs[64], qh[8], signs[32], scales[4].
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 110;
                        float d = Half(q, o);
                        for (int e = 0; e < 64; e++) {
                            int ib = e / 8;
                            float db = d * (1 + 2 * ((q[o + 106 + ib / 2] >> (4 * (ib & 1))) & 0xF));
                            int index = q[o + 2 + e] | (((q[o + 66 + e / 8] >> (e % 8)) & 1) << 8);
                            int entry = GridEntry(IQGridsReference.IQ3S, index);
                            for (int j = 0; j < 4; j++) {
                                y[b * 256 + e * 4 + j] = db * (2 * ((entry >> (4 * j)) & 0xF) + 1) * Sign(q[o + 74 + e / 2], (e & 1) * 4 + j);
                            }
                        }
                    }
                    break;
                case BlockQuantFormat.IQ1_S:
                    // dequantize_row_iq1_s: d, qs[32], qh[8] (uint16: high index bits, scale, delta sign).
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 50;
                        float d = Half(q, o);
                        for (int ib = 0; ib < 8; ib++) {
                            int qh = q[o + 34 + 2 * ib] | (q[o + 35 + 2 * ib] << 8);
                            float dl = d * (2 * ((qh >> 12) & 7) + 1);
                            float delta = (qh & 0x8000) != 0 ? -0.125f : 0.125f;
                            for (int l = 0; l < 4; l++) {
                                int entry = GridEntry(IQGridsReference.IQ1S, q[o + 2 + ib * 4 + l] | (((qh >> (3 * l)) & 7) << 8));
                                for (int j = 0; j < 8; j++) {
                                    y[b * 256 + ib * 32 + l * 8 + j] = dl * ((float)(((entry >> (2 * j)) & 3) - 1) + delta);
                                }
                            }
                        }
                    }
                    break;
                case BlockQuantFormat.IQ1_M:
                    // dequantize_row_iq1_m: qs[32], qh[16] (a nibble per index), scales[8] (4 uint16 with d in the top bits).
                    for (int b = 0; b < count / 256; b++) {
                        int o = b * 56;
                        var sc = new int[4];
                        for (int i = 0; i < 4; i++) {
                            sc[i] = q[o + 48 + 2 * i] | (q[o + 49 + 2 * i] << 8);
                        }
                        int dBits = (sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000);
                        float d = Mathf.HalfToFloat((ushort)dBits);
                        for (int e = 0; e < 32; e++) {
                            int s = e / 2;
                            float dl = d * (2 * ((sc[s / 4] >> (3 * (s % 4))) & 7) + 1);
                            int nibble = (q[o + 32 + e / 2] >> (4 * (e & 1))) & 0xF;
                            float delta = (nibble & 8) != 0 ? -0.125f : 0.125f;
                            int entry = GridEntry(IQGridsReference.IQ1S, q[o + e] | ((nibble & 7) << 8));
                            for (int j = 0; j < 8; j++) {
                                y[b * 256 + e * 8 + j] = dl * ((float)(((entry >> (2 * j)) & 3) - 1) + delta);
                            }
                        }
                    }
                    break;
            }
            return y;
        }

        // The grid values of the IQ2 and IQ3_XXS types, entry e of a grid, and the signs of ksigns_iq2xs.
        private static readonly float[] IQ2Map = { 8, 25, 43 };
        private static readonly float[] IQ3XXSMap = { 4, 12, 20, 28, 36, 44, 52, 62 };

        private static int GridEntry(uint[] grid, int e) => (int)((grid[e >> 1] >> (16 * (e & 1))) & 0xFFFF);

        private static int KSigns(int index) {
            int bits = 0;
            for (int i = index; i != 0; i >>= 1) {
                bits += i & 1;
            }
            return index | ((bits & 1) << 7);
        }

        private static float Sign(int signs, int j) => ((signs >> j) & 1) != 0 ? -1f : 1f;

        // kvalues_iq4nl of ggml-common.h.
        private static readonly int[] IQ4Values = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        private static int TernaryTrit(int b, int pow3) => (((b * pow3) & 0xFF) * 3 >> 8) - 1;

        private static readonly int[] MXFP4Values = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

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
            AssertMatMul(backend, format, m, k);
        }

        /// <summary>
        /// The GPU kernels for 2 to 16 rows of input (Rows4, Rows8, Rows16), at the edges of each. k is not a multiple of
        /// the 128 values that these kernels read per step, except for the formats with blocks of 256 values, and is not
        /// a multiple of 4 for F16.
        /// </summary>
        [Test]
        public void MatMul_WithAFewRows_GivesTheProductWithTheDequantizedWeight([ValueSource(nameof(Formats))] BlockQuantFormat format,
            [Values(2, 3, 4, 5, 8, 9, 11, 16, 17)] int m) {
            int block = BlockQuant.BlockSize(format);
            int k = block == 256 ? 768 : block == 2 ? 162 : 160;
            AssertMatMul(BackendType.GPUCompute, format, m, k);
        }

        /// <summary>
        /// The one-row GPU kernels with 8 and 16 rows of the weight per group (VecMat8, VecMat16), which run for a
        /// larger N. N is not a multiple of their rows.
        /// </summary>
        [Test]
        public void MatMul_WithOneRowAndALargeN_GivesTheProductWithTheDequantizedWeight([ValueSource(nameof(Formats))] BlockQuantFormat format,
            [Values(1027, 4099)] int n) {
            AssertMatMul(BackendType.GPUCompute, format, 1, 512, n);
        }

        // One block and three blocks, with an odd number of half scales and partial tiles on both axes.
        [TestCase(32)]
        [TestCase(96)]
        public void MatMul_Q4_0_DecodesBothHalvesOfEachBlock(int k) {
            AssertMatMul(BackendType.GPUCompute, BlockQuantFormat.Q4_0, 67, k, 69);
        }

        private static readonly Type Kernels = typeof(BlockQuant).Assembly.GetType("Unity.InferenceEngine.Layers.BlockQuantKernels");

        /// <summary>
        /// The one-row GPU kernels with integer dot products (Compute.Shaders.BlockQuantDp4a), which run on Direct3D 12
        /// and Vulkan for large weights. They quantize the input to int8 in blocks of 32 values, as llama.cpp does, so
        /// the expected product uses the input quantized the same way. A value that rounds the other way on the GPU
        /// may change the product by one step of the input.
        /// </summary>
        [Test]
        public void MatMul_WithIntegerDotProducts_GivesTheProductWithTheQuantizedInput([ValueSource(nameof(Formats))] BlockQuantFormat format,
            [Values(37, 1027)] int n, [Values(512, 4352)] int k) {
            var minValues = Kernels.GetField("Dp4aMinValues", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
            var usesDp4a = Kernels.GetMethod("UsesDp4a", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
            object saved = minValues.GetValue(null);
            minValues.SetValue(null, 0L);
            try {
                if (!(bool)usesDp4a.Invoke(null, new object[] { format, k, n })) {
                    Assert.Ignore($"No integer kernel for {format} on {SystemInfo.graphicsDeviceType}.");
                }
                AssertMatMul(BackendType.GPUCompute, format, 1, k, n, quantizeInput: true);
            } finally {
                minValues.SetValue(null, saved);
            }
        }

        /// <summary>
        /// The tiled GPU kernels with integer dot products (Dp4aTiled*), for many rows of input, on Direct3D 12 and
        /// Vulkan, with tiles of 64 rows (17 rows) and 128 rows (70, 130). M and N are not multiples of the tiles, and k holds more than one chunk of 64 values of each
        /// super-block.
        /// </summary>
        [Test]
        public void MatMul_WithIntegerDotProductsAndManyRows_GivesTheProductWithTheQuantizedInput(
            [ValueSource(nameof(Formats))] BlockQuantFormat format, [Values(17, 70, 130)] int m, [Values(37, 1027)] int n,
            [Values(512, 4352)] int k) {
            var usesTiled = Kernels.GetMethod("UsesDp4aTiled", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
            if (!(bool)usesTiled.Invoke(null, new object[] { format, m, k })) {
                Assert.Ignore($"No tiled integer kernel for {format} on {SystemInfo.graphicsDeviceType}.");
            }
            AssertMatMul(BackendType.GPUCompute, format, m, k, n, quantizeInput: true);
        }

        // A partial group after the first 512 values. Q4_K also consumes the scaled sums.
        [TestCase(BlockQuantFormat.Q8_0, 19, 576)]
        [TestCase(BlockQuantFormat.Q4_K, 131, 768)]
        public void MatMul_TiledIntegerDotProducts_ReadTheLastPartialGroup(BlockQuantFormat format, int m, int k) {
            var usesTiled = Kernels.GetMethod("UsesDp4aTiled", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
            if (!(bool)usesTiled.Invoke(null, new object[] { format, m, k })) {
                Assert.Ignore($"No tiled integer kernel for {format} on {SystemInfo.graphicsDeviceType}.");
            }
            AssertMatMul(BackendType.GPUCompute, format, m, k, 67, quantizeInput: true);
        }

        /// <summary>
        /// More rows than one dispatch axis holds (65535 groups): the quantization of the input rows for the tiled
        /// integer kernels continues along z.
        /// </summary>
        [Test]
        public void MatMul_WithIntegerDotProductsAndMoreRowsThanADispatchAxis_GivesTheProductWithTheQuantizedInput() {
            const BlockQuantFormat format = BlockQuantFormat.Q8_0;
            const int m = 70000, k = 64, n = 7;
            var usesTiled = Kernels.GetMethod("UsesDp4aTiled", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
            if (!(bool)usesTiled.Invoke(null, new object[] { format, m, k })) {
                Assert.Ignore($"No tiled integer kernel for {format} on {SystemInfo.graphicsDeviceType}.");
            }
            AssertMatMul(BackendType.GPUCompute, format, m, k, n, quantizeInput: true);
        }

        /// <summary>The input quantized as block_q8_1 of ggml (quantize_q8_1), and the largest scale of its blocks.</summary>
        private static float[] QuantizeQ8_1(float[] x, out float maxScale) {
            var q = new float[x.Length];
            maxScale = 0;
            for (int b = 0; b < x.Length / 32; b++) {
                float amax = 0;
                for (int i = 0; i < 32; i++) {
                    amax = Math.Max(amax, Math.Abs(x[32 * b + i]));
                }
                float d = amax / 127f, inv = amax == 0 ? 0 : 1f / d;
                maxScale = Math.Max(maxScale, d);
                for (int i = 0; i < 32; i++) {
                    float s = x[32 * b + i] * inv;
                    q[32 * b + i] = d * (Math.Sign(s) * (float)Math.Floor(Math.Abs(s) + 0.5f));
                }
            }
            return q;
        }

        // Without quantizeInput, the float kernels run: the integer kernels change the product by the rounding of the input.
        private static void AssertMatMul(BackendType backend, BlockQuantFormat format, int m, int k, int N = N, bool quantizeInput = false) {
            bool saved = BlockQuant.IntegerDotProducts;
            BlockQuant.IntegerDotProducts = quantizeInput;
            try {
                AssertMatMulWith(backend, format, m, k, N, quantizeInput);
            } finally {
                BlockQuant.IntegerDotProducts = saved;
            }
        }

        private static void AssertMatMulWith(BackendType backend, BlockQuantFormat format, int m, int k, int N, bool quantizeInput) {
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
            float maxScale = 0;
            float[] xq = quantizeInput ? QuantizeQ8_1(x, out maxScale) : x;
            for (int i = 0; i < m; i++) {
                for (int n = 0; n < N; n++) {
                    double expected = 0, magnitude = 0, maxW = 0;
                    for (int c = 0; c < k; c++) {
                        expected += (double)xq[i * k + c] * w[n * k + c];
                        magnitude += Math.Abs((double)xq[i * k + c] * w[n * k + c]);
                        maxW = Math.Max(maxW, Math.Abs(w[n * k + c]));
                    }
                    double rounding = 2 * maxScale * maxW;
                    Assert.That(actual[i * N + n], Is.EqualTo(expected).Within(1e-5 * magnitude + rounding + 1e-7), $"row {i}, output {n}");
                }
            }
        }

        [Test]
        public void ExpertMatMul_UsesTheSelectedWeight([ValueSource(nameof(Backends))] BackendType backend,
            [ValueSource(nameof(Formats))] BlockQuantFormat format, [Values(false, true)] bool shareInput) {
            const int tokens = 2, routes = 3, experts = 4;
            int k = format == BlockQuantFormat.F16 ? 34 : 256;
            int inputRoutes = shareInput ? 1 : routes;
            byte[] blocks = Blocks(format, k, N * experts, 1);
            float[] w = Dequantize(format, blocks, k * N * experts);
            float[] x = Values(tokens * inputRoutes * k, 2);
            int[] ids = { 3, 0, 3, 1, 2, 0 };
            var packedShape = BlockQuant.PackedShape(format, k, N * experts);
            var inputShape = new TensorShape(tokens, inputRoutes, k);
            var indexShape = new TensorShape(tokens, routes);

            var graph = new FunctionalGraph();
            var input = graph.AddInput<float>(inputShape);
            var weight = graph.AddInput<int>(packedShape);
            var indices = graph.AddInput<int>(indexShape);
            var model = graph.Compile(BlockQuant.ExpertMatMul(input, weight, indices, format, k, N, experts));

            using var worker = new Worker(model, backend);
            using var tx = new Tensor<float>(inputShape, x);
            using var tw = new Tensor<int>(packedShape, BlockQuant.Pack(format, blocks, k, N * experts));
            using var ti = new Tensor<int>(indexShape, ids);
            worker.Schedule(tx, tw, ti);
            using var output = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            Assert.That(output.shape, Is.EqualTo(new TensorShape(tokens, routes, N)));
            float[] actual = output.DownloadToArray();
            for (int route = 0; route < ids.Length; route++) {
                int inputOffset = (shareInput ? route / routes : route) * k;
                for (int row = 0; row < N; row++) {
                    int weightOffset = (ids[route] * N + row) * k;
                    double expected = 0, magnitude = 0;
                    for (int col = 0; col < k; col++) {
                        double product = (double)x[inputOffset + col] * w[weightOffset + col];
                        expected += product;
                        magnitude += Math.Abs(product);
                    }
                    Assert.That(actual[route * N + row], Is.EqualTo(expected).Within(1e-5 * magnitude + 1e-7),
                        $"route {route}, output {row}");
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
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.IQ2_XXS, 256, 3), Is.EqualTo(3 * 68));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.IQ3_S, 512, 3), Is.EqualTo(6 * 112));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.IQ1_S, 256, 3), Is.EqualTo(3 * 52));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.IQ1_M, 256, 3), Is.EqualTo(3 * 56));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.MXFP4, 32, 3), Is.EqualTo(52));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.TQ1_0, 256, 3), Is.EqualTo(3 * 56));
            Assert.That(BlockQuant.PackedByteCount(BlockQuantFormat.TQ2_0, 256, 3), Is.EqualTo(3 * 68));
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
