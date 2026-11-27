using Unity.Mathematics;

namespace Doji.AI {

    /// <summary>The dequantization of ggml for the IQ2 and IQ3 types, on ggml blocks (d first).</summary>
    internal static unsafe class IQDequantize {

        // The values of the grid indices of each type (grid_map of gguf-py).
        private static readonly float[] IQ2Map = { 8, 25, 43 };
        private static readonly float[] IQ3XXSMap = { 4, 12, 20, 28, 36, 44, 52, 62 };

        // Entry e of a grid from its word grid[e / 2]: 8 values of 2 bits or 4 values of 4 bits. Burst does not take
        // managed arrays as arguments, so the callers read the word.
        private static uint Entry(uint word, int e) => (word >> (16 * (e & 1))) & 0xFFFF;

        // ksigns_iq2xs: the 7 sign bits of 8 values and an eighth bit that makes the number of minus signs even.
        private static int KSigns(uint index) => (int)(index | ((uint)(math.countbits(index) & 1) << 7));

        private static float Sign(int signs, int j) => ((signs >> j) & 1) != 0 ? -1f : 1f;

        private static float H(byte* b) => math.f16tof32(*(ushort*)b);

        // d, qs[64]: 8 blocks of 32 values, each two words: 4 grid indices (bytes) into iq2xxs_grid, then 4 sign
        // indices of 7 bits and a 4-bit scale. Values d * (0.5 + scale) * 0.25 * grid * sign.
        internal static void IQ2_XXS(byte* b, float* y) {
            float d = H(b);
            for (int ib = 0; ib < 8; ib++) {
                uint g = *(uint*)(b + 2 + 8 * ib), aux = *(uint*)(b + 6 + 8 * ib);
                float db = d * (0.5f + (aux >> 28)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    int index = (int)((g >> (8 * l)) & 0xFF);
                    uint entry = Entry(IQGrids.IQ2XXS[index >> 1], index);
                    int signs = KSigns((aux >> (7 * l)) & 127);
                    for (int j = 0; j < 8; j++) {
                        y[ib * 32 + l * 8 + j] = db * IQ2Map[(entry >> (2 * j)) & 3] * Sign(signs, j);
                    }
                }
            }
        }

        // d, qs[32] (uint16: a 9-bit index into iq2xs_grid and a 7-bit sign index for 8 values), scales[8] (a 4-bit
        // scale for each 16 values).
        internal static void IQ2_XS(byte* b, float* y) {
            float d = H(b);
            ushort* qs = (ushort*)(b + 2);
            byte* scales = b + 66;
            for (int e = 0; e < 32; e++) {
                int s = e / 2;
                float db = d * (0.5f + ((scales[s / 2] >> (4 * (s & 1))) & 0xF)) * 0.25f;
                int index = qs[e] & 511;
                uint entry = Entry(IQGrids.IQ2XS[index >> 1], index);
                int signs = KSigns((uint)qs[e] >> 9);
                for (int j = 0; j < 8; j++) {
                    y[e * 8 + j] = db * IQ2Map[(entry >> (2 * j)) & 3] * Sign(signs, j);
                }
            }
        }

        // d, qs[32] (the low 8 bits of the indices into iq2s_grid), signs[32] (8 sign bits per index), qh[8] (the high
        // 2 bits of 4 indices per byte), scales[8] (a 4-bit scale for each 16 values).
        internal static void IQ2_S(byte* b, float* y) {
            float d = H(b);
            byte* qs = b + 2;
            byte* signs = b + 34;
            byte* qh = b + 66;
            byte* scales = b + 74;
            for (int e = 0; e < 32; e++) {
                int s = e / 2;
                float db = d * (0.5f + ((scales[s / 2] >> (4 * (s & 1))) & 0xF)) * 0.25f;
                int index = qs[e] | (((qh[e / 4] >> (2 * (e % 4))) & 3) << 8);
                uint entry = Entry(IQGrids.IQ2S[index >> 1], index);
                for (int j = 0; j < 8; j++) {
                    y[e * 8 + j] = db * IQ2Map[(entry >> (2 * j)) & 3] * Sign(signs[e], j);
                }
            }
        }

        // d, qs[64] (indices into iq3xxs_grid, 4 values each), then 8 words, one per block of 32 values: 4 sign
        // indices of 7 bits (8 values each) and a 4-bit scale. Values d * (0.5 + scale) * 0.5 * grid * sign.
        internal static void IQ3_XXS(byte* b, float* y) {
            float d = H(b);
            byte* qs = b + 2;
            uint* aux = (uint*)(b + 66);
            for (int ib = 0; ib < 8; ib++) {
                float db = d * (0.5f + (aux[ib] >> 28)) * 0.5f;
                for (int l = 0; l < 4; l++) {
                    int signs = KSigns((aux[ib] >> (7 * l)) & 127);
                    for (int h = 0; h < 2; h++) {
                        int index = qs[ib * 8 + l * 2 + h];
                        uint entry = Entry(IQGrids.IQ3XXS[index >> 1], index);
                        for (int j = 0; j < 4; j++) {
                            y[ib * 32 + l * 8 + h * 4 + j] = db * IQ3XXSMap[(entry >> (4 * j)) & 0xF] * Sign(signs, h * 4 + j);
                        }
                    }
                }
            }
        }

        // d, qs[64] (the low 8 bits of the indices into iq3s_grid, 4 values each), qh[8] (the ninth bits), signs[32]
        // (one bit per value), scales[4] (a 4-bit scale for each 32 values). Values d * (1 + 2 scale) * grid * sign,
        // with the grid values 1, 3, .., 15.
        internal static void IQ3_S(byte* b, float* y) {
            float d = H(b);
            byte* qs = b + 2;
            byte* qh = b + 66;
            byte* signs = b + 74;
            byte* scales = b + 106;
            for (int e = 0; e < 64; e++) {
                int ib = e / 8;
                float db = d * (1 + 2 * ((scales[ib / 2] >> (4 * (ib & 1))) & 0xF));
                int index = qs[e] | (((qh[e / 8] >> (e % 8)) & 1) << 8);
                uint entry = Entry(IQGrids.IQ3S[index >> 1], index);
                for (int j = 0; j < 4; j++) {
                    y[e * 4 + j] = db * (2 * ((entry >> (4 * j)) & 0xF) + 1) * Sign(signs[e / 2], (e & 1) * 4 + j);
                }
            }
        }

        // The shift of the grid values of IQ1_S and IQ1_M (IQ1S_DELTA).
        private const float IQ1Delta = 0.125f;

        // d, qs[32] (the low 8 bits of the indices into iq1s_grid, 8 values each), qh[8] (uint16, one per 32 values:
        // the high 3 bits of 4 indices, a 3-bit scale and the sign of the delta). Values d * (2 scale + 1) * (grid + delta),
        // with the grid values -1, 0, 1.
        internal static void IQ1_S(byte* b, float* y) {
            float d = H(b);
            byte* qs = b + 2;
            ushort* qh = (ushort*)(b + 34);
            for (int ib = 0; ib < 8; ib++) {
                float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
                float delta = (qh[ib] & 0x8000) != 0 ? -IQ1Delta : IQ1Delta;
                for (int l = 0; l < 4; l++) {
                    int index = qs[ib * 4 + l] | (((qh[ib] >> (3 * l)) & 7) << 8);
                    uint entry = Entry(IQGrids.IQ1S[index >> 1], index);
                    for (int j = 0; j < 8; j++) {
                        y[ib * 32 + l * 8 + j] = dl * ((float)((int)((entry >> (2 * j)) & 3) - 1) + delta);
                    }
                }
            }
        }

        // qs[32] (the low 8 bits of the indices into iq1s_grid), qh[16] (a nibble per index: the high 3 bits and the
        // sign of the delta), scales[8] (4 uint16: 3-bit scales of 16 values each, and the 4 parts of the float16 d in
        // their top 4 bits). Values d * (2 scale + 1) * (grid + delta).
        internal static void IQ1_M(byte* b, float* y) {
            byte* qs = b;
            byte* qh = b + 32;
            ushort* sc = (ushort*)(b + 48);
            ushort dBits = (ushort)((sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000));
            float d = math.f16tof32(dBits);
            for (int e = 0; e < 32; e++) {
                int s = e / 2;
                float dl = d * (2 * ((sc[s / 4] >> (3 * (s % 4))) & 7) + 1);
                int nibble = (qh[e / 2] >> (4 * (e & 1))) & 0xF;
                float delta = (nibble & 8) != 0 ? -IQ1Delta : IQ1Delta;
                int index = qs[e] | ((nibble & 7) << 8);
                uint entry = Entry(IQGrids.IQ1S[index >> 1], index);
                for (int j = 0; j < 8; j++) {
                    y[e * 8 + j] = dl * ((float)((int)((entry >> (2 * j)) & 3) - 1) + delta);
                }
            }
        }
    }
}
