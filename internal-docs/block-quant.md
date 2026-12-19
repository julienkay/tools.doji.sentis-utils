# BlockQuant

`BlockQuant.MatMul` and `BlockQuant.Gather` read linear and embedding weights that stay in quantized blocks on the device. They copy what llama.cpp does with its `mul_mat` and `get_rows` kernels on quantized tensors: the weight is never dequantized as a whole, and each kernel dequantizes the values it reads. A weight takes the memory of its blocks only: about 1.06 bytes per value for Q8_0, 0.56 for Q4_0 and Q4_K, 0.69 for Q5_0 and Q5_K, 0.83 for Q6_K, 0.33 for Q2_K and 0.43 for Q3_K, against 2 for float16.

The F16 format holds plain float16 values in the same layers. A float16 weight that is cast to float32 before a MatMul costs the cast of the whole weight on each run, and the float32 copy. With F16, the kernels read the float16 values directly, as llama.cpp does for F16 tensors.

## Expert matrices

`BlockQuant.ExpertMatMul` reads an expert index for each token and route. Pack the weight as `experts * n` contiguous rows of `k` values in expert order. A token can share its input vector across routes or supply one vector per route. Each GPU group reads a tile of one selected expert, using the same block readers as dense matmul. The CPU job reads one expert per route.

## Formats

`BlockQuantFormat` has the ggml types that GGUF files use: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, TQ1_0, TQ2_0 and F16. Q4_K_M files hold Q4_K, Q5_K, Q6_K and Q8_0 tensors. Q2_K and Q3_K files also hold Q2_K and Q3_K tensors. Q4_0, Q4_1, Q5_0 and Q5_1 are the older ggml types, and many GGUF files still use them. IQ4_NL and IQ4_XS hold 4-bit indices into a table of 16 non-uniform values (`kvalues_iq4nl`). Q2_K and Q3_K_M files of Qwen2.5 hold IQ4_NL tensors for the matrices whose rows are not a multiple of 256. IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S take each group of 8 values (IQ2) or 4 values (IQ3) from a fixed grid of points (`iq2xxs_grid` and so on in ggml), with sign bits and 4-bit scales. IQ2_M, IQ3_XS and IQ3_M files mix these types. MXFP4 (the OCP microscaling format) holds 4-bit E2M1 values (`kvalues_mxfp4`, doubled) and one E8M0 byte per block of 32, a power of two. TQ1_0 and TQ2_0 hold the values -1, 0 and 1 of ternary models (BitNet b1.58, TriLM) with a float16 scale per 256 values: TQ1_0 packs 5 values per byte in base 3 (the byte is the fraction of 256 that the trits give, so a product with 3^n brings trit n to the top), TQ2_0 2 bits per value. IQ1_S and IQ1_M take groups of 8 values from a grid of points of -1, 0 and 1 (`iq1s_grid`), shifted by a delta of plus or minus 1/8, with 3-bit scales. IQ1_M has no separate d: its float16 d is in the top 4 bits of its 4 uint16 scales. A weight has n rows of k values, as a linear layer of n outputs and k inputs, which is the layout of GGUF files and of `torch.nn.Linear`. k must be a multiple of the block size (32 for Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 and IQ4_NL, 256 for the K-quants and the other IQ types, 2 for F16).

`BlockQuant.Pack` turns ggml blocks into an int tensor that compute shaders read as 32-bit words:

| Format | ggml block | Packed |
|---|---|---|
| Q8_0 | 34 bytes: float16 scale, 32 int8 | All int8 values (n x k bytes), then all scales. The ggml block is not a whole number of words. |
| Q4_K | 144 bytes: d, dmin, 12 bytes of 6-bit scales and mins, 128 bytes of 4-bit values | The blocks as they are. |
| Q5_K | 176 bytes: as Q4_K, with 32 bytes of fifth bits before the 4-bit values | The blocks as they are. |
| Q6_K | 210 bytes: 128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 int8 scales, d | Each block and 2 zero bytes (53 words). |
| F16 | a pair of float16 values (4 bytes) | The values as they are, two per word. |
| Q4_0 | 18 bytes: float16 scale, 16 bytes of 4-bit values | All 4-bit values (16 bytes per block), then all scales. |
| Q4_1 | 20 bytes: float16 scale and min, 16 bytes of 4-bit values | The blocks as they are. |
| Q5_0 | 22 bytes: float16 scale, 4 bytes of fifth bits, 16 bytes of 4-bit values | All 4-bit values, then all fifth bits (4 bytes per block), then all scales. |
| Q5_1 | 24 bytes: float16 scale and min, 4 bytes of fifth bits, 16 bytes of 4-bit values | The blocks as they are. |
| Q2_K | 84 bytes: 16 bytes of 4-bit scales and mins, 64 bytes of 2-bit values, d, dmin | The blocks as they are. |
| Q3_K | 110 bytes: 32 bytes of high bits, 64 bytes of 2-bit values, 12 bytes of 6-bit scales, d | Each block and 2 zero bytes (28 words). |
| IQ4_NL | 18 bytes: float16 scale, 16 bytes of 4-bit indices | All 4-bit indices (16 bytes per block), then all scales, as Q4_0. |
| MXFP4 | 17 bytes: E8M0 scale, 16 bytes of 4-bit indices | All 4-bit indices (16 bytes per block), then all scales (1 byte per block). |
| TQ1_0 | 54 bytes: 48 bytes of 5 trits each, 4 bytes of 4 trits each, float16 d | The blocks, each followed by 2 zero bytes (14 words). |
| TQ2_0 | 66 bytes: 64 bytes of 2-bit values, float16 d | The blocks, each followed by 2 zero bytes (17 words). |
| IQ4_XS | 136 bytes: d, 2 bytes of high scale bits, 4 bytes of low scale bits, 128 bytes of 4-bit indices | The blocks as they are. |
| IQ2_XXS | 66 bytes: d, 8 pairs of words (4 grid indices; 4 sign indices and a 4-bit scale) | d moved to the end of the block, and 2 zero bytes (17 words). |
| IQ2_XS | 74 bytes: d, 32 16-bit grid points (9-bit index, 7-bit sign index), 8 bytes of 4-bit scales | As IQ2_XXS (19 words). |
| IQ2_S | 82 bytes: d, 32 bytes of low index bits, 32 bytes of signs, 8 bytes of high index bits, 8 bytes of 4-bit scales | As IQ2_XXS (21 words). |
| IQ3_XXS | 98 bytes: d, 64 grid indices, 8 words of 4 sign indices and a 4-bit scale | As IQ2_XXS (25 words). |
| IQ3_S | 110 bytes: d, 64 bytes of low index bits, 8 bytes of ninth bits, 32 bytes of signs, 4 bytes of 4-bit scales | As IQ2_XXS (28 words). |
| IQ1_S | 50 bytes: d, 32 bytes of low index bits, 8 uint16 (high index bits, 3-bit scale, delta sign) | As IQ2_XXS (13 words). |
| IQ1_M | 56 bytes: 32 bytes of low index bits, 16 bytes of a nibble per index (high bits, delta sign), 4 uint16 of 3-bit scales and the parts of d | The blocks as they are. |

## Layers

- `BlockQuantMatMul(input, weight)`: `input @ Wᵀ`, input (..., k) float32, output (..., n) float32.
- `BlockQuantGather(weight, indices)`: rows of W as float32, (indices..., k). A tied lm_head and embedding use one packed tensor: both layers read the same weight input.

Both are in `Unity.InferenceEngine.Layers` with `[Operator]`, built like [GatedDeltaRule](gated-delta-rule.md). Do not save a model with them: see "Custom layers" in the [README](README.md).

## GPU kernels

`Compute.Shaders.BlockQuant.compute`, one kernel per format and case:

- `VecMat4*`, `VecMat8*` and `VecMat16*` for one row of input (decoding one token), any k: see [One row of input](#one-row-of-input). On Direct3D 12 and Vulkan, the low-bit formats run `Dp4aVecMat*` of `Compute.Shaders.BlockQuantDp4a.compute` instead for large weights: see [Integer dot products](#integer-dot-products-dp4a). Both shaders include `BlockQuantShared.hlsl` (the scale conversions and the IQ grids). All threads of a group compute the same 4, 8 or 16 rows of W. They take the units of these rows in turn (split over k), so neighbouring threads read neighbouring words, and a thread reads the input values of a unit once for all rows of the group. The input is read from the buffer, not copied to groupshared memory: each group copied the whole row, which cost more than it saved. A unit is a few words that share their scales, so the scales are decoded once per unit: one word for Q8_0, Q5_K, F16 and the formats that use `VECMAT4`; 4 words (32 values) for Q4_K and Q6_K; 16 values for Q4_0, IQ4_NL, IQ4_XS and the IQ2 and IQ3 types; 8 values (two calls of `Value4`) for Q2_K, Q3_K, IQ1_S, IQ1_M and TQ2_0. A unit covers at most 16 consecutive input values: with 32, neighbouring threads read the input too far apart, and the kernel was slower. The partial sums of the threads are added in groupshared memory.
- Lookup tables (the IQ grids, the IQ4_NL and MXFP4 values, the powers of 3 of TQ1_0) are copied to groupshared memory at the start of each kernel. In the immediate constant buffer of a `static const` array, the threads of a warp that read different entries wait for each other. A float copy of the expanded IQ2_XXS grid (8 KB) was slower than the packed grid.
- With FXC, the 8-value units (`VECMAT8`) gave wrong sums for Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, MXFP4 and TQ1_0, although each `Value4` call was correct; `VECMAT4` and the explicit units are correct. The `MatMul_GivesTheProductWithTheDequantizedWeight` tests with one row catch this.
- `Half` converts float16 without a branch: a normal half gets the float exponent bias, a subnormal half is its mantissa times 2^-24. Moving the bits of a subnormal half into a float and scaling it does not work: GPUs flush float32 denormals to zero.
- `Rows4*`, `Rows8*` and `Rows16*` for 2 to 16 rows of input (the tokens of a speculative draft, a short turn): see [A few rows of input](#a-few-rows-of-input).
- `Tiled*` for 17 rows of input or more (a prompt): each group of 8 x 8 threads computes a tile of 64 x 64 outputs. For each chunk of 16 values of k, the group writes 64 rows of the input and 64 dequantized rows of W to groupshared memory as float4s of 4 rows, and each thread adds 8 x 8 products per value from two float4 reads of each tile. Each thread dequantizes 4 values of 4 rows of W with `Value4*(row, c)`. So each value of W is dequantized once per 64 input rows. A tile row has one float4 of padding, so the threads that write neighbouring rows of k use different banks. These kernels are about twice as fast as the earlier ones with 16 x 16 threads, 4 x 4 outputs per thread and scalar groupshared reads. Each thread loads the next chunk of X and dequantizes the next values of W into registers before it computes with the current chunk, so the loads overlap the products. Tiles of 128 x 64 and 128 x 128 (too many registers for 256 threads), and chunks of 32 values of k, were slower. On Direct3D 12 and Vulkan, Q4_K, Q5_K, Q6_K and Q8_0 run `Dp4aTiled*` instead: see [Many rows with integer dot products](#many-rows-with-integer-dot-products).
- `Gather*`: one thread per output value.

Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, MXFP4, TQ1_0, TQ2_0 and the IQ types share one set of kernels (the `KERNELS4` macro). Each format has `Value4*(row, c)`, which dequantizes 4 consecutive values from one word of quantized values; the 4 values share a scale in all these formats. The `Rows*` kernels take units of 4 values in turn, the tiled kernels write 4 values of W to groupshared memory at a time, and `Gather*` picks one of the 4. The kernels of the other formats were written first and read a word of 8 values (K-quants) per unit.

`TiledQ4_0` uses the same tile and accumulation order. Each 32-value block stores values 0–15 in the low nibbles and 16–31 in the high nibbles of the same words. `TILE_PAIR_Q4_0` reads each packed word and scale once, then decodes two successive tiles from the registers. Only the second tile prefetches the next weight block. Both tiles prefetch input values.

The grids of the IQ1, IQ2 and IQ3 types are constant arrays in the shader and in `IQGrids.cs`, one 16-bit entry per grid point (8 values of 2 bits, or 4 values of 4 bits), generated from the grids of gguf-py. The packed layout moves d of these blocks to their end, so a word of the block holds whole fields. The eighth sign bit of a group of 8 (`ksigns_iq2xs`) makes the number of minus signs even, so the kernels compute it from the 7 stored bits.

The earlier `MatMul*` kernels (now removed) read each value of W once per 4 input rows. A prompt chunk of 256 rows through a large head (Qwen2.5, 151936 x 896) was then one dispatch of several seconds, and Windows reset the GPU (D3D12 `887a0006`, device removed). The tiled kernels finish that dispatch in a small part of the time.

All kernels compute in float32. `TiledMinRows` (internal, 17) is where the tiled kernels take over. `Half()` converts the float16 scales by hand, because `f16tof32` may flush subnormal values to zero and K-quant scales are often subnormal. The tiled kernels read k in chunks of 16 values; F16 allows any even k, so the last chunk sets the values of X and W past k to zero.

## A few rows of input

**In plain words.** To write one token, a model reads all its weights once; the arithmetic is small next to that read. So the model can process a few tokens in one run for about the cost of one, if the kernel reads each weight once for all the tokens. Speculative decoding (prompt lookup decoding in transformers, `prompt_lookup_num_tokens`) and short chat turns depend on this. The earlier kernels for 2 to 16 rows did not have this property, so a run of a few tokens cost 2.5 to 9 times one token.

**Origin.** llama.cpp has the same kind of kernel: `mul_mat_vec_q` ("MMVQ") multiplies a quantized matrix by up to 8 vectors in one pass (`MMVQ_MAX_BATCH_SIZE`), and switches to its tiled kernels (`mul_mat_q`) for more. The general name is a small-batch GEMV (matrix-vector product for a few vectors).

**How.** Each warp of a `Rows*` kernel computes 4 rows of W for all rows of X in one pass, so each value of W is read and dequantized once. The threads take units of 4 values in turn with `Value4*`, as `ExpertMatMul*` does. For each chunk of 128 values of k, the group copies the chunk of X to groupshared memory, and each thread loads the next chunk of X and of W into registers before it computes with the current one. The sums of a thread (4 rows of W x T rows of X) are added across the warp through groupshared memory in rounds of 32: thread j adds sum j of the 32 threads, from rows of 33 floats so the reads use different banks.

There are three variants, with T = 4, 8 and 16 sums per row of W. The dispatch takes the smallest that holds the rows. With one kernel of 16 sums, 2 rows took twice the time of a kernel with 4 sums: the registers of the unused sums cut the warps that a GPU core runs at once.

What did not work, measured on an RTX 3060 (D3D12, Q8_0, 2048 -> 8192):

- The old `MatMul*` kernels (one row of W per warp, 4 rows of X at a time): 2.5 times the time of one row for 2 to 4 rows, 5 times for 5 to 7 rows. Each thread read 16 values of X per word of W.
- The tiled kernels for 8 to 16 rows: 5 to 9 times the time of one row. A tile has 64 rows of X, so 8 rows use an eighth of it, and a weight of 2048 rows gives only 32 groups.
- X read from the buffer by each warp, without groupshared memory: the time grew by about half the time of one row for each row of X.

Time of one MatMul, in microseconds (RTX 3060, D3D12, Unity 6000.6.4f1, December 2026):

| Weight | Rows: 1 | 2 | 4 | 8 | 11 | 16 |
|---|---|---|---|---|---|---|
| Q8_0 8192 -> 2048, before | 80 | 200 | 214 | 761 | 749 | 760 |
| Q8_0 8192 -> 2048, after | 81 | 88 | 96 | 177 | 227 | 271–349 |
| Q8_0 3072 -> 32064, before | 345 | 1072 | 1076 | 2039 | 2014 | 2046 |
| Q8_0 3072 -> 32064, after | 341 | 385–395 | 443–467 | 721–739 | 1112–1278 | 1331–1382 |
| Q4_K 8192 -> 2048, before | 94 | 198 | 205 | 850 | 852 | 866 |
| Q4_K 8192 -> 2048, after | 85–97 | 151–160 | 161–169 | 218–236 | 344–452 | 378–408 |

Q4_K and the other K-quants gain less than Q8_0: `Value4Q4_K` decodes the scales of a sub-block for each 4 values, where `VecMat` decodes them once per 32 values. A unit of several words per thread for these formats (as `VecMat` has) is not done yet.

## One row of input

**In plain words.** A decode step multiplies one row of input by each weight. The step is bound by the GPU, and most of its GPU time is in these products. A product must read the whole weight, so it is fast only when enough threads read at once.

**Before.** A group had 4 warps, and each warp computed 4 rows of W. A key or value projection of 512 rows gave 128 warps. The RTX 3060 has 28 cores, and each core runs many warps at once to hide the memory latency, so 128 warps left it mostly idle: these products read at about 65 GB/s, where the large ones read at about 270 GB/s.

**How.** All threads of a group (`TN`, 64 or 128) compute the same `RWN` rows of W and split k: thread t takes units t, t + TN, t + 2·TN, and so on. Each thread keeps one sum per row; the group adds the sums in groupshared memory in a tree of log2(TN) rounds, and threads 0 to RWN - 1 write the outputs. This is the "split-K" GEMV of llama.cpp's `mul_mat_vec` kernels and of most GPU BLAS libraries.

`BlockQuantKernels.VecMatRows` picks the rows per group:

- Fewer rows give a small n more groups. With n < 1024, 4 rows were faster than 8 for all formats.
- More rows reuse each input value for more rows of W, which helps the formats with many instructions per byte (4 bits and fewer). These take 8 rows from n = 1024; Q4_K takes 16 rows from n = 4096.
- Q8_0, Q5_K and F16 read more bytes per value, and 4 rows were best at all n. They have only `VecMat4`.
- Q4_K and Q6_K (units of 32 values) use 64 threads per group, the others 128: the k of 2048 has only 64 units of Q4_K, so 128 threads left half of them idle.

Time of the one-row MatMuls of a Llama 3.2 1B decode step (16 layers of q, k, v, o, gate, up, down, and the head), sum in milliseconds, RTX 3060, D3D12, Unity 6000.6.4f1, December 2026, synthetic weights of each format:

| Format | Before | After |
|---|---|---|
| Q8_0 | 6.28 | 4.9 |
| Q4_K | 5.45 | 4.27 |
| Q4_0 | 5.75 | 4.66 |
| Q5_K | 7.56 | 6.66 |
| Q6_K | 7.64 | 6.19 |
| IQ4_XS | 6.27 | 4.89 |
| IQ2_XXS | 6.50 | 5.93 |
| F16 | 8.96 | 8.35 |

A Q8_0 key projection (2048 -> 512) went from about 16.5 to 10.5 µs. A steady decode step (50 steps, before and after alternated twice) went from:

| Model | Before | After |
|---|---|---|
| Llama 3.2 1B Q8_0 | 6.1–6.3 ms | 5.8–5.9 ms |
| Qwen3 8B Q8_0 | 31.5–31.8 ms | 30.0–30.2 ms |
| Qwen3 14B IQ4_XS | 58.9–59.4 ms | 45.2–46.4 ms |
| Qwen3 32B IQ2_XXS | 140.9–145.0 ms | 131.9–133.2 ms |

The 14B gains most: its k and v projections have n = 1024, and IQ4_XS has many instructions per byte.

What did not change the time: an unrolled Q8_0 unit of 4 words per thread, and 8 rows for Q8_0 (fewer groups for the key and value projections).

## Integer dot products (dp4a)

**In plain words.** The float kernels turn each 2-, 3- or 4-bit value of W into a float and multiply it with a float of X. For the low-bit formats this arithmetic, not the memory read, set the time: Qwen3 32B IQ2_XXS read its weights at about 70 GB/s, Qwen3 8B Q8_0 at about 300 GB/s. llama.cpp instead quantizes X to int8 and adds products of 4 int8 pairs in one instruction (dp4a). `Compute.Shaders.BlockQuantDp4a.compute` does the same with `dot4add_i8packed`.

**Origin.** `mul_mat_vec_q` ("MMVQ") in `ggml-cuda/mmvq.cu`, with the dot products of `ggml-cuda/vecdotq.cuh` (`vec_dot_q4_K_q8_1`, `vec_dot_iq2_xxs_q8_1` and so on) and `quantize_q8_1` in `ggml-cuda/quantize.cu`.

**How.**

1. `QuantizeQ8_1` writes X as block_q8_1 into a temporary tensor: for each block of 32 values, d = max |x| / 127, the int8 values round(x / d) (half away from zero, as `roundf`), and d times their sum. One thread per block.
2. `Dp4aVecMat4*` and `Dp4aVecMat8*` split K over a group of 64 threads, as `VecMat*`, with one block of 32 values per unit. A unit turns the values of W into packed int8 (4 per word) and adds `dot4add_i8packed` of them with the words of X. The scales of W and X apply once per block (twice for Q2_K, Q3_K and Q6_K, which have a scale per 16 values).
3. Offsets and mins use the sums of X: Q4_0 is d (sum(q x) - 8 dx sum(qx)), the mins of Q4_K, Q5_K and Q2_K multiply d times the sum, Q3_K and Q6_K subtract 4 and 32 times the sum of each 16 values (`dot4add_i8packed(0x01010101, x)`).
4. IQ2_XXS: each byte of a grid entry holds 4 values of 2 bits; `IQ2Int8` spreads them to 4 bytes, maps them to 8, 25, 43 with one multiply-add (no carry between bytes), and negates the signed bytes as (v xor m) + (m and 1).
5. IQ4_NL, IQ4_XS: a groupshared table gives, for each byte, the int8 table values of both nibbles. A lookup per nibble through register selects (as `__byte_perm` in llama.cpp has no HLSL counterpart) was slower than the float kernel.

**Accuracy.** The int8 input changes the product by about 0.3 % to 0.6 % of its largest value (relative to the float kernels, random data); with mins (Q4_K, Q5_K) the difference is larger next to the small result of the two large terms. llama.cpp makes the same trade. Greedy text of Qwen3 14B IQ4_XS and 32B IQ2_XXS was the same for the first 60 to 96 tokens of four prompts, and coherent after. `MatMul_WithIntegerDotProducts_GivesTheProductWithTheQuantizedInput` compares the kernels with the product of the dequantized weight and the input quantized on the CPU.

**When.** `BlockQuantKernels.UsesDp4a`: one row of input, a format with an integer kernel, k a multiple of 32, k * n at least 4M values (`Dp4aMinValues`), and a GPU that runs the kernels. Below 4M values, the quantize dispatch costs more than it saves: a key projection of 2048 -> 512 took about 18 µs against 13 µs. Q8_0 has no integer kernel: its float kernels already read near the speed of the memory, and the integer one was slower.

**Graphics APIs.** Direct3D 11 (FXC) has no such instruction. The shader uses `#pragma use_dxc`; Unity then compiles it for Direct3D 12 as Shader Model 6.0, where `Dot4AddI8Packed` is not valid ("not valid in shader model cs_6_0"). Unity 6000.6.4f1 has no requirement keyword for Shader Model 6.4, so `#pragma require Int64BufferAtomics` raises it to 6.6 (`WaveMultiPrefix` and `InlineRayTracing` worked on Direct3D 12 but not on Vulkan). With the requirement, the kernels are not supported on Direct3D 11 (`ComputeShader.IsSupported` is false, and a dispatch logs "Kernel at index (0) is invalid"), so `Dp4aSupported` checks it once and the float kernels run. `#pragma only_renderers d3d11 vulkan` keeps it out of the other platforms. Tested on Direct3D 11 (float path), Direct3D 12 and Vulkan.

Time of the one-row MatMuls of a Llama 3.2 1B decode step, all on the integer kernels, sum in milliseconds (RTX 3060, D3D12, Unity 6000.6.4f1, December 2026, synthetic weights):

| Format | Float | Integer |
|---|---|---|
| Q4_0 | 4.41 | 4.04 |
| IQ4_NL | 5.21 | 4.41 |
| IQ4_XS | 5.22 | 4.36 |
| Q4_K | 6.05 | 4.11 |
| Q5_K | 6.76 | 4.61 |
| Q6_K | 6.40 | 5.07 |
| Q2_K | 7.49 | 3.56 |
| Q3_K | 9.26 | 3.77 |
| IQ2_XXS | 6.13 | 4.25 |

A steady decode step (50 steps, before and after alternated twice): Qwen3 32B IQ2_XXS 131.7–132.9 ms -> 74.4–74.8 ms, Qwen3 14B IQ4_XS 45.2–45.6 ms -> 32.2–32.6 ms.

What did not work: quantizing X inside the matmul kernel (each thread quantizes its block of 32 values in registers, no dispatch and no buffer). Each group then reads and quantizes all of X: Q4_K took 6.35 ms against 4.11 ms with the dispatch.

Not done yet: IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, Q4_1, Q5_0, Q5_1, MXFP4 and the TQ types run the float kernels. A quantized X shared by the q, k and v projections (one dispatch for three matmuls) would cut the cost for small weights.

FXC (the shader compiler of Direct3D 11) miscompiled the Q4_K scale unpacking when it used variable shifts (`word >> (8 * (j & 3))`): the products were wrong, with no error. `ByteAt` picks the byte from a vector of the four bytes instead. The tests run on Direct3D 11, Direct3D 12 and Vulkan.

## Many rows with integer dot products

**In plain words.** With many rows of input (a prompt, the 16384 tokens of an image in a diffusion transformer), a matmul is bound by arithmetic, not by the weight read. The float tiled kernels turn each value of W into a float and do one multiply-add per value pair. The integer kernels quantize X to int8 and add 4 products of int8 pairs per instruction. The values of W need no float conversion at all: the nibbles of a Q4_K word are already 4 small integers.

**Origin.** `mul_mat_q` ("MMQ") in `ggml-cuda/mmq.cuh`, which llama.cpp runs for prompts on GPUs without int8 tensor cores (dp4a).

**Packing.** `QuantizeRowsQ8_1` uses eight threads per block of 32 input values. Each thread loads four adjacent values. Shared memory holds the partial maxima and integer sums. A group covers up to 512 values of one row. Lanes beyond the row or column count contribute zeros through both barriers and skip the stores.

The scratch tensor starts with packed words in `[K / 64, M, 16]` order, followed by scales and scaled sums, both in `[K / 32, M]` order. This puts the rows needed for one step of the tiled product next to each other. The allocation size, rounding and one-row kernel are unchanged.

**Product.** `Dp4aTiled*` (the `DP4A_TILED` macro) computes a tile of 64 x 64 outputs with 8 x 8 threads, 8 x 8 outputs per thread, as the float tiled kernels. For each chunk of 64 values of k (two sub-blocks of 32), the group writes the int8 values of X and W to groupshared memory, 4 rows or 4 columns per uint4, and the scales of each row and column. A thread adds `dot4add_i8packed` of its 8 x 8 pairs of words into ints, then applies the scales once per group of values: d_x d_w sum(q_x q_w), and for the formats with mins (Q4_K, Q5_K) - (d_x sum(q_x)) (dmin_w m_w) once per 32 values.

Each format has two functions: `TileW*` turns word ww of a chunk into int8 words for both sub-blocks, `TileScales*` gives the scale of each 16 values and the min of each sub-block.

- Q4_K: the low and the high nibbles of the same 8 words are the two sub-blocks.
- Q5_K: as Q4_K, with the fifth bit (bit s of the qh word) in bit 4 of each byte.
- Q6_K: a chunk is quarters 2p and 2p + 1 of a half; each 6-bit value q becomes the int8 q - 32 without a carry between bytes: (q & 31) | (0xE0 if bit 5 is clear). Its scales are per 16 values, so its kernel applies them twice per 32 values (`GROUP` 16); the 4 scales of a chunk are one word.
- Q8_0: the int8 values as they are, one scale per 32.

**When.** `BlockQuantKernels.UsesDp4aTiled`: `BlockQuant.IntegerDotProducts` (and the internal `UseDp4aTiled`), Q4_K, Q5_K, Q6_K or Q8_0, k a multiple of 64, 17 rows or more, and a GPU that runs the integer shader (not Direct3D 11).

**Accuracy.** Against the float kernels, relative RMS 0.38 % on random data, as the one-row integer kernels. In the SeedVR2 7B transformer (Crisp), the output against the PyTorch reference went from 38.4 to 37.6 dB, and the scores of an upscaled texture against its ground truth did not change.

Time of one MatMul, Q4_K, 4096 rows of input, RTX 3060, D3D12, Unity 6000.6.4f1, December 2026 (median of 5 runs; TFLOPS counts 2 m k n):

| k -> n | Float tiled | Integer tiled |
|---|---|---|
| 3072 -> 9216 | 44.8 ms (5.2 TFLOPS) | 16.7 ms (13.9) |
| 3072 -> 3072 | 15.0 ms (5.2) | 5.6 ms (13.8) |
| 3072 -> 12288 | 60.0 ms (5.2) | 22.0 ms (14.0) |
| 12288 -> 3072 | 67.8 ms (4.6) | 23.3 ms (13.3) |

A second run with all four formats (the float times of this run were about 10 % slower than the first, so compare within a row):

| k -> n | Q5_K float / int | Q6_K float / int | Q8_0 float / int |
|---|---|---|---|
| 3072 -> 9216 | 52.7 / 18.3 ms | 59.0 / 21.3 ms | 47.0 / 18.0 ms |
| 3072 -> 3072 | 16.8 / 6.7 ms | 17.6 / 7.2 ms | 14.0 / 6.0 ms |
| 3072 -> 12288 | 70.3 / 24.4 ms | 80.4 / 28.9 ms | 63.6 / 24.2 ms |
| 12288 -> 3072 | 85.9 / 26.5 ms | 103.4 / 29.4 ms | 70.7 / 26.4 ms |

The SeedVR2 7B transformer at 16384 tokens (2048 x 2048 output, all Q4_K) went from 42 to 25 s.

Not done yet: the other formats (Q4_0, IQ4_NL, IQ4_XS, Q2_K, Q3_K, IQ2_XXS map the same way, as their one-row integer kernels show), and a register prefetch of the next chunk as in the float tiled kernels.

## CPU path

A Burst job per row of W: it dequantizes the row into a temporary buffer (`BlockQuant.DequantizeRow`) and takes its dot product with each input row.

After a change to the jobs, the Burst cache of a project (`Library/BurstCache`) kept the old code: the F16 case of the jobs did nothing, with no error, until the cache was deleted. The same happened when the formats Q4_0 to Q3_K were added: the pack and dequantization jobs skipped them, so the tests of these formats failed on the CPU and the GPU. Tests run with `-burst-disable-compilation` showed the managed code was correct.
