# BlockQuant

`BlockQuant.MatMul` and `BlockQuant.Gather` read linear and embedding weights that stay in quantized blocks on the device. They copy what llama.cpp does with its `mul_mat` and `get_rows` kernels on quantized tensors: the weight is never dequantized as a whole, and each kernel dequantizes the values it reads. A weight takes the memory of its blocks only: about 1.06 bytes per value for Q8_0, 0.56 for Q4_K, 0.69 for Q5_K and 0.83 for Q6_K, against 2 for float16.

The F16 format holds plain float16 values in the same layers. A float16 weight that is cast to float32 before a MatMul costs the cast of the whole weight on each run, and the float32 copy. With F16, the kernels read the float16 values directly, as llama.cpp does for F16 tensors.

## Formats

`BlockQuantFormat` has the ggml types that GGUF files use most: Q8_0, Q4_K, Q5_K, Q6_K and F16. Q4_K_M files hold Q4_K, Q5_K, Q6_K and Q8_0 tensors. A weight has n rows of k values, as a linear layer of n outputs and k inputs, which is the layout of GGUF files and of `torch.nn.Linear`. k must be a multiple of the block size (32 for Q8_0, 256 for the K-quants, 2 for F16).

`BlockQuant.Pack` turns ggml blocks into an int tensor that compute shaders read as 32-bit words:

| Format | ggml block | Packed |
|---|---|---|
| Q8_0 | 34 bytes: float16 scale, 32 int8 | All int8 values (n x k bytes), then all scales. The ggml block is not a whole number of words. |
| Q4_K | 144 bytes: d, dmin, 12 bytes of 6-bit scales and mins, 128 bytes of 4-bit values | The blocks as they are. |
| Q5_K | 176 bytes: as Q4_K, with 32 bytes of fifth bits before the 4-bit values | The blocks as they are. |
| Q6_K | 210 bytes: 128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 int8 scales, d | Each block and 2 zero bytes (53 words). |
| F16 | a pair of float16 values (4 bytes) | The values as they are, two per word. |

## Layers

- `BlockQuantMatMul(input, weight)`: `input @ Wᵀ`, input (..., k) float32, output (..., n) float32.
- `BlockQuantGather(weight, indices)`: rows of W as float32, (indices..., k). A tied lm_head and embedding use one packed tensor: both layers read the same weight input.

Both are in `Unity.InferenceEngine.Layers` with `[Operator]`, so a `.sentis` file can hold them (see [GatedDeltaRule](gated-delta-rule.md)).

## GPU kernels

`Compute.Shaders.BlockQuant.compute`, one kernel per format and case:

- `VecMat*` for one row of input (decoding one token), with k up to 4096: the input row goes to groupshared memory. A group computes 4 rows of W with 32 threads each. The threads of a row take its words in turn, so neighbouring threads read neighbouring words. A word of quantized values is the unit of work: 4 int8 values (Q8_0), or 8 values of two sub-blocks (K-quants), or 2 float16 values (F16). The 32 partial sums of a row are added in groupshared memory.
- `MatMul*` for 2 to 7 rows of input, or one row with a longer k: the same split over W, 4 input rows at a time, read from the buffer.
- `Tiled*` for 8 rows of input or more (a prompt): each group of 16 x 16 threads computes a tile of 64 x 64 outputs. For each chunk of 16 values of k, the group writes 64 rows of the input and 64 dequantized rows of W to groupshared memory, and each thread adds 4 x 4 products per value. So each value of W is dequantized once per 64 input rows, not once per 4. `Value*(row, c)` dequantizes one value, as `Gather*` does.
- `Gather*`: one thread per output value.

The `MatMul*` kernels read each value of W once per 4 input rows. A prompt chunk of 256 rows through a large head (Qwen2.5, 151936 x 896) was then one dispatch of several seconds, and Windows reset the GPU (D3D12 `887a0006`, device removed). The tiled kernels finish that dispatch in a small part of the time.

All kernels compute in float32. `TiledMinRows` (internal, 8) is where the tiled kernels take over. `Half()` converts the float16 scales by hand, because `f16tof32` may flush subnormal values to zero and K-quant scales are often subnormal.

FXC (the shader compiler of Direct3D 11) miscompiled the Q4_K scale unpacking when it used variable shifts (`word >> (8 * (j & 3))`): the products were wrong, with no error. `ByteAt` picks the byte from a vector of the four bytes instead. The tests run on Direct3D 11, Direct3D 12 and Vulkan.

## CPU path

A Burst job per row of W: it dequantizes the row into a temporary buffer (`BlockQuant.DequantizeRow`) and takes its dot product with each input row.

After a change to the jobs, the Burst cache of a project (`Library/BurstCache`) once kept the old code: the F16 case of the jobs did nothing, with no error, until the cache was deleted. Tests run with `-burst-disable-compilation` showed the managed code was correct.
