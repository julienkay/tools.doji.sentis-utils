# Attention: slicing, flash attention and ScaledDotProductAttention

## What it does

Attention computes a score for every pair of query and key, a matrix of size queries × keys per head. For a big image model, or a long text prompt, that matrix can be the largest tensor in the model. Both options here give the same result (apart from rounding) without ever holding the full matrix:

- **Slicing** (`Attention.Slice`, `ModelFile.SliceAttention`) computes the scores for a few queries at a time, at most a given number of bytes.
- **Flash attention** (`Attention.UseFlashAttention`, `ModelFile.UseFlashAttention`) computes attention in one GPU kernel that keeps the scores in fast on-chip memory and never writes them out.
- **`Attention.ScaledDotProductAttention`** is an attention layer that a graph built in code calls directly, as torch's `scaled_dot_product_attention`. It takes a KV cache as it is and is fast for one query against many keys (decode).

## Similar approaches

- **diffusers `enable_attention_slicing`** does the same slicing.
- **Flash decoding** (Tri Dao et al.) splits the keys of one query into blocks that run in parallel, then merges the blocks with their maxima. `ScaledDotProductAttention` does this for a few queries.
- **FlashAttention** (Tri Dao), **xFormers memory-efficient attention**, and PyTorch's **`scaled_dot_product_attention`** compute softmax in tiles of keys with a running maximum and sum ("online softmax"), so the score matrix never exists.

## How it works with Inference Engine

Inference Engine has no attention operator. An exported model spells attention out as separate layers: MatMul (query × key), optionally a scale (ScalarMad) and a mask (Add), Softmax, then MatMul with the values.

1. **Find the pattern.** We walk the layers from each Softmax on the last axis backwards and forwards to find that chain. The middle results must be used only inside the chain.
2. **Replace it.** The chain becomes one custom `AttentionLayer` that takes query, key, value and mask.
3. **Run it.**
   - Sliced: the layer computes the same operations with the backend's own MatMul and Softmax, but for a block of query rows at a time.
   - Flash: on the GPU backend, it dispatches our `FlashAttention` compute shader (64 queries per thread group, online softmax over tiles of keys). Shapes the kernel can't handle fall back to slicing: a head size above 128, broadcast between query, key and value, or other backends.

### Two flash kernels

`Compute.Shaders.FlashAttention` and `Compute.Shaders.FlashAttentionPrefetch` have the same kernels (`FlashAttention`, `FlashAttentionHalf`), parameters and tiles, and give the same output up to float rounding. `ScaledDotProductAttention.FlashShader` picks one by graphics API: the prefetch shader on Direct3D 12, the first one everywhere else.

The prefetch kernel differs in three ways:

- The threads of 4 queries share the softmax: each keeps the running maximum in registers and a partial sum of its own keys. The first kernel keeps the maximum and sum in groupshared memory.
- It loads the next chunk of queries and keys, and the values of the tile, to registers before the products of the current chunk.
- Each thread loads one float at a time, so the 32 lanes of a warp read 32 consecutive floats of the keys and values. With `keyRows` (keys not transposed, as `ScaledDotProductAttention` passes them) the first kernel reads each key with a stride.

The same compiled kernel ran at very different speeds on the two APIs (RTX 3060, `FlashAttentionBenchmark`, 2 x 12 heads, 4096 queries and keys, head size 128):

| Kernel | Direct3D 11 | Direct3D 12 |
| --- | --- | --- |
| `FlashAttention` | 55 ms | 81 ms |
| Shared softmax only | 66 ms | 71 ms |
| Shared softmax, prefetch | 57 ms | 78 ms |
| `FlashAttentionPrefetch` | 67 ms | 65 ms |

Compiling with DXC (`#pragma use_dxc`) did not change the Direct3D 12 time. 32 queries per group with the queries kept in groupshared memory was 5 times slower. Without the products (only loads, barriers and softmax), the prefetch kernel took about half of its time on Direct3D 12: the kernel is limited by its loads, and more queries per group (fewer loads of each key) is the next step, within the 32 KB of groupshared memory.

## ScaledDotProductAttention

The GGUF graphs of tools.doji.transformers wrote attention as MatMul(query, keyᵀ), scale, mask, Softmax and MatMul with the value, with the query heads of each key head as one more axis. In decode, each step has one query and thousands of keys. The Transpose of the key copied the whole cache in every layer and step, and Inference Engine's MatMul and Softmax are slow for one row against many columns. At a long context, the attention took most of the step.

The layer takes:

- query (batch, heads, queries, size), key (batch, key heads, keys, size), value (batch, key heads, keys, value size), not transposed;
- heads a multiple of key heads: query head h reads key head h / (heads / key heads), as `repeat_kv` in transformers;
- an optional mask that broadcasts to (batch, heads, queries, keys), and a float scale.

On the GPU backend, with size and value size at most 128:

- **8 queries or fewer:** `AttentionSplit` runs one thread group of 256 threads for each query row and block of 256 keys. Each thread computes the score of one key. The group reduces the maximum and the sum of exp, then sums exp × value for each value column. `AttentionCombine` merges the blocks of each row with their maxima, as flash decoding does. The kernel reads the mask with a stride for each axis, 0 for a broadcast axis.
- **More queries:** the `FlashAttention` kernel, with `keyRows` (the key is not transposed) and `groupSize` (the key head of each query head). It reads a mask with all keys that is the same for all batches and heads, or one for each batch and head.
- **Other masks, other backends, larger sizes:** the backend's Transpose, MatMul, ScalarMad, Add and Softmax.

The source generator of Inference Engine adds `FunctionalLayer.ScaledDotProductAttention`. Do not save a model with this layer: see "Custom layers" in the [README](README.md).

**Merged heads.** With `mergeHeads: true`, the output is (batch, queries, heads × value size): what transformers' `sdpa_attention_forward` returns after `transpose(1, 2)`, and the attention module reshapes before `o_proj`. The kernels write each value to that place, so the transpose and reshape layers go away. A decode step is limited by the CPU cost of each layer, so two fewer layers per block count. `mergeHeads` is a field of the layer. The generated loader reads the fields by position, so `.sentis` files saved before the field was added do not load; such files are not supported anyway.

## UpdateCache

`Attention.UpdateCache(past, states, cachePosition)` is the `update` of transformers' cache layers. past is (batch, heads, length, size), states (batch, heads, tokens, size), and cachePosition the positions of the tokens (`cache_position`), consecutive. The layer reads the first position on the CPU:

- **At the end** (first position = length): the output is past, then states, as `torch.cat` in `DynamicLayer`. Two strided copies (`MemCopyStride`).
- **Inside** (all positions below length): the output is past with the states at their positions, as `index_copy_` in `StaticLayer`. When the layer is the last reader of past and the storage owns it ([FittedModelStorage](fitted-model-storage.md)), the output is past itself and only the states are copied. Otherwise the layer copies past first.

states can also be (batch, tokens, heads × size), the key or value projection as it comes out of the MatMul, before `view` and `transpose(1, 2)`. The layer then writes each head to its row of the cache (one kernel on the GPU, one strided copy per row elsewhere), so the reshape and transpose layers go away.

The cache layout (batch, heads, length, size) keeps the rows of one head together, so a cache that grows cannot take new rows in place: the heads after the first one move. A cache of fixed length has room for all rows of each head, so it can.

## Exported attention

`Attention.UseScaledDotProductAttention` (`ModelFile.UseScaledDotProductAttention`) replaces the eager attention of an export of transformers with `ScaledDotProductAttention`, as transformers' `attn_implementation="sdpa"` computes it:

1. **Find the pattern.** From each Softmax on the last axis: MatMul of the query with the key whose last two axes are swapped (a Transpose from an ONNX import, a MoveDim from `FunctionalTensor`), an optional ScalarMad (the scale, without bias), an optional mask Add, and the MatMul with the value. The middle results must be used only inside the chain.
2. **Skip `repeat_kv`.** For grouped-query attention, the export repeats each key and value head: Unsqueeze on axis 2, Expand, Reshape. The layer reads each key head for its query heads, so the key and the value go in before the repeat. A Shape layer that reads the repeated tensor (for example the length of the keys for the mask) reads the unrepeated one instead, if only Selects of other axes than the heads read it.
3. **Remove the rest.** The Transpose, the repeat and the eager layers are removed when nothing else reads them.

So a decode step neither transposes nor repeats the cache in each layer.

`Attention.UseUpdateCache` (`ModelFile.UseUpdateCache`) replaces the Concat that appends the new keys or values to each named cache input with `UpdateCache`, and adds an int input for the positions (`cache_position`). Inference Engine keeps the inputs at the indices 0 to count − 1, so each tensor from the new index on moves up by one. With positions after the cache, the model computes what the Concat did. A cache input that another layer also reads keeps its Concat.

## Unmasked 64-channel heads

Set `ModelOptimizations.FlashAttention64 = true` when optimizing a model that contains `ScaledDotProductAttention`. This is opt-in. The layer selects the specialized shader at execution time on Direct3D 11 and 12 for float32 queries, keys and values with 64 channels each, at least 32 keys, more than eight queries and no mask. The usual backend and dispatch limits still apply. Grouped-query attention, separate and merged head layouts, and partial tiles are supported.

The shader holds 64 query rows in shared memory through the entire loop over keys. Each group of 128 threads processes 32 keys per iteration. The query tile takes 16 KiB, the key and value tiles reuse the same 8 KiB, and the softmax scratch space takes the remaining 8 KiB. Eight lanes cooperate on the maximum for each set of four queries. They retain float32 sums and weighted outputs across tiles. The XOR in the tile indices spreads transposed writes across shared memory banks and is reversed on reads. No score matrix or extra GPU buffer is allocated.

Floating-point results can differ slightly from the general shader. Run `ScaledDotProductAttentionTest.FlashAttention64_MatchesStandardKernel` for comparison with the existing path.

## Integer scores

Set `ModelOptimizations.IntegerAttention = true` for a model with `ScaledDotProductAttention` and 128 channels per head, such as the flows of TRELLIS.2. This is opt-in, because it changes the output slightly. The layer uses the integer kernels for float32 queries, keys and values without a mask, with more than eight queries, where the GPU has integer dot products (Direct3D 12 with Shader Model 6.4, Vulkan). Otherwise it runs the float32 kernels.

`QuantizeHeads` rounds each row of the queries, keys and values to int8 with one float scale per row, once per layer. `IntegerAttention` then computes each score with 32 `dot4add_i8packed`, and the softmax in float32. For the sum of the values, it rounds the weights of each query on a tile of 64 keys to 0 to 127, where 127 is the largest weight in the tile. Each of the 8 keys that a thread computes takes the rounding error of the key before, so that many small weights are not lost from the sum. One `dot4add_i8packed` then adds the values of four keys for one channel. The scale of the values of a key goes into its weight, and the sums of the tiles add up in float32.

The gain comes from shared memory. 64 queries of 128 channels take 8 KiB in int8 and all 32 KiB in float32, so the int8 queries stay in shared memory for all keys, and a score takes a quarter of the reads. The values take a quarter of the reads and arithmetic operations, too.

Skipping the values of key tiles with small weights was tried and dropped. In the shape flow of tools.doji.blip-3d at 64³, the weights are spread over too many tiles: with a threshold that kept the error, the kernel was no faster. Tokens in Morton order changed little.

One dispatch computes at most 2 x 10^9 pairs of a query and a key (`IntegerAttention.MaxPairsPerDispatch`), or one head if a head has more. With 28000 tokens, the 12 heads of a TRELLIS.2 flow take six dispatches. In a run with [ScheduleInParts](schedule-in-parts.md) each of them is its own submission, because Windows resets the GPU when one submission runs for about 2 seconds.

On random data the output of one layer differs from the float32 kernel by 0.7 to 1.6 % (relative RMS). In a whole model, compare this error with the error of the quantized weights on real inputs: random inputs overstate it. In the shape flow of tools.doji.blip-3d it is much smaller than the error of Q4_K weights (see `porting-plan.md` there). Run `ScaledDotProductAttentionTest.IntegerAttention_IsCloseToTheStandardKernel` for the comparison of the kernels.

## ProjectedHeads

`Attention.ProjectedHeads(projection, bias, part, parts, heads, scale, cos, sin)` makes the queries, keys or values for `ScaledDotProductAttention` from a joint projection such as `to_qkv`. One kernel adds the bias, picks the part, applies the RMSNorm of each head with its weight, rotates neighbor pairs (RoPE) and writes (batch, heads, tokens, head size). The norm and the rotation are optional.

Built from separate layers, this takes an Add, a Slice, an RMSNormalization, a Mul and a `Rotary` or a Transpose for each of the three parts. The head size must be even and at most 128. `ProjectedHeadsTest` compares it with the separate layers.

## Limits

- A model changed by slicing or flash attention can't be saved with `ModelWriter`. Do not save a model with `ScaledDotProductAttention` either: see "Custom layers" in the [README](README.md).
- A model whose attention is written differently (for example a fused operator, or a different layer order) is not matched and stays as it is.
