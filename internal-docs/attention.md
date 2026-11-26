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

The source generator of Inference Engine adds the layer to the model loader and writer, so a `.sentis` file can hold it. Such a file loads only where sentis-utils is installed.

## UpdateCache

`Attention.UpdateCache(past, states, cachePosition)` is the `update` of transformers' cache layers. past is (batch, heads, length, size), states (batch, heads, tokens, size), and cachePosition the positions of the tokens (`cache_position`), consecutive. The layer reads the first position on the CPU:

- **At the end** (first position = length): the output is past, then states, as `torch.cat` in `DynamicLayer`. Two strided copies (`MemCopyStride`).
- **Inside** (all positions below length): the output is past with the states at their positions, as `index_copy_` in `StaticLayer`. When the layer is the last reader of past and the storage owns it ([FittedModelStorage](fitted-model-storage.md)), the output is past itself and only the states are copied. Otherwise the layer copies past first.

The cache layout (batch, heads, length, size) keeps the rows of one head together, so a cache that grows cannot take new rows in place: the heads after the first one move. A cache of fixed length has room for all rows of each head, so it can.

## Limits

- A model changed by slicing or flash attention can't be saved with `ModelWriter`. A model with `ScaledDotProductAttention` can.
- A model whose attention is written differently (for example a fused operator, or a different layer order) is not matched and stays as it is.
