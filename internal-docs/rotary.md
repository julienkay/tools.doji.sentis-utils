# Rotary

`Attention.ApplyRotaryPosEmb` applies the rotary position embedding (RoPE) to a query or a key in one layer.

## The problem

A decode step of a small language model on the GPU is limited by the CPU, not the GPU. Inference Engine schedules each layer on the CPU, and each layer costs about the same, however small its work is. In a decode step of Llama-3.2-1B, 702 layers run, and only 113 of them are matrix multiplications.

With standard ops, the rotary embedding of one query or key takes about ten layers: the transpose to (batch, heads, tokens, head size), two slices, a negation and a concat for `rotate_half`, two multiplications and an addition, plus slices and a concat when only part of the head is rotated. A Llama block has two of them, so about 20 of its 42 layers are the rotary embedding.

## The fix

One layer reads x in the layout that comes out of the projection, (batch, tokens, heads, head size), and writes (batch, heads, tokens, head size) with the rotary embedding applied:

```
out[b, h, t, d] = x[b, t, h, d] * cos[t, d] + turned[d] * sin[t, d]    for d < rotary size
out[b, h, t, d] = x[b, t, h, d]                                         for the other values
```

`turned` is (-second, first) of the pair of value d. Two pairings exist:

- **Halves** (`interleaved` false): value d pairs with value d + rotary size / 2, as `rotate_half` in transformers.
- **Neighbors** (`interleaved` true): value 2j pairs with value 2j + 1, as GPT-J and llama.cpp. The GGUF Llama weights have the query and key rows permuted for this pairing.

cos and sin are inputs, computed once per run and shared by all layers, so every rope scaling (llama3, linear, YaRN, LongRoPE) works without a change to the layer.

- **GPU.** One thread for each output value.
- **CPU.** The same loop in C#, for the CPU backend and the tests.

## Similar to

- `rotary` of the Hugging Face kernels hub (kernels-community), which transformers can load in place of `apply_rotary_pos_emb`.
- llama.cpp's `rope`, one op per query or key.
- Liger Kernel's `liger_rotary_pos_emb`.

## How

- The class is `Unity.InferenceEngine.Layers.Rotary`, built like [GatedDeltaRule](gated-delta-rule.md): the Inference Engine source generator adds `FunctionalLayer.Rotary`. Do not save a model with this layer: see "Custom layers" in the [README](README.md).
- cos and sin are (..., tokens, rotary size). The layer reads them as tokens rows, shared by all batches, or batch * tokens rows, one set per batch.

## Limits

- float only.
- The GPUCompute and CPU backends.
