# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-20

### Added

- `GgufWeights` gives the tensors of a GGUF file as weights of a `FunctionalGraph`. Linear, embedding and expert weights stay quantized on the device. The class comes from `tools.doji.transformers`. It is in the assembly `Doji.SentisUtils.Gguf`, which compiles only when the project has `tools.doji.formats.gguf`.

- `GgufWeights.PackedWeight` gives a GGUF tensor of any rank packed for `BlockQuant`, in the formats the caller reads, for layers other than `MatMul` that read packed weights, such as `SparseConv.Submanifold3x3x3`.

- `ModelOptimizations.FlashAttention64` keeps query tiles in shared memory for unmasked float32 attention with 64 channels per head on Direct3D 11 and 12.

- `ModelOptimizations.IntegerAttention` computes unmasked attention with 128 channels per head from int8 queries, keys and values on Direct3D 12 and Vulkan. The softmax stays float32. The output differs slightly from the float32 kernels, so it is off by default.

- `Attention.ProjectedHeads` makes the queries, keys or values of attention from a joint projection such as `to_qkv` in one layer: the bias, the split into heads, the RMSNorm of each head, the rotary position embedding and the transpose.

- `SparseConv.NeighborMap` and `SparseConv.Submanifold3x3x3` run submanifold sparse 3D convolutions with a 3 x 3 x 3 kernel on the features of the occupied voxels of a grid, as the decoders of TRELLIS.2 need, on CPU and GPUCompute. The weight can be float32, or F16 or Q8_0 blocks packed by `BlockQuant`, which the GPU kernel reads without a float32 copy.

- `FourierCodegen.Plan` and `FourierCodegen.Write` generate compute kernels for real 2D Fourier transforms. Set `ModelOptimizations.FourierShader` to use these kernels on supported GPUs.

- `Doji.AI.Fusion` (prototype): `FusionGrouping.Plan` finds the groups of elementwise and layout layers in a model that one kernel could run, and `FusionCensus` (Editor only) reports them with an estimate of the bytes fusion would save.

- `ElementwiseFusion.Apply` replaces each group of elementwise and layout layers on floats with one layer that runs a kernel generated in the Editor with `FusionCodegen`, on GPUCompute and CPU. Reshape, Transpose, Slice, Narrow, Select, Split, Expand and Concat in a group cost no copy: the kernel reads through them, and through a Gather, whose indices it reads as a table. A group can end with RMSNormalization, LayerNormalization, Softmax, LogSoftmax, ReduceSum, ReduceMean, ReduceMax or ReduceMin over the last axis, or with InstanceNormalization, or ReduceSum, ReduceMean, ReduceMax or ReduceMin over any axes, which the kernel computes one row at a time, and the elementwise layers after a normalization run in the same kernel, also through a Reshape: a GroupNorm built from ops (Reshape, InstanceNorm, Reshape back, scale, shift, SiLU) is one kernel. On the GPU, the long rows of a norm are split over many thread groups. A Shape layer that reads a tensor computed inside a kernel (as `ReshapeLike` does) is replaced by a layer that computes the shape from the kernel's inputs. Without a generated kernel for its inputs' shapes, the layer runs its program in a Burst interpreter on the CPU, and the layers it replaced on the GPU. A model changed by it cannot be saved. `ElementwiseFusion.LastSkipped` and `FusionKernels.FallbackReasons` say which groups stayed layers and why.

- `ModelOptimizations` has four opt-in edits for convolutional models: `SubPixelConvTranspose` replaces a strided ConvTranspose with a Conv and a DepthToSpace; `FuseConvolutionPadding` folds a reflect Pad into the Winograd convolutions that read it; `FuseConvolutionOutputs` folds the Add after a Winograd convolution into it, so two summed convolutions run as one; `TransformedWeightCacheBytes` lets Winograd convolutions keep their transformed weights on the GPU instead of transforming them in each run, at 4 times the memory of their weights.

- `ModelFile.CreateWorkerAsync` loads weights across Unity updates and disposes a partial worker if the load is canceled.

- `Ops.WriteSlice` writes a tensor into a region of another tensor in place, on CPU and GPUCompute. The rest of the target keeps its values, and nothing is allocated, so a large tensor can be filled piece by piece.

- `WorkerUtils.GetGpuWeightBufferBytes` reports the allocated GPU buffer bytes for a worker’s model weights.

- `BlockQuant.ExpertMatMul` applies selected expert matrices per token on CPU and GPUCompute. It reads the weights from packed blocks.

- `Fused.GatedAddLayerNorm` is `Fused.GatedAddRMSNorm` with a LayerNorm: the gated residual add of an adaLN-Zero block and the modulated LayerNorm of the next sublayer in one layer, as the blocks of DiT and TRELLIS.2 need.

- `Attention.ApplyRotaryPosEmb` applies the rotary position embedding to a query or a key in one layer, as `apply_rotary_pos_emb` of transformers. It also transposes the input from (batch, tokens, heads, head size) to (batch, heads, tokens, head size). It supports half and neighbor pairing and partial rotary embedding.

- `Fused.AddRMSNorm` adds the output of a sublayer to the residual stream and applies an RMSNorm to the sum in one layer, as `fused_add_rms_norm` of vLLM. It returns the sum and the norm.

- `Fused.SiluAndMul` returns `silu(gate) * up` in one layer, as the MLP of Llama computes it.

- `Fused.GatedAddRMSNorm` adds the output of a sublayer to the residual stream with a gate and a bias, and applies an RMSNorm with a scale and a shift to the sum, in one layer, as the adaLN-Zero blocks of diffusion transformers (DiT) do. It returns the sum and the norm.

- `Fused.BiasGeluTanh` adds a bias and applies the GELU with the tanh approximation (`gelu(approximate="tanh")` of PyTorch) in one layer. `Functional.Gelu` is the exact form.

- `Fused.GroupNorm` applies `nn.GroupNorm`, and optionally SiLU after it, in one layer, as the norms of the resnet blocks of diffusion VAEs and UNets. Built from Inference Engine layers, the same work takes a Reshape, an InstanceNorm, a Reshape, a Mul, an Add and a Swish, each a full pass over the tensor.

- `ZeroCopyReshape.Apply` and `ModelFile.UseZeroCopyReshape` let Reshape, Flatten, Squeeze, Unsqueeze and Identity layers run without a copy on `BackendType.GPUCompute`. When the layer is the last reader of its input, the output takes the GPU buffer of the input. This works in workers of `ModelFile.CreateWorker`. Other workers, and inputs that the caller owns, still get a copy. A model changed this way cannot be saved with `ModelWriter`.

- `ModelOptimizations` and `ModelFile.Optimize` apply the chosen graph edits (attention, `UseUpdateCache`, `UseHalfPrecision`, `UseFastResize`, `UseWinogradConv`, `UseNarrowConv`, `UseLargeConv`, `UseLargeTranspose`, `UseZeroCopyReshape`) in the order that lets each one find its pattern. Called one by one in another order, an edit can find nothing: for example, `UseUpdateCache` after `UseHalfPrecision` replaces no Concat. `ModelFile.UseFastResize` applies `FunctionalResize.UseFastResize`. The graph edits see through the layers of `ZeroCopyReshape`, so `UseScaledDotProductAttention` also fuses attention after `UseZeroCopyReshape`.

- `WorkerUtils.TryReleaseActivations` frees the memory of a worker's tensors and buffer pool, except its weights and the inputs the caller set. A worker of `ModelFile.CreateWorker` that is kept for later runs then holds only its weights, and the next run needs no weight upload.

- `BlockQuant.IntegerDotProducts` turns the integer kernels of `BlockQuant.MatMul` on or off (see Changed).

- `FunctionalReshape.DepthToSpace` rearranges (N, C r², H, W) to (N, C, H r, W r) in the order of `Functional.PixelShuffle` (ONNX DepthToSpace, mode DCR), for outputs of any size. On the GPU, `Functional.PixelShuffle` gives a wrong output when the output has more than 524280 pixels (for example 768 x 768): its dispatch has more than 65535 thread groups on one axis and does not run.

- `LargeConv.Apply` and `ModelFile.UseLargeConv` let the Conv and ConvTranspose layers of a model run on `BackendType.GPUCompute` at any output size. Before, a Conv or ConvTranspose with more than 4194240 output positions (2048 x 2048 in 2D) did not run on the GPU: Unity logged "Thread group count is above the maximum allowed limit", and the output was wrong. Above that size, the layer runs the same kernels in several dispatches. Below it, the layer runs unchanged. `ModelOptimizations.LargeConv` applies it.

- `LargeTranspose.Apply` and `ModelFile.UseLargeTranspose` let the Transpose layers of a model run on `BackendType.GPUCompute` at any size. Before, a Transpose that swaps two blocks of axes with more than 1048560 values in one of them, such as an image of 1024 x 1024 or more from channels first to channels last, did not run on the GPU: Unity logged "Exceeded safe compute dispatch group count limit per dimension", and the output was wrong. Above that size, the layer runs the same kernel in several dispatches. Otherwise, the layer runs unchanged. `ModelOptimizations.LargeTranspose` applies it.

- `WinogradConv.Apply` and `ModelFile.UseWinogradConv` run the 2D Conv layers with a 3 x 3 kernel, stride 1, dilation 1, one group and at least 32 input and output channels as Winograd F(4 x 4, 3 x 3) on the GPU, with 4 times fewer multiplications. Such Convs make up most of the work of a VAE decoder, a UNet and an upscaler. The output differs from Inference Engine's Conv by rounding, more than for the other kernels: the error scales with the largest values of the output. The layer transforms the weights in each run and keeps no copy of them. `WinogradConv.ChunkBytes` sets the most GPU memory of its temporary buffers. Like `NarrowConv`, it also replaces Convs whose weights are quantized to uint8 (`DequantizeUint8`). Where Inference Engine runs the Conv with Unity's machine learning API (Direct3D 12) and that is faster, the layer runs Inference Engine's Conv. `ModelOptimizations.WinogradConv` applies it.

- `NarrowConv.Apply` and `ModelFile.UseNarrowConv` run the 1D and 2D Conv layers with one group and 1 to 32 output channels with GPU kernels made for them, such as the last Conv of a VAE decoder or of an upscaler (3 output channels), or the Convs of the dense blocks of ESRGAN (32 output channels). The GPU Conv of Inference Engine computes 64 output channels per thread group and throws away the rest, so such a Conv can take as long as a Conv with many more output channels. A 1 x 1 Conv with more than 4 output channels keeps the Conv of Inference Engine. The output differs from Inference Engine's Conv only by rounding. Where Inference Engine runs the Conv with Unity's machine learning API (Direct3D 12) and that is faster, the layer runs Inference Engine's Conv. `ModelOptimizations.NarrowConv` applies it.

- `FunctionalResize.Interpolate` resizes the spatial axes of a tensor as `Functional.Interpolate` does, with the same output. On the GPU, the resize of a 4D tensor (N, C, H, W) writes its output in order and is faster. `FunctionalResize.UseFastResize` replaces the Resize layers of a loaded model in the same way.

- `RadixTopK.Apply` and `ModelFile.UseRadixTopK` run the TopK layers of a model with a parallel GPU kernel. The GPU TopK of Inference Engine runs one thread per row and keeps the top k values in a sorted list, so a TopK with a large k over a long row, such as the 2048 best keypoints of a score map, is very slow. The new kernel runs one thread group per row, finds the k-th value with a radix select and sorts the k values with a bitonic sort. The values and indices are the same as Inference Engine's TopK, also for equal values. Rows shorter than 256 values, and the CPU backend, keep Inference Engine's TopK. `ModelOptimizations.RadixTopK` applies it.

### Changed

- `BlockQuant.MatMul` reuses packed Q4_0 weights across two GPU tiles. Tiled integer kernels pack input rows in the order they read them, using the same amount of temporary memory.
- Do not save a model that uses the layers of sentis-utils (`Attention.ApplyRotaryPosEmb`, `Fused`, `Attention.ScaledDotProductAttention`, `Attention.UpdateCache`, `LinearAttention.GatedDeltaRule`, `BlockQuant`, `FunctionalResize`, `LargeConv`, `LargeTranspose`, `NarrowConv`, `WinogradConv`) with `ModelWriter.Save`. Such a file loads only with the same version of sentis-utils. `.sentis` files saved with `ScaledDotProductAttention` before this version do not load.
- `Attention.ScaledDotProductAttention` takes `mergeHeads`. With `true`, it returns (batch, queries, heads * value size), the layout of transformers' attention output after `transpose(1, 2)` and the reshape. The kernels write this layout, so the model needs no transpose and reshape layers after the attention.
- `Attention.UpdateCache` also takes states of shape (batch, tokens, heads * size), as a key or value projection gives them. It writes each head to its row of the cache, so the model needs no reshape and transpose layers before it.
- `BlockQuant.MatMul` on the GPU has new kernels for 2 to 16 rows of input. They read each weight block once for all rows. A run of a few tokens (a speculative draft, a short chat turn) now costs about as much as one token, not several times as much. The tiled kernels now start at 17 rows.
- `BlockQuant.MatMul` on the GPU with one row of input (decoding one token) splits each row of the weight over all threads of a group. Small weights, such as key and value projections, now keep the GPU busy, so decoding is faster for all formats.
- `BlockQuant.MatMul` on the GPU with one row of input uses integer dot products (`dot4add_i8packed`) on Direct3D 12 and Vulkan for large weights of Q4_0, IQ4_NL, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and IQ2_XXS, as llama.cpp does. It quantizes the input to int8 in blocks of 32 values first, so the result differs slightly from the float kernels. Decoding of these formats is much faster. Direct3D 11 keeps the float kernels. Set `BlockQuant.IntegerDotProducts` to false for the float kernels everywhere.
- `BlockQuant.MatMul` on the GPU with 17 or more rows of Q4_K, Q5_K, Q6_K or Q8_0 input (a prompt, the tokens of an image) uses tiled kernels with integer dot products on Direct3D 12 and Vulkan, as the `mul_mat_q` kernels of llama.cpp do. Large inputs run much faster. The input is quantized to int8 in blocks of 32 values, so the result differs slightly from the float kernels, as with one row. Direct3D 11 keeps the float kernels.
- Flash attention (`Attention.UseFlashAttention`, and `Attention.ScaledDotProductAttention` with more than 8 queries) runs a faster kernel on Direct3D 12. It reads the keys and values in larger contiguous blocks, so attention over many image or video tokens is faster there. Its output can differ from earlier versions by float rounding. Other graphics APIs keep the previous kernel.

### Fixed

- `BlockQuant.MatMul` on the GPU gave wrong values with the tiled integer kernels (Q4_K, Q5_K, Q6_K and Q8_0 on Direct3D 12 and Vulkan) for more than 65535 rows of input.
- `BlockQuant.MatMul` on the GPU gave wrong values for F16 weights with many rows of input when k was not a multiple of 16.
- `FunctionalReshape.PixelShuffle` on the GPU gave a wrong output when the output had more than 524280 pixels (for example 768 x 768). It now uses the layer of `FunctionalReshape.DepthToSpace`.

## [0.2.0] - 2026-12-01

### Added

- `FunctionalReshape.ReshapeLike`, which reshapes a tensor of a `FunctionalGraph` to the shape of another at run time, as `x.reshape(y.shape)` in torch.
- `FunctionalReshape.PixelShuffle`, the channel order of torch's `pixel_shuffle`. Inference Engine's `Functional.PixelShuffle` uses the order of ONNX `DepthToSpace` in DCR mode, so it gives another result than torch when the output has more than one channel.
- `Ops.NonZero`, which returns the indices of the non-zero elements like ONNX NonZero, with shape (rank, count).
- `Ops.ThrowIfDisposed`, to check a tensor before a worker reads it. A worker that reads a disposed tensor gives wrong values with no exception.
- `WorkerUtils.CreateWorkerWithWeightsOnGpu`, which uploads a model's weights to the GPU in chunks and frees their CPU copy, so the weights are not in RAM and on the GPU at the same time. This also frees the RAM of a model loaded from a `.sentis` file.
- `ModelFile`, an open `.sentis` file whose weights stay in the file. `ModelFile.CreateWorker` reads each weight from the file into native memory, and on the GPU backend uploads it while it reads the next one, so the weights are never in managed memory. It can create a worker again later. `KeepWeightsInMemory` keeps a copy of the weights in native memory instead, so a new worker does not read the file. The file stays open until the `ModelFile` is disposed.
- `Attention.Slice` and `ModelFile.SliceAttention`, like diffusers' attention slicing: each attention of a model (MatMul, optional scale and mask, Softmax, MatMul) becomes one layer that computes its scores for a few queries at a time. The result is the same, and an attention holds at most the given bytes of scores.
- `Attention.UseFlashAttention` and `ModelFile.UseFlashAttention`: each attention of a model becomes one layer that runs a flash attention kernel on the GPU backend. The kernel computes the softmax in tiles of keys, so the scores are never in memory. Other backends, and shapes that the kernel does not support, use the sliced path.
- `QuantizedGather.Fuse`: a uint8 embedding table (DequantizeUint8, then Gather) dequantizes only the rows it gathers, not the whole table. `ModelFile` does this when it opens a file.
- `ModelFile.CreateStreamingWorker`, a GPU worker that uploads each weight before the first layer that reads it and frees it after the last one, so the GPU holds the weights of a few layers at a time. Run it with `StreamingWorker.ScheduleIterable`.
- `WorkerUtils.DisposeAndMoveWeightsToCpu`, which disposes such a worker and moves the weights back into the model, so the model can create a worker again.
- `WorkerUtils.TryGiveInput`, which sets an input and gives it to the worker: the next run frees it after the last layer that reads it. `WorkerUtils.TakeOutput` takes an output from the worker without a copy. A KV cache can go through a worker of `ModelFile.CreateWorker` this way and stay in memory only once. `WorkerUtils.TryReserveOutput` gives an output buffers of a given shape from the next run on, so a cache that grows by many tokens in each run, as in chunked prefill, can take the buffer that the layer before freed. Without it, the old and the new cache of all layers were in memory at the same time during such a run. `WorkerUtils.ClearOutputReservation` removes the reservation.
- `HalfPrecision.Apply` and `ModelFile.UseHalfPrecision` make the named float inputs and outputs of a model float16 (`DataType.Short`). The model casts each such input to float32 right before the first layer that reads it, and each such output to float16 right after the layer that writes it. A KV cache can then stay in float16 between runs, at half the memory. The float16 outputs need the GPU backend and a worker of `ModelFile.CreateWorker`. `ModelFile.HasHalfPrecisionWeights` tells whether a model has float16 weights.
- `WorkerScheduling.ScheduleInParts` (`commandBuffer.ScheduleInParts(worker, ...)`), which schedules one run of a worker in parts: each `MoveNext` schedules layers until a time budget is used, or until a callback ends the part, and then executes the command buffer once and submits it to the GPU (`GL.Flush`). On Direct3D 12, Windows resets the GPU when one submission runs longer than 2 seconds, so a long run in parts does not lose the device. Call it once per frame to spread a long run over frames. The outputs are the same as `Worker.Schedule()`. The worker keeps recording into the command buffer afterwards, so execute it after each later `Schedule()`.
- `Readbacks.Avoid` and `Readbacks.Find`. A small CPU value, such as a sequence length, that a GPU layer reads and a later layer reads on the CPU made the worker download it, and the download waited for all GPU work before it. `Avoid` gives such a value a CPU copy. `ModelFile` does this when it opens a file, so a run of its workers no longer stops the main thread at these layers. The outputs are the same.
- `LinearAttention.GatedDeltaRule`, the gated delta rule of Gated DeltaNet (Qwen3.5, Qwen3-Next) in one layer, for any number of tokens. It runs a compute shader on the GPU backend and also runs on the CPU backend. A model with this layer can be saved to a `.sentis` file. Such a file loads only where sentis-utils is installed.
- `ExternalWeights` and `IWeightSource`: a model built with a `FunctionalGraph` can take its weights from any source, for example a file format that Inference Engine does not read. `ExternalWeights.Add` adds a weight of the source to the graph, and `ExternalWeights.Compile` returns a `ModelFile` that reads each weight from the source when it creates a worker, as it reads a `.sentis` file. The optimizer sees only the shapes of these weights, so it does not copy their data. `LoadModel` and backends other than CPU and GPUCompute need a `.sentis` file.
- `IWeights`: the tensors of a weights file as weights of a `FunctionalGraph`, whatever the file format (`Has`, `Shape`, `Weight`, `MatMul`, `Embedding`, `Compile`). A model builder written against it loads from every format that implements it, for example GGUF and safetensors.
- `BlockQuant.MatMul` and `BlockQuant.Gather`: linear and embedding weights that stay in the Q8_0, Q4_K, Q5_K or Q6_K blocks of ggml (the types of GGUF files) on the device. The kernels dequantize the values they read, so a weight takes the memory of its blocks only. `BlockQuant.Pack` turns ggml blocks into the weight tensor of the layers. Both layers run on the GPU and CPU backends, and a `.sentis` file can hold them. On the GPU, an input of 8 rows or more, such as a prompt, runs tiled kernels that dequantize each value of the weight once per 64 rows of input.
- `BlockQuantFormat.F16`: `BlockQuant.MatMul` and `BlockQuant.Gather` also read plain float16 weights. The kernels read the float16 values directly, so a float16 weight is not cast to float32 as a whole on each run. `ModelFile.HasHalfPrecisionWeights` is true for a model with such weights.
- `BlockQuantFormat` has the ggml types Q4_0, Q4_1, Q5_0, Q5_1, Q2_K and Q3_K. `BlockQuant.MatMul` and `BlockQuant.Gather` read them on the GPU and CPU backends, so weights of these types also take the memory of their blocks only.
- `BlockQuantFormat.IQ4_NL` and `BlockQuantFormat.IQ4_XS`: the ggml types with 4-bit indices into a table of 16 non-uniform values. `BlockQuant.MatMul` and `BlockQuant.Gather` read them on the GPU and CPU backends.
- `BlockQuantFormat` has the ggml types IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S: groups of 8 or 4 values from a fixed grid of points, with sign bits and 4-bit scales. `BlockQuant.MatMul` and `BlockQuant.Gather` read them on the GPU and CPU backends.
- `BlockQuantFormat.TQ1_0` and `BlockQuantFormat.TQ2_0`: the ggml types of ternary models (values -1, 0 and 1 with a float16 scale per 256 values), 5 values per byte in base 3 or 2 bits per value. `BlockQuant.MatMul` and `BlockQuant.Gather` read them on the GPU and CPU backends.
- `BlockQuantFormat.MXFP4`: the ggml type with blocks of 32 4-bit E2M1 values and a power-of-two scale (E8M0). `BlockQuant.MatMul` and `BlockQuant.Gather` read it on the GPU and CPU backends.
- `BlockQuantFormat.IQ1_S` and `BlockQuantFormat.IQ1_M`: the ggml types with groups of 8 values from a grid of points of -1, 0 and 1, shifted by a delta, with 3-bit scales. `BlockQuant.MatMul` and `BlockQuant.Gather` read them on the GPU and CPU backends.
- `Attention.ScaledDotProductAttention`, softmax(scale * query keyᵀ + mask) value in one layer, as torch's `scaled_dot_product_attention` with `enable_gqa=True`. The key and the value are not transposed, and several query heads can read one key head, so a KV cache goes in as it is. On the GPU backend, a few queries (decode) run a kernel that splits the keys of each query into blocks, and more queries run the flash attention kernel, so the scores are never in memory. Other backends use MatMul and Softmax. A model with this layer can be saved to a `.sentis` file.
- `Attention.UpdateCache`, the `update` of transformers' cache layers in one layer: it writes the keys or values of new tokens after a KV cache (`torch.cat`), or at their positions in a cache of fixed length (`index_copy_`). On a worker of `ModelFile.CreateWorker`, a cache of fixed length that was given with `WorkerUtils.TryGiveInput` is written in place and comes back as the output, so a step does not copy the cache. A `.sentis` file can hold the layer.
- `Attention.UseScaledDotProductAttention` and `ModelFile.UseScaledDotProductAttention`: the eager attention of an export of transformers (MatMul with the transposed key, scale, mask, Softmax, MatMul) becomes one `ScaledDotProductAttention` layer. A key and value that the export repeats for grouped-query attention (`repeat_kv`) go in before the repeat, and the layers that only the attention used are removed.
- `Attention.UseUpdateCache` and `ModelFile.UseUpdateCache`: the Concat that appends new keys or values to a named cache input becomes `UpdateCache`, with a new input for the positions of the tokens (`cache_position`), so the model also runs with a cache of fixed length.
- `ModelFile.EditModel` changes the model description of the workers that a `ModelFile` creates, for example to reconnect layers or add inputs. It throws if the edit changes the constants, whose data stays in the file.
- `Tensors.Zeros`, a tensor of zeros on the CPU or the GPU. On the GPU, a kernel writes the zeros, so no RAM is used to upload them.
- A float16 KV cache: `Attention.UpdateCache` writes float states into a float16 cache, and `Attention.ScaledDotProductAttention` reads a float16 key and value, on the GPU. `HalfPrecision.Apply` and `ModelFile.UseHalfPrecision` add no casts for a cache that goes only through these layers, so a step does not convert the cache to float32 and back.

### Changed

- The package is now `tools.doji.sentis-utils` (was `com.doji.sentis-utils`). Remove `com.doji.sentis-utils` from your project and install `tools.doji.sentis-utils`. The scoped registry needs the `tools.doji` scope.
- `BlockQuant.MatMul` with 8 rows of input or more (a prompt) is faster for all formats. The tiled kernels keep the tiles in groupshared memory as float4 values, each thread computes 8 x 8 outputs, and each thread loads the next chunk of the input and the weights while it computes with the current one.
- The float16 outputs of `HalfPrecision.Apply` round to the nearest float16, with ties to even, as torch's `.half()`. Before, they could round toward zero: on an NVIDIA GPU with D3D, values came out one float16 step too small.
- `Ops.TakeOwnership` and `Ops.WaveOwnership` throw an `ObjectDisposedException` for a disposed tensor.
- `ModelFile.CreateWorker` and `WorkerUtils.CreateWorkerWithWeightsOnGpu` upload the weights through two small staging buffers and a copy kernel. Before, each upload used `ComputeBuffer.SetData`, whose staging memory the graphics driver frees only some frames later, so loading a model without frames between needed RAM for all of its weights at once.
- The workers of `ModelFile.CreateWorker` reuse a free GPU buffer for a tensor only if the buffer is at most twice the size of the tensor. When a run starts, they free the buffers that no tensor took during the last run. Above 256 KiB, they round the size of a new buffer up to the next step of a quarter of its power of two (at most 4 MiB), so a tensor that grows, such as a KV cache, can take the buffer of a shorter one. Before, a small output that the worker keeps between runs, such as a KV cache entry, could keep a large buffer, and each run allocated more.
- `BlockQuant.MatMul` on the GPU backend is faster for one row of input, as in a decode step. Each warp computes 4 rows of the weight and reads the input once for them, and a thread decodes the scales of a block once for several words. The lookup tables of the IQ types, IQ4_NL, MXFP4 and TQ1_0 are in groupshared memory. Before, a weight with more than 4096 columns used the kernel for several rows of input, which computed the row 4 times.
- `ModelFile.StreamingWorker` submits each weight upload right away. Before, Unity kept the upload memory of each weight until the end of the frame, so a run without frames between its layers needed more RAM.

## [0.1.1] - 2026-02-17

- Compatibility update for Sentis v2.5.0

## [0.1.0] - 2025-04-01

- Compatibility update for Sentis v2.1.0


## [0.0.0] - 2024-08-16

- Initial Release
