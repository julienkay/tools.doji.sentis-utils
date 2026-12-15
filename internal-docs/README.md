# How sentis-utils works (internal notes)

Short pages, one per idea. Each one says what the feature does, which well-known approach it copies, and how it is built on top of Unity Inference Engine (formerly Sentis). These pages are for maintainers and are not part of the package.

To pick the features for a model, start at [Choosing optimizations](choosing.md): the features by model type, and what to look out for.

| Page | In one line | Similar to |
|---|---|---|
| [Fourier](fourier.md) | Recognizes separable real DFTs and generates single-dispatch GPU kernels. | Radix-2 FFT |
| [ModelFile](model-file.md) | Weights stay in the `.sentis` file until a worker needs them. | safetensors lazy loading, `low_cpu_mem_usage` |
| [ExternalWeights](external-weights.md) | A model built in code takes its weights from any source, such as a GGUF file. | transformers `from_pretrained(gguf_file=...)`, accelerate `init_empty_weights` |
| [GpuUpload](gpu-upload.md) | Uploads data through two small reused staging buffers. | Upload ring buffers in D3D12/Vulkan engines |
| [FittedModelStorage](fitted-model-storage.md) | A GPU buffer pool that wastes less and lets the KV cache pass through without copies. | PyTorch's CUDA caching allocator |
| [ZeroCopyReshape](zero-copy-reshape.md) | Reshape, Flatten, Squeeze, Unsqueeze and Identity move the GPU buffer of their input to their output instead of copying it. | ONNX Runtime's aliasing reshape, PyTorch `view` |
| [StreamingWorker](streaming-worker.md) | The GPU holds the weights of a few layers at a time. | diffusers `enable_sequential_cpu_offload` |
| [Attention](attention.md) | Attention without the full score matrix in memory, and an attention layer for a KV cache that is fast in decode. | diffusers attention slicing, FlashAttention, flash decoding, torch `scaled_dot_product_attention` |
| [QuantizedGather](quantized-gather.md) | A uint8 embedding table dequantizes only the rows it reads. | llama.cpp `get_rows` on quantized tensors |
| [HalfPrecision](half-precision.md) | Chosen inputs and outputs stay float16 between runs. | float16 KV cache in transformers, vLLM, llama.cpp |
| [ScheduleInParts](schedule-in-parts.md) | One run of a worker spread over frames, with one command buffer execute per part. | Time-sliced jobs with a frame budget |
| [Readbacks](readbacks.md) | Small CPU values that a GPU layer reads get a CPU copy, so the CPU never downloads them. | Sizes kept on the host in PyTorch |
| [GatedDeltaRule](gated-delta-rule.md) | The linear attention of Gated DeltaNet in one layer, for any number of tokens. | flash-linear-attention `fused_recurrent_gated_delta_rule` |
| [Rotary](rotary.md) | The transpose and the rotary embedding of a query or key in one layer, not about ten. | HF kernels hub `rotary`, llama.cpp `rope` |
| [Fused](fused.md) | The residual add and the next RMSNorm in one layer, and the SiLU of the gate times the up projection in one layer. | vLLM `fused_add_rms_norm` and `silu_and_mul` |
| [Dispatch audit](dispatch-audit.md) | Which GPU kernels of Inference Engine fail above a size or write slowly, measured; `LargeDepthToSpace`, `Resize2D`, `LargeConv` and `LargeTranspose` fix four. Conv throughput, `NarrowConv` for Convs with few output channels, `WinogradConv` for 3 x 3 Convs. | Coalesced memory access, grid-stride indexing in CUDA kernels |
| [Convolution edits](convolution-edits.md) | Winograd convolutions keep their transformed weights, read through a folded reflect pad and add the following Add in their output transform; a strided ConvTranspose becomes a Conv and a DepthToSpace. | Convolution epilogues and padding folds (cuDNN, CUTLASS, TVM), sub-pixel convolution |
| [RadixTopK](radix-topk.md) | TopK in parallel on the GPU: a radix select per row, then a bitonic sort of the k results. | PyTorch `torch.topk` on CUDA (radix select) |
| [WriteSlice](write-slice.md) | Writes a tensor into a region of another tensor in place, on any axes, without the copy of the whole target that Inference Engine's multi-axis `SliceSet` makes. | PyTorch `copy_` into a view |
| [Fusion census](fusion-census.md) | Editor only: groups the elementwise and layout layers one generated kernel could run, and estimates the bytes fusion saves (phase 1 of the op-fusion compiler). | TVM operator fusion, XLA fusion merger |
| [Elementwise and layout fusion](elementwise-fusion.md) | Prototype: replaces groups of elementwise and layout layers, optionally closed by a row reduction (RMSNorm, LayerNorm, Softmax, LogSoftmax, ReduceSum, ReduceMean, ReduceMax, ReduceMin) and the elementwise layers after a norm, with one layer that runs a kernel generated in the Editor (HLSL and Burst), with the layout layers as index math. Without a generated kernel, the CPU runs a Burst interpreter and the GPU the original layers (phases 2 to 6 of the op-fusion compiler; from the unfused SeedVR2 DiT it matches the hand fusion). | TorchInductor pointwise codegen and index functions, XLA fusion, Triton fused softmax |
| [SparseConv](sparse-conv.md) | Submanifold 3 x 3 x 3 convolutions of sparse voxel features: a GPU hash table finds the neighbors, an implicit GEMM reads them. | flex_gemm `sparse_submanifold_conv3d`, spconv `SubMConv3d` |
| [BlockQuant](block-quant.md) | Linear and embedding weights stay in Q8_0, Q4_K, Q5_K or Q6_K blocks on the device. | llama.cpp `mul_mat` and `get_rows` on quantized tensors |

For the KV cache and chunked prefill of language models, see `internal-docs/` in tools.doji.transformers.

## The tricks these pages share

- **Inference Engine internals.** sentis-utils has an `.asmref` into `Unity.InferenceEngine`, so its code compiles into that assembly and can use internal types such as `Layer`, `IModelStorage`, `ComputeFunction` and `PartialInferenceContext`. A few things that are private (for example `Worker.m_Storage`) are reached by reflection.
- **Custom layers.** A feature that changes how a model runs edits `Model.layers` before a worker is created: it replaces a group of layers with one custom `Layer` subclass whose `Execute` dispatches our own compute shader. The layers in the namespace `Unity.InferenceEngine.Layers` with the `[Operator]` attribute of Inference Engine get a functional API from its source generator (see [GatedDeltaRule](gated-delta-rule.md)). Do not save a model that sentis-utils built or changed with `ModelWriter.Save`. This applies to graphs that use `Attention.ApplyRotaryPosEmb`, `Fused.AddRMSNorm`, `Fused.SiluAndMul`, `Attention.ScaledDotProductAttention`, `Attention.UpdateCache`, `LinearAttention.GatedDeltaRule`, `BlockQuant.MatMul`, `BlockQuant.Gather` or `BlockQuant.ExpertMatMul`, to models changed by `Attention.UseScaledDotProductAttention`, `Attention.UseUpdateCache` or `ZeroCopyReshape.Apply` (and their `ModelFile` versions), and, in tools.doji.transformers, to the models of `AutoModelForCausalLM.FromGguf` and `FromPretrained`. Such a model contains custom operators (for example `Rotary`, `CacheUpdate`, `ScaledDotProductAttention`). The saved file is a valid `.sentis` file, but it loads only in projects that have tools.doji.sentis-utils installed, in the same version: the custom operators can change between versions. The layers in `Unity.InferenceEngine.Layers` with `[Operator]` can still be written to a temporary file, which the tests use to check them.
- **Custom storage.** `ModelFile.CreateWorker` gives the worker a `FittedModelStorage` instead of Inference Engine's `ModelStorage`, through the internal `Worker(Model, IBackend, IModelStorage)` constructor.
