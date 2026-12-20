# Choosing optimizations

Which sentis-utils features to use for a model, and what to look out for. This page is for sessions that add or optimize a model in a package built on Inference Engine (tools.doji.transformers, diffusers, crisp, com.doji.depth-anything, sam3, and others). Each row links to the page that explains the feature; read that page before you use it.

When you add a feature to sentis-utils, add its row here.

## By model type

### Language models (decoder-only transformers)

| Need | Use | Page |
|---|---|---|
| Load a large `.sentis` file without a managed copy of the weights | `ModelFile.Open`, `CreateWorker` / `CreateWorkerAsync` | [ModelFile](model-file.md) |
| Weights from GGUF or another source, graph built in code | `GgufWeights` for a GGUF file, `ExternalWeights` for another source, then `Compile` to a `ModelFile` | [ExternalWeights](external-weights.md) |
| Quantized weights on the GPU (Q4_K, Q8_0, F16, ...) | `BlockQuant.MatMul`, `BlockQuant.Gather`, `BlockQuant.ExpertMatMul` for MoE | [BlockQuant](block-quant.md) |
| uint8 model from `ModelQuantizer` with a large vocabulary | `QuantizedGather.Fuse` | [QuantizedGather](quantized-gather.md) |
| Attention with a KV cache, fast decode | `Attention.ScaledDotProductAttention` (graph in code) or `UseScaledDotProductAttention` (loaded model); `Attention.UpdateCache` / `UseUpdateCache` | [Attention](attention.md) |
| Long unmasked attention with 64 channels per head | Set `ModelOptimizations.FlashAttention64` for `ScaledDotProductAttention` on Direct3D 11 and 12 | [Attention](attention.md) |
| Long unmasked attention with 128 channels per head | Set `ModelOptimizations.IntegerAttention` for `ScaledDotProductAttention` on Direct3D 12 and Vulkan. It changes the output slightly | [Attention](attention.md) |
| Joint QKV projection with QK RMSNorm and RoPE (TRELLIS.2) | `Attention.ProjectedHeads` | [Attention](attention.md) |
| RoPE | `Attention.ApplyRotaryPosEmb` | [Rotary](rotary.md) |
| Assemble an output from tiles or blocks on the GPU, outside a graph | `Ops.WriteSlice` (a write along one axis is already in place with `IBackend.SliceSet(X, O, axis, start, step)`) | [WriteSlice](write-slice.md) |
| Residual add + RMSNorm, SiLU MLP | `Fused.AddRMSNorm`, `Fused.SiluAndMul` | [Fused](fused.md) |
| Gated DeltaNet layers (Qwen3.5, Qwen3-Next) | `LinearAttention.GatedDeltaRule` | [GatedDeltaRule](gated-delta-rule.md) |
| KV cache memory | `ModelFile.UseHalfPrecision` on the cache inputs and outputs | [HalfPrecision](half-precision.md) |
| No GPU-to-CPU sync for sequence lengths | `Readbacks.Avoid` (`ModelFile` applies it) | [Readbacks](readbacks.md) |
| Keep the KV cache between runs without copies | `WorkerUtils.TakeOutput`, `TryGiveInput`, `TryReserveOutput` with `FittedModelStorage` | [FittedModelStorage](fitted-model-storage.md) |

Decode runs hundreds of small layers per token, so the number of layers matters as much as the work in them: prefer the fused layers.

### Diffusion transformers (DiT, MMDiT, FLUX, SeedVR2 NaDiT)

| Need | Use | Page |
|---|---|---|
| adaLN-Zero residual and modulated norm | `Fused.GatedAddRMSNorm`, `Fused.GatedAddLayerNorm` for a LayerNorm (DiT, TRELLIS.2) | [Fused](fused.md) |
| GELU tanh with a bias | `Fused.BiasGeluTanh` | [Fused](fused.md) |
| Attention over many image or video tokens | `ModelFile.UseFlashAttention`, or `SliceAttention` when flash does not apply | [Attention](attention.md) |
| Model larger than VRAM | `ModelFile.CreateStreamingWorker` (much slower: all weights upload on every run) | [StreamingWorker](streaming-worker.md) |
| Quantized linear weights | `BlockQuant.MatMul` | [BlockQuant](block-quant.md) |

### Convolutional models (VAE decoders and encoders, UNets, upscalers, depth and segmentation models)

| Need | Use | Page |
|---|---|---|
| Real 2D DFT expressed as separable FP32 matrix products, as in LaMa | `FourierCodegen.Plan` and `Write`, then `ModelOptimizations.FourierShader` | [Fourier](fourier.md) |
| GroupNorm, GroupNorm + SiLU | `Fused.GroupNorm(input, scale, bias, groups, epsilon, silu)` | [Fused](fused.md) |
| Nearest or bilinear upsample | `FunctionalResize.Interpolate` (graph in code), `FunctionalResize.UseFastResize` (loaded model) | [Dispatch audit](dispatch-audit.md) |
| Pixel shuffle, DepthToSpace | `FunctionalReshape.PixelShuffle` (torch order), `FunctionalReshape.DepthToSpace` (ONNX DCR) | [Dispatch audit](dispatch-audit.md) |
| 3 x 3 Conv with stride 1 and at least 32 input and output channels (VAE decoder, UNet, ESRGAN) | `WinogradConv.Apply`, `ModelFile.UseWinogradConv`: 2 to 3.6 times faster on the GPU for wide Convs on Direct3D 11 and Vulkan, 1.3 to 1.7 times on Direct3D 12; error up to 1e-4 of the largest output value | [Dispatch audit](dispatch-audit.md) |
| Reflect Pad before a 3 x 3 Conv, a sum of two convolutions or a convolution plus a residual (fast Fourier convolutions, LaMa, ResNet blocks), strided ConvTranspose (decoders) | `ModelOptimizations.FuseConvolutionPadding`, `FuseConvolutionOutputs`, `SubPixelConvTranspose`, opt-in `TransformedWeightCacheBytes` (4 times the Winograd weights in VRAM): Big-LaMa 165 to 139 ms at 512 on Direct3D 11, 122 to 85 ms on Direct3D 12 | [Convolution edits](convolution-edits.md) |
| Conv with 1 to 32 output channels (conv_out of a VAE decoder, last Conv of an upscaler, dense blocks of ESRGAN) | `NarrowConv.Apply`, `ModelFile.UseNarrowConv`: 6 to 7 times faster on the GPU with 1 to 4 output channels, 1.4 times with 32 (3 x 3); on Direct3D 12, 2.4 times with 1 to 4 and none with 5 to 32 | [Dispatch audit](dispatch-audit.md) |
| Conv or ConvTranspose with more than 4194240 output positions (2048 x 2048) | `LargeConv.Apply`, `ModelFile.UseLargeConv` | [Dispatch audit](dispatch-audit.md) |
| Transpose of an image of 1024 x 1024 or more between channels first and channels last (any Transpose that swaps two blocks of axes with more than 1048560 values in one) | `LargeTranspose.Apply`, `ModelFile.UseLargeTranspose` | [Dispatch audit](dispatch-audit.md) |
| Large images | Process in tiles that keep every op under the limits below | [Dispatch audit](dispatch-audit.md) |

### Sparse voxel models (TRELLIS and TRELLIS.2 decoders)

| Need | Use | Page |
|---|---|---|
| Submanifold sparse 3 x 3 x 3 convolution of (N, C) voxel features (spconv `SubMConv3d`, flex_gemm `sparse_submanifold_conv3d`) | `SparseConv.NeighborMap` once per set of coordinates, then `SparseConv.Submanifold3x3x3` for each convolution on it, with a float32 weight or an F16 or Q8_0 one packed by `BlockQuant` (`GgufWeights.PackedWeight` gives it from a GGUF file) | [SparseConv](sparse-conv.md) |

### Any model

| Need | Use | Page |
|---|---|---|
| A run longer than a frame in a real-time app | `commandBuffer.ScheduleInParts` | [ScheduleInParts](schedule-in-parts.md) |
| No GPU copy in Reshape, Flatten, Squeeze, Unsqueeze and Identity | `ModelFile.UseZeroCopyReshape` (loaded model, `ModelFile` worker), `ZeroCopyReshape.Apply` | [ZeroCopyReshape](zero-copy-reshape.md) |
| Free activations of a worker kept for later | `WorkerUtils.TryReleaseActivations` | [FittedModelStorage](fitted-model-storage.md) |
| TopK over a long row with a large k (keypoint selection, top-k of a score map) | `RadixTopK.Apply`, `ModelFile.UseRadixTopK`: Inference Engine's GPU TopK runs one thread per row and can take seconds | [RadixTopK](radix-topk.md) |
| Upload many weights in batch mode or one long step | `GpuUpload` (`ModelFile.CreateWorker` uses it) | [GpuUpload](gpu-upload.md) |
| Many elementwise layers in a row, with Reshape, Transpose, Slice, Concat or Gather between them, optionally ending in RMSNorm, LayerNorm, Softmax, ReduceSum or ReduceMean over the last axis, or in InstanceNorm or a GroupNorm built from ops, and a PRelu even alone, between two convolutions (prototype, not in `ModelOptimizations`) | `ElementwiseFusion.Apply` after all other edits, kernels from `FusionCodegen` in the package that ships the model (without them, a Burst interpreter on the CPU) | [Elementwise fusion](elementwise-fusion.md) |

## Order of graph edits

Several edits look for patterns of Inference Engine layers, and an earlier edit can change those layers. The result stays correct in any order, but an edit that runs too late finds nothing, and the model runs without it. `ModelOptimizations` (`ModelFile.Optimize`) applies the edits in this order; use it rather than calling them one by one.

1. Attention: one of `UseScaledDotProductAttention`, `UseFlashAttention` or `SliceAttention`. They are alternatives: all three take the MatMul, Softmax, MatMul pattern, and the first one applied wins.
2. `UseUpdateCache`. It looks for a Concat that reads a cache input.
3. `UseHalfPrecision`. It puts a cast after each float16 input, which hides the Concat from `UseUpdateCache`: so after it.
4. `UseFastResize`, then `FourierShader`. Match the Fourier layout before zero-copy views and elementwise fusion.
5. `UseWinogradConv`. Before `UseNarrowConv`, so a 3 x 3 Conv with 32 output channels runs as Winograd. `ModelOptimizations.SubPixelConvTranspose` goes just before it, so the Conv it makes can become Winograd or NarrowConv; `FuseConvolutionPadding`, `FuseConvolutionOutputs` and `TransformedWeightCacheBytes` go just after it, in that order, since each looks for the Winograd layers and a cached layer is not folded.
6. `UseNarrowConv`. Both also replace the layers of `UseLargeConv`, but go first by habit.
7. `UseLargeConv`. No other edit looks for Conv or ConvTranspose.
8. `UseLargeTranspose`. After `ElementwiseFusion.Apply`, which fuses only Inference Engine's Transpose.
9. `UseRadixTopK`. No other edit looks for TopK.
10. `UseZeroCopyReshape`, last by habit. The other edits see through its `ZeroCopyView` layers (`GraphIndex` gives the wrapped Reshape), so an attention fusion after it still finds `repeat_kv`.

`QuantizedGather.Fuse` and `Readbacks.Avoid` run when `ModelFile` opens a file, before all of these.

A new edit that matches layer types must use `GraphIndex` (or `ZeroCopyView.Unwrap`), so it sees through `ZeroCopyView`, and gets its place in `ModelOptimizations`.

## What to look out for

- **Never save a changed model.** A model that uses sentis-utils layers, or that a `Use...` pass changed, must not go through `ModelWriter.Save`. Convert and save the plain model, then apply the passes after each load.
- **Dispatch limits on the GPU.** Some Inference Engine ops skip their dispatch above 65535 thread groups on one axis. The output is then wrong, and the log shows only a warning, "Exceeded safe compute dispatch group count limit per dimension". Treat that warning as an error. Known limits: DepthToSpace above 524280 output pixels, ScaleBias and BatchNorm above 524280 pixels per channel, LayerNorm above 65535 rows (tokens), Conv above 4194240 output pixels (2048 x 2048; `LargeConv` fixes it), a 2D Transpose with a block over 1048560 values (`LargeTranspose` fixes it). The full table is in [Dispatch audit](dispatch-audit.md).
- **Reshape is a full copy on the GPU** in Inference Engine. `ModelFile.UseZeroCopyReshape` removes the copy only when the reshape is the last reader of its input and the worker uses `FittedModelStorage` (a `ModelFile` worker); a plain `Worker` still copies. Prefer the fused layers that take the layout the model needs directly (`mergeHeads` of `ScaledDotProductAttention`, the (batch, tokens, heads * size) states of `UpdateCache`).
- **Readbacks.** `DownloadToArray` in a batch-mode loop without frames keeps every readback in RAM. Use a reused array with `ComputeBuffer.GetData`, or let a frame pass between runs. A CPU read of a GPU tensor waits for the GPU: keep shape math on the CPU (see [Readbacks](readbacks.md)).
- **A new kernel or a fused layer needs an output check.** Compare with the unfused graph or the CPU backend in an EditMode test, at a small shape and at a shape above any dispatch limit.
- **Measure before you claim a speedup.** Follow the `model-perf-run` skill: one Unity at a time, headless, repeated runs, warm and cold separated. To find slow kernels, compare an op's bytes per second with a plain elementwise copy, as [Dispatch audit](dispatch-audit.md) does.
- **No machine figures in changelogs.** Timings and memory peaks go in a README performance table with the date, Unity version and hardware.
