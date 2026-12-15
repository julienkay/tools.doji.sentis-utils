# Dispatch audit

How the GPU kernels of Inference Engine map work to thread groups, where that breaks above a size, and where it is slow. Read from the source of `com.unity.ai.inference` (`Runtime/Core/Backends/GPUCompute/GPUCompute.cs`, `Compute.Backend.gen.cs` and the compute shaders in `Runtime/Core/Resources/Sentis/ComputeShaders/`). Timings are in [Measurements](#measurements).

## The two ways Inference Engine dispatches

On a device with `SystemInfo.supportsMachineLearning` (Direct3D 12; not Direct3D 11 or Vulkan), the worker's GPU backend is `GfxDeviceBackend` (`Backends/GfxDevice/GfxDeviceBackend.cs`). It runs Conv, MatMul, Gemm (Dense) and the reductions with Unity's machine learning API (`MachineLearningContext`, `MachineLearningOperatorDispatcher`) instead of the compute shaders below. Conv falls back to the compute shaders with a fused activation (Conv followed by Relu) or a dilation other than 1 on the first spatial axis. See [Direct3D 12](#direct3d-12).

- **Split.** `UnrolledDispatch` and `UnrolledDispatchFast` (`CommandBufferHelper.cs`) treat the work as one flat range of threads and spread the thread groups over X and Y, so no axis has more than 65535 groups. The elementwise ops of `Compute.Backend.gen.cs`, `Split`, `MemCopy` and `MemSet` split the same way by hand. These ops have no size limit.
- **Plain.** `cb.Dispatch(fn, x, y, z)` divides each axis by the thread group size and dispatches. Above 65535 groups on an axis it logs only a warning ("Exceeded safe compute dispatch group count limit per dimension"). The dispatch then does not run, and the output keeps whatever the buffer held. The reductions of `Compute.Backend.gen.cs` check the limit and fall back to a split kernel; the ops below do not.

## Ops that break above a size

The limit is 65535 groups on one axis. "Fails above" is the size at which that axis reaches 65536 groups.

| Op (kernel) | Thread group | Axes (X, Y, Z) | Fails above | Who hits it |
|---|---|---|---|---|
| DepthToSpace (`DepthToSpace*`), SpaceToDepth, RoiAlign | 8 x 8 x 1 | N C, H W, 1 | 524280 output pixels (768 x 768) | Pixel shuffle in upscalers and VAE decoders. Confirmed: wrong output. `LargeDepthToSpace` replaces it. |
| ScaleBias, BatchNormalization | 8 x 8 x 1 | H W, C / 4, N | 524280 pixels per channel | BatchNorm or a fused scale and bias at high resolution |
| LayerNormalization, InstanceNormalization (the mean and variance pass, `AverageVariancePoolReduce` and `GlobalAverageVariancePool`) | 1 x 64 x 1 | rows, length / 4, 1 | 65535 rows (LayerNorm: tokens; InstanceNorm: N C) | LayerNorm over more than 65535 tokens, for example the video tokens of a video DiT |
| LayerNormalization, RMSNormalization (tail) | 8 x 8 x 1 | axis, rows, 1 | 524280 rows | Same models, after the limit above |
| Conv (`Conv*_Generic`, `Conv*_1x1_Generic`, and on Direct3D `Conv2D_KxK`, `Conv2D_1x1`), ConvTranspose (generic and `ConvTranspose*_KxK`) | 16 x 8 x 1, 4 pixels per thread | H W / 4, C out, N | 4194240 output pixels (2048 x 2048) | Convolutions at 4K output, for example the last layers of an upscaler, or a VAE decoder at 2048 x 2048. Confirmed: Unity logs "Thread group count is above the maximum allowed limit" as an error, and the output is wrong. `LargeConv` fixes both. |
| Upsample 1D and 2D (`Upsample*`, Resize) | 1 x 8 x 8 | N C, H, W | 65535 channels | Unlikely |
| ScatterND | 8 x 16 x 1 | slice length, indices, 1 | 524280 values per slice | Unlikely |
| TopK | 8 x 8 x 1 | inner, outer, 1 | 524280 rows | Unlikely |
| Transpose (2D path, `Transpose2D`) | 16 x 16 x 1 | W, H, 1 | 1048560 rows or columns | A Transpose that swaps two blocks of axes: an image of 1024 x 1024 or more from channels first to channels last, or back (Crisp's UnpackTile). Confirmed: wrong output, Direct3D 12. `LargeTranspose` fixes it. |

## Ops that are slow by layout

A warp is 32 threads in the order X, then Y, then Z of the group. A write is fast when the 32 threads of a warp write 32 neighboring values.

- **DepthToSpace.** X is the channel, Y is the pixel. A warp of an 8 x 8 group covers 8 channels x 4 pixels, so it writes 8 pieces of 16 bytes, each H W values apart. With 3 output channels (an RGB pixel shuffle), 5 of the 8 X threads have no work. `LargeDepthToSpace` puts the pixel innermost: one thread per output value, in output order.
- **Upsample2D.** The group is 1 x 8 x 8 over (N C, H, W): a warp covers 8 rows x 4 columns, so it writes 8 pieces of 16 bytes. A layout with W on X writes 128 neighboring bytes.
- **InstanceNormalization.** The mean and variance pass reduces 256 values per group of 64 threads, in passes, until one group is left per channel. A GroupNorm with 32 groups gives only 32 rows, so the last passes keep only 32 groups busy.
- **Transpose (not 2D) and Slice.** One thread per output value, with rank-8 index math; the read side is not coalesced. This is expected for a general gather; a fused or 2D path is faster where the pattern is known.

## Fixes in sentis-utils

- **`LargeDepthToSpace`** (`FunctionalReshape.DepthToSpace`, `FunctionalReshape.PixelShuffle`): one thread per output value, in output order, and thread groups over two axes. No size limit, and 2 to 3x faster.
- **`Resize2D`** (`FunctionalResize.Interpolate`, and `FunctionalResize.UseFastResize` for a loaded model): the same layout for the 2D Resize, with the scale, bias and rounding of Inference Engine (`OpsUtils.GetScaleAndBias`), so the output is the same. Other ranks, a resize of N or C, and the CPU backend run Inference Engine's Resize.

- **`LargeConv`** (`LargeConv.Apply`, `ModelFile.UseLargeConv`, `ModelOptimizations.LargeConv`): replaces each Conv with `SplitDispatchConv` and each ConvTranspose with `SplitDispatchConvTranspose`. Above 4194240 output positions on the GPU, they run copies of Inference Engine's conv kernels (`Compute.Shaders.LargeConv`, `LargeConvTranspose`, `LargeConvGeneric`, from Inference Engine 2.6.1) in several dispatches of at most 65535 thread groups. The only change in the kernels: `_GroupOffsetX` is added to the thread group index of the spatial axis, and `Conv2D_1x1` and the generic kernels read the weights of batch z at z * `_WeightBatchStride` (0 for a Conv; `WinogradConv` uses it). `LargeConvKernels` picks the kernel and sets its parameters as `GPUComputeBackend` does, so the output is the same. Below the limit, on the CPU and for a depthwise Conv, the layers run Inference Engine's Conv and ConvTranspose unchanged. After an Inference Engine upgrade, compare the copied kernels with the new ones.

  A first version ran the Conv in bands of output rows (slice of the input rows with the kernel's extent, Conv, copy into the output), with Inference Engine's own kernels. It cost 13 to 16 percent more per output position for the copies; the split dispatch costs nothing measurable.

- **`LargeTranspose`** (`LargeTranspose.Apply`, `ModelFile.UseLargeTranspose`, `ModelOptimizations.LargeTranspose`): replaces each Transpose with `SplitDispatchTranspose`. When Inference Engine would run the Transpose with `Transpose2D` (`ShapeInference.IsTranspose2D`) and one block has more than 1048560 values, it runs a copy of that kernel (`Compute.Shaders.LargeTranspose`, from Inference Engine 2.6.1) in dispatches of at most 65535 thread groups per axis; the only change is `GroupOffset`, added to the thread group index, and the values are copied as 32-bit words, so int tensors work too. Otherwise, and on the CPU, it runs Inference Engine's Transpose. Apply it after `ElementwiseFusion.Apply`, which fuses only Inference Engine's Transpose (a fused Transpose has no such limit).

- **`NarrowConv`** (`NarrowConv.Apply`, `ModelFile.UseNarrowConv`, `ModelOptimizations.NarrowConv`): replaces each 1D and 2D Conv with one group and 1 to 4 output channels, or 5 to 32 with a kernel larger than 1 x 1 (the weights a constant, or a constant behind Cast), with its own layer. For 1 to 4 output channels, its kernel (`Compute.Shaders.NarrowConv`) gives each thread the 4 output channels (a float4) of 4 output positions of one row, 16 apart, in thread groups of 16 x 16 (2D) or 256 x 1 (1D). For a chunk of input channels, the group copies the input tile it reads and the weights to groupshared memory; each thread computes the offsets of its tile values once, for all channels. The groups form a grid over width and height, so the output size has no practical limit. For 5 to 32 output channels, or a tile that does not fit in groupshared memory (large stride or dilation), `NarrowConvTiled` computes the Conv as a matrix product, as Inference Engine's `Conv2D_KxK`, with a tile of 32 output channels x 128 positions instead of 64 x 64: 32 x 4 threads of 8 channels x 4 positions, steps of 16 values of K (input channels x kernel positions). The 32 threads of a warp read the same 8 weights, as 2 float4. `NarrowConvTiled3x3` knows the kernel size at compile time; with a runtime kernel size, the divisions that map K to channel and kernel position cost about a third of the time. 3D and the CPU run Inference Engine's Conv (`LargeConvKernels` above the dispatch limit). The sums run in another order than Inference Engine's, so the output differs by rounding (relative error below 1e-4 in the tests). See [Conv throughput](#conv-throughput) for the gain.

- **`WinogradConv`** (`WinogradConv.Apply`, `ModelFile.UseWinogradConv`, `ModelOptimizations.WinogradConv`): replaces each 2D Conv with a 3 x 3 kernel, stride 1, dilation 1, one group and at least 32 input and output channels with its own layer, which runs Winograd F(4 x 4, 3 x 3) (Lavin and Gray 2016; cuDNN, ncnn and TensorRT use it for these shapes). See [Winograd](#winograd) below.

The pattern of the first two: `index = (group.y * GroupsX + group.x) * 256 + thread`, with `GroupsX` at most 32768, then the output coordinates from the index. Neighboring threads write neighboring values, and a dispatch of any size stays under 65535 groups per axis.

## Measurements

One op per model, on the GPU backend, 20 runs per sync, median of 5. GB/s counts one read of the input and one write of the output; a norm reads its input twice, so it moves more than shown. The copy (`x * 1.5`, split dispatch) is the reference for what the GPU reaches. The raw kernels are compute shaders dispatched outside Inference Engine, with output equal to Inference Engine's (max difference 0). RTX 3060 12 GB, Unity 6000.6.4f1, Direct3D 11, Inference Engine 2.6.1, float32, 2026-12-09. The table shows the first run. Three more runs (two on Direct3D 11, one on Direct3D 12; the second Direct3D 11 run overlapped another Unity process) gave the same picture: Inference Engine's Upsample 40 to 63 GB/s, the raw one-thread-per-output kernel 235 to 249 GB/s; DepthToSpace 45 to 76 GB/s, `LargeDepthToSpace` 131 to 240 GB/s. GroupNorm on 1 x 512 x 128 x 128 varied most, 0.94 to 1.81 ms.

| Op | Shape (input) | Inference Engine | Alternative | Speedup |
|---|---|---|---|---|
| Copy (reference) | 1 x 64 x 512 x 512 | 0.455 ms, 295 GB/s | | |
| DepthToSpace r2 | 1 x 12 x 360 x 360 (RGB 720) | 0.156 ms, 80 GB/s | `LargeDepthToSpace` 0.070 ms, 179 GB/s | 2.2x |
| DepthToSpace r4 | 1 x 48 x 180 x 180 (RGB 720) | 0.157 ms, 79 GB/s | `LargeDepthToSpace` 0.066 ms, 189 GB/s | 2.4x |
| DepthToSpace r2 | 1 x 256 x 128 x 128 | 0.430 ms, 78 GB/s | `LargeDepthToSpace` 0.144 ms, 233 GB/s | 3.0x |
| Upsample nearest 2x | 1 x 512 x 128 x 128 | 2.95 ms, 57 GB/s | raw, one thread per input value 0.531 ms, 316 GB/s | 5.6x |
| Upsample nearest 2x | 1 x 256 x 256 x 256 | 5.41 ms, 62 GB/s | raw, one thread per output value 1.35 ms, 248 GB/s | 4.0x |
| Upsample nearest 2x | 1 x 128 x 512 x 512 | 11.0 ms, 61 GB/s | raw, one thread per output value 2.71 ms, 248 GB/s | 4.1x |
| InstanceNorm | 1 x 512 x 128 x 128 | 0.470 ms, 143 GB/s | | |
| GroupNorm 32 (Reshape, InstanceNorm, Reshape) | 1 x 512 x 128 x 128 | 0.935 ms, 72 GB/s | | |
| GroupNorm 32 | 1 x 128 x 512 x 512 | 3.22 ms, 83 GB/s | | |
| LayerNorm | 4096 x 3072 | 0.622 ms, 162 GB/s | | |
| RMSNorm | 4096 x 3072 | 0.590 ms, 171 GB/s | | |
| Permute (0, 2, 1, 3) | 1 x 4096 x 24 x 128 | 0.577 ms, 174 GB/s | | |
| Permute (1, 0), Transpose2D | 4096 x 3072 | 0.379 ms, 266 GB/s | | |
| Reshape | 4096 x 3072 | 0.336 ms, 299 GB/s | | |

`Resize2D` through a worker, as a user runs it (`FunctionalResize.Interpolate` vs `Functional.Interpolate`), median of 3 runs, same machine, Direct3D 11:

| Mode | Shape (input), scale 2 | Inference Engine | `Resize2D` | Speedup |
|---|---|---|---|---|
| nearest | 1 x 512 x 128 x 128 | 2.95 ms, 57 GB/s | 0.729 ms, 230 GB/s | 4.0x |
| nearest | 1 x 256 x 256 x 256 | 5.41 ms, 62 GB/s | 1.43 ms, 234 GB/s | 3.8x |
| nearest | 1 x 128 x 512 x 512 | 10.9 ms, 62 GB/s | 2.86 ms, 235 GB/s | 3.8x |
| linear | 1 x 256 x 256 x 256 | 5.94 ms, 57 GB/s | 1.74 ms, 192 GB/s | 3.4x |

`LargeConv` against Inference Engine's Conv just below the limit, 3 x 3, padding 1, median of 5 rounds of 20 runs, same machine, Direct3D 11. Inference Engine cannot run the larger size: its output is wrong. Bands: the first version, 120 channels (CPU tensors of Inference Engine hold at most 2 GiB). Split dispatch: the current version, 64 channels, to stay under the RAM limit of the run.

| Conv | Inference Engine, 2047 x 2047 | `LargeConv`, 2049 x 2049 | Cost per output position |
|---|---|---|---|
| 120 to 120 channels, bands | 194 ms | 221 ms | +13 % |
| 64 to 3 channels, bands | 49.9 ms | 57.9 ms | +16 % |
| 64 to 64 channels, split dispatch | 51.5 ms | 51.9 ms | +0.5 % |
| 64 to 3 channels, split dispatch | 50.0 ms | 50.0 ms | 0 % |

The 64 to 3 Conv takes as long as the 64 to 64 one: the kernel computes 8 output channels per thread and 64 per thread group, so with 3 channels most of the work is thrown away. A Conv with few output channels is a candidate for its own kernel.

What this says:

- **Upsample is the largest gain.** Inference Engine's nearest upsample reaches a fifth of the bandwidth at every size. A VAE decoder upsamples three times at growing sizes, so a 1024 x 1024 decode of an SD-style VAE (512 channels from 128 to 256 and to 512, 256 channels from 512 to 1024) spends about 35 ms on it per image, extrapolated from the rows above; the alternative would take about 9 ms.
- **DepthToSpace** gains 2 to 3x from `LargeDepthToSpace`, on top of working above 524280 pixels.
- **Reshape is a full copy on the GPU** (`GPUComputeBackend.Reshape` calls `MemCopy`). It runs at copy speed, but it should cost nothing. GroupNorm, which ONNX models export as Reshape, InstanceNorm, Reshape, takes twice the time of the InstanceNorm alone because of the two copies. Since `ZeroCopyReshape`, a Reshape, Flatten, Squeeze, Unsqueeze or Identity that is the last reader of its input moves the buffer to its output instead (see [ZeroCopyReshape](zero-copy-reshape.md)).
- **GroupNorm** has its own layer since `Fused.GroupNorm`, which also removes the two copies.
- **The norms and Permute (0, 2, 1, 3)** reach 55 to 60 percent of the copy. A norm moves at least three passes of data (two reads, one write), so they are near their limit; no change planned.

### Conv throughput

Inference Engine's Conv at the shapes of an SD-style VAE decoder (1024 x 1024 output), a UNet at 64 x 64 latents and an ESRGAN-style upscaler (RRDB blocks at 512 x 512, then 2x). Batch 1, padding k / 2, stride 1, float32, median of 5 rounds of 20 runs, RTX 3060 12 GB, Unity 6000.6.4f1, Inference Engine 2.6.1, 2026-12-09. TFLOPS counts 2 x multiply-adds of the convolution. The spec peak of the RTX 3060 is about 12.7 TFLOPS float32, at its boost clock. Direct3D runs `Conv2D_KxK` and `Conv2D_1x1`; Vulkan runs `Conv2D_Generic` and `Conv2D_1x1_Generic`.

| Conv | Output | Direct3D 11 | TFLOPS | Vulkan | TFLOPS |
|---|---|---|---|---|---|
| VAE 512 to 512, 3 x 3 | 128 x 128 | 12.96 ms | 5.97 | 14.27 ms | 5.42 |
| VAE 512 to 512, 3 x 3 | 256 x 256 | 51.35 ms | 6.02 | 56.54 ms | 5.47 |
| VAE 256 to 256, 3 x 3 | 512 x 512 | 51.93 ms | 5.96 | 56.81 ms | 5.44 |
| VAE 512 to 256, 1 x 1 | 512 x 512 | 10.60 ms | 6.48 | 11.98 ms | 5.74 |
| VAE 128 to 128, 3 x 3 | 1024 x 1024 | 52.41 ms | 5.90 | 57.07 ms | 5.42 |
| VAE 128 to 3, 3 x 3 (conv_out) | 1024 x 1024 | 25.47 ms | 0.28 | 27.86 ms | 0.26 |
| UNet 320 to 320, 3 x 3 | 64 x 64 | 1.39 ms | 5.44 | 1.46 ms | 5.17 |
| UNet 1280 to 1280, 3 x 3 | 16 x 16 | 1.64 ms | 4.62 | 1.64 ms | 4.61 |
| ESRGAN 64 to 32, 3 x 3 | 512 x 512 | 3.25 ms | 2.97 | 3.59 ms | 2.69 |
| ESRGAN 192 to 64, 3 x 3 | 512 x 512 | 9.75 ms | 5.95 | 10.92 ms | 5.31 |
| ESRGAN 64 to 64, 3 x 3 | 1024 x 1024 | 13.06 ms | 5.92 | 14.61 ms | 5.29 |
| ESRGAN 64 to 3, 3 x 3 (last conv) | 1024 x 1024 | 12.73 ms | 0.28 | 13.81 ms | 0.26 |

What this says:

- **Wide convolutions run at about 6 TFLOPS, about half the spec peak.** That is good for a direct convolution in a compute shader. The Vulkan (generic) kernels are about 10 percent slower. A faster kernel for wide 3 x 3 convolutions would need a different algorithm: Winograd F(2x2, 3x3) does 2.25 times fewer multiplications, and cuDNN and ncnn use it for these shapes. That is a large kernel to write and check.
- **Few output channels waste almost all of the work.** A thread group computes 64 output channels (8 threads of 8), so a Conv with 3 output channels computes 61 channels that it throws away: 0.28 TFLOPS. The conv_out of the VAE at 1024 x 1024 takes 25 ms, half the time of the 128 to 128 Conv before it, for 1/43 of its work. The last conv of an upscaler has the same problem. `NarrowConv` fixes it (table below).
- **32 output channels waste half the group:** 3 TFLOPS. The dense blocks of ESRGAN (growth 32) run every second Conv at this rate. `NarrowConv` has a kernel with 32 output channels per group (second table below).

`NarrowConv` against Inference Engine's Conv, same setup and date. TFLOPS count the real output channels.

| Conv | Output | Inference Engine, Direct3D 11 | `NarrowConv`, Direct3D 11 | Inference Engine, Vulkan | `NarrowConv`, Vulkan |
|---|---|---|---|---|---|
| VAE 128 to 3, 3 x 3 (conv_out) | 1024 x 1024 | 24.65 ms | 3.36 ms (2.16 TFLOPS) | 27.86 ms | 3.82 ms |
| VAE 128 to 3, 3 x 3 (conv_out) | 512 x 512 | 6.21 ms | 0.90 ms | 6.85 ms | 1.04 ms |
| ESRGAN 64 to 3, 3 x 3 (last conv) | 1024 x 1024 | 12.51 ms | 1.68 ms | 13.81 ms | 1.88 ms |
| 64 to 1, 3 x 3 | 1024 x 1024 | 12.55 ms | 1.68 ms | 13.77 ms | 1.89 ms |
| 64 to 3, 1 x 1 | 1024 x 1024 | 1.46 ms | 0.91 ms | 1.60 ms | 0.90 ms |
| 512 to 4, 3 x 3 | 128 x 128 | 1.73 ms | 0.68 ms | 1.89 ms | 0.74 ms |

- 6 to 7 times faster for a 3 x 3 Conv. The kernel computes 4 output channels; with 3, a quarter of its work is thrown away.
- The 1 x 1 Conv reads its input at about 290 GB/s, near the memory bandwidth of the RTX 3060 (360 GB/s). The 128 to 3 Conv at 1024 x 1024 reads 512 MiB of input, at least 1.4 ms at that bandwidth; it takes 3.4 ms. A faster version could read the rows of the tile as float4 for stride 1.
- A small output with many input channels (512 to 4 at 128 x 128) has only 16 thread groups for 28 multiprocessors. Splitting the input channels over groups would fill the GPU.
- Earlier versions, for the record. One thread per 4 output positions, the input read directly from the buffer, the weights in groupshared memory: 14.5 ms for the 128 to 3 Conv at 1024 x 1024; the 9 reads per channel and position went to the L2 cache. The groupshared tile with offsets computed in the copy loop: 4.0 ms. With offsets computed once: 3.4 ms.

`NarrowConv` with 5 to 32 output channels (`NarrowConvTiled3x3`) against Inference Engine's Conv, same setup and date.

| Conv | Output | Inference Engine, Direct3D 11 | `NarrowConv`, Direct3D 11 | Inference Engine, Vulkan | `NarrowConv`, Vulkan |
|---|---|---|---|---|---|
| ESRGAN 64 to 32, 3 x 3 | 512 x 512 | 3.25 ms | 2.27 ms (4.26 TFLOPS) | 3.68 ms | 2.50 ms |
| ESRGAN 160 to 32, 3 x 3 | 512 x 512 | 8.14 ms | 5.61 ms (4.31 TFLOPS) | 8.66 ms | 5.75 ms |
| 64 to 16, 3 x 3 | 512 x 512 | 3.18 ms | 2.24 ms | 3.44 ms | 2.30 ms |
| 64 to 8, 3 x 3 | 512 x 512 | 3.22 ms | 2.22 ms | 3.43 ms | 2.28 ms |
| 320 to 32, 3 x 3 | 128 x 128 | 1.12 ms | 0.95 ms | 1.28 ms (min) | 1.05 ms |
| 64 to 32, 1 x 1 | 512 x 512 | 0.37 ms | 0.36 ms | 0.42 ms | 0.36 ms |

- 1.4 to 1.5 times faster at 32 output channels, 3 x 3. Per useful output channel, the kernel reaches about 4.3 TFLOPS, below the 6 TFLOPS of Inference Engine's kernel at 64 output channels: it copies 128 + 32 values per step of K for 32 x 128 products, against 64 + 64 for 64 x 64.
- Below 32 output channels the time stays the same: the tile computes 32 channels and throws away the rest. A tile of 16 or 8 channels would gain more at 8 and 16 output channels.
- The 1 x 1 Conv is bound by memory, and both kernels take the same time. `NarrowConv.Apply` leaves 1 x 1 Convs with 5 to 32 output channels to Inference Engine. Run alone, the tiled 1 x 1 took 0.36 ms on both APIs; in a run after the other cases it took 1.1 to 1.2 ms twice, not explained.
- First tiled version, with the kernel size at runtime: 2.73 ms for 64 to 32 and 6.90 ms for 160 to 32 (Direct3D 11).
- Vulkan, Inference Engine's 320 to 32: median 3.35 ms, min 1.28 ms; the median was disturbed.

### Winograd

`WinogradConv` cuts the output in tiles of 4 x 4. Each tile reads 6 x 6 input values. Four passes (`Compute.Shaders.WinogradConv`, then `LargeConvKernels.BatchedMatMul`):

1. `WinogradWeights`: U = G g G^T for each pair of output and input channel, as (36, output channels, input channels). It runs in each run of the layer, so the layer keeps no copy of the weights: the transformed weights are 4 times as large (36 values for 9). An opt-in cache keeps them, and reflect pads and the following Add can fold into the layer: see [Convolution edits](convolution-edits.md).
2. `WinogradInput`: V = B^T d B for each tile and input channel, as (36, input channels, tiles).
3. 36 matrix products M = U V over the input channels, as (36, output channels, tiles): one dispatch of the copied 1 x 1 Conv kernel of Inference Engine (`Conv2D_1x1` on Direct3D, `Conv2D_1x1_Generic` elsewhere) with a batch of 36, where batch z reads its weights at z * `_WeightBatchStride`.
4. `WinogradOutput`: A^T M A, plus bias and the fused Relu, written to the 4 x 4 output positions of the tile.

The tiles run in chunks: V and M of one chunk take at most `WinogradConv.ChunkBytes` (default 64 MiB), so the temporary buffers stay small at 1024 x 1024. The worker keeps them in its pool: with 256 MiB, the SDXL VAE decoder at 1024 x 1024 held about 460 MiB more GPU memory than without Winograd; with 64 MiB, about 40 MiB, and it ran as fast. A single Conv with 64 MiB against 256 MiB (Direct3D 11): VAE 512 to 512 at 256 x 256 14.56 ms against 18.42 ms, VAE 128 to 128 at 1024 x 1024 21.81 ms against 24.96 ms, ESRGAN 64 to 64 at 1024 x 1024 9.33 ms against 10.29 ms, VAE 512 to 512 at 128 x 128 4.44 ms against 3.72 ms. The tables below were measured with 256 MiB. With fewer tiles than one per 32 channels (1280 channels at 16 x 16), the weight transform costs more than it saves, and the layer runs Inference Engine's Conv. The CPU runs Inference Engine's Conv.

Lessons from the Winograd experiments of unity-ml-performance-lab (`investigations/android-quest/worker-winograd.md`, LaMa on Quest and an RTX 3060): F(4 x 4, 3 x 3) in float32 is accurate enough (their largest error against the original model about 2e-5 to 3e-5); the transforms of `WinogradHalf.compute` are reused here; a separate matrix product per coefficient through Inference Engine's MatMul was the first step, and tuned matrix kernels gave about 10 percent more; direct and implicit convolution kernels lost against Winograd. Here, Inference Engine's batched MatMul reached about 3 TFLOPS on these products, and its 1 x 1 Conv kernel about 6.5: with MatMul, the VAE 512 to 512 at 256 x 256 took 30.0 ms instead of 17.9 ms.

Precision: the transforms multiply values by up to 8 and add them, so the rounding error scales with the largest values of the output, not with each value. In the tests the error is below 1e-4 of the largest output value; a single output of 0.15 in a Conv with 256 input channels was off by 1e-3.

`WinogradConv` against Inference Engine's Conv, same setup and date. TFLOPS count the multiply-adds of the direct Conv, so they can exceed the spec peak.

| Conv | Output | Inference Engine, Direct3D 11 | `WinogradConv`, Direct3D 11 | Inference Engine, Vulkan | `WinogradConv`, Vulkan |
|---|---|---|---|---|---|
| VAE 512 to 512 | 128 x 128 | 13.19 ms | 3.67 ms (3.6 x) | 14.27 ms | 4.31 ms |
| VAE 512 to 512 | 256 x 256 | 52.65 ms | 17.87 ms (2.9 x) | 56.54 ms | 21.15 ms |
| VAE 256 to 256 | 512 x 512 | 52.73 ms | 18.08 ms (2.9 x) | 56.81 ms | 20.86 ms |
| VAE 128 to 128 | 1024 x 1024 | 52.56 ms | 24.29 ms (2.2 x) | 57.07 ms | 28.17 ms |
| UNet 320 to 320 | 64 x 64 | 1.38 ms | 0.48 ms | 1.46 ms | 0.54 ms |
| UNet 640 to 640 | 32 x 32 | 1.45 ms | 0.65 ms | 1.62 ms | 0.68 ms |
| UNet 1280 to 1280 | 32 x 32 | 5.29 ms | 2.28 ms | 6.25 ms | 2.44 ms |
| UNet 1280 to 1280 | 16 x 16 | 1.63 ms | 2.14 ms before the fallback; now Inference Engine's Conv | 1.64 ms | 1.67 ms (fallback) |
| ESRGAN 192 to 64 | 512 x 512 | 10.03 ms | 6.14 ms | 10.92 ms | 6.85 ms |
| ESRGAN 64 to 64 | 1024 x 1024 | 13.32 ms | 9.74 ms | 14.61 ms | 10.41 ms |
| 64 to 64 | 256 x 256 | 0.86 ms | 0.60 ms | 0.93 ms | 0.64 ms |
| 32 to 32 | 512 x 512 | 1.66 ms | 1.17 ms | 1.85 ms | 1.27 ms |

- 2.2 to 3.6 times faster for the wide Convs of a VAE decoder and a UNet. The gain falls with the output size per channel: at 1024 x 1024 with 128 channels, the transforms move more memory per multiplication.
- With 32 to 64 channels, 1.4 times: the transforms, bound by memory, take a large part.
- The 36 products reach about 5 TFLOPS: the VAE 512 to 512 at 256 x 256 took 3.39 ms without them, 18.42 ms with them. For 128 channels at 1024 x 1024, the transforms take about half the time (11.47 of 24.96 ms).
- Matrix kernels written for the products (2026-12-09, Direct3D 11) did not beat the copied 1 x 1 Conv kernel, which reads groupshared memory as float4 values:

  | Kernel | VAE 512 to 512, 256 x 256 | VAE 128 to 128, 1024 x 1024 | ESRGAN 64 to 64, 1024 x 1024 | 640 to 640, 32 x 32 |
  |---|---|---|---|---|
  | Copied 1 x 1 Conv kernel (64 x 64 tile, 4 x 8 per thread) | 18.42 ms | 24.96 ms | 10.29 ms | 0.68 ms |
  | 128 x 128 tile, 8 x 8 per thread, scalar groupshared reads | 22.66 ms | 30.47 ms | 15.16 ms | 1.13 ms |
  | 128 x 128, float4 groupshared reads, 8 input channels per step | 17.70 to 18.14 ms | 25.88 to 26.09 ms | 12.64 to 12.91 ms | 0.95 to 1.04 ms |
  | Same, 16 input channels per step | 18.59 ms | 27.68 ms | 13.74 ms | 1.02 ms |
  | 64 x 64, float4 groupshared reads, 4 x 4 per thread | 22.46 ms | 28.33 ms | 10.47 ms | 0.67 ms |
  | U stored transposed (both operands read in rows), double-buffered groupshared tiles, 128 x 64 | 20.06 ms | 26.51 ms | 13.59 ms | 0.73 ms |

  The best gained 4 percent on the largest Conv and lost on the others. A larger gain needs transforms fused with the products (no V and M in memory), or a compiler other than FXC (`#pragma use_dxc` on Direct3D 12 and Vulkan), not tried.

### Direct3D 12

Unity 6.6 picks Direct3D 12 on Windows when a project lists no graphics API. There, Inference Engine runs Conv with Unity's machine learning API (see [The two ways Inference Engine dispatches](#the-two-ways-inference-engine-dispatches)), about twice as fast as its compute shaders on Direct3D 11. The compute shaders themselves run at the same speed on both: our copies of `Conv2D_KxK`, unchanged, took 13.19 ms for the VAE 512 to 512 at 128 x 128 on Direct3D 12, as on Direct3D 11, where the machine learning API took 6.40 ms. That path also gives a wrong output (zeros) above the dispatch limit, so `LargeConv` is still needed.

The custom Conv layers check `LargeConvKernels.UsesMachineLearningConv` (the backend is `GfxDeviceBackend`, no fused activation, dilation 1) and then leave the Conv to Inference Engine where it is faster, below the dispatch limit:

- `WinogradConv`: only with at least 128 input and output channels and at least 32768 tiles times channels (640 channels at 32 x 32 runs Winograd; 320 at 32 x 32 does not).
- `NarrowConv`: never the tiled kernel (5 to 32 output channels); the kernel per thread (1 to 4) only with at least 65536 output positions.
- Running Winograd's 36 products with the machine learning API (`backend.MatMul` on the (36, Cout, Cin) and (36, Cin, tiles) tensors) was slower than the copied 1 x 1 Conv kernel: 22.96 ms against 18.92 ms for the VAE 512 to 512 at 256 x 256.

Direct3D 12, same setup and date. "Inference Engine" is its Conv through the machine learning API; "with ReLU" is a Conv followed by Relu, which Inference Engine fuses and then runs with its compute shaders.

| Conv | Output | Inference Engine | Custom layer, before the check | Custom layer now |
|---|---|---|---|---|
| VAE 512 to 512 (Winograd) | 128 x 128 | 6.40 ms | 3.77 ms | 3.92 ms |
| VAE 512 to 512 (Winograd) | 256 x 256 | 25.13 ms | 18.81 ms | 18.87 ms |
| VAE 256 to 256 (Winograd) | 512 x 512 | 25.46 ms | 18.95 ms | 18.55 ms |
| VAE 128 to 128 (Winograd) | 1024 x 1024 | 27.11 ms | 25.37 ms | 25.32 ms |
| UNet 320 to 320 (Winograd) | 64 x 64 | 0.71 ms | 0.50 ms | 0.50 ms |
| UNet 1280 to 1280 (Winograd) | 32 x 32 | 3.38 ms | 2.29 ms | 2.35 ms |
| UNet 640 to 640 (Winograd) | 32 x 32 | 0.84 ms | 0.68 ms | 0.64 ms |
| UNet 320 to 320 (Winograd) | 32 x 32 | 0.22 ms | 0.24 ms | 0.23 ms (Inference Engine) |
| UNet 320 to 320 (Winograd) | 16 x 16 | 0.13 ms | 0.20 ms | 0.15 ms (Inference Engine) |
| ESRGAN 192 to 64 (Winograd) | 512 x 512 | 5.09 ms | 6.25 ms | 5.10 ms (Inference Engine) |
| ESRGAN 64 to 64 (Winograd) | 1024 x 1024 | 7.96 ms | 10.19 ms | 7.63 ms (Inference Engine) |
| 32 to 32 (Winograd) | 512 x 512 | 0.47 ms | 1.29 ms | 0.48 ms (Inference Engine) |
| VAE 128 to 3 (`NarrowConv`) | 1024 x 1024 | 7.70 ms | 3.25 ms | 3.21 ms |
| ESRGAN 64 to 3 (`NarrowConv`) | 1024 x 1024 | 3.92 ms | 1.62 ms | 1.58 ms |
| VAE 512 to 4 (`NarrowConv`) | 128 x 128 | 0.46 ms | 0.67 ms | 0.45 ms (Inference Engine) |
| ESRGAN 64 to 32 (`NarrowConv`, tiled) | 512 x 512 | 1.10 ms | 3.23 ms | 1.11 ms (Inference Engine) |
| 160 to 32 (`NarrowConv`, tiled) | 512 x 512 | 2.61 ms | 7.44 ms | 2.46 ms (Inference Engine) |
| VAE 512 to 512 with ReLU (Winograd) | 128 x 128 | 12.83 ms | 3.65 ms | 3.76 ms |
| 64 to 32 with ReLU (`NarrowConv`, tiled) | 512 x 512 | 3.17 ms | 2.90 ms | 3.04 ms |
| VAE 128 to 3 with ReLU (`NarrowConv`) | 1024 x 1024 | 24.62 ms | 3.13 ms | 3.32 ms |

- Winograd stays 1.3 to 1.7 times faster for the wide Convs of a VAE decoder and a UNet, against 2.9 to 3.6 times on Direct3D 11.
- A model whose Convs are followed by Relu does not get the machine learning path for them: there, the custom layers keep their Direct3D 11 gains.
- A benchmark process that ran all cases in one process was killed by the RAM watchdog at 18.2 GB private bytes on Direct3D 12 (one worker per case). Run the cases in batches.
