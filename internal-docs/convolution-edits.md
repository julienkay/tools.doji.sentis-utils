# Convolution edits: transformed weights, folded pads and adds, sub-pixel ConvTranspose

Four graph edits around `WinogradConv` for convolutional models: Big-LaMa first, any model with 3 x 3 convolutions after a reflect pad, summed convolution branches or strided ConvTranspose. All are opt-in options of `ModelOptimizations`. They keep the standard .sentis model, an ordinary `Worker` and portable compute shaders. Like the other layer replacements, the edited model cannot be saved with `ModelWriter`.

| Option | Edit | Similar to |
|---|---|---|
| `SubPixelConvTranspose` | `SubPixelConvTranspose.Apply`: a strided ConvTranspose becomes a Conv and a DepthToSpace. | Sub-pixel convolution (Shi et al. 2016), the ConvTranspose rewrites of TensorRT and ncnn |
| `FuseConvolutionPadding` | `WinogradConv.FuseReflectPadding`: a reflect Pad that only Winograd convolutions read is folded into them. | Padding folded into the convolution's input load (cuDNN, TVM's `pad` inlining) |
| `FuseConvolutionOutputs` | `WinogradConv.FuseOutputs`: the Add after a Winograd convolution is folded into it. | Convolution epilogues (CUTLASS, cuDNN fused ops); TVM's "out-elemwise-fusable" pattern; concatenating the K dimension of two GEMMs |
| `TransformedWeightCacheBytes` | `WinogradConv.CacheTransformedWeights`: the Winograd layers keep their transformed weights. | Weight pre-transformation at build time (TensorRT, ncnn `create_pipeline`) |

`ModelOptimizations.Apply` runs them in this order: `SubPixelConvTranspose` before `WinogradConv`, then the pad fold, the add fold, and the cache last, since a cached layer is not folded again.

## SubPixelConvTranspose

A ConvTranspose with stride s computes each of its s x s output phases (the outputs at y = s m + by, x = s n + bx) as a small Conv of its input: only the kernel taps whose offsets fall on that phase contribute. `Apply` puts the s x s phases side by side as output channels of one Conv over the input, with each phase's taps at their offsets and zeros elsewhere, and a DepthToSpace (CRD) interleaves them. For the k3 s2 p1 output-padding-1 ConvTranspose of Big-LaMa's decoder this is a 2 x 2 Conv with 4 times the output channels; the 256 model of the lab was already exported that way.

It applies to 2D ConvTransposes with equal strides of at least 2, dilation 1, one group, no auto padding, equal begin and end pads, and float weights in memory, when the output size is a multiple of the stride for any input size (s divides k + output padding - 2 p). The rewrite reads and rewrites the weights when it runs, so the model's weights must be in memory. The output differs from Inference Engine's ConvTranspose only in the order of the sums.

Inference Engine's ConvTranspose on the GPU is much slower than its Conv: in Big-LaMa at 512 x 512 its 3 ConvTransposes took about 26 ms on Direct3D 11, as long as its 108 3 x 3 convolutions.

## Reflect pads folded into Winograd

`FuseReflectPadding` takes a reflect Pad of the height and width (the N and C pads zero) that is not a model output and whose readers are all `WinogradConv` layers with no padding of their own. The readers read the Pad's input instead, take its pads as their own and set `reflect`. In the input transform, `WinogradInput` reflects the coordinates of the 6 x 6 tile (`REFLECT` keyword): a row inside the padded input is read at `abs(y)`, or at `2 (H - 1) - y` past the end; a row past the padded input (a tile past the output edge) reads zero, as with zero padding. The padded tensor is never written.

The CPU and the Conv fallback (few tiles, or Inference Engine's Conv on Direct3D 12) reflect-pad into a temporary tensor and run the Conv without pads.

## Adds folded into Winograd

`FuseOutputs` takes an Add whose input is a `WinogradConv` that no other layer reads, with no activation and no cache:

- **Two summed convolutions over different inputs** (`out = conv(x1) + conv(x2)`, the local output of a fast Fourier convolution block, `l2l(x_l) + g2l(x_g)`) become one layer. Its matrix products run over the input channels of both: the weight transform writes the second convolution's weights after the first's along the input channels of U, the input transform writes the second input after the first along the channels of V, and the biases are summed. One output transform, one write of the output. Both need the same pads and reflect mode.
- **A convolution plus another tensor** (`out = conv(x) + y`, the global output `l2g(x_l) + spectral(x_g)`) becomes a layer that adds y in its output transform (`RESIDUAL` keyword).

The extra tensors are inputs 3, 4 and 5 of the layer (X2, W2, R), after the X, W, B that Inference Engine's source generator knows: the generator reads each named input without a bounds check, so the names stay three. The planner needs the folded layer to have the shape of its first convolution: it folds unless the shapes it can infer show a broadcast that changes it (`TensorSizes.KeepsShape`). In Big-LaMa's 256 model, Inference Engine's partial shape inference loses the sizes after the first layers, so the shapes are checked again when the layer runs: if the parts differ in shape (a broadcast), the layer runs the convolutions with Inference Engine and adds them with its broadcasting Add.

This is a fixed epilogue in the Winograd kernel, not convolutions as "out-fusable" nodes of the elementwise fusion compiler: the compiler still groups the layers after the Add. A convolution with a general epilogue from the compiler's codegen was not built.

## Cached transformed weights

Winograd transforms the weights (U = G g G^T, 36 values per 9) in every run, so the layer keeps no copy of them. `CacheTransformedWeights(model, budgetBytes)` gives the Winograd layers whose weights are a constant a tensor index for their transformed weights, in model order while the total stays within the budget. A cached layer transforms its weights in its first run on the GPU, into a buffer of its own outside the pool, and stores it in the worker's storage at that index. No layer reads the index, so the storage keeps the tensor until it is disposed; a `ConditionalWeakTable` per layer records which storages hold it, so several workers of one model each keep their own copy. The default budget, 0, caches nothing: the transformed weights take 4 times the memory of the weights, in addition to them (567 MiB for Big-LaMa).

Do not combine it with `StreamingWorker` or other lazy weights: the cache holds the transformed copy of every cached layer for the worker's life, which is what streaming avoids. Storing U as float16 was not tried: the 36 products run on Inference Engine's copied 1 x 1 Conv kernel, which reads float32 weights, so float16 storage needs its own matrix kernel, and the cache saved only 2 to 3 ms on Direct3D 11.

## Measurements: Big-LaMa

RTX 3060, Unity 6000.6.4f1, Inference Engine 2.6.1, 2026-12-15. The lab's float32 models: the semantic 256 model (one packed 1 x 4 x 512 x 512 input, 1415 layers) and the production 512 model (image and mask, 1470 layers), 108 Winograd convolutions each. One headless process per graphics API builds and warms a worker for every variant, then runs 3 rounds in which each variant, in a rotated order, records the worker into a command buffer and times 10 executions with a 1-value readback (the lab's method); the table gives the median of the 30 samples. A process takes about 80 s for 9 variants at both sizes. Every variant matched stock Inference Engine on 4 fixtures within the lab's tolerance (abs(error) <= 2e-4 + 1e-3 abs(stock); worst 0.15 of it). "conv,fusion" is Winograd and NarrowConv with the elementwise fusion compiler.

| Variant | 256, Direct3D 11 | 512, Direct3D 11 | 256, Direct3D 12 | 512, Direct3D 12 |
|---|---|---|---|---|
| Stock Inference Engine | 50.1 ms | 228.9 ms | 42.6 ms | 140.8 ms |
| conv,fusion | 37.9 ms | 173.0 ms | 40.4 ms | 122.4 ms |
| + cache only | 35.3 ms | 170.7 ms | 41.2 ms | 119.9 ms |
| + pad fold only | 35.8 ms | 167.8 ms | 41.8 ms | 116.7 ms |
| + add fold only | 35.6 ms | 170.1 ms | 40.5 ms | 118.6 ms |
| + sub-pixel only | 37.1 ms (no ConvTranspose) | 156.5 ms | 40.7 ms | 98.3 ms |
| + cache, pad | 33.7 ms | 165.9 ms | 41.5 ms | 113.5 ms |
| + cache, pad, adds | 32.2 ms | 162.0 ms | 41.5 ms | 109.7 ms |
| + cache, pad, adds, sub-pixel | 32.4 ms | 145.9 ms | 41.4 ms | 85.4 ms |

With the Fourier pass of another branch (generated FFT kernels for the spectral transform, not committed here), in a separate process of the same kind:

| Variant | 256, Direct3D 11 | 512, Direct3D 11 | 256, Direct3D 12 | 512, Direct3D 12 |
|---|---|---|---|---|
| fourier, conv, fusion | 26.7 ms | 92.9 ms | 31.1 ms | 107.5 ms |
| + cache, pad, adds, sub-pixel | 21.3 ms | 65.4 ms | 31.8 ms | 71.3 ms |

The hand-written plan of the lab (SentisComputePlan, Direct3D 11) took about 21.5 ms at 256 and 77.8 ms at 512; its artifacts are gone, so these targets are historical.

- On Direct3D 11 the four edits save 5 to 6 ms at 256 and 27 ms at 512 (28 ms with the Fourier pass). Sub-pixel is the largest single step at 512.
- On Direct3D 12, Inference Engine runs Conv with Unity's machine learning API, and the Winograd layers leave LaMa's convolutions at 256 to it (see [Dispatch audit](dispatch-audit.md#direct3d-12)): the edits change nothing there, and the folded pads and adds run as a fallback. At 512 the Winograd kernels run and the edits save 37 ms; sub-pixel alone saves 24 ms.
- Without the Fourier pass, the spectral transform runs as 432 MatMuls with DFT matrices (about 20 ms at 256 and 80 ms at 512 on Direct3D 11 in a per-layer profile).
- One process per variant, as measured first, gave the same steps within 1 to 2 ms but cost about 20 s per variant, mostly Unity's start.

Not built: merging the two convolutions that read the same input (`l2l` and `l2g` of a fast Fourier convolution block, which could share one input transform), and a convolution epilogue from the fusion compiler's codegen instead of the fixed Add.
