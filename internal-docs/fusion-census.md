# Fusion census (op-fusion compiler, phase 1)

The census walks a `Model`, sorts each layer into a fusion class, groups the layers that one generated kernel could run, and estimates the bytes moved with and without fusion. It generates no code and changes no model. It is phase 1 of the op-fusion compiler; its gate decides whether the codegen phases are worth building. The plan is in the vault: `wiki/syntheses/inference-engine-op-fusion-compiler.md`.

## Result

**Gate: passed.** In the SeedVR2 7B DiT built without the hand-fused layers (14252 layers at 2048 px), the groups hold 12095 of the 12347 elementwise and layout layers (98 %). Of the elementwise and copy layer types the 2048 px profile counted, 11899 of 12883 are in a group (92 %); the rest are 738 `Gather` (opaque here, see below), 139 `Slice` and 107 `Add`. Fusion would cut the layers from 14252 to 3223 and the bytes these layers move from 1198 GB to 237 GB per run (80 % less).

On the hand-fused DiT of today (6459 layers), the census still finds 996 groups: 3730 layers after fusion, fusible bytes 244 GB to 129 GB (47 % less). Most of what is left there are copies around the window attention (Slice, Reshape, Concat, Expand, MoveDim).

What the numbers say, beyond the gate:

- **Compiled from the unfused graph beats the hand fusion on bytes and layers.** All layers' bytes: unfused 1403 GB, hand-fused 584 GB, compiled from unfused about 442 GB (1403 - 961), compiled on top of the hand fusion about 469 GB (584 - 115). Layers: 6459 hand-fused, 3223 compiled from unfused. The hand-fused layers (`GatedAddRMSNormalization`, `BiasGeluTanh`, `Rotary`) are opaque to the census, so groups stop at them.
- **The bytes are not the whole story.** At the 295 GB/s copy bandwidth of the RTX 3060 (`dispatch-audit.md`), 1198 GB of fusible traffic is about 4 s and 237 GB about 0.8 s; the hand-fused graph's 244 GB is about 0.8 s. These are estimates from the census, not measurements. The profile at 2048 px charged about 10 s to these layers, so per-layer overhead (dispatch, the profiler's wait, `ScheduleInParts`) is a large share. The layer count after fusion matters as much as the bytes.
- **The VAE needs a GroupNorm reduction.** With the old GroupNorm chain, the census groups the Mul, Add, Swish and Reshape after each `InstanceNormalization` (253 to 174 layers in the encoder, 54 % of fusible bytes saved), but `InstanceNormalization` does not reduce over the last axis, so it closes no group. `Fused.GroupNorm` cuts the encoder to 79 layers. The compiler matches that only with a GroupNorm-shaped reduction (phase 4, "later InstanceNormalization and GroupNorm" in the plan).
- **Crisp's image ops (c13b47d) fuse well but are Gather-bound.** One 512 to 2048 px upscale runs 1968 layers; fusion leaves 764, and the fusible bytes drop from 12.3 GB to 3.4 GB (73 %). The blur is the best case (42 layers to 4, 91 % less). Every op that addresses edges or upsamples reads through `Gather`, which stays opaque, so PackTile, UnpackTile and the bilinear upsampling keep one Gather pass each.

## Census per model

Measured 2026-12-14 with sentis-utils 29b74ec plus the census fixes of this page's commit, Crisp 41d3b74 (models) and c13b47d (image ops), Inference Engine 2.6.1, Unity 6000.6.4f1. Graphs only: no worker, no GPU. Bytes are the estimate described below. "Fusible" means elementwise and layout layers, plus the reductions that close a group.

| Model | Layers | Fusible layers in groups | Groups | Layers after fusion | Fusible bytes, unfused to fused | Saved |
|---|---|---|---|---|---|---|
| DiT, unfused, 2048 px (16384 tokens, 58 text tokens) | 14252 | 12095 of 12347 (98 %) | 1353 (287 closed by RMSNorm) | 3223 | 1198 GB to 237 GB | 80 % |
| DiT, hand-fused (Crisp 41d3b74) | 6459 | 3579 of 3906 (92 %) | 996 (146 closed by RMSNorm) | 3730 | 244 GB to 129 GB | 47 % |
| VAE encoder, GroupNorm chain, 512 px tile | 253 | 110 of 174 (63 %) | 31 | 174 | 10.6 GB to 4.8 GB | 54 % |
| VAE decoder, GroupNorm chain, 64 x 64 latent tile | 339 | 150 of 233 (64 %) | 43 | 232 | 19.3 GB to 8.3 GB | 57 % |
| VAE encoder, `Fused.GroupNorm` | 79 | 8 of 21 (38 %) | 3 | 74 | 1.6 GB to 1.5 GB | 5 % |
| VAE decoder, `Fused.GroupNorm` | 101 | 8 of 24 (33 %) | 3 | 96 | 2.3 GB to 2.2 GB | 4 % |
| Crisp image ops (c13b47d), one 512 to 2048 px upscale | 1968 | 1564 of 1592 (98 %) | | 764 | 12.3 GB to 3.4 GB | 73 % |

Layer classes (elementwise / layout / reduction / opaque / shape computation):

| Model | Classes |
|---|---|
| DiT, unfused | 4898 / 7449 / 426 / 1479 / 0 |
| DiT, hand-fused | 669 / 3237 / 285 / 2268 / 0 |
| VAE encoder, chain | 80 / 94 / 22 / 35 / 22 |
| VAE decoder, chain | 108 / 125 / 30 / 46 / 30 |

### DiT, unfused: the largest groups

| Groups | Layers each | Layer types | Bytes unfused | Bytes fused |
|---|---|---|---|---|
| 179 | 10 | tanh GELU with the bias: Add x2, Mul x3, ScalarMad x4, Tanh | 623 GB | 54 GB |
| 72 | 15 | RoPE of q or k with the transpose: Add, Concat x3, Expand, MoveDim, Mul x2, Narrow x4, Neg, Reshape x2 | 160 GB | 22 GB |
| 144 | 3 | qk norm: Slice, Reshape, RMSNormalization | 81 GB | 27 GB |
| 106 | 4 | gated residual and norm: Add x2, Mul, RMSNormalization | 61 GB | 27 GB |

Group sizes: 454 of 2 layers, 181 of 3, 108 of 4, 125 of 5-8, 341 of 9-16, 71 of 17-32, 73 of 33 or more. With `NormEpilogue` (the scale and shift after an RMSNorm join its group): 1317 groups, 3224 layers, 224 GB fused: little change. Why it adds so little was not looked into.

Opaque in the unfused DiT: 501 `BlockQuantMatMul`, 738 `Gather` (window gathers), 234 `ScaledDotProductAttention`, 6 `MatMul`. Reductions that close no group: 139 `ReduceSum` over the window axis (axis 0).

### Crisp image ops (c13b47d), per band

c13b47d ran these as eager `Ops` calls, one Inference Engine operator each; the census rebuilds each chain as a functional graph of one band, with the band sizes of `CpuImageOps.Band` (2^20 values per temporary). The case: 512 x 512 RGBA to 2048 x 2048, 4x model, the defaults of `UpscaleOptions` at c13b47d (tiles of 256 with 16 overlap, 6 fidelity iterations, smoothing 1, a 7-tap Gaussian).

| Operation (one band) | Runs | Layers | After fusion | Fusible bytes | Fused | Saved |
|---|---|---|---|---|---|---|
| PackTile (288 x 288 tile) | 4 | 5 | 4 | 3.8 MB | 1.9 MB | 50 % |
| UnpackTile (1024 x 1024 region) | 4 | 5 | 3 | 99.0 MB | 51.0 MB | 48 % |
| BackProject: difference (32 low rows) | 96 | 6 | 3 | 17.8 MB | 8.8 MB | 51 % |
| BackProject: blur (506 rows) | 12 | 42 | 4 | 365.8 MB | 31.8 MB | 91 % |
| BackProject: upsample rows (128 rows) | 24 | 6 | 4 | 34.0 MB | 14.0 MB | 59 % |
| BackProject: upsample columns (128 rows) | 96 | 7 | 3 | 52.0 MB | 16.0 MB | 69 % |
| Finish, color (128 rows) | 16 | 2 | 1 | 16.0 MB | 8.0 MB | 50 % |

The box downsample (`ReduceMean` over axes 1 and 3 of a 5D view) is not a last-axis reduction, so it closes no group. The normal-map `Finish` graph made `FunctionalGraph.Compile` throw a `NullReferenceException` in Inference Engine 2.6.1 (`SubgraphMatcher.IsSmallConstant` in `ContractSubExpressionPass`); c13b47d never compiled it as a graph, so this is not a Crisp bug. It is left out.

## How it works

Code: `tools.doji.sentis-utils/Editor/Fusion/FusionCensus.cs`, and the grouping in `Runtime/Scripts/Fusion/` (moved there in phase 2, see [elementwise-fusion.md](elementwise-fusion.md)), namespace `Doji.AI.Fusion`. Tests: `Tests/Editor/FusionGroupingTest.cs`.

- **Where it lives.** The census: an asmref into `Unity.InferenceEngine.Editor`. That assembly is Editor only and Inference Engine gives it `InternalsVisibleTo`, so the census uses `Layer.InferPartial`, `PartialInferenceContext`, `GraphIndex` and `ZeroCopyView` without reflection, and ships in no player. The seam for a later split: the folder, the namespace and the public API (`FusionGrouping.Plan`, `FusionCensus.Run`) depend only on Inference Engine and on `GraphIndex` and `ZeroCopyView` of sentis-utils. A package of its own would keep the asmref and copy or reference those two.
- **Classes** (`OpClasses`), after TVM: elementwise (unary, binary with broadcast, `Where`, `Clip`, casts, `ScalarMad`, `ScaleBias`, `DequantizeUint8`), layout (`Reshape`, `Flatten`, `Squeeze`, `Unsqueeze`, `Transpose`, `MoveDim`, `Slice`, `Expand`, `Concat`, `Identity`, and also `Narrow`, `Select`, `Split`, `Tile`), reduction (`Reduce*`, `Softmax`, `LogSoftmax`, `RMSNormalization`, `LayerNormalization`, `InstanceNormalization`), and opaque for the rest. `Gather` is opaque: its index is data. Every sentis-utils layer is opaque. A layer whose outputs only CPU reads (shape inputs) is a shape computation and is left out.
- **Grouping** (`FusionGrouping`), after XLA's merger: in model order, each elementwise or layout layer joins the group of each producer of its data inputs (not the shape inputs read on the CPU). A reduction over the last axis (Reduce* with axes {-1}, Softmax and LogSoftmax on the last axis, RMSNorm, LayerNorm) joins the group of its input 0 and closes it; a group has at most one. A merge is refused if: the edge broadcasts (an elementwise layer or Expand larger than the input would run the small producer once per value), it makes a cycle (a path out of the group and back), the group would read more than 16 tensors, the bytes would grow, or the repeated work would pass 8 simple operations per written value (values read at different positions, or once per pass of a closing reduction: 2 for norms, 3 for Softmax). A tensor that a layer outside reads is an extra output.
- **Bytes** come from Inference Engine's shape inference with given input shapes (`TensorSizes`); weights are not read. A layer alone reads each data input once and writes each output once; a Slice, Narrow, Split, Select or Gather reads only its output's worth of its input. A group reads each input once (broadcast inputs from cache) and writes each output once. Bytes moved are a proxy for time on memory-bound layers; the census does not model dispatch cost, caches or the second pass of a norm.

## How to run it

The census is a library call:

```csharp
var census = FusionCensus.Run("name", model, new Dictionary<string, TensorShape> { ["input"] = new TensorShape(1, 3, 512, 512) });
Debug.Log(census.ToMarkdown());
```

For a `ModelFile`, call it inside `ModelFile.EditModel(model => ...)`, which leaves the model unchanged. The runs above used a scratch Unity project with Crisp as a local package and an Editor asmdef named `Doji.AI.Crisp.Benchmark` (Crisp gives it `InternalsVisibleTo`), which called `SeedVR2Dit.Build`, `SeedVR2Vae.BuildEncoder`/`BuildDecoder` (with `SliceAttention`, as the upscaler does) and a copy of `SeedVR2Dit` with the three hand-fused calls replaced by their op chains: `residual + gate * (output + bias)` then `RMSNorm(x, scale) + shift`; the tanh GELU as `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`; RoPE as Narrow, Reshape, Neg, Concat, Mul, Add after the transpose. That copy has the newer window gathers, so it has 14252 layers, not the 14633 of the profile. The probe sources are in the session notes, not in this repository. Building a graph needs `-batchmode` without `-nographics` when it calls `SliceAttention`, which loads compute kernels.

## Next

- Phase 2 (elementwise and broadcast codegen) pays off most on the unfused DiT; on the hand-fused DiT, the window copies are the target.
- A GroupNorm reduction is needed for the VAE.
- Gather as an index function (Inductor's indirect indexing) would close the gap in Crisp's image ops and the DiT's window gathers.
