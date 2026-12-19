# SparseConv

`SparseConv.NeighborMap` and `SparseConv.Submanifold3x3x3` run the submanifold sparse 3D convolutions of voxel models, such as the decoders of TRELLIS and TRELLIS.2.

## The problem

A sparse voxel model keeps features only at the occupied voxels of a grid: N voxels with integer coordinates (N, 3) and features (N, C). The decoders of TRELLIS.2 run 3 x 3 x 3 convolutions on such tensors at grids up to 512³, where a dense tensor would not fit in memory. A submanifold convolution computes an output only at the input voxels and reads only the occupied neighbors:

```
output[n] = bias + sum over the 27 offsets v of W[v] x[neighbor(n, v)]    (0 for a missing neighbor)
```

Inference Engine has no sparse tensors and no hash tables, so there is no way to find the neighbors with standard ops.

## The fix

Two layers:

- **`SparseNeighborMap`** builds the (N, 27) int map of the neighbor indices once per set of coordinates. On the GPU it fills a hash table of the coordinates (open addressing with linear probing, slots claimed with `InterlockedCompareExchange`, at most half full), then looks up the 27 neighbors of each voxel in one thread each. A model computes the map once per resolution level and passes it to every convolution on that level.
- **`SparseSubmanifoldConv3D`** is an implicit GEMM: the product of the (N, 27 Ci) matrix of the gathered neighbor features with the transposed (Co, 27 Ci) weight. The gathered matrix is never stored. Each thread group computes 64 voxels by 64 output channels and reads its tiles of the gathered matrix through the neighbor map into groupshared memory.

The weight can also stay in the packed blocks of [BlockQuant](block-quant.md): F16 (2 bytes per value) or Q8_0 (34 bytes per 32 values). The kernels `SubmanifoldConvF16` and `SubmanifoldConvQ8_0` decode each weight value as they load the tile, so no float32 copy of the weight exists, and a model that keeps float16 weights does not cast them in each run. A ggml tensor of shape (Co, 3, 3, 3, Ci) packs to the same ints as a (Co, 27 Ci) matrix when Ci is a multiple of the block (2 or 32 values), so the GGUF tensor of a TRELLIS.2 convolution needs no reordering.

The CPU backend runs the same arithmetic in C#, for the tests.

## Similar to

- flex_gemm `sparse_submanifold_conv3d`, which TRELLIS.2 uses: the same hash table neighbor map and implicit GEMM, the same weight layout (Co, 3, 3, 3, Ci) and the same offset order. Offset v = 9 a + 3 b + c is (a - 1, b - 1, c - 1) on the three coordinates.
- spconv `SubMConv3d` (TRELLIS) and torchsparse: the same operation, with other neighbor map builders.

## How

- The classes are `Unity.InferenceEngine.Layers.SparseNeighborMap` and `SparseSubmanifoldConv3D`, with the `[Operator]` attributes, so the source generator of Inference Engine writes `FunctionalLayer.SparseNeighborMap` and `FunctionalLayer.SparseSubmanifoldConv3D`. Do not save a model with these layers: see "Custom layers" in the [README](README.md).
- `Doji.AI.SparseConv` is the public functional API. The weight of a torch `Conv3d` (Co, Ci, 3, 3, 3) is `permute(0, 2, 3, 4, 1)` of it, reshaped to (Co, 27 Ci). The overload with a `BlockQuantFormat` takes the packed weight and the number of output channels; `SparseConv.Supports` says which formats and channel counts it reads.
- One dispatch of the convolution computes at most 2.5 x 10^11 multiply-adds (`SparseSubmanifoldConv3D.MaxProductsPerDispatch`). In a run with [ScheduleInParts](schedule-in-parts.md) each dispatch of a larger convolution is its own submission. A convolution of the TRELLIS.2 shape decoder from 1024 to 4096 channels on 30000 voxels would otherwise take about 3 seconds in one submission, and Windows resets the GPU after about 2.
- The dispatches spread over two or three axes, so they stay under the limit of 65535 groups per axis for millions of voxels.

## Limits

- Only 3 x 3 x 3 kernels with stride 1 and dilation 1, one batch item, and float32 features. Weights in float32, F16 or Q8_0 only.
- The grid side is at most 1024 (the hash key is (x R + y) R + z).
- The coordinates must be distinct. Two voxels at the same coordinates get the same index in the map.
- The GEMM is a plain tiled kernel with float32 multiply-adds, also for packed weights: no integer dot products and no tensor cores.
- Only the CPU and GPUCompute backends.

## Used by

tools.doji.blip-3d: the shape and texture decoders of TRELLIS.2.
