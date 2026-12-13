# WriteSlice

`Ops.WriteSlice(values, target, starts, axes)` writes a tensor into a region of another tensor in place, on CPU and GPUCompute. The rest of the target keeps its values. Nothing is allocated.

## What it adds to Inference Engine

Inference Engine has two `SliceSet` calls on `IBackend`:

| Call | Region | Copies the whole target first |
|---|---|---|
| `SliceSet(X, O, axis, start, step)` | one axis | no: a strided memcopy into `O` |
| `SliceSet(X, values, O, starts, axes, steps)` | any axes | yes: `MemCopy(X, O)`, then the write |

So a write along **one** axis was already in place: `Ops.Concat`, the chunked output of `AttentionLayer` and `CacheUpdate` use it and gain nothing from WriteSlice. WriteSlice is new for a region cut on **two or more axes**, such as a tile of an image (height and width). It is the multi-axis `SliceSet` without the copy: the GPU side dispatches the same `k_SliceSet` kernel on the target alone, the CPU side copies contiguous rows in a Burst job.

Limits: float and int tensors only (both kernels copy 32-bit elements), steps of 1. The region must lie inside the target. It throws otherwise.

## Similar to

PyTorch `target[..., y:y+h, x:x+w] = values` on a tensor that exists (`copy_` into a view).

## Where it helps: the search of 2026-12-13

Searched sentis-utils, transformers, diffusers and crisp for Concat built in steps, `SliceSet`, Pad-then-Add assembly, whole-tensor copies to change a region, window gather/scatter and tiled blending.

| Candidate | Where | What WriteSlice changes | Gain | Effort |
|---|---|---|---|---|
| Tiled VAE decode | diffusers `VaeDecoder.TiledDecodeAsync` | Tiles stay on the GPU: blend there, write each into the output. No readback per tile, no upload of the image. | Large for big images (measured below) | Done: diffusers branch `gpu-tiled-vae-decode` |
| Tiled VAE encode and decode | crisp `SeedVR2Upscaler.Encode` / `Decode` | It blends by weighted accumulation (sum and count), not by overwrite. WriteSlice covers only the parts of a tile without overlap; the overlaps need an add into a region. | Small: each tile is read back into one reused array and added into one result array, so no tiles pile up in RAM, and the output is a CPU array anyway. Only the CPU blend and the per-tile wait would go. | Not worth an `AddSlice` op |
| Image tiles of the upscalers | crisp `TextureUpscale` / `TileWorker` | Tiles are assembled in CPU image buffers by design (the output is a CPU image). | Small | Not worth it |
| `Ops.Concat` (all overloads) | sentis-utils `Ops.cs` | Already in place (one-axis `SliceSet`). | None | - |
| Chunked attention output | sentis-utils `AttentionLayer.Execute` | Already in place (one-axis `SliceSet`). | None | - |
| KV cache | sentis-utils `CacheUpdate` | Already in place (`MemCopyStride`). | None | - |
| Marigold, StreamDiffusion, Flux2/3 batch Concats | diffusers pipelines | Small tensors (latents, embeddings), one-axis Concat. | Negligible | - |
| SeedVR2 DiT window order, txt broadcast + Concat; Flux joint attention Concat; RDFlow Concats | graph code (`F.Concat`) | Inside a compiled graph, not eager Ops: WriteSlice cannot reach them. It would need a custom layer that writes into a shared output. | Unknown | High |

## Measured: tiled VAE decode, GPU blend vs CPU blend

RTX 3060 12 GB, Unity 6000.3.8f1, D3D12, Inference Engine of the diffusers project. FLUX.2 VAE (`AtomicChat/FLUX-3-Image-Klein-GGUF` `vae/ae.safetensors`), float32, tile 512 px, random latents. Probe `VaeTileProbe` (git-ignored, diffusers companion project). Time includes reading the image back into a reused array (`ComputeBuffer.GetData`); the CPU path's time also includes the upload of the image that this readback forces. RAM = working set. GPU = nvidia-smi above idle.

| Image | Path | Warm decode | Peak RAM | Peak GPU above idle |
|---|---|---|---|---|
| 1536 x 1536 | GPU blend | 5.02 s | about the same | about the same |
| 1536 x 1536 | CPU blend | 5.18 s | (both paths in one process) | |
| 4096 x 4096 | GPU blend | 39.9 s | 2.37 GiB | 2.75 GiB |
| 4096 x 4096 | CPU blend | 42.3 s | 5.30 GiB | 2.47 GiB |

4096 px: one process per path, 3 runs each, the first run included in the peaks. At 1536 px both paths ran in one process, so their memory peaks are not separated.

- Output equal: the test `VaeTiling_OnTheGpu_GivesTheImageOfTheCpuBlend` (tiny FLUX.2, tiles of 1/2 and 1/3 of the image) passes at 1e-6; the probe's largest difference between the paths was 1.2e-7.
- RAM: the CPU path holds every decoded tile and the whole image as managed arrays. The GPU path holds none.
- GPU: the GPU path holds the output image (192 MiB at 4096 px, float32) and the tiles of two rows on the GPU.
- Time: the VAE itself is most of the decode. The gain grows with the image: no blocking readback per tile and no CPU blend.

The CPU path also had a bug, fixed in the same commit: a last tile that reached past the right edge was copied into the start of the next pixel row.
