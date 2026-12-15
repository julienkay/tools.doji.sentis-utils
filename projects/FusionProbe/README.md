# Fusion probe

The benchmarks and checks behind [Elementwise fusion](../../internal-docs/elementwise-fusion.md): the fusion census, the
SeedVR2 DiT and VAE end to end, the GroupNorm microbenchmark, and Crisp's image operations and whole upscale against
Crisp's own code. A project of its own, because it needs Crisp. Its assembly is named `Doji.AI.Crisp.Benchmark`, which
Crisp lets see its internal types (`GpuImageOps`, `TextureUpscale`, `GgufConvNetworks`).

## Setup

- **Crisp:** a checkout of `tools.doji.crisp` next to this repository (`<parent>/tools.doji.crisp`). `Packages/manifest.json`
  points there and at `tools.doji.sentis-utils` of this checkout, with relative paths. From a git worktree under
  `.claude/worktrees/`, change the Crisp path to an absolute one locally, and do not commit it.
- **Unity:** the version in `ProjectSettings/ProjectVersion.txt`. Other packages (Doji GGUF and Safetensors, which Crisp
  needs) come from OpenUPM on the first open.
- **Models:** read from the Hugging Face cache (`HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`), at
  the snapshots named in the sources. The probe downloads nothing.
  - Real-ESRGAN General x4v3 GGUF (`julienkay/Real-ESRGAN-gguf`): `crispmodel`, `crispfull`.
  - SeedVR2 7B DiT GGUF Q4_K_M (`AInVFX/SeedVR2_comfyUI`): `gen` (unless `E2E_SKIP_DIT=1`), `diag`, `run`, the census `dit` cases.
  - SeedVR2 VAE fp16 safetensors (`numz/SeedVR2_comfyUI`): `vae-gen`, `vae`, the census `vae` case.
- **Memory:** follow the `model-perf-run` skill: the RAM watchdog for any mode that loads a model, one Unity instance at a
  time, never the open Editor.

## Running

`./run.ps1 -Mode <mode> -Api d3d12|d3d11 [-Variant <variant>] [-Runs <n>] [-Unity <Unity.exe>]` runs
`Doji.AI.Crisp.CensusProbe.E2EProbe.Run` headless, writes the log to `Logs/` and prints its `E2E` lines. The mode is
`E2E_MODE`; the other options are environment variables.

| Mode | What it does | Options |
|---|---|---|
| `gen` | Writes the fused kernels of every graph the modes below run to `Assets/CensusProbe/Generated` (not committed). Run it first, and after any change to the compiler or to the graphs, then delete `Library/BurstCache`. | `E2E_SKIP_DIT=1` skips the SeedVR2 DiT (no DiT model needed). `E2E_EXTRA_KEYS=<file>`: keys to generate too, one per line, such as the "missing key" lines of a run. |
| `crisp` | Crisp's CPU image operations: the hand-written Burst jobs against the op graphs, unfused, compiled and interpreted. | |
| `box` | Each Crisp image operation graph alone, unfused against compiled, on the GPU and the CPU. | `E2E_BOX_ONLY=<text>`: only the graphs whose name contains it. |
| `gpuhand` | Crisp's `GpuImageOps` for one upscale's image operations. | |
| `gpupipe` | The fidelity lock and Finish on the GPU: `GpuImageOps` against the whole-image graphs (per iteration and as one graph), with a per-layer profile; the band graphs back to back. | `E2E_SKIP_UNFUSED=1` skips the unfused graphs. |
| `crispmodel` | Checks that the whole-upscale graph's PackTile, network and UnpackTile give Crisp's values. | |
| `crispfull` | One whole Crisp upscale: Crisp's `TextureUpscale.Run`, Crisp with its network compiled, the network alone, and the whole upscale as one graph (4 tiles and batched), with a profile by layer type. | `E2E_SKIP_UNFUSED=1`, `E2E_NO_LOCK=1` (no fidelity lock). |
| `gbug` | The Inference Engine Gather case found by the census. | |
| `gn-gen`, `gn` | Generates, then runs, the GroupNorm with SiLU microbenchmark: `Fused.GroupNorm` against the op chain, compiled. | |
| `vae-gen`, `vae` | Generates, then runs, the SeedVR2 VAE decoder on a 64 x 64 latent tile. | `-Variant hand`, `chain`, `compiled-chain`, `compiled-hand`. |
| `diag` | Fusion diagnostics of the SeedVR2 DiT: skipped groups and their reasons. | |
| `run` (default) | The SeedVR2 DiT at 2048 px. | `-Variant hand`, `unfused`, `compiled`, `compiled-unfused`; `E2E_RUNS`, `E2E_OUT` (output folder). |

The census (`CensusProbe.Run`) builds graphs only: `-executeMethod Doji.AI.Crisp.CensusProbe.CensusProbe.Run` with
`CENSUS_CASE` (`dit`, `dit-unfused`, `vae`, `crisp`) and `CENSUS_OUT` (the Markdown file to append to).

A D3D12 run sometimes ends with `d3d12: Device failed error (887a0006)` (see the elementwise fusion page); run it again.
