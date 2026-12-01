# Sentis Utils

Memory and speed features for Unity Inference Engine (formerly Sentis): weights that stay in the file, flash attention, quantized GGUF weights on the GPU, and long runs spread over frames.

[OpenUPM](https://openupm.com/packages/tools.doji.sentis-utils/) · [Documentation](https://docs.doji-tech.com/tools.doji.sentis-utils/) · [Changelog](tools.doji.sentis-utils/CHANGELOG.md) · [More packages](https://www.doji-tech.com/)

## Installation

<details>
<summary>Install from OpenUPM</summary>

1. In **Edit > Project Settings > Package Manager**, add a scoped registry:
   - Name: `OpenUPM`
   - URL: `https://package.openupm.com`
   - Scope: `tools.doji`
2. In **Window > Package Manager**, open **My Registries** and install **Sentis Utils**.

Or, with the [OpenUPM CLI](https://openupm.com/docs/getting-started-cli.html): `openupm add tools.doji.sentis-utils`

</details>

## Usage

```csharp
using Doji.AI;
using Unity.InferenceEngine;

using var file = ModelFile.Open("model.sentis");
file.UseFlashAttention();
using Worker worker = file.CreateWorker(BackendType.GPUCompute);
```

`ModelFile` reads only the model description. `CreateWorker` reads the weights one at a time and uploads each one straight to the GPU, so a large model never has a copy in managed memory, or in RAM and on the GPU at once.

Also in the package:

- `BlockQuant`: linear and embedding layers that keep the quantized weights of GGUF files on the GPU, from Q8_0 and the K-quants to the IQ types.
- `Attention.ScaledDotProductAttention` and `Attention.UpdateCache`: attention and KV cache layers as in torch and transformers.
- `ScheduleInParts`: spreads one run of a worker over frames, and keeps long runs under the GPU timeout of Direct3D 12.
- `Ops`: tensor operations in the style of torch, for pre- and postprocessing.

[Transformers](https://github.com/julienkay/tools.doji.transformers) and [Diffusers](https://github.com/julienkay/tools.doji.diffusers) build on these features, and [AI Model Hub](https://github.com/julienkay/tools.doji.model-hub) loads models with them.

## Development

Open `projects/SentisUtils` in Unity to work on the package and run its EditMode tests. `internal-docs/` explains how each feature works with Inference Engine.

## Acknowledgements

- [FlashAttention](https://github.com/Dao-AILab/flash-attention), the tiled attention algorithm behind `UseFlashAttention`.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml, whose quantization formats `BlockQuant` reads.
- [PyTorch](https://pytorch.org/), [transformers](https://github.com/huggingface/transformers) and [diffusers](https://github.com/huggingface/diffusers), whose APIs and memory techniques the layers follow.

---

<sub>Made by [Doji Technologies](https://www.doji-tech.com/)</sub>
