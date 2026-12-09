# Fused

`Fused.AddRMSNorm`, `Fused.SiluAndMul`, `Fused.GatedAddRMSNorm` and `Fused.BiasGeluTanh` do the work of several layers of a transformer block in one.

## The layers

- **`AddRMSNormalization`** (`Fused.AddRMSNorm(input, residual, scale, epsilon)`). A decoder block adds the output of each sublayer to the residual stream, and the next sublayer starts with an RMSNorm of the sum. The layer has two outputs: the sum `residual + input`, which the block keeps as its residual stream, and the RMSNorm of the sum, `scale * sum / sqrt(mean(sum^2) + epsilon)` over the last axis. The formula is the one of the RMSNormalization layer of Inference Engine. Unfused, this is an Add (one dispatch) and an RMSNormalization (two reduction dispatches and one for the scale, for a hidden size above 256).
- **`SiluAndMul`** (`Fused.SiluAndMul(gate, up)`). The MLP of Llama computes `silu(gate_proj(x)) * up_proj(x)`. Unfused, Inference Engine runs a Swish (from `x * sigmoid(x)`) and a Mul.

- **`GatedAddRMSNormalization`** (`Fused.GatedAddRMSNorm(input, residual, gate, bias, scale, shift, epsilon)`). A diffusion transformer with adaLN-Zero (DiT, MMDiT, the NaDiT of SeedVR2) adds each sublayer as `residual + gate * (output + bias)`, and starts the next sublayer with a norm modulated by the time embedding, `norm(sum) * scale + shift`. The layer has the sum and the modulated RMSNorm as outputs; gate, bias, scale and shift are vectors of the last axis. Unfused: Add (bias), Mul (gate), Add (residual), RMSNormalization (three dispatches), Mul and Add.
- **`BiasGeluTanh`** (`Fused.BiasGeluTanh(input, bias)`). The bias of a linear layer and the GELU with the tanh approximation (`gelu(approximate="tanh")`), which the MLPs of DiTs and GPT-2 use. Inference Engine's `Gelu` is the exact erf form; the tanh form in functional ops is an Add and about eight elementwise layers.

Each layer has a GPU kernel (`Compute.Shaders.Fused.compute`) and a CPU loop.

- **AddRMSNorm on the GPU.** One thread group of 256 threads per row. Each thread adds its values, writes the sum and adds up its squares. A reduction in group shared memory gives the mean. A second pass recomputes the sum from the inputs and writes the norm, so the group does not read the sum back from memory that other threads wrote.
- **SiluAndMul on the GPU.** One thread per value.
- **GatedAddRMSNorm on the GPU.** As AddRMSNorm, with the gate and bias in the sum and the shift after the norm.
- **BiasGeluTanh on the GPU.** One thread per value. tanh(u) is computed as `1 - 2 / (exp(2u) + 1)`, which stays finite for large |u|.
- All split a large number of groups over two axes, because a dispatch has at most 65535 groups on an axis.

## Use in tools.doji.transformers

The GGUF graphs keep the residual stream as `hiddenStates + pending`. The output of a sublayer waits in `pending`, and the next norm adds it with `AddRMSNorm`. The last block's output goes into the final norm the same way. A Llama block goes from 8 dispatches for its two adds and norms to 2, and from 2 layers to 1 for the MLP activation. Llama-3.2-1B: 350 layers to 302 in a decode step.

## Effect

On an RTX 3060 (D3D12), the decode step of Llama-3.2-1B Q8_0 was already GPU-bound at 350 layers: 90–100 % GPU utilization in `nvidia-smi`, with the main thread waiting in `GL.Flush`. The fused layers did not change the time of a step in alternating runs. They lower the CPU time to schedule a step. That matters on a GPU that is fast compared with its CPU, and in the frame budget of generation in Play mode. See `performance-experiments.md` in tools.doji.transformers.

## Similar to

- vLLM `fused_add_rms_norm` and `silu_and_mul`.
- The `activation` and RMSNorm kernels of the Hugging Face kernels hub.

## Use in Crisp (SeedVR2)

The SeedVR2 7B transformer at 16384 tokens (2048 x 2048 output) went from 14633 layers to 7953 with `GatedAddRMSNorm`, `BiasGeluTanh` and `Attention.ApplyRotaryPosEmb`. Its elementwise layers work on tensors of 16384 x 3072 floats (200 MB), so each pass costs about 1.2 ms of memory bandwidth on an RTX 3060: there the fusion saves GPU time, not only scheduling. Measured 2026-12-09, Unity 6000.6.4f1, D3D12, integer matmul kernels: with each layer timed on its own, 23.0 s to 17.0 s; unprofiled, the transformer compute went from about 18 s to 15-17 s. The 36-block comparison with the PyTorch reference gives the same differences as before.
