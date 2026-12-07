# Fused

`Fused.AddRMSNorm` and `Fused.SiluAndMul` do the work of two layers of a transformer block in one.

## The layers

- **`AddRMSNormalization`** (`Fused.AddRMSNorm(input, residual, scale, epsilon)`). A decoder block adds the output of each sublayer to the residual stream, and the next sublayer starts with an RMSNorm of the sum. The layer has two outputs: the sum `residual + input`, which the block keeps as its residual stream, and the RMSNorm of the sum, `scale * sum / sqrt(mean(sum^2) + epsilon)` over the last axis. The formula is the one of the RMSNormalization layer of Inference Engine. Unfused, this is an Add (one dispatch) and an RMSNormalization (two reduction dispatches and one for the scale, for a hidden size above 256).
- **`SiluAndMul`** (`Fused.SiluAndMul(gate, up)`). The MLP of Llama computes `silu(gate_proj(x)) * up_proj(x)`. Unfused, Inference Engine runs a Swish (from `x * sigmoid(x)`) and a Mul.

Each layer has a GPU kernel (`Compute.Shaders.Fused.compute`) and a CPU loop.

- **AddRMSNorm on the GPU.** One thread group of 256 threads per row. Each thread adds its values, writes the sum and adds up its squares. A reduction in group shared memory gives the mean. A second pass recomputes the sum from the inputs and writes the norm, so the group does not read the sum back from memory that other threads wrote.
- **SiluAndMul on the GPU.** One thread per value.
- Both split a large number of groups over two axes, because a dispatch has at most 65535 groups on an axis.

## Use in tools.doji.transformers

The GGUF graphs keep the residual stream as `hiddenStates + pending`. The output of a sublayer waits in `pending`, and the next norm adds it with `AddRMSNorm`. The last block's output goes into the final norm the same way. A Llama block goes from 8 dispatches for its two adds and norms to 2, and from 2 layers to 1 for the MLP activation. Llama-3.2-1B: 350 layers to 302 in a decode step.

## Effect

On an RTX 3060 (D3D12), the decode step of Llama-3.2-1B Q8_0 was already GPU-bound at 350 layers: 90–100 % GPU utilization in `nvidia-smi`, with the main thread waiting in `GL.Flush`. The fused layers did not change the time of a step in alternating runs. They lower the CPU time to schedule a step. That matters on a GPU that is fast compared with its CPU, and in the frame budget of generation in Play mode. See `performance-experiments.md` in tools.doji.transformers.

## Similar to

- vLLM `fused_add_rms_norm` and `silu_and_mul`.
- The `activation` and RMSNorm kernels of the Hugging Face kernels hub.
