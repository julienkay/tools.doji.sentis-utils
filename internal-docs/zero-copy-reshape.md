# ZeroCopyReshape: a reshape that moves the buffer

## What it does

On the GPU, Inference Engine runs Reshape as a full copy: `GPUComputeBackend.Reshape` calls `MemCopy`, which reads and writes every value. Flatten, Squeeze and Unsqueeze call the same `Reshape`, and Identity calls `MemCopy`. The [dispatch audit](dispatch-audit.md) measured a 4096 x 3072 float Reshape at copy speed, and an earlier SeedVR2 profile showed about 2 s of transformer time in Reshape and Slice.

`ZeroCopyReshape.Apply(model)` (or `ModelFile.UseZeroCopyReshape()`) replaces these five layers with a `ZeroCopyView` layer. When it is safe, the output tensor takes the GPU buffer of the input, with the new shape, and nothing runs on the GPU. Otherwise the layer that it replaced runs as before, with its copy.

## Similar approaches

**PyTorch's `view` and `reshape`** return a tensor that shares the storage of its input; the storage is refcounted, so either tensor can be freed first. **ONNX Runtime** runs Reshape, Squeeze, Unsqueeze and Flatten as aliases: the kernel declares that its output may reuse the input buffer (`Alias(0, 0)`), and the allocation planner shares the buffer when the input has no later reader.

ONNX Runtime's planner is the model here: share only when nothing reads the input afterwards.

## The problem: one owner per buffer

Each tensor of a worker owns its `ComputeTensorData`, and the storage frees each tensor on its own: after the last layer that reads it, or, for outputs, when the next run starts. The freed buffer goes to the pool, and the next tensor can take it in the same run. Two tensors that share a buffer would break this: the first one freed puts the buffer in the pool while the other still reads it, and the second one releases it again. Unity's own code has the note `TODO<tensordata> refcount tensordata` on its Squeeze and Unsqueeze.

## Options

1. **Refcounted buffers in `FittedModelStorage`.** The output shares the buffer, and the storage counts its owners. Any reshape could share, also when the input has later readers. But each place that releases a buffer must check the count, and in-place writers must too: `TryMoveToOutput` (CacheUpdate) writes into a tensor it owns; with a shared buffer it would also change the other tensor. Callers can take outputs with `TakeOutput` or dispose them, outside the storage, and do not know about the count.
2. **Move the buffer when the reshape is the last reader** (chosen). The input tensor gives its buffer to the output and keeps no data, so each buffer still has one owner. This needs nothing new in the release paths. It covers the usual case: a reshape right after the layer that wrote its input (the view after a projection, the Reshape around InstanceNorm in GroupNorm).
3. **A model pass that removes the Reshape**, and has the readers of its output read the input. The readers need the new shape, which a layer does not know; it reads the shape of the tensor it gets. This does not work without changing every reader.

## How it works with Inference Engine

- **The layer.** `ZeroCopyView` is a hand-written `Layer` subclass (no `[Operator]`, so the source generator does not run on it) that holds the layer it replaces. Shape inference, `IsInputCPURead` (the shape input of Reshape is read on the CPU), the CPU fallback planning, the profiler marker and the op name all go to that layer. `Execute` computes the output shape as the replaced layer does and calls `FittedModelStorage.TryReshapeToOutput`. If that returns false, it runs the replaced layer's `Execute`.
- **The move.** `TryReshapeToOutput(input, output, shape)` uses the condition of `TryMoveToOutput`: the layer is the last reader of the input, and the storage owns it (a tensor of the model, or an input given with `WorkerUtils.TryGiveInput`). It makes a new tensor of the new shape, gives it the input's `dataOnBackend`, sets the input's data to null, and stores the output. When the storage frees the input after the layer, there is nothing to free. The output frees the buffer later, as any tensor does.
- **When it copies.** The layer copies, as before, when: the input has a later reader; the input is a model input that the caller owns (`SetInput`), or a model output; the input is not on the GPU or the layer runs on the CPU fallback backend; or the worker does not use `FittedModelStorage` (a plain `Worker`, `StreamingWorker`, `WorkerUtils` workers).
- **Order of commands.** Layers record into one command buffer. A kernel that wrote the buffer as the input runs before any kernel that reads it as the output, so moving the buffer does not need a barrier or a flush.
- **Capacity.** A buffer from the pool can be larger than the tensor (up to `MaxWaste` times). The output has the same number of values as the input, so it fits.

## Measured

Probe `projects/SentisUtils/Assets/Editor/Probe/DispatchBench.cs`, `DB_FILTER=Reshape`, `DB_ZC=1` for a worker of `ModelFile.CreateWorker` after `UseZeroCopyReshape`. RTX 3060, Direct3D11, Unity 6000.6.4f1, 2026-12-09. Median of 7 rounds of 20 runs, in 3 processes per mode, alternating. Float input 4096 x 3072.

| Graph | Plain worker | ZeroCopyReshape |
|---|---|---|
| Mul by 1.5 | 0.33-0.34 ms | 0.33-0.34 ms (one run 0.49) |
| Mul, then Reshape to 4096 x 24 x 128 | 0.66-0.67 ms (one run 0.93) | 0.33-0.35 ms |
| Reshape of the model input | 0.32 ms | 0.33 ms (copies: the caller owns the input) |

With the edit, Mul and Reshape cost what the Mul alone costs: the Reshape runs nothing on the GPU.

## Limits

- The other graph edits see through `ZeroCopyView`: `GraphIndex` gives the layer it wraps (`ZeroCopyView.Unwrap`), so `Attention.UseScaledDotProductAttention` still finds `repeat_kv` (Unsqueeze, Expand, Reshape) after this pass. `ModelOptimizations` still applies it last.
- A model with `ZeroCopyView` layers cannot be saved: `SerializeFields` throws.
- A given input that a reshape moves loses its data. The caller already must not use a given input.
- Slice is not a view here: it would need an offset into the buffer, and Inference Engine's kernels read every tensor from offset 0.
