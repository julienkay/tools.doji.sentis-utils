# FittedModelStorage: a buffer pool that fits

## What it does

A worker keeps its tensors in a "storage", which also recycles GPU buffers: when a tensor is no longer needed, its buffer goes into a pool, and a later tensor can take it. `FittedModelStorage` replaces Inference Engine's `ModelStorage` with a pool that wastes less memory over many runs, and it lets a tensor pass through the worker without a copy (used for the KV cache of language models).

## Why we need it

Inference Engine's pool gives a tensor the smallest free buffer that is big enough, of any size. With a language model that runs again and again, a small tensor (a KV cache entry that the worker keeps between runs) could take a huge buffer (for example one that held a weight converted to float32), and every run then allocated new large buffers. GPU memory grew run after run.

## Similar approaches

**PyTorch's CUDA caching allocator** keeps freed GPU blocks for reuse instead of returning them to the driver, rounds sizes into size classes so a block fits many requests, and splits large blocks. `torch.cuda.empty_cache()` gives unused blocks back.

## How it works with Inference Engine

`IModelStorage` is internal, and `Worker(Model, IBackend, IModelStorage)` is an internal constructor. sentis-utils compiles into Inference Engine (see the [index](README.md)), so `ModelFile.CreateWorker` can pass a `FittedModelStorage`. The rules:

- **Fit.** A tensor takes a free buffer only if the buffer is at most 2 times the tensor's size (`MaxWaste`).
- **Size classes.** A new buffer above 256 KiB is rounded up to the next step of a quarter of its power of two, at most 4 MiB. A tensor that grows a little each run can then take the buffer of the step before.
- **Free what nobody used.** When a run starts, the pool frees the buffers that no tensor took during the last run. So the pool follows what the model needs now, not its all-time peak.
- **Give an input** (`WorkerUtils.TryGiveInput`). The storage becomes the owner of an input tensor and frees it right after the last layer that reads it. Normally the caller owns inputs, so they stay alive for the whole run.
- **Take an output** (`WorkerUtils.TakeOutput`). The caller takes an output tensor out of the storage and owns it. No copy is made.
- **Reserve an output** (`WorkerUtils.TryReserveOutput`). From the next run on, the output gets a buffer of at least the reserved shape, even when it is smaller. Use it for a cache that grows by many tokens per run (chunked prefill): each layer's old cache is freed after the layer, and with buffers of the final length the next layer's new cache can take it. Without it, a freed buffer is too small for the next, longer cache, so every layer allocates a new one and the old and the new cache are both in memory until the next run starts. The pool cannot free buffers in the middle of a run: the run is recorded into a command buffer that still uses them.

Give and take together let a KV cache go in and out of the worker while existing only once in GPU memory.

- **Release the activations** (`WorkerUtils.TryReleaseActivations`). Frees every tensor except the model's constants and the inputs the caller set: the outputs of the last run, given inputs and all free buffers of the pool. A worker kept between runs then holds only its weights, and the next run needs no weight upload. Crisp keeps the three SeedVR2 workers this way: the 7B transformer's 4.5 GB of weights took 4-5 s to upload from the GGUF file on each run. Call it after the readback of the outputs: the GPU must have finished the run.

- **Write in place** (`TryMoveToOutput`, for layers). A layer that is the last reader of a tensor that the storage owns (a given input, or a tensor of the model) can make that tensor its output and write into it. `CacheUpdate` does this for a cache of fixed length: the given cache comes back as the output, with the new tokens written into it.

- **Packed types.** It allocates `Short` (float16) and `Byte` tensors with their packed size: two float16 or four uint8 values in each 32-bit element. Inference Engine's own storage can't allocate them.

## Limits

- Only workers from `ModelFile.CreateWorker` use it. `StreamingWorker` and `WorkerUtils` workers still use Inference Engine's storage.
- On D3D12, Unity places every buffer under 32 MiB in 64 MiB heaps. It gives an empty heap back a few frames after its last buffer is released (`G:/Unity/BugRepros/D3D12BufferHeapRelease/FINDINGS.txt`). A loop without frames, such as a batch-mode test or a long editor loop, keeps those heaps: in the SeedVR2 runs at 2048 x 2048, about 2.3 GB stayed in GPU memory after `TryReleaseActivations` freed the buffers. Tensors that get bigger every run also leave holes in the heaps; see the KV cache page in tools.doji.transformers.
- A buffer that a run frees stays in GPU memory until the GPU has run the work that uses it. If many runs are scheduled without waiting, the buffers they free add up. A caller that runs a model many times with tensors that grow, as chunked prefill does, waits for the GPU between runs.
