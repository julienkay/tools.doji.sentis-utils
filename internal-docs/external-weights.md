# ExternalWeights: weights from any source

## What it does

`ExternalWeights` builds a model in code whose weights come from an `IWeightSource`, not from managed arrays. The first source is a GGUF file (`GgufWeights`, see below), whose tensors are converted to float16 or float32 by Burst jobs. `ExternalWeights.Compile` returns a [ModelFile](model-file.md), so everything a `.sentis` file gets also works here: one weight at a time to the GPU, `KeepWeightsInMemory`, `CreateStreamingWorker`, `UseHalfPrecision`.

```csharp
var graph = new FunctionalGraph();
var weights = new ExternalWeights(graph, source);
var w = weights.Add("blk.0.ffn_up.weight", DataType.Short, new TensorShape(1024, 3584)).Type(DataType.Float);
graph.AddOutput(Functional.MatMul(x, w), "y");
using ModelFile file = weights.Compile();
```

## Similar approaches

- **transformers `from_pretrained(gguf_file=...)`** loads a GGUF file into a PyTorch model of the same architecture.
- **accelerate `init_empty_weights`** builds the model on the meta device (shapes only), then fills each weight in.

## How it works with Inference Engine

1. **Weights are graph inputs while the graph is built.** `Add` calls `FunctionalGraph.AddInput` with the fixed shape and data type of the weight. A `Functional.Constant` would need the data in a managed array, and the optimizer of `Compile` would fold and copy it.
2. **Compile runs the full optimizer on shapes only.** The optimizer cannot fold an input, so a float16 weight followed by `.Type(DataType.Float)` keeps its Cast layer, and no weight data is ever created. Passes that need constant values do not apply to these weights: for example `FuseDensePass` needs a constant bias. A model without biases (Llama, Qwen) loses nothing.
3. **The inputs become constants without data.** After `FunctionalGraph.Compile`, each weight input becomes a `Constant` with a shape, a length and a data type but no array (the internal constructor `Constant(index, shape, lengthBytes, dataType)`), and is removed from `Model.inputs`. A `ModelFile` treats such constants as weights to read later.
4. **The ModelFile reads each weight from the source.** For a `.sentis` file it reads the file at the offset of the weight. Here it calls `IWeightSource.Read(key, destination)` with a view of its staging buffer, or of its native copy for `KeepWeightsInMemory`. The source converts straight into that memory, so a weight exists in RAM only in the staging buffer before it goes to the GPU. Weights that layers read on the CPU go into managed arrays when the `ModelFile` is made, as for a `.sentis` file.

## GGUF files

`GgufWeights` implements `IWeights` for a `GgufFile` of tools.doji.formats.gguf. It maps each GGUF type to its `BlockQuantFormat`: `MatMul`, `Embedding` and `ExpertMatMul` keep those weights in their blocks on the device. Other tensors become float16 or float32. tools.doji.transformers, tools.doji.diffusers and tools.doji.blip-3d build their GGUF graphs with it.

The class is in its own assembly, `Doji.SentisUtils.Gguf` (`Runtime/Gguf/`), not in the assembly of Inference Engine like the rest of `Runtime/`. A version define compiles the assembly only when the project has tools.doji.formats.gguf, so sentis-utils does not depend on that package. An assembly that uses `GgufWeights` must reference `Doji.SentisUtils.Gguf`, and its package must depend on tools.doji.formats.gguf.

When you add a format to `BlockQuant`, add its GGUF type to `GgufWeights.TryFormat`.

## Limits

- `LoadModel` and backends other than CPU and GPUCompute need the whole model with its weights, so they need a `.sentis` file and throw `NotSupportedException`.
- The upload does not read the next weight while it uploads one: the source converts on the main thread, one weight after the other.
- Such a model cannot be saved with `ModelWriter`: its constants have no data.
