# Real 2D Fourier transforms

Use this pass for a static FP32 graph that expresses a real Fourier transform as products with sine and cosine matrices. The graph must use orthonormal scaling, batch one and square 32 × 32 or 64 × 64 planes. A real tensor has shape [1, C, N, N]. A spectrum has shape [1, 2C, N, N/2+1]. The real and imaginary planes alternate by channel. The pass accepts up to 65,535 channels per dispatch.

## Generate the shader in the Editor

Load a temporary model with its constants. Collect the keys for all models that will share the shader. Each key selects the size and direction of one kernel.

```csharp
var keys = new HashSet<string>();
var plan = ModelLoader.Load(path);
int count = FourierCodegen.Plan(plan, keys);
if (count > 0)
    FourierCodegen.Write(keys, "Assets/Resources/Fusion/MyFourier.compute");
```

`FourierCodegen.Plan` changes the temporary model. If you also use elementwise fusion, apply the other planned graph edits and collect `FusionCodegen.Keys` on this model. Discard the temporary model after generation. Import the generated shader before using it. Keep the shader and its Unity metadata in the project that ships the model.

## Load the original model at runtime

```csharp
var options = new ModelOptimizations {
    FourierShader = Resources.Load<ComputeShader>("Fusion/MyFourier"),
    WinogradConv = true,
    NarrowConv = true
};
var model = ModelLoader.Load(path);
int count = options.Apply(model).FourierTransforms;
// Apply ElementwiseFusion here if the project generated its kernels.
using var worker = new Worker(model, BackendType.GPUCompute);
```

For file-backed weights, call `file.Optimize(options)` before `file.CreateWorker`. The matcher reads candidate basis matrices through the file's weight source. It needs no separate weight bundle. Each load validates the graph and coefficients again. Keep the original .sentis file. Saving a model after this rewrite is unsupported.

## Recognition and execution

Follow the tensor edges from a Reshape or Add through the real and imaginary branches. Verify both axes, the packing order, the signs of the trigonometric matrices and the weights for the inverse. Each match has six MatMuls and six other layers. An intermediate that another layer or model output needs prevents the rewrite. The algorithm preserves unrelated work interleaved by the importer.

The shader uses one thread group per channel. It reorders samples by reversed index bits, performs radix-2 FFT stages on both axes in shared memory and divides by N. The generator embeds a table of 32 complex roots. The 64 × 64 kernel uses 32 KiB of group memory. The transform changes the order of arithmetic, so compare against the original model with a numerical tolerance.

A missing or unsupported kernel leaves its original graph in place. A CPU Worker runs the retained layers. GPU execution checks the actual input shape because partial shape inference can lose spatial dimensions. On a mismatch the layer runs the original operations. Use `Fourier.ResetCounters()` and `Fourier.ShapeFallbacks` to diagnose this case. Check the replacement count independently. Quantized bases, other layouts, arbitrary matrix products and explicit ONNX DFT nodes require other rules.

## Measurements

Big-LaMa with the Fourier pass and the convolution edits: see [Convolution edits](convolution-edits.md#measurements-big-lama).
