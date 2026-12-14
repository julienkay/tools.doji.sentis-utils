# Elementwise and layout fusion (op-fusion compiler, phases 2 and 3)

`ElementwiseFusion.Apply` replaces each group of elementwise and layout layers of a model with one `FusedElementwise` layer. The layer runs a kernel that `FusionCodegen` generated in the Editor: one pass over memory for the whole group, on the GPU (HLSL) and on the CPU (Burst). When no kernel was generated for its key, it runs its original layers. Phase 1, the census that finds the groups, is in [fusion-census.md](fusion-census.md); the plan is in the vault: `wiki/syntheses/inference-engine-op-fusion-compiler.md`.

Status: prototype. Not in `ModelOptimizations`, not used by any package yet. Closing reductions (phase 4) do not join groups yet.

## Result

Microbenchmark, 2026-12-14: chains of 1 to 16 binary ops on two 16384 x 3072 float inputs (201 MB each), unfused (one Inference Engine layer per op) and fused (one generated kernel). "full": every op reads `y` of the same shape. "bias": the first op adds a bias of 3072 values that broadcasts over the rows. Median of 5 rounds, workers alternated; GPU rounds of 10 runs, CPU rounds of 2. RTX 3060, Unity 6000.6.4f1, Inference Engine 2.6.1, sentis-utils on this page's commit.

| Ops | GPU D3D11, unfused | GPU D3D11, fused | GPU D3D12, unfused | GPU D3D12, fused | CPU, unfused | CPU, fused |
|---|---|---|---|---|---|---|
| 1 (no fusion) | 1.94 ms | 1.91 ms | 2.06 ms | 2.05 ms | 48.9 ms | 48.6 ms |
| 2 | 3.79 ms | 2.04 ms | 3.84 ms | 2.06 ms | 97.6 ms | 47.3 ms |
| 4 | 7.37 ms | 2.02 ms | 7.47 ms | 2.06 ms | 192 ms | 47.3 ms |
| 8 | 14.6 ms | 2.00 ms | 14.6 ms | 2.14 ms | 390 ms | 48.5 ms |
| 16 | 28.8 ms | 2.02 ms | 28.7 ms | 2.04 ms | 774 ms | 47.6 ms |
| 2, bias | 4.46 ms | 2.06 ms | 4.55 ms | 2.09 ms | 83.6 ms | 47.4 ms |
| 4, bias | 7.74 ms | 2.06 ms | 8.30 ms | 2.24 ms | 184 ms | 50.1 ms |
| 8, bias | 15.0 ms | 2.13 ms | 16.1 ms | 2.19 ms | 379 ms | 48.4 ms |
| 16, bias | 29.1 ms | 2.05 ms | 30.4 ms | 2.19 ms | 791 ms | 48.7 ms |

- **A fused chain costs what one op costs.** The fused kernel reads `x` and `y` once and writes once: 604 MB in about 2.0 ms on the GPU, about 300 GB/s, the copy ceiling of `dispatch-audit.md` (295 GB/s). Unfused, each op is one such pass: 16 ops are 14x slower on the GPU and 16x on the CPU.
- **Broadcast costs nothing measurable.** The bias input reads through an offset from the collapsed shape: one integer division per axis on the GPU, hidden by memory time. On the CPU the first version computed the offset per value and ran at 64 to 130 ms; the Burst job now walks spans of the innermost axis, and runs at the speed of the full case.
- **Values.** Fused against unfused, maximum absolute difference: 0 on the CPU, up to 2.4e-7 on the GPU (the shader compiler contracts multiply-adds differently in one kernel). The EditMode tests compare within 1e-5 absolute plus 1e-5 relative.
- **D3D12 in batch mode.** The D3D12 sweep in one process reached 15.9 GB of private bytes and the RAM watchdog stopped it after 7 cases; the last two cases ran in processes of their own. That is the known heap release of D3D12 without frames (see the `model-perf-run` skill), not the fused layer.

Not measured yet: whole models (the SeedVR2 DiT, VAE and Crisp's image ops), generated kernels against the hand-fused layers, Editor codegen and shader compile time. Those need reductions (phase 4) to be worth a run.

## Layout layers (phase 3)

Microbenchmark, 2026-12-14: 4 binary ops with `y` on 16384 x 3072 floats, then layout layers, then 4 binary ops with `z` of the shape after the layout. Same method and machine as above.

| Layout in the chain | GPU D3D11, unfused | GPU D3D11, fused | GPU D3D12, unfused | GPU D3D12, fused | CPU, unfused | CPU, fused |
|---|---|---|---|---|---|---|
| Transpose (16384, 3072) to (3072, 16384) | 16.1 ms | 3.26 ms | 16.0 ms | 3.38 ms | 666 ms | 115 ms |
| Narrow: first half of the last axis | 11.8 ms | 1.46 ms | 11.8 ms | 1.49 ms | 319 ms | 33.4 ms |
| Split heads: Reshape to (16384, 48, 64), Transpose to (48, 16384, 64) | 17.5 ms | 2.76 ms | 17.4 ms | 2.76 ms | 482 ms | 82.6 ms |
| Rotate half: two Narrows, a Neg and a Concat | 17.7 ms | 2.63 ms | 17.8 ms | 2.62 ms | 475 ms | 61.9 ms |

- **Layout layers cost no pass of their own.** The fused kernels move x, y, z and the output once: 805 MB (403 MB for the Narrow, which reads only half of x and y) in 2.6 to 3.3 ms, 250 to 310 GB/s, near the copy ceiling. Unfused, the Transpose, Reshape, Narrow and Concat each copy.
- **A transpose of the innermost axis needs tiles.** The first version ran one thread per output value in order, so the transposed reads of x and y stepped 3072 floats between neighbor threads: 30.1 ms on D3D11, twice the unfused time, and 545 ms on the CPU. The tiled variant (below) brought it to 3.26 ms and 115 ms. A transpose that keeps the innermost axis (the heads case, 64 values in a row) needs no tiles.
- **CPU.** The fused CPU kernels run at 7 to 13 GB/s against 12.5 GB/s for a plain chain. The heads case walks spans of 64 values only, and the transpose touches a new cache line per row of a tile.
- **Values.** Maximum absolute difference fused against unfused: 0 in every layout case, CPU and GPU.

### How layouts become index math

- **Joins.** `FusedProgram.Supports` accepts these layout layers on floats: Reshape, Flatten, Squeeze, Unsqueeze, Identity, Transpose, MoveDim, Slice, Narrow, Select, Split, Expand, and Concat of two or three tensors. Tile and Gather stay opaque. The grouping rules of phase 1 apply: an Expand joins only on an input the group does not compute, so a value is never computed once per copy.
- **Program.** `FusedGraph.Build` walks from the sinks (outputs no member reads) to the inputs. An elementwise layer becomes an instruction; a layout layer becomes a step on the path to its input. Each tensor the group reads becomes a read register per path: x read straight and through a Narrow is two reads. A computed tensor reached by two different layout paths is computed once per path. The kernel never sees the layout layers.
- **Index math, at run time.** `FusedIndexing.TryPlan` computes every shape of the group as the layers' own `Execute` would (shape inputs read on the CPU), then a map for each node: its coordinates as a base plus multiples of the output's axes. Transpose permutes coordinates, Slice, Narrow and Split scale and shift them, Select fixes one, Expand and broadcast drop them, a Concat input shifts its axis. A Reshape goes through the linear offset and writes it in the coordinates of the input shape; an output axis that crosses an axis boundary of the input splits in two (the merge-heads case), and one that cannot split evenly fails. Then each read, output and Concat position is a base plus strides, and the axes collapse where every form reads them contiguously. The plan is cached until the input shapes or shape values change.
- **Modes.** Each read is `F` (value i), `S` (one value at its base) or `B` (base plus strides); each output `F` or `B`, after a slash: `FBB/F`. An output the group also reads through a Transpose is written at strided offsets; one that would be written in part or twice (an output above a Slice) fails the plan.
- **Concat.** A Concat becomes an instruction that picks its input by the position along its axis. Reads inside one Concat input carry a guard: they read only where the position falls in that input, so they never read outside their tensor. The instructions of every input run for every value, on zeros where the guard is off. A Concat inside another Concat input, or more than 4 Concats in a group, is not built.
- **Tiles.** When a read or write steps across the innermost axis and is contiguous along another axis, the modes end in `/T` and the kernel covers tiles: 16 x 16 values per GPU group (rows of 16 along the innermost axis), 32 x 32 per CPU job iteration.
- **Fallback.** A layout the index math cannot write (a Reshape of a transposed view whose rows do not divide, a Reshape inside a Concat input whose range crosses an axis) makes the layer run its layers, as a missing kernel does; `FusionCodegen.Keys` lists no key for it.
- **ZeroCopyView.** The grouping sees through `ZeroCopyView`; a fused group holds the Reshape it wraps, and the fallback runs that Reshape with a copy.

## How it works

Code: `Runtime/Scripts/Fusion/` (namespace `Doji.AI.Fusion`, compiled into Inference Engine's assembly like the rest of `Runtime/`), and `Editor/Fusion/FusionCodegen.cs`. Tests: `Tests/Editor/ElementwiseFusionTest.cs`, with generated kernels in `Tests/Editor/Generated/`.

- **Where it lives.** The grouping (`FusionGrouping`, `OpClasses`, `TensorSizes`) moved from `Editor/Fusion/` to `Runtime/Scripts/Fusion/`, because the rewrite runs when a model loads, also in a player. The census and the code generator stay Editor only. The seam for a split is unchanged: the namespace, the two folders, and the public API (`ElementwiseFusion.Apply`, `FusionCodegen`, `FusionKernels`, `FusedArgs`).
- **Grouping.** `ElementwiseFusion` calls `FusionGrouping.Plan` with options that accept only layers a kernel can run (`FusedProgram.Supports`): the ops of `FusedOp` on floats (Add, Sub, Mul, Div, Pow, Min, Max, the unary math ops and activations, `ScalarMad`, `HardTanh`, `Clip`) and the layout layers of the section above, at most 16 reads and 8 outputs (Direct3D 11 allows 8 writable buffers). Other elementwise layers and reductions count as opaque. Without input shapes, a layer joins only where shape inference proves its input has its output's shape (same fixed or named dynamic sizes); pass concrete shapes for models with unnamed dynamic sizes.
- **Program and key.** `FusedProgram` turns a group into instructions over registers: bound inputs first, then one register per instruction. A float constant with one value becomes a `Const` instruction, so the kernel binds no buffer for it. The canonical text holds the version (`e2`), the number of reads and their Concat guards, the instructions with their parameters as exact float bits, and the output registers. The kernel key adds the modes (see the layout section): one letter per read, `F` (one value per output value, read at i), `S` (one value) or `B` (a base plus strides), then one per output, and `/T` for a tiled kernel. Sizes and strides are kernel parameters, so a new size needs no new kernel, only a new mode pattern does. Codegen and the load-time rewrite compute the same key.
- **The layer.** `FusedElementwise` holds its original layers, as `ZeroCopyView` does. At each run it computes the index plan (`FusedIndexing`, see the layout section), picks the modes, and looks the key up in `FusionKernels`. With no kernel, another backend (GPUPixel), or shapes it cannot run, it runs the original layers and frees their intermediate tensors after their last reader; `FusionKernels.Fallbacks` and `MissingKeys` count these. Strided reads and writes go through the output shape collapsed to the fewest axes: axes of size 1 drop, and neighbor axes merge where every form reads both contiguously or not at all. The layer cannot be saved.
- **Kernels.** GPU: one thread per output value, 256 per group, groups split over two axes, as the hand-fused elementwise layers do. CPU: an `IJobParallelFor` over blocks of 4096 values; it waits on the job fences of its inputs and outputs and sets its own, as Inference Engine's jobs do. The formulas are copied from Inference Engine 2.6.1's own kernels (`PointwiseUnary`, `Broadcast`, `Tensor.cginc`, `BurstCPU.Jobs.*`): Pow is `SignedPow` on the GPU and `math.pow` on the CPU, as there.
- **Rewrite.** The fused layer replaces its group, and the layers are sorted again (Kahn's algorithm, ties by old position), because a group's output can be read by a layer between two members.

## How to use it

1. Build the model. Run `ElementwiseFusion.Apply(model, inputShapes)` after all other graph edits: the attention fusions and other edits match elementwise layers that fusion would hide.
2. In the Editor, generate the kernels the model needs, in the package that ships it:

```csharp
var keys = FusionCodegen.Keys(model, inputShapes);
FusionCodegen.Write(keys, "Crisp", "Packages/tools.doji.crisp/Runtime/Fusion", "Doji.AI.Crisp");
```

`Write` puts `Resources/Fusion/Crisp.compute` and `Crisp.FusedKernels.cs` under the folder. The C# file's assembly must reference `Unity.InferenceEngine`, `Unity.Burst` and `Unity.Mathematics` and allow unsafe code. Its class registers the kernels at load (`InitializeOnLoadMethod` in the Editor, `RuntimeInitializeOnLoadMethod` in a player). Keys can also come from a run: `FusionKernels.MissingKeys` lists the keys that fused layers looked up and did not find.
3. Keep a test that fails when the generated files are stale, as `ElementwiseFusionTest.GeneratedKernelsAreUpToDate` does: it compares `FusionCodegen.Emit` with the files, and rewrites them when `FUSION_REGENERATE=1`. Unity imports rewritten files in the next Editor session.

## Next

- Phase 4: a closing row reduction (RMSNorm, Softmax, LayerNorm), and a GroupNorm reduction for the VAE.
- Whole-model runs on the SeedVR2 DiT and VAE and Crisp's image ops, and generated kernels against `Fused.BiasGeluTanh` and the other hand-fused layers.
- A model with unnamed dynamic sizes (`-1`) fuses only with input shapes: shape inference cannot prove two unknown sizes equal, and layout layers join only with known sizes.
- The CPU transpose runs at about half the speed of a plain chain; a tile that stages the transposed reads in a small buffer may close the gap.
- The grouping does not know which layouts the index math can write: a group that always fails the plan runs its layers every time. Count such groups in the census of the target models.
