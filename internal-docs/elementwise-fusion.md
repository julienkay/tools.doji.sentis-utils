# Elementwise and layout fusion (op-fusion compiler, phases 2 to 6)

`ElementwiseFusion.Apply` replaces each group of elementwise and layout layers of a model, optionally closed by a reduction over the last axis, with one `FusedElementwise` layer. The layer runs a kernel that `FusionCodegen` generated in the Editor: one pass over memory for the whole group, on the GPU (HLSL) and on the CPU (Burst). When no kernel was generated for its key, the CPU runs the group's program in a Burst interpreter, and the GPU runs the original layers. Phase 1, the census that finds the groups, is in [fusion-census.md](fusion-census.md); the plan is in the vault: `wiki/syntheses/inference-engine-op-fusion-compiler.md`.

Status: prototype. Not in `ModelOptimizations`, not used by any package yet.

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

Not measured yet: whole models (the SeedVR2 DiT, VAE and Crisp's image ops), generated kernels against the hand-fused layers, Editor codegen and shader compile time. They are the next step.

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
- **CPU transpose, later.** Tiles of 64 x 64 (32 before), and a read or write that is contiguous along the tile axis but not along the innermost axis goes through a tile on the stack, so the inner loop steps by 1: the transpose case went from 115 to 97 to 101 ms (two runs; 109 ms with the larger tile alone). The interpreter now walks the same tiles when the innermost axis fills one of its blocks (64 values): 550 to 135 ms. With a shorter innermost axis (Crisp's UnpackTile, 3 channels) tiles made it 4x slower, so it keeps its blocks there.
- **CPU transpose, closed (2026-12-14).** Closed at about 8 GB/s for the generated kernel: the probes below found no further gain, and a transpose with two transposed inputs reads two inputs row by row in pieces, which a plain chain does not. The generated tiled transpose runs at about 8 GB/s against 12.5 GB/s for a plain chain, after the staged tiles (see the layout section). The rest is likely the strided rows of the tile (a page per row) and the prefetcher. Tried on 2026-12-14 (16384 x 3072, transposed inputs x and y, two runs each): without the staged tiles 119 to 129 ms against 103 to 108 ms with them; tiles of 32 (116 to 128 ms) and 128 (100 to 130 ms) instead of 64 change nothing clear. Measured again with the Burst cache cleared before each run (a noisy day): tiles of 32, 64 and 128 gave 126 to 136, 117 to 130 and 137 ms, all correct. A run that seemed to show the interpreter at 37 ms with tiles of 128 was wrong: Burst had kept the interpreter compiled with tiles of 64 after the constant changed (Library/BurstCache), so it covered a quarter of the tiles the C# side scheduled, and the benchmark's worker still held the generated kernel's values there. The benchmark now checks the interpreter in a worker of its own; clear the Burst cache after a change to a constant or a method that Burst jobs use. Tile order (2026-12-14): the job iterations walked the tiles along the innermost axis first, so each tile read 64 new rows of the transposed inputs, 256 bytes each, and the prefetcher saw no stream. `FusedArgs.TileOrder` now walks the tiles along the tile axis first when more forms are contiguous along it than along the innermost axis (`FusedArgs.ChooseTileOrder`, set per launch), so consecutive tiles of a thread continue the same input rows. Generated kernel: 91 to 106 ms in five runs, against 117 to 137 ms the same day before. The interpreter gains nothing measurable (128 to 133 ms). A staged tile in the interpreter, as in the generated kernels, made it slower (157 to 162 ms) and was dropped. A 4 x 4 transpose with float4 loads and stores for the staged tiles (instead of a value at a time with a stride) changed nothing measurable (102 to 106 ms, three runs): the copy into the tile is not the bound. Left untried: tiles longer along the axis the transposed reads stream along than along the innermost axis.
- **Values.** Maximum absolute difference fused against unfused: 0 in every layout case, CPU and GPU.

### How layouts become index math

- **Joins.** `FusedProgram.Supports` accepts these layout layers on floats: Reshape, Flatten, Squeeze, Unsqueeze, Identity, Transpose, MoveDim, Slice, Narrow, Select, Split, Expand, Concat of two or three tensors, and Gather (see Gathers below). Tile stays opaque. The grouping rules of phase 1 apply: an Expand joins only on an input the group does not compute, so a value is never computed once per copy.
- **Program.** `FusedGraph.Build` walks from the sinks (outputs no member reads) to the inputs. An elementwise layer becomes an instruction; a layout layer becomes a step on the path to its input. Each tensor the group reads becomes a read register per path: x read straight and through a Narrow is two reads. A computed tensor reached by two different layout paths is computed once per path. The kernel never sees the layout layers.
- **Index math, at run time.** `FusedIndexing.TryPlan` computes every shape of the group as the layers' own `Execute` would (shape inputs read on the CPU), then a map for each node: its coordinates as a base plus multiples of the output's axes. Transpose permutes coordinates, Slice, Narrow and Split scale and shift them, Select fixes one, Expand and broadcast drop them, a Concat input shifts its axis. A Reshape goes through the linear offset and writes it in the coordinates of the input shape; an output axis that crosses an axis boundary of the input splits in two (the merge-heads case), and one that cannot split evenly fails. Then each read, output and Concat position is a base plus strides, and the axes collapse where every form reads them contiguously. The plan is cached until the input shapes or shape values change.
- **Modes.** Each read is `F` (value i), `S` (one value at its base) or `B` (base plus strides); each output `F` or `B`, after a slash: `FBB/F`. An output the group also reads through a Transpose is written at strided offsets; one that would be written in part or twice (an output above a Slice) fails the plan.
- **Concat.** A Concat becomes an instruction that picks its input by the position along its axis. Reads inside one Concat input carry a guard: they read only where the position falls in that input, so they never read outside their tensor. The instructions of every input run for every value, on zeros where the guard is off. A Concat inside another Concat's input adds its own condition to the guard (a read is in input 0 of Concat 1 and input 1 of Concat 0). A group holds up to 8 Concats.
- **Branch axes.** Inside one Concat input, the space axis that walks the Concat axis is replaced by a branch axis of the input's own length (`Space.Alias`): a Reshape inside the input (the pairs of interleaved RoPE) then splits only the input's positions, not the whole axis. The forms count a branch axis as its axis minus its start. When an axis splits, each branch axis of it splits too.
- **Tiles.** When a read or write steps across the innermost axis and is contiguous along another axis, the modes end in `/T` and the kernel covers tiles: 16 x 16 values per GPU group (rows of 16 along the innermost axis), 32 x 32 per CPU job iteration.
- **Fallback.** A layout the index math cannot write (a Reshape of a transposed view whose rows do not divide) makes the layer run its layers, as a missing kernel does; `FusionCodegen.Keys` lists no key for it. When every shape is known when the rewrite runs, it plans each group then and leaves a group that fails as layers, so no run pays for the failed plan.
- **Gathers.** A Gather is a lookup: its indices are a table of ints the kernel reads, and the coordinate of its data input along the gathered axis is the table's value at a position of its own, a form over the output's axes like a Concat position (`FusedIndexing.LookupSlot`). A read below a Gather adds, for each lookup on its path, a stride times the table value to its offset (the lookup terms of `FusedProgram.Terms`, part of the key); such a read is always `B`. A negative index counts from the end of the axis, as the Gather does. Up to 16 lookups and 32 terms per group, and no tiles (the tables are read along the innermost axis). A group with Gathers can close with a reduction: the row kernels compute the lookups with the other forms, at the start of each row and at each value (a Softmax over gathered columns, a LayerNorm of gathered rows with its epilogue). The index math fails on a Reshape or a Concat along the gathered axis between a Gather and its reads; the grouping keeps them apart. A Gather whose output several layers read, one of them a layout layer, writes its output: a blur's seven windows of one gathered block would be fourteen lookups. An elementwise producer does not join a Gather that reads its values more than once (an upsample). A value that the group computes and also writes, and that the group first reaches under a Gather (the residual that a blur's taps read), is computed once more at its own positions to be written (`FusedGraph`, one more sink). This covers Crisp's edge addressing (clamped indices), its upsampling (i / 4 and the next column) and its flips, which Crisp could also write as formulas; a table needs no pattern matching and fits any indices, including indices computed at run time.
- **ZeroCopyView.** The grouping sees through `ZeroCopyView`; a fused group holds the Reshape it wraps, and the fallback runs that Reshape with a copy.

## Closing row reductions (phase 4)

Microbenchmark, 2026-12-14: 4 binary ops with `y` on 16384 x 3072 floats, then a reduction over the last axis (rows of 3072). Same method and machine as above; GPU numbers are the last of three rounds, which agreed within about 0.15 ms.

| Reduction after the chain | GPU D3D11, unfused | GPU D3D11, fused | GPU D3D12, unfused | GPU D3D12, fused | CPU, unfused | CPU, fused |
|---|---|---|---|---|---|---|
| RMSNormalization (scale of 3072) | 9.68 ms | 2.33 ms | 10.2 ms | 2.65 ms | 270 ms | 53.1 ms |
| LayerNormalization (scale and bias) | 9.81 ms | 2.47 ms | 10.3 ms | 3.07 ms | 277 ms | 55.9 ms |
| Softmax | 10.3 ms | 2.01 ms | 10.9 ms | 2.18 ms | 289 ms | 67.1 ms |
| ReduceMean, keepdims | 8.21 ms | 1.41 ms | 8.43 ms | 1.50 ms | 219 ms | 25.8 ms |

- **A chain and its norm cost about one pass.** The fused kernels read `x` and `y` once and write once (604 MB; 402 MB for the mean): Softmax runs at 300 GB/s on D3D11, the norms at 245 to 260 GB/s, 4 to 5x faster than unfused. Unfused, Inference Engine runs a norm as two or three kernels of its own (statistics, then the values), after one pass per op of the chain.
- **Keep the row.** The first version computed the row again in each pass. The passes read `x` and `y` from memory again, not from cache: RMSNorm 3.16 ms, Softmax 4.32 ms on D3D11, and Softmax 155 ms on the CPU. Rows of up to 4096 values now stay in registers or groupshared memory (GPU) or on the stack (CPU) between passes.
- **The norms keep their rows in registers.** The norms first kept their rows in groupshared memory, like Softmax, and were slower than Softmax by 0.3 to 0.7 ms (D3D12: RMSNorm 2.49 ms, LayerNorm 2.71 ms, Softmax 2.06 ms). The cause is the scale and bias, which every row reads in its last pass. Probes on the RMSNorm kernel (D3D12 and D3D11): without the scale read it ran at 2.03 ms, as fast as Softmax. A scale index computed without the stride math changed nothing. A scale of 1 KB (`X2[c & 255]`) instead of 12 KB ran at 2.03 ms. So the cost is the scale's misses in the L1 cache, not the load instructions. On NVIDIA GPUs groupshared memory and L1 share one memory, and each group's 16 KB `FusedRow` leaves little L1 for the scale while the reads of `x` and `y` stream through it. A 12 KB `FusedRow` closed half the gap. The norms now keep each thread's 16 values of a row of up to 4096 in registers, through a loop over `k` that the compiler unrolls: RMSNorm 2.02 to 2.10 ms and LayerNorm 2.08 to 2.16 ms, against Softmax 2.00 to 2.08 ms in the same runs. Softmax in registers measured slower (2.36 to 2.54 ms), so it keeps groupshared memory; the one-pass reductions (Sum, Mean, Max, Min) keep nothing.
- **CPU.** The fused row kernels run at 9 to 16 GB/s against 12.5 GB/s for a plain chain. The Softmax row computes `exp` once per value, four values at a time.
- **Values.** Maximum absolute difference fused against unfused: up to 1.4e-6 on the GPU and 8e-6 on the CPU (LayerNorm), from the order of the sums.

### How a row kernel works

- **Joins.** A group may end with one reduction over the last axis of its input: ReduceSum, ReduceMean, ReduceMax and ReduceMin with axes {-1}, Softmax and LogSoftmax on the last axis, RMSNormalization, LayerNormalization. The grouping rules of phase 1 decide (`FusionGrouping`): the reduction joins the group of its data input, and its scale and bias stay inputs. A reduction no kernel computes (ReduceL2, ReduceProd, ...) closes no group, so the layers before it still fuse.
- **Epilogue.** After a row normalization (Softmax, LogSoftmax, RMSNormalization, LayerNormalization), elementwise layers of the same size join the group (`NormEpilogue`, on for the rewrite): the scale, shift and gated residual of `GatedAddRMSNorm`, a mask after a Softmax. The program marks the normalized value with a `RowValue` instruction; the instructions after it run in the last pass of the row kernel, after the value, and write the outputs from it on. The rest of the program runs in the first pass. The epilogue must read the value at the position of the row (`FusedIndexing` checks it): a Transpose or a broadcast between the norm and the epilogue fails the plan.
- **Program.** `FusedGraph.Build` starts from the reduction's input: it is the first sink, and its shape is the index space of the kernel. The scale and bias are reads that broadcast to that shape, like an elementwise layer's inputs. The program ends with a `FusedRow` (kind, the registers of the input, scale and bias, the epsilon), and its result is the register after the instructions. In the key, the reduction is its own part (`RMSNorm 4 2 -1 3727c5ac`), the result's mode is `R`, and the version (see the key below) is `e5`.
- **Rows.** A row is a run of `RowLength` output positions, the last axis of the reduction's input, so any layout before the reduction works: a row can read across a transposed input or across the heads of a merged-heads Reshape. GPU: one group of 256 threads per row; each thread takes every 256th value, and the threads combine their sums or maxima in groupshared memory. CPU: one job iteration per row.
- **Passes.** The first pass computes the reduced values, writes the group's other outputs (a residual sum that the model also returns) and keeps the values. RMSNorm and LayerNorm then write `scale * (x / sqrt(mean(x * x) + epsilon))` and `scale * ((x - mean) / sqrt(variance + epsilon)) + bias`, with the variance as `mean(x * x) - mean(x)^2`, as Inference Engine's `GlobalAverageVariancePool` computes it. Softmax takes the maximum, then the sum of `exp(x - max)`, then writes `exp(x - max) / sum`. A row longer than 4096 values is computed again in each pass.
- **Offsets.** When the innermost collapsed axis holds whole rows, each strided form is computed once per row and stepped by the column; otherwise per value, as in an elementwise kernel. Row kernels are never tiled.
- **InstanceNormalization and GroupNorm.** InstanceNormalization on an input of rank 3 or more closes a group too: its rows are axes 2 and on (one row per batch and channel), with LayerNorm's formula and the scale and bias of the row's channel. GroupNorm built from ops, as Crisp's VAE does without `Fused.GroupNorm` (Reshape to (1, groups, -1), InstanceNorm, Reshape back, scale, shift, SiLU), is one kernel: the epilogue may pass through layers that keep the order of the values (Reshape, Flatten, Squeeze, Unsqueeze, Identity), and an output after such a Reshape maps to the row's index space through it.
- **Split rows (GPU).** A row normalization (RMSNorm, LayerNorm, InstanceNorm) with rows longer than 4096 values runs in two dispatches of one kernel, one group per chunk of 4096 values of a row: phase 0 writes the chunk's sums to a temporary buffer, phase 1 adds up the sums of the row and writes the chunk's values. A VAE GroupNorm has 32 rows of up to a million values; one group per row left most of the GPU idle. Such a row does not fit the groupshared cache, so the values are read twice either way.
- **Shape readers.** `ReshapeLike(x)` reads the shape of `x` with a Shape layer, and a GroupNorm of a residual sum reshapes with the shape of the sum: the kernel would need the Shape layer's output before it computes `x`. The rewrite replaces such a Shape layer with `ShapeThrough` (option `FusionOptions.ShapeThrough`, on in the rewrite), which computes the shape from the shapes of the tensors the elementwise and layout chain to `x` starts from, as `FusedIndexing` does, without reading data. The grouping then counts the Shape layer as a reader of those tensors, so `x` stays inside the kernel. A Shape layer whose chain has more than 256 layers, or whose shapes the planning shapes do not give, stays a reader of `x`: the kernel writes `x`, and the group splits there.
- **Reductions over other axes.** ReduceSum, ReduceMean, ReduceMax and ReduceMin over any set of axes close a group too, as Crisp's box downsample (a `ReduceMean` over axes 1 and 3 of a band reshaped to (rows, 4, width, 4, channels)) needs. `FusedIndexing` orders the axes of the kernel's index space with the kept axes first and the reduced axes innermost: a row is then the values of one output value, and the output is written by row, in its own order. The reductions need nothing else.
- **Short rows.** On the GPU, a ReduceSum, ReduceMean, ReduceMax or ReduceMin with rows of up to 32 values gives each row one thread instead of a group of 256. Crisp's difference band (box downsample of 32 low rows, minus the low image, times a mask; D3D12, RTX 3060, 2026-12-14, median of 10 runs of 10): unfused 30.3 ms, compiled 0.093 ms; Inference Engine's ReduceMean over two inner axes is that slow. On the CPU, short rows run in the interpreter, a block of rows per job iteration: each block of up to 64 positions holds whole rows, the interpreter evaluates it as one block, and reduces each row's values from the register. Short rows over inner axes use it even where a generated kernel exists: the generated row kernel takes one row per job iteration, and was slower than the layers there (5.2 ms against 1.9 ms). A generated CPU kernel for short rows, one row after the other, hung the Burst 2.0.0 compiler in three versions, so there is none. The difference band on the CPU, three runs: layers 1.70 to 2.08 ms, interpreter 0.81 to 0.95 ms; before the interpreter stepped its offsets with a carry (below) it was at parity with the layers (1.54 to 2.17 ms). When the reduction reads an input directly (no instruction before it, no other output, no Concat or Gather on the read: a box downsample), the interpreter skips the blocks: the reduced axes are the innermost and multiply to the row length, so a value's offset is its row's base plus an offset that is the same in every row; those are computed once per job iteration, the row base steps with a carry, and each row is a sum of loads. Difference band on the CPU, three runs: 0.275 to 0.288 ms, against 0.87 to 1.5 ms through the blocks; the box downsample alone took 0.8 to 0.9 ms of that.
- **Limits.** A row of length 0 runs the layers (the layers write what a reduction of nothing gives). ReduceL1, ReduceL2, ReduceProd, ReduceLogSumExp and the other reductions stay opaque. Softmax, LogSoftmax, RMSNormalization and LayerNormalization close a group only over the last axis, InstanceNormalization over axes 2 and on.

## Interpreter (phase 5)

On the CPU, a key with no generated kernel runs in `FusedInterpreter`: one Burst job, compiled once into the package, that runs any program as data. A model nobody generated kernels for still gets one pass over memory per group, also in a player. The GPU has no interpreter: it runs the original layers (the plan leaves an HLSL interpreter out of the prototype).

Same benchmark as above, CPU, median ms (unfused, generated kernel, interpreter), 2026-12-14. The row cases and "rotate" come from a later run, after the row passes of the interpreter were vectorized:

| Case | Unfused | Generated | Interpreter |
|---|---|---|---|
| full, 2 ops | 113.0 | 52.3 | 56.8 |
| full, 8 ops | 451.7 | 52.4 | 68.0 |
| full, 16 ops | 823.5 | 49.8 | 71.2 |
| bias, 4 ops | 197.3 | 52.6 | 66.3 |
| bias, 16 ops | 783.2 | 50.2 | 99.4 |
| layout: transpose | 718.2 | 123.4 | 592.1 |
| layout: slice | 314.0 | 33.1 | 40.5 |
| layout: heads | 479.2 | 83.8 | 115.9 |
| layout: rotate | 490.8 | 63.8 | 172.3 |
| row: rmsnorm | 244.4 | 49.6 | 112.5 |
| row: layernorm | 239.3 | 47.6 | 130.0 |
| row: softmax | 235.7 | 52.6 | 147.5 |
| row: mean | 205.1 | 24.0 | 56.7 |

The interpreter is faster than the unfused layers in every case. On plain chains it stays within 1.1x to 2x of the generated kernel, because each instruction still runs as a vectorized loop over a block. It is slowest where the generated kernel gains most from knowing the layout at compile time: the transpose (no tiling, so its strided reads miss the cache) and the row kernels (2 to 3x).

### How the interpreter works

- **Program as data.** `FusedCode` is the program in fixed arrays: one opcode, three operands and two parameters per instruction, the Concat guards, and the modes of the launch (`F`, `S`, `B` per read and output, `R` for a reduction's result). It holds up to 192 instructions and 208 registers; a larger program runs its original layers.
- **Blocks.** The job runs over the same blocks of 4096 values as a generated kernel. Inside a block, it works on 256 positions at a time (`FusedInterpreterJob.Width`): it reads every input into a register buffer of 256 values, then runs each instruction over the 256 values before the next one. The switch on the opcode and the block's setup (Concat branches, offsets) cost once per 256 values, and each loop vectorizes. A strided read or write along an innermost axis of at least 16 values with stride 1 is one copy per run of that axis, so a block that spans several runs (heads of 64 values) copies 64 values at a time. Blocks of 64 were slower: with 16 instructions the interpreter took 66 to 68 ms against 49 to 54 ms with 256 (CPU microbenchmarks, 2026-12-14), and 128 was in between. Strided offsets are computed once per position, stepped along the innermost axis.
- **Formulas.** The same as the generated CPU kernels (`math.pow` for Pow, Inference Engine's Erf and Gelu), so the interpreter and a generated kernel give the same values.
- **Rows.** One job iteration per row, with the passes of the generated row kernels: the first pass caches the row (up to 4096 values, on the stack) and computes the statistics four values at a time; the last pass of a norm computes only the registers that the scale and bias depend on. Longer rows compute the values again in each pass.
- **Switch.** `FusionKernels.PreferInterpreter` runs the interpreter even when a generated kernel exists, for tests and benchmarks. `FusionKernels.Interpreted` counts its runs. The tests run every case through it (`InterpreterGivesTheValuesOfTheModel`).

## End to end (phase 6)

### SeedVR2 7B DiT at 2048 px

The transformer of Crisp's SeedVR2 (GGUF Q4_K_M, integer matmuls), one step at 2048 x 2048 px (16384 tokens, 58 text tokens), GPU, Direct3D 12, RTX 3060, Unity 6000.6.4f1, Inference Engine 2.6.1, Crisp 41d3b74, 2026-12-14. One process per variant: the worker is created, one warm-up run, then 3 timed runs, each scheduled in parts of 32 layers and timed to the readback of the output. "Unfused" is the census's probe copy of the DiT with `GatedAddRMSNorm`, `BiasGeluTanh` and the interleaved `Rotary` written as their op chains. Kernels from `FusionCodegen` for both graphs (32 keys).

| Variant | Layers | Run, median |
|---|---|---|
| Unfused | 14252 | 15.73 s |
| Hand-fused (Crisp today) | 6459 | 12.53 s |
| Compiled from the unfused graph | 3760 | 12.71 s |
| Compiled on top of the hand fusion | 4231 | 12.46 s |

- **The compiler matches the hand fusion from the unfused graph:** 12.71 s against 12.53 s (1.4 % slower), the target of the plan was 1.1x. With the norm epilogue (added after these runs), the scale, shift and gated residual after each norm join the norm's kernel: 12.63 s, 3761 layers, values as close. It saves 3 s per step against the unfused graph. On top of the hand fusion, it gains little (0.5 %): the hand-fused layers already hold the large passes, and what is left are copies around the window attention.
- **Values.** After the 36 blocks, compiled and uncompiled outputs differ by 1.6 % (relative L2), as much as the hand-fused and the unfused graph differ from each other (also 1.6 %): reordered float sums, amplified through the blocks. No NaN.
- **First run.** The first version fused 1291 groups of the unfused graph and kept 10397 layers, 13.3 s. Four limits cost the rest. They are fixed:
  - Groups with outputs of different shapes (the text tokens broadcast to windows of two lengths) failed the plan at every run. The rewrite now splits such a group into one group per output shape, each recomputing the layers they share, and reads an output of another part instead of recomputing it.
  - A Concat inside another Concat's input (interleaved RoPE inside the Concat of rotated and passed channels, inside the Concat with the text tokens) was not built. Guards are now a condition per Concat.
  - More than 4 Concats in a group (queries and keys in one group: 6). Now 8.
  - A Reshape inside a Concat input crossed into the next axis, because the space axis spanned the whole Concat. Branch axes fix it.
- **What stays unfused (before Gathers joined groups):** the 738 window Gathers (index as data), 501 matmuls, 234 attentions, 142 Slices and 139 ReduceSums over the window axis (axis 0, not a last-axis reduction).

### Crisp image operations on the CPU

The graphs of the census (Crisp c13b47d's image operations, one band each) for one 512 to 2048 px upscale, against Crisp's hand-written Burst jobs (41d3b74) on the same upscale (4 tiles, 6 back-projection iterations, smoothing 1). CPU, median of 5 runs per graph times its runs per upscale, `-burst-force-sync-compilation`, same machine and date.

| Operation (one band) | Runs | Unfused | Compiled | Interpreter |
|---|---|---|---|---|
| PackTile | 4 | 1.49 ms | 1.56 ms | 1.20 ms |
| UnpackTile | 4 | 11.53 ms | 6.87 ms | 7.90 ms |
| BackProject: difference | 96 | 2.34 ms | 0.90 ms | 1.03 ms |
| BackProject: blur | 12 | 27.32 ms | 5.52 ms | 8.73 ms |
| BackProject: upsample rows | 24 | 5.21 ms | 3.76 ms | 3.87 ms |
| BackProject: upsample columns | 96 | 4.90 ms | 2.25 ms | 2.51 ms |
| Finish, color | 16 | 1.12 ms | 0.31 ms | 0.53 ms |
| **Whole upscale** | | **1218 ms** | **497 ms** | **582 ms** |

Hand-written Burst jobs, whole upscale: 123 ms. The compiled graphs take 4x that; the plan's target was 1.2x. The Gathers (edge addressing, upsampling) stay one pass each, the box downsample is a `ReduceMean` over axes 1 and 3 (not the last axis), and each band is a worker run of its own. The Burst rewrite of the image operations was the right call.

With Gathers as lookups (2026-12-14, same machine, a noisier day: unfused 1139 to 1456 ms), every graph but the difference band is one fused layer, and the blur is 4 (the gathered block, then the windows). CPU, whole upscale: compiled 454 to 538 ms in three runs, interpreter 617 to 747 ms, hand-written jobs 124 ms. Per band, compiled: PackTile 0.29 to 0.46 ms, UnpackTile 6.9 to 8.3 ms, blur 6.3 to 7.1 ms, upsample rows 3.2 to 4.1 ms, upsample columns 0.97 to 1.18 ms. The CPU kernels read each value through a table and an offset, so the gain there is small; the hand-written jobs walk rows with pointers.

On the GPU (D3D12, RTX 3060, median of 10 runs of 10), unfused against compiled: PackTile 0.15 to 1.3 ms against 0.05 to 0.23 ms, UnpackTile 0.8 to 3.2 ms against 0.15 to 0.20 ms, blur 1.7 against 0.26 ms, upsample rows 0.9 to 2.5 against 0.28 to 0.30 ms, upsample columns 0.4 to 3.4 against 0.09 ms, difference 31 against 0.1 ms. On UnpackTile, Inference Engine's own GPU layers give other values than the CPU (max difference 0.999), the fused kernel the same as the CPU. Inference Engine's GPU Transpose (1, 2, 0) of (3, 1024, 1024) dispatches 65536 thread groups on one axis and does not run; `LargeTranspose` fixes it for unfused models (see [Dispatch audit](dispatch-audit.md)).

### Crisp's fidelity lock on the GPU

Crisp's GPU image operations (`GpuImageOps`, 41d3b74) for one 512 to 2048 px upscale: `BackProject` (6 iterations, all 4 channels, smoothing 1, clamped edges) and `Finish`. The same as Functional API graphs over whole images, all 4 channels at once (probe `CrispGpuGraphs`): the box mean is a `ReduceMean`, the 7-tap blur is 14 `IndexSelect`s with clamped indices, the bilinear upsample with aligned pixel centers is 4 `IndexSelect`s and two weight constants. Outputs match the hand-written kernels within 2.4e-7. RTX 3060, Unity 6000.6.4f1, Inference Engine 2.6.1, 2026-12-14, median of 10 runs, three processes per API, alternating.

| Variant | D3D12 | D3D11 |
|---|---|---|
| `GpuImageOps` (97 dispatches) | 17.7 to 18.9 ms | 17.3 to 17.8 ms |
| One graph per iteration, then `Finish` (7 runs, 6 layers each) | 15.1 to 15.7 ms (once 22.4) | 15.7 to 15.8 ms |
| The whole pipeline as one graph (355 layers, 31 after fusion) | 17.9 to 18.4 ms | 14.2 to 14.6 ms |
| The band graphs of the CPU section, back to back (252 runs, one sync) | 19.7 to 20.4 ms | 17.3 to 17.8 ms |

- **Where the 37 to 39 ms came from.** The box benchmark timed each band graph on its own, with a sync every 10 runs, and multiplied by its runs per upscale. The same 252 runs back to back with one sync take 17 to 20 ms: the CPU submits them in 5.6 to 7.2 ms while the GPU works. The gap to `GpuImageOps` was the benchmark's syncs, not the kernels.
- **What the compiler needed.** Before, a fidelity lock iteration fused 59 layers into 28 to 30: the group of the residual and the row blur failed ("an output or a normalized value at gathered positions", the residual is also an output) and needed more than 4 lookups. With both fixed (see Gathers), an iteration is 6 layers: the box mean, the residual with the row blur, the column blur, the two Gathers of the upsample's rows, and the upsample with the add (in the whole graph, with the next iteration's mean). Per iteration before: 18.7 to 19.6 ms on D3D11.
- **Per kernel** (the whole graph layer by layer, a sync after each, D3D11; D3D12 within 10 %): the first mean 0.65 ms, residual and row blur 0.40 ms, column blur 0.21 ms, each row Gather 0.23 ms (Inference Engine's), upsample with add and the next mean 1.73 ms, the last upsample with the clamp 1.32 ms. The upsample kernels are two thirds of the time. They move 128 to 192 MB at 75 to 110 GB/s, against about 360 GB/s for the GPU: each value computes its offsets with a loop over the axes (two divisions per axis; the box mean's rows of 16 values do not step along the innermost axis) and reads 8 tables. The pipeline's least traffic is about 1.15 GB, 3.2 ms at full bandwidth, so the next gain is in the index math, not in fusion. `GpuImageOps` runs one channel per dispatch over interleaved pixels, so it moves about 4 times that.
- **Tried and dropped: a lookup of a lookup.** Letting the upsample's row Gathers join their two Gather readers (`GatherEdgeOk`) fused every layer (19 for the pipeline) but was slower: whole graph 17.7 to 18.0 ms against 14.6 ms on D3D11, 18.6 to 18.8 against 18.1 to 18.5 ms on D3D12, per iteration unchanged. Writing the 2048 gathered rows once (0.2 ms each) saves per-value index math in the upsample.
- **Not needed for parity.** Batching the band runs, recording once and replaying, tiled stencils and several reductions in one kernel: whole-image graphs remove the bands, the CPU submits a whole pipeline in 0.6 to 1.6 ms under the GPU's time, and the blur is already 2 kernels of 0.6 ms per iteration. Next, if more is wanted: a vector path that computes the offsets once per 4 values of the innermost axis (the channels), and one table read per distinct table (the upsample's 8 lookups use 4 tables).
- **For Crisp.** A GPU backend built from such graphs (one per iteration, or one for the pipeline) matches `GpuImageOps` on both APIs. It needs a graph variant per set of locked channels and per edge mode (wrapped indices are other tables). Crisp is unchanged; `GpuImageOps` stays its GPU backend until Crisp chooses.

### Crisp's whole upscale as one graph

The whole upscale of `TextureUpscale.Run` (Crisp 41d3b74) as one `FunctionalGraph` (probe `CrispFull`): PackTile as two `IndexSelect`s, the network of `GgufConvNetworks` (Real-ESRGAN General x4v3, SRVGGNetCompact) on each of the 4 tiles, UnpackTile, the 2 x 2 tiles joined with `Concat`, the fidelity lock on RGB, `Finish` and the constant alpha. A 512 x 512 color image to 2048 x 2048 with Crisp's defaults. Timed from the upload of the image to the download of the result, as `TextureUpscale.Run`. RTX 3060, Unity 6000.6.4f1, Inference Engine 2.6.1, 2026-12-15, median of 7 runs, two processes per API, alternating.

| Variant | D3D12 | D3D11 |
|---|---|---|
| Crisp as it is (`GpuImageOps`) | 224 to 226 ms | 236 to 241 ms |
| Crisp with its network compiled (`ElementwiseFusion` on the tile model) | 179 to 187 ms | 197 to 207 ms |
| The whole upscale as one compiled graph, 4 tiles | 146 to 152 ms | 189 to 193 ms |
| The same, the 4 tiles as one batch of 4 | 144 to 149 ms | 187 to 203 ms |
| The network alone, 4 tiles, as Crisp runs it | 147 to 150 ms | 199 ms |
| The network alone, compiled | 105 to 109 ms | 160 to 165 ms |

The outputs match Crisp's within 1.8e-7; Crisp with its network compiled gives Crisp's output exactly.

- **The network is most of the upscale.** The image operations of the sections above are about 18 ms of 225 to 240.
- **PRelu was a quarter of the network.** Profiled layer by layer (D3D11): Conv 134 to 147 ms, Inference Engine's PRelu 62 to 69 ms for 132 layers (0.47 ms each, about 90 GB/s), everything else fused 14 ms. A PRelu between two convolutions has no neighbor to join, so PRelu is now a fused operation and fuses alone too (`FusedProgram.FusesAlone`). After that, all fused layers (the PRelus, PackTile, UnpackTile, the fidelity lock) take 39 to 50 ms. On D3D12, Inference Engine runs the convolutions with Unity's machine learning API: Conv 96 to 104 ms.
- **What the whole graph adds, beyond the compiled network:** 30 to 40 ms on D3D12 and 8 to 15 ms on D3D11. Part is the fused image operations (about 14 ms against about 18 ms), part is what Crisp's pipeline does around them: four worker runs, the CPU checks for constant channels, the separate dispatches. Not split further. Batching the 4 tiles changes little.
- **Inference Engine's Transpose bug again.** The unfused graph gave wrong values (max difference 0.45 without the fidelity lock, which hid most of it): the Transpose (3, 1024, 1024) to channels last of UnpackTile hits the 65535 thread group limit (see [Dispatch audit](dispatch-audit.md)). `UseLargeTranspose` after `ElementwiseFusion.Apply` fixes it. A fused group whose kernel is missing on the GPU runs its own layers, and those are not replaced by `LargeTranspose`: with 3 kernels missing, the compiled graph gave the same wrong values.
- **Open: keys at generation against keys at run time.** `FusionCodegen.Keys` on this graph missed 3 keys that the run asked for (the groups of the network's last Add, the tile Concats and the first mean of the fidelity lock, `BBBBBBBB/BR` and `BBBB/FF`). The probe generated them from the run's `FusionKernels.MissingKeys`. Not investigated.
- **D3D12 device removal.** 3 of about 20 D3D12 runs of this day ended with `887a0006`, twice while running a graph without fused kernels. Not reproduced on demand; not investigated.

### The probe

The measurements of this page with Crisp and SeedVR2 come from the probe project [`projects/FusionProbe`](../projects/FusionProbe/README.md): the census, the SeedVR2 DiT and VAE end to end, the GroupNorm microbenchmark, `crisp`, `gpupipe`, `crispmodel` and `crispfull`. It needs a checkout of `tools.doji.crisp` next to this repository and the models in the Hugging Face cache. Its README lists the modes and their environment variables. Run `E2E_MODE=gen` first: the generated kernels are not committed.

### Diagnostics

- `ElementwiseFusion.LastSkipped`: the groups the last `Apply` left as layers, by reason and layer types ("no index math through Reshape ((6, 24, 160, 60) from (6, 24, 160, 30, 2)): ...").
- `FusionKernels.FallbackReasons`: why fused layers ran their layers at run time, with counts.
### SeedVR2 VAE decoder

One 64 x 64 latent tile (512 px), D3D12, RTX 3060, Unity 6000.6.4f1, float32, 2026-12-14, median of 5 runs after a warm-up. Two runs of each variant in alternation agreed within 2 ms. Before `ShapeThrough`, the compiled ops took 253 ms (184 layers): the residual sums before each GroupNorm were kernels of their own.

| Variant | Layers | Time |
|---|---|---|
| Hand: `Fused.GroupNorm` | 101 | 246 ms |
| GroupNorm as ops, unfused | 339 | 360 ms |
| GroupNorm as ops, compiled | 173 (31 fused) | 251 ms |
| Hand, compiled | 96 (3 fused) | 248 ms |

- **Output.** Against the unfused ops: maximum difference 3.8e-6 for compiled, 4.0e-6 for hand; no NaN.
- **One GroupNorm**, microbenchmark of 20 runs, GroupNorm with SiLU of an input `x`: (1, 128, 512, 512) hand 2.22 ms, ops 10.1 ms, compiled 4.26 ms with one group per row, 2.45 ms with split rows; (1, 512, 128, 128) hand 0.69 ms, compiled 0.69 ms. Of a sum `a + b` read by `ReshapeLike`: compiled 2.20 ms against hand 2.65 ms (one kernel for the sum and the norm; 3.39 ms before `ShapeThrough`).

## How it works

Code: `Runtime/Scripts/Fusion/` (namespace `Doji.AI.Fusion`, compiled into Inference Engine's assembly like the rest of `Runtime/`), and `Editor/Fusion/FusionCodegen.cs`. Tests: `Tests/Editor/ElementwiseFusionTest.cs`, with generated kernels in `Tests/Editor/Generated/`.

- **Where it lives.** The grouping (`FusionGrouping`, `OpClasses`, `TensorSizes`) moved from `Editor/Fusion/` to `Runtime/Scripts/Fusion/`, because the rewrite runs when a model loads, also in a player. The census and the code generator stay Editor only. The seam for a split is unchanged: the namespace, the two folders, and the public API (`ElementwiseFusion.Apply`, `FusionCodegen`, `FusionKernels`, `FusedArgs`).
- **Grouping.** `ElementwiseFusion` calls `FusionGrouping.Plan` with options that accept only layers a kernel can run (`FusedProgram.Supports`): the ops of `FusedOp` on floats (Add, Sub, Mul, Div, Pow, Min, Max, the unary math ops and activations, `ScalarMad`, `HardTanh`, `Clip`) and the layout layers of the layout section, at most 16 reads and 8 outputs (Direct3D 11 allows 8 writable buffers). The closing reductions of the row section join too. Other elementwise layers and reductions count as opaque. Without input shapes, a layer joins only where shape inference proves its input has its output's shape (same fixed or named dynamic sizes); pass concrete shapes for models with unnamed dynamic sizes.
- **Program and key.** `FusedProgram` turns a group into instructions over registers: bound inputs first, then one register per instruction. A float constant with one value becomes a `Const` instruction, so the kernel binds no buffer for it. The canonical text holds the version (`e5`), the number of reads and their Concat guards, the instructions with their parameters as exact float bits, the closing reduction or `-`, and the output registers. The kernel key adds the modes (see the layout section): one letter per read, `F` (one value per output value, read at i), `S` (one value) or `B` (a base plus strides), then one per output (`R` for the reduction's result), and `/T` for a tiled kernel. Sizes and strides are kernel parameters, so a new size needs no new kernel, only a new mode pattern does. Codegen and the load-time rewrite compute the same key.
- **The layer.** `FusedElementwise` holds its original layers, as `ZeroCopyView` does. At each run it computes the index plan (`FusedIndexing`, see the layout section), picks the modes, and looks the key up in `FusionKernels`. With no kernel on the CPU, it runs the interpreter. With no kernel on the GPU, another backend (GPUPixel), or shapes it cannot run, it runs the original layers and frees their intermediate tensors after their last reader; `FusionKernels.Fallbacks`, `FallbackReasons` and `MissingKeys` count these. Strided reads and writes go through the output shape collapsed to the fewest axes: axes of size 1 drop, and neighbor axes merge where every form reads both contiguously or not at all. The layer cannot be saved.
- **Kernels.** GPU: one thread per output value (one group per row for a row kernel), 256 per group, groups split over two axes, as the hand-fused elementwise layers do. CPU: an `IJobParallelFor` over blocks of 4096 values; it waits on the job fences of its inputs and outputs and sets its own, as Inference Engine's jobs do. The formulas are copied from Inference Engine 2.6.1's own kernels (`PointwiseUnary`, `Broadcast`, `Tensor.cginc`, `BurstCPU.Jobs.*`): Pow is `SignedPow` on the GPU and `math.pow` on the CPU, as there.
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

- Generated kernels against `Fused.BiasGeluTanh` and the other hand-fused layers, one by one.
- A model with unnamed dynamic sizes (`-1`) fuses only with input shapes: shape inference cannot prove two unknown sizes equal, and layout layers join only with known sizes.

## Open items

Questions the measurements of phases 3 to 6 left open:

- **Interpreter.** A strided read or write that covers n consecutive values of the innermost axis is now one copy, and a guarded read whose block lies wholly inside (or outside) its Concat input reads as an unguarded one (or is zero). CPU microbenchmarks against the generated kernels, same machine, 2026-12-14: RMSNorm 63 against 49 ms (74 before), LayerNorm 62 against 50 ms (98 before), Softmax 61 against 53 ms, heads 80 against 81 ms (108 before), rotate half 117 against 63 ms (175 before). A Concat's branch is now decided once per block from its two ends: a block of 64 values that lies wholly in one input of a Concat skips the per-value guards and positions, the Concat copies that input, and the instructions that only feed the other inputs (each instruction's guard comes from its operands') do not run. In the rotate case the 4 ops before the rotate run once per block, not once per half. Rotate, interpreter against generated kernel, two runs on a noisy day: 110 and 130 ms against 63 and 69 ms (146 to 171 ms before). Deciding the branch alone, without skipping the instructions, changed nothing measurable: the per-value select was not the cost. The offsets of a strided read across runs of the innermost axis now step the outer coordinates with a carry, instead of dividing the position by each axis at the start of every run; with short runs (a box downsample's 4 values) that division was most of the read. Interpreter, same benchmarks: transpose 128 ms (154 to 188 before), heads 77 ms (88 to 117), rotate 78 ms (110 to 130). Blocks of 256 instead of 64 (Blocks above), two runs on 2026-12-14, interpreter against generated kernel: RMSNorm 51 against 51 ms, LayerNorm 46 to 47 against 47 ms, Softmax 49 against 54 ms, mean 25 against 25 ms, slice 31 against 37 ms, heads 77 against 99 ms, rotate 64 to 66 against 73 ms, 16 instructions 49 to 54 against 48 ms, transpose 130 to 132 against 125 ms (the tiles of 64 keep blocks of at most 64 there). Crisp's whole upscale through the interpreter: 307 and 334 ms (410 to 417 before), compiled 262 and 281 ms. Apart from the transpose, the interpreter is now as fast as the generated kernels on these cases.
- **Crisp image operations.** On the GPU, as whole-image graphs, the compiled fidelity lock now matches or beats `GpuImageOps` on D3D12 and D3D11 (see [Crisp's fidelity lock on the GPU](#crisps-fidelity-lock-on-the-gpu)), and the whole upscale as one compiled graph, network included, takes 0.65x of Crisp's time on D3D12 and 0.8x on D3D11 (see [Crisp's whole upscale as one graph](#crisps-whole-upscale-as-one-graph)). On the CPU the compiled graphs take about 2.2x Crisp's hand-written jobs: after the direct short rows (row section), compiled 251 and 256 ms against 115 and 118 ms, difference band 0.37 ms. Earlier on 2026-12-14, after the span walk (below), two runs on a noisy day: compiled 356 and 383 ms, interpreter 518 and 532 ms, hand-written jobs 122 and 128 ms (compiled 373 to 431 ms before). Per upscale, compiled: difference about 100 ms (96 runs of 0.95 to 1.5 ms: the short rows read the high image at about 4 GB/s through per-value offsets), upsample columns 100 to 123 ms (96 runs of 1.05 to 1.28 ms, about 15 GB/s, near the memory's rate), blur 62 to 68 ms, upsample rows 48 ms, UnpackTile 16 to 17 ms. The rest of the gap is the structure: the hand-written jobs make fewer passes over memory than one kernel per graph. Span walk: a generated CPU kernel's span loop computed each strided form with `a.Offset` (a division by each axis) at every span of the innermost axis, and Crisp's innermost axis is 4 channels; `FusedRuns` now steps the outer coordinates with a carry and `FusedArgs.RunStep` gives each form's change. Upsample rows went from 3.8 to 2.0 ms, UnpackTile from 6.9 to 7.6 ms to 4.0 to 4.4 ms.
