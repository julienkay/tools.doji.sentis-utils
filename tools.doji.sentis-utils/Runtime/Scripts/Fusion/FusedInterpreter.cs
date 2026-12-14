using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using static Unity.Mathematics.math;

namespace Doji.AI.Fusion {

    /// <summary>
    /// A fused program as data for <see cref="FusedInterpreter"/>: the instructions, and the modes of one launch.
    /// </summary>
    internal unsafe struct FusedCode {

        /// <summary>The most instructions the interpreter runs.</summary>
        public const int MaxInstructions = 192;

        /// <summary>The most registers: reads and instructions.</summary>
        public const int MaxRegisters = 208;

        public int InputCount, InstructionCount, OutputCount, ConcatCount, LookupCount, TermCount;
        /// <summary>The read and the lookup of each lookup term: <see cref="FusedProgram.Terms"/>.</summary>
        public fixed int TermRead[FusedProgram.MaxTerms];
        public fixed int TermLookup[FusedProgram.MaxTerms];
        /// <summary>1 for a read with lookup terms.</summary>
        public fixed byte Looked[FusedArgs.MaxInputs];
        public fixed byte Op[MaxInstructions];
        public fixed int A[MaxInstructions];
        public fixed int B[MaxInstructions];
        public fixed int C[MaxInstructions];
        public fixed float P0[MaxInstructions];
        public fixed float P1[MaxInstructions];
        /// <summary>The ordinal of each Concat instruction among the Concats.</summary>
        public fixed int Concat[MaxInstructions];
        /// <summary>The number of inputs of each Concat.</summary>
        public fixed int ConcatArity[FusedProgram.MaxConcats];
        /// <summary>The guard of each read: <see cref="FusedProgram.Guards"/>.</summary>
        public fixed int Guard[FusedArgs.MaxInputs];
        /// <summary>
        /// The guard of each instruction: the Concat inputs its value belongs to, from its operands' guards (a Concat
        /// drops its own). A block that lies wholly in another input of such a Concat skips the instruction: only that
        /// Concat reads it, and the Concat copies the other input. 0 for all when an output or the row reads a guarded
        /// value.
        /// </summary>
        public fixed int InsGuard[MaxInstructions];
        /// <summary>The mode of each read: <see cref="Full"/>, <see cref="Scalar"/> or <see cref="Strided"/>.</summary>
        public fixed byte ReadMode[FusedArgs.MaxInputs];
        public fixed int Output[FusedArgs.MaxOutputs];
        /// <summary>The mode of each output: <see cref="Full"/>, <see cref="Strided"/> or <see cref="Row"/>.</summary>
        public fixed byte OutputMode[FusedArgs.MaxOutputs];
        /// <summary>The closing reduction (<see cref="FusedReduction"/>) and its registers.</summary>
        public int RowKind, RowInput, RowScale, RowBias;
        /// <summary>
        /// The instructions before the epilogue (<see cref="FusedProgram.PrologueCount"/>), and the register of the
        /// normalized values (<see cref="FusedProgram.ReductionRegister"/>).
        /// </summary>
        public int PrologueCount, RowValue;
        /// <summary>
        /// 1 for the registers that the last pass of a row reads before the epilogue: what the scale and bias of a norm
        /// and the epilogue depend on. With the row kept in memory, the last pass computes only those.
        /// </summary>
        public fixed byte Need[MaxRegisters];

        public const byte Full = 0, Scalar = 1, Strided = 2, Row = 3;

        /// <summary>The program as code, without the modes; false when it is too large for the interpreter.</summary>
        public static bool TryCreate(FusedProgram program, out FusedCode code) {
            code = default;
            if (program.InputCount > FusedArgs.MaxInputs || program.Outputs.Count > FusedArgs.MaxOutputs ||
                program.Instructions.Count > MaxInstructions || program.RegisterCount > MaxRegisters) {
                return false;
            }
            code.InputCount = program.InputCount;
            code.InstructionCount = program.Instructions.Count;
            code.OutputCount = program.Outputs.Count;
            int concat = 0;
            for (int k = 0; k < program.Instructions.Count; k++) {
                var ins = program.Instructions[k];
                code.Op[k] = (byte)ins.Op;
                code.A[k] = ins.A;
                code.B[k] = ins.B;
                code.C[k] = ins.C;
                code.P0[k] = ins.P0;
                code.P1[k] = ins.P1;
                if (ins.IsConcat) {
                    code.ConcatArity[concat] = ins.Arity;
                    code.Concat[k] = concat++;
                }
            }
            code.ConcatCount = concat;
            code.LookupCount = program.LookupCount;
            code.TermCount = program.Terms.Count;
            for (int t = 0; t < program.Terms.Count; t++) {
                code.TermRead[t] = program.Terms[t].read;
                code.TermLookup[t] = program.Terms[t].lookup;
                code.Looked[program.Terms[t].read] = 1;
            }
            for (int m = 0; m < program.InputCount; m++) {
                code.Guard[m] = program.Guards[m];
            }
            for (int j = 0; j < program.Outputs.Count; j++) {
                code.Output[j] = program.Outputs[j];
            }
            int RegisterGuard(ref FusedCode c, int r) => r < 0 ? 0 : r < c.InputCount ? c.Guard[r] : c.InsGuard[r - c.InputCount];
            for (int k = 0; k < program.Instructions.Count; k++) {
                int g = RegisterGuard(ref code, code.A[k]) | RegisterGuard(ref code, code.B[k]) | RegisterGuard(ref code, code.C[k]);
                if (program.Instructions[k].IsConcat) {
                    g &= ~(3 << (2 * code.Concat[k]));
                }
                code.InsGuard[k] = g;
            }
            bool guardedEnd = false;
            for (int j = 0; j < program.Outputs.Count; j++) {
                guardedEnd |= RegisterGuard(ref code, program.Outputs[j]) != 0;
            }
            guardedEnd |= RegisterGuard(ref code, program.Row.Input) != 0 || RegisterGuard(ref code, program.Row.Scale) != 0 ||
                RegisterGuard(ref code, program.Row.Bias) != 0;
            if (guardedEnd) {
                for (int k = 0; k < program.Instructions.Count; k++) {
                    code.InsGuard[k] = 0;
                }
            }
            code.RowKind = (int)program.Row.Kind;
            code.RowInput = program.Row.Input;
            code.RowScale = program.Row.Scale;
            code.RowBias = program.Row.Bias;
            code.PrologueCount = program.PrologueCount;
            code.RowValue = program.ReductionRegister;
            // The registers the scale, the bias and the epilogue read, through the instructions: a register's operands
            // come before it.
            if (program.Row.Scale >= 0) {
                code.Need[program.Row.Scale] = 1;
            }
            if (program.Row.Bias >= 0) {
                code.Need[program.Row.Bias] = 1;
            }
            for (int r = program.ReductionRegister + 1; r < program.RegisterCount; r++) {
                code.Need[r] = 1;
            }
            for (int r = program.RegisterCount - 1; r >= program.InputCount; r--) {
                if (code.Need[r] == 0 || r == program.ReductionRegister) {
                    continue;
                }
                var ins = program.Instructions[r - program.InputCount];
                for (int o = 0; o < ins.Arity; o++) {
                    code.Need[ins.Operand(o)] = 1;
                }
            }
            return true;
        }

        /// <summary>Sets the modes of one launch from its mode string ("FBS/FR").</summary>
        public void SetModes(string modes) {
            for (int m = 0; m < InputCount; m++) {
                ReadMode[m] = modes[m] switch { 'F' => Full, 'S' => Scalar, _ => Strided };
            }
            for (int j = 0; j < OutputCount; j++) {
                OutputMode[j] = modes[InputCount + 1 + j] switch { 'F' => Full, 'R' => Row, _ => Strided };
            }
        }
    }

    /// <summary>
    /// Runs a fused program on the CPU without generated code: the fallback when no kernel was generated for a key,
    /// as in a player that runs a model nobody generated kernels for.
    /// </summary>
    /// <remarks>
    /// The interpreter works on blocks of <see cref="FusedInterpreterJob.Width"/> positions: each instruction runs
    /// over the whole block before the next one, so the dispatch on the operation costs once per block and the inner
    /// loops vectorize. The formulas are those of the generated CPU kernels. A row reduction runs one row per job
    /// iteration, with the passes of the generated row kernels.
    /// </remarks>
    internal static class FusedInterpreter {

        public static JobHandle Schedule(in FusedCode code, in FusedArgs args, JobHandle dependency) {
            var job = new FusedInterpreterJob { a = args, code = code };
            if (FusedInterpreterJob.ShortRows(code, args)) {
                int rows = FusedInterpreterJob.RowsPerIteration(args);
                return job.Schedule((args.Rows + rows - 1) / rows, 1, dependency);
            }
            if (code.RowKind != (int)FusedReduction.None) {
                return job.Schedule(args.Rows, max(1, FusedArgs.Block / max(1, args.RowLength)), dependency);
            }
            if (FusedInterpreterJob.UseTiles(args)) {
                return job.Schedule(args.Tiles, 1, dependency);
            }
            return job.Schedule(args.Blocks, 1, dependency);
        }
    }

    [BurstCompile(OptimizeFor = OptimizeFor.Performance, FloatMode = FloatMode.Default, FloatPrecision = FloatPrecision.Standard)]
    internal unsafe struct FusedInterpreterJob : IJobParallelFor {

        /// <summary>The positions of one block of the interpreter.</summary>
        public const int Width = 256;

        /// <summary>The longest row kept in memory between the passes of a row reduction.</summary>
        private const int RowCache = 4096;

        public FusedArgs a;
        public FusedCode code;

        public void Execute(int index) {
            int registers = code.InputCount + code.InstructionCount;
            var regs = (float*)UnsafeUtility.Malloc(registers * Width * sizeof(float), 16, Allocator.Persistent);
            int* q = stackalloc int[(FusedProgram.MaxConcats + FusedProgram.MaxLookups) * Width + FusedProgram.MaxConcats];
            int* off = stackalloc int[Width];
            if (ShortRows(code, a)) {
                ShortRows(index, regs, q, off);
            } else if (code.RowKind == (int)FusedReduction.None && UseTiles(a)) {
                Tile(index, regs, q, off);
            } else if (code.RowKind == (int)FusedReduction.None) {
                int start = index * FusedArgs.Block;
                int end = min(start + FusedArgs.Block, a.Length);
                for (int s = start; s < end; s += Width) {
                    int n = min(Width, end - s);
                    Evaluate(s, n, regs, q, off, 0, code.InstructionCount);
                    Write(s, n, regs, off, false);
                }
            } else {
                Row(index, regs, q, off);
            }
            UnsafeUtility.Free(regs, Allocator.Persistent);
        }

        /// <summary>
        /// Whether a launch runs by tiles: when it is tiled and its innermost axis fills a block. With a shorter axis,
        /// each row of a tile would be a block of a few positions, and the cost per block would dominate.
        /// </summary>
        public static bool UseTiles(in FusedArgs args) => args.TileAxis >= 0 && args.Rank > 0 && args.Dims[args.Rank - 1] >= Width;

        /// <summary>
        /// One tile of <see cref="FusedArgs.Tile"/> x <see cref="FusedArgs.Tile"/> positions over the innermost axis
        /// and <see cref="FusedArgs.TileAxis"/>, as the generated tiled kernels walk it: each row of the tile is a run
        /// of positions along the innermost axis, and a read that is contiguous along the tile axis (a transpose)
        /// finds the next row's values in the cache lines of the row before.
        /// </summary>
        private void Tile(int index, float* regs, int* q, int* off) {
            int last = a.Rank - 1, tb = a.TileAxis;
            int dA = a.Dims[last], dB = a.Dims[tb];
            int tilesA = (dA + FusedArgs.Tile - 1) / FusedArgs.Tile, tilesB = (dB + FusedArgs.Tile - 1) / FusedArgs.Tile;
            int rest = index;
            int xA0, xB0;
            if (a.TileOrder != 0) {
                xB0 = rest % tilesB * FusedArgs.Tile;
                rest /= tilesB;
                xA0 = rest % tilesA * FusedArgs.Tile;
                rest /= tilesA;
            } else {
                xA0 = rest % tilesA * FusedArgs.Tile;
                rest /= tilesA;
                xB0 = rest % tilesB * FusedArgs.Tile;
                rest /= tilesB;
            }
            int nA = min(FusedArgs.Tile, dA - xA0), nB = min(FusedArgs.Tile, dB - xB0);
            int i0 = 0, cB = 0, c = 1;
            for (int ax = last; ax >= 0; ax--) {
                int d = a.Dims[ax];
                int x;
                if (ax == last) {
                    x = xA0;
                } else if (ax == tb) {
                    x = xB0;
                    cB = c;
                } else {
                    x = rest % d;
                    rest /= d;
                }
                i0 += x * c;
                c *= d;
            }
            for (int b = 0; b < nB; b++) {
                int ib = i0 + b * cB;
                for (int t = 0; t < nA; t += Width) {
                    int n = min(Width, nA - t);
                    Evaluate(ib + t, n, regs, q, off, 0, code.InstructionCount);
                    Write(ib + t, n, regs, off, false);
                }
            }
        }

        /// <summary>
        /// The offset of form <paramref name="slot"/> at position s when positions s to s + n - 1 lie in one run of the
        /// innermost axis and the form steps by 1 along it, so they are n consecutive values; otherwise -1.
        /// </summary>
        private int ContiguousRun(int slot, int s, int n) {
            int rank = a.Rank;
            if (rank == 0 || a.Strides[slot * FusedArgs.MaxRank + rank - 1] != 1 || s % a.Dims[rank - 1] + n > a.Dims[rank - 1]) {
                return -1;
            }
            return a.Offset(slot, s);
        }

        /// <summary>
        /// Whether form <paramref name="slot"/> steps by 1 along an innermost axis of at least 16 values, so that
        /// <see cref="CopyRuns"/> beats a copy per value.
        /// </summary>
        private bool UnitInner(int slot) => a.Rank > 0 && a.Dims[a.Rank - 1] >= 16 && a.Strides[slot * FusedArgs.MaxRank + a.Rank - 1] == 1;

        /// <summary>
        /// Copies positions s to s + n - 1 between the block <paramref name="block"/> and memory at
        /// <paramref name="off"/>, one copy per run of the innermost axis, for a form that steps by 1 along it: a block
        /// that spans several runs (heads of 64 values in a block of 256) needs no copy per value.
        /// </summary>
        private void CopyRuns(int s, int n, int* off, float* memory, float* block, bool read) {
            int inner = a.Dims[a.Rank - 1];
            for (int j = 0; j < n;) {
                int len = min(inner - (s + j) % inner, n - j);
                if (read) {
                    UnsafeUtility.MemCpy(block + j, memory + off[j], len * sizeof(float));
                } else {
                    UnsafeUtility.MemCpy(memory + off[j], block + j, len * sizeof(float));
                }
                j += len;
            }
        }

        /// <summary>The offsets of form <paramref name="slot"/> at positions s to s + n - 1, stepping along the innermost axis.</summary>
        private void Offsets(int slot, int s, int n, int* dst) {
            int rank = a.Rank;
            if (rank == 0) {
                for (int j = 0; j < n; j++) {
                    dst[j] = a.Base[slot];
                }
                return;
            }
            int inner = a.Dims[rank - 1];
            int step = a.Strides[slot * FusedArgs.MaxRank + rank - 1];
            int o = a.Offset(slot, s);
            int x = s % inner;
            if (x + n <= inner) {
                for (int j = 0; j < n; j++) {
                    dst[j] = o + j * step;
                }
                return;
            }
            // Across runs of the innermost axis: the coordinates of the outer axes step with a carry, without the
            // divisions of a.Offset at each run (a box downsample's runs are 4 values long).
            var c = new Coordinates();
            int rest = s / inner;
            for (int axis = rank - 2; axis >= 0; axis--) {
                int d = a.Dims[axis];
                c.X[axis] = rest % d;
                rest /= d;
            }
            int baseIndex = slot * FusedArgs.MaxRank;
            for (int j = 0; j < n; j++) {
                dst[j] = o;
                o += step;
                if (++x == inner) {
                    x = 0;
                    o -= step * inner;
                    for (int axis = rank - 2; axis >= 0; axis--) {
                        int stride = a.Strides[baseIndex + axis];
                        o += stride;
                        if (++c.X[axis] < a.Dims[axis]) {
                            break;
                        }
                        c.X[axis] = 0;
                        o -= stride * a.Dims[axis];
                    }
                }
            }
        }

        /// <summary>The coordinates of a position on the axes, for <see cref="Offsets"/>.</summary>
        private struct Coordinates {
            public fixed int X[FusedArgs.MaxRank];
        }

        /// <summary>The positions of Concat <paramref name="c"/> where its input <paramref name="b"/> is: from lo to hi - 1.</summary>
        private void Range(int c, int b, out int lo, out int hi) {
            int split1 = a.Splits[2 * c], split2 = a.Splits[2 * c + 1];
            lo = b == 0 ? int.MinValue : b == 1 ? split1 : split2;
            hi = b == 0 ? split1 : b == 1 && code.ConcatArity[c] == 3 ? split2 : int.MaxValue;
        }

        /// <summary>
        /// Where the branch of each Concat is kept after its positions in <paramref name="q"/>: the input of Concat c
        /// that every position of the block reads, or -1 when the block crosses a split.
        /// </summary>
        private static int* Branches(int* q) => q + (FusedProgram.MaxConcats + FusedProgram.MaxLookups) * Width;

        /// <summary>
        /// The input of Concat <paramref name="c"/> that all positions s to s + n - 1 read, or -1. Within one run of
        /// the innermost axis the Concat position moves by a fixed step, so the two ends decide it.
        /// </summary>
        private int Branch(int c, int s, int n) {
            int rank = a.Rank;
            int slot = FusedIndexing.ConcatSlot + c;
            int q0, q1;
            if (rank == 0) {
                q0 = q1 = a.Base[slot];
            } else {
                int inner = a.Dims[rank - 1];
                if (s % inner + n > inner) {
                    return -1;
                }
                q0 = a.Offset(slot, s);
                q1 = q0 + (n - 1) * a.Strides[slot * FusedArgs.MaxRank + rank - 1];
            }
            int split1 = a.Splits[2 * c], split2 = a.Splits[2 * c + 1];
            int arity = code.ConcatArity[c];
            int b0 = q0 < split1 ? 0 : arity == 2 || q0 < split2 ? 1 : 2;
            int b1 = q1 < split1 ? 0 : arity == 2 || q1 < split2 ? 1 : 2;
            return b0 == b1 ? b0 : -1;
        }

        /// <summary>Computes the reads and instructions <paramref name="from"/> to <paramref name="to"/> - 1 at positions s to s + n - 1.</summary>
        private void Evaluate(int s, int n, float* regs, int* q, int* off, int from, int to, bool neededOnly = false) {
            bool* inside = stackalloc bool[Width];
            int* branches = Branches(q);
            for (int c = 0; c < code.ConcatCount; c++) {
                branches[c] = Branch(c, s, n);
                if (branches[c] < 0) {
                    Offsets(FusedIndexing.ConcatSlot + c, s, n, q + c * Width);
                }
            }
            // The table value of each lookup, after the Concat positions.
            int* values = q + FusedProgram.MaxConcats * Width;
            for (int l = 0; l < code.LookupCount; l++) {
                int* v = values + l * Width;
                Offsets(FusedIndexing.LookupSlot + l, s, n, v);
                int* table = (int*)a.Tables[l];
                int dim = a.TableDim[l];
                for (int j = 0; j < n; j++) {
                    int value = table[v[j]];
                    v[j] = value < 0 ? value + dim : value;
                }
            }
            for (int m = 0; m < code.InputCount; m++) {
                if (neededOnly && code.Need[m] == 0) {
                    continue;
                }
                float* d = regs + m * Width;
                float* x = (float*)a.Ptr[m];
                int g = code.Guard[m];
                byte mode = code.ReadMode[m];
                // A guarded read: where the block lies wholly inside (or outside) its Concat inputs, it reads as an
                // unguarded one (or is zero).
                int inCount = n;
                // Concats the block lies wholly in decide the read alone.
                bool mixed = false;
                for (int c = 0; c < code.ConcatCount && inCount > 0; c++) {
                    int b = FusedProgram.GuardBranch(g, c);
                    if (b >= 0) {
                        if (branches[c] < 0) {
                            mixed = true;
                        } else if (branches[c] != b) {
                            inCount = 0;
                        }
                    }
                }
                if (mixed && inCount > 0) {
                    for (int j = 0; j < n; j++) {
                        inside[j] = true;
                    }
                    for (int c = 0; c < code.ConcatCount; c++) {
                        int b = FusedProgram.GuardBranch(g, c);
                        if (b < 0 || branches[c] >= 0) {
                            continue; // a Concat the block lies wholly in: the branch matched above
                        }
                        int* qc = q + c * Width;
                        Range(c, b, out int lo, out int hi);
                        for (int j = 0; j < n; j++) {
                            inside[j] &= qc[j] >= lo && qc[j] < hi;
                        }
                    }
                    inCount = 0;
                    for (int j = 0; j < n; j++) {
                        inCount += inside[j] ? 1 : 0;
                    }
                }
                if (inCount == 0) {
                    UnsafeUtility.MemClear(d, n * sizeof(float));
                    continue;
                }
                int run = mode == FusedCode.Strided && code.Looked[m] == 0 ? ContiguousRun(m, s, n) : -1;
                if (mode == FusedCode.Strided && run < 0) {
                    Offsets(m, s, n, off);
                    for (int t = 0; t < code.TermCount; t++) {
                        if (code.TermRead[t] != m) {
                            continue;
                        }
                        int stride = a.TermStride[t];
                        int* v = values + code.TermLookup[t] * Width;
                        for (int j = 0; j < n; j++) {
                            off[j] += stride * v[j];
                        }
                    }
                }
                if (inCount == n) {
                    if (mode == FusedCode.Full) {
                        UnsafeUtility.MemCpy(d, x + s, n * sizeof(float));
                    } else if (run >= 0) {
                        UnsafeUtility.MemCpy(d, x + run, n * sizeof(float));
                    } else if (mode == FusedCode.Scalar) {
                        float v = x[a.Base[m]];
                        for (int j = 0; j < n; j++) {
                            d[j] = v;
                        }
                    } else if (code.Looked[m] == 0 && UnitInner(m)) {
                        CopyRuns(s, n, off, x, d, true);
                    } else {
                        for (int j = 0; j < n; j++) {
                            d[j] = x[off[j]];
                        }
                    }
                } else {
                    for (int j = 0; j < n; j++) {
                        if (!inside[j]) {
                            d[j] = 0;
                        } else {
                            d[j] = mode switch { FusedCode.Full => x[s + j], FusedCode.Scalar => x[a.Base[m]], _ => run >= 0 ? x[run + j] : x[off[j]] };
                        }
                    }
                }
            }
            RunInstructions(from, to, regs, q, n, neededOnly);
        }

        private void RunInstructions(int from, int to, float* regs, int* q, int n, bool neededOnly) {
            int* branches = Branches(q);
            for (int k = from; k < to; k++) {
                if (neededOnly && code.Need[code.InputCount + k] == 0 || Skipped(code.InsGuard[k], branches)) {
                    continue;
                }
                Run(k, regs, q, n);
            }
        }

        /// <summary>Whether a value with guard <paramref name="g"/> belongs to a Concat input that the block does not read.</summary>
        private bool Skipped(int g, int* branches) {
            if (g == 0) {
                return false;
            }
            for (int c = 0; c < code.ConcatCount; c++) {
                int b = FusedProgram.GuardBranch(g, c);
                if (b >= 0 && branches[c] >= 0 && branches[c] != b) {
                    return true;
                }
            }
            return false;
        }

        /// <summary>
        /// Writes the outputs other than a row reduction's result at positions s to s + n - 1: those before the
        /// normalized values, or with <paramref name="epilogue"/> those from them on.
        /// </summary>
        private void Write(int s, int n, float* regs, int* off, bool epilogue) {
            for (int j = 0; j < code.OutputCount; j++) {
                byte mode = code.OutputMode[j];
                if (mode == FusedCode.Row || code.Output[j] >= code.RowValue != epilogue) {
                    continue;
                }
                float* v = regs + code.Output[j] * Width;
                float* y = (float*)a.Ptr[FusedArgs.MaxInputs + j];
                int run = mode == FusedCode.Strided ? ContiguousRun(FusedIndexing.OutputSlot + j, s, n) : -1;
                if (mode == FusedCode.Full) {
                    UnsafeUtility.MemCpy(y + s, v, n * sizeof(float));
                } else if (run >= 0) {
                    UnsafeUtility.MemCpy(y + run, v, n * sizeof(float));
                } else {
                    Offsets(FusedIndexing.OutputSlot + j, s, n, off);
                    if (UnitInner(FusedIndexing.OutputSlot + j)) {
                        CopyRuns(s, n, off, y, v, false);
                    } else {
                        for (int t = 0; t < n; t++) {
                            y[off[t]] = v[t];
                        }
                    }
                }
            }
        }

        private int RowOutput() {
            for (int j = 0; j < code.OutputCount; j++) {
                if (code.OutputMode[j] == FusedCode.Row) {
                    return j;
                }
            }
            return -1;
        }

        /// <summary>One row of a row reduction: the passes of the generated row kernels.</summary>
        /// <summary>
        /// Whether a launch reduces short rows (ReduceSum, ReduceMean, ReduceMax, ReduceMin over up to
        /// <see cref="FusedProgram.ShortRow"/> values, a box downsample) a block of rows at a time: one row per job
        /// iteration would cost more than the row.
        /// </summary>
        public static bool ShortRows(in FusedCode code, in FusedArgs args) =>
            args.RowLength > 0 && args.RowLength <= FusedProgram.ShortRow && (FusedReduction)code.RowKind is
                FusedReduction.Sum or FusedReduction.Mean or FusedReduction.Max or FusedReduction.Min;

        /// <summary>The short rows of one job iteration: about <see cref="FusedArgs.Block"/> values.</summary>
        public static int RowsPerIteration(in FusedArgs args) => max(1, FusedArgs.Block / args.RowLength);

        /// <summary>
        /// The short rows of iteration <paramref name="index"/>: blocks of whole rows, up to <see cref="Width"/>
        /// positions each, evaluated as one block of positions; then each row's values are reduced from the register.
        /// </summary>
        private void ShortRows(int index, float* regs, int* q, int* off) {
            int len = a.RowLength;
            int perBlock = max(1, Width / len);
            int r0 = index * RowsPerIteration(a);
            int r1 = min(r0 + RowsPerIteration(a), a.Rows);
            var kind = (FusedReduction)code.RowKind;
            float* y = (float*)a.Ptr[FusedArgs.MaxInputs + RowOutput()];
            if (DirectRows(r0, r1, y)) {
                return;
            }
            float* xv = regs + code.RowInput * Width;
            for (int r = r0; r < r1; r += perBlock) {
                int rows = min(perBlock, r1 - r);
                int s = r * len;
                Evaluate(s, rows * len, regs, q, off, 0, code.PrologueCount);
                Write(s, rows * len, regs, off, false);
                for (int i = 0; i < rows; i++) {
                    float* v = xv + i * len;
                    float acc = v[0];
                    switch (kind) {
                        case FusedReduction.Max:
                            for (int j = 1; j < len; j++) {
                                acc = max(acc, v[j]);
                            }
                            break;
                        case FusedReduction.Min:
                            for (int j = 1; j < len; j++) {
                                acc = min(acc, v[j]);
                            }
                            break;
                        default:
                            for (int j = 1; j < len; j++) {
                                acc += v[j];
                            }
                            if (kind == FusedReduction.Mean) {
                                acc /= len;
                            }
                            break;
                    }
                    y[r + i] = acc;
                }
            }
        }

        /// <summary>
        /// Short rows that reduce one input directly (a box downsample: no instruction before the reduction, no other
        /// output, no Concat or Gather on the read), rows r0 to r1 - 1; false when the launch is not of that kind.
        /// The reduced axes are the innermost axes and their sizes multiply to the row length, so a value's offset is
        /// its row's base plus an offset that is the same in every row: those are computed once, and the row base
        /// steps with a carry over the kept axes. Each row is then a sum of loads, without the blocks of the general
        /// path.
        /// </summary>
        private bool DirectRows(int r0, int r1, float* y) {
            int m = code.RowInput;
            if (m >= code.InputCount || code.PrologueCount != 0 || code.OutputCount != 1 || code.Guard[m] != 0 ||
                code.Looked[m] != 0 || code.ReadMode[m] == FusedCode.Scalar) {
                return false;
            }
            int len = a.RowLength, rank = a.Rank;
            // The kept axes are 0 to k - 1: the axes after them multiply to the row length.
            int k = rank, product = 1;
            while (k > 0 && product < len) {
                product *= a.Dims[--k];
            }
            if (product != len) {
                return false;
            }
            bool full = code.ReadMode[m] == FusedCode.Full;
            int* rel = stackalloc int[FusedProgram.ShortRow];
            int origin = full ? 0 : a.Offset(m, 0);
            for (int j = 0; j < len; j++) {
                rel[j] = full ? j : a.Offset(m, j) - origin;
            }
            var c = new Coordinates();
            int rest = r0;
            for (int axis = k - 1; axis >= 0; axis--) {
                int d = a.Dims[axis];
                c.X[axis] = rest % d;
                rest /= d;
            }
            int baseIndex = m * FusedArgs.MaxRank;
            int rowBase = full ? r0 * len : a.Offset(m, r0 * len);
            float* x = (float*)a.Ptr[m];
            var kind = (FusedReduction)code.RowKind;
            for (int r = r0; r < r1; r++) {
                float* p = x + rowBase;
                float acc = p[rel[0]];
                switch (kind) {
                    case FusedReduction.Max:
                        for (int j = 1; j < len; j++) {
                            acc = max(acc, p[rel[j]]);
                        }
                        break;
                    case FusedReduction.Min:
                        for (int j = 1; j < len; j++) {
                            acc = min(acc, p[rel[j]]);
                        }
                        break;
                    default:
                        for (int j = 1; j < len; j++) {
                            acc += p[rel[j]];
                        }
                        break;
                }
                y[r] = kind == FusedReduction.Mean ? acc / len : acc;
                // The next row's base.
                if (full) {
                    rowBase += len;
                    continue;
                }
                for (int axis = k - 1; axis >= 0; axis--) {
                    int stride = a.Strides[baseIndex + axis];
                    rowBase += stride;
                    if (++c.X[axis] < a.Dims[axis]) {
                        break;
                    }
                    c.X[axis] = 0;
                    rowBase -= stride * a.Dims[axis];
                }
            }
            return true;
        }

        private void Row(int row, float* regs, int* q, int* off) {
            int len = a.RowLength;
            int start = row * len;
            float n = len;
            var kind = (FusedReduction)code.RowKind;
            int jr = RowOutput(); // none when an epilogue reads the normalized values
            float* y = jr >= 0 ? (float*)a.Ptr[FusedArgs.MaxInputs + jr] : null;
            float* xv = regs + code.RowInput * Width;
            bool cached = len <= RowCache;
            float* cache = stackalloc float[RowCache];

            // The first pass: the values, the other outputs, the cache, the statistics.
            float acc = kind switch {
                FusedReduction.Softmax or FusedReduction.LogSoftmax or FusedReduction.Max => float.NegativeInfinity,
                FusedReduction.Min => float.PositiveInfinity,
                _ => 0f,
            };
            float acc2 = 0f;
            for (int c0 = 0; c0 < len; c0 += Width) {
                int w = min(Width, len - c0);
                Evaluate(start + c0, w, regs, q, off, 0, code.PrologueCount);
                Write(start + c0, w, regs, off, false);
                if (cached) {
                    UnsafeUtility.MemCpy(cache + c0, xv, w * sizeof(float));
                } else {
                    Stats(kind, xv, w, ref acc, ref acc2);
                }
            }
            if (cached) {
                Stats(kind, cache, len, ref acc, ref acc2);
            }

            switch (kind) {
                case FusedReduction.Sum:
                case FusedReduction.Max:
                case FusedReduction.Min:
                    y[row] = acc;
                    return;
                case FusedReduction.Mean:
                    y[row] = acc / n;
                    return;
            }

            // The statistics of the row.
            float mean = 0f, den = 1f, m = acc, sum = 0f, l = 0f;
            switch (kind) {
                case FusedReduction.RMSNorm:
                    den = sqrt(acc / n + a.Epsilon);
                    break;
                case FusedReduction.InstanceNorm:
                case FusedReduction.LayerNorm:
                    mean = acc / n;
                    den = sqrt(acc2 / n - mean * mean + a.Epsilon);
                    break;
                case FusedReduction.Softmax:
                case FusedReduction.LogSoftmax:
                    if (cached) {
                        if (kind == FusedReduction.Softmax) {
                            sum = ExpSum(cache, len, m); // the cache now holds exp(x - max)
                        } else {
                            for (int j = 0; j < len; j++) {
                                sum += exp(cache[j] - m);
                            }
                        }
                    } else {
                        for (int c0 = 0; c0 < len; c0 += Width) {
                            int w = min(Width, len - c0);
                            Evaluate(start + c0, w, regs, q, off, 0, code.PrologueCount);
                            for (int j = 0; j < w; j++) {
                                sum += exp(xv[j] - m);
                            }
                        }
                    }
                    l = m + log(sum);
                    break;
            }

            // The last pass: the normalized values, then the epilogue.
            bool epilogue = code.PrologueCount < code.InstructionCount;
            float* scale = code.RowScale >= 0 ? regs + code.RowScale * Width : null;
            float* bias = code.RowBias >= 0 ? regs + code.RowBias * Width : null;
            float* d = epilogue ? regs + code.RowValue * Width : null;
            for (int c0 = 0; c0 < len; c0 += Width) {
                int w = min(Width, len - c0);
                Evaluate(start + c0, w, regs, q, off, 0, code.PrologueCount, neededOnly: cached);
                float* v = cached ? cache + c0 : xv;
                float* o = epilogue ? d : y + start + c0;
                switch (kind) {
                    case FusedReduction.RMSNorm:
                        for (int j = 0; j < w; j++) {
                            o[j] = scale[j] * (v[j] / den);
                        }
                        break;
                    case FusedReduction.InstanceNorm:
                    case FusedReduction.LayerNorm:
                        for (int j = 0; j < w; j++) {
                            o[j] = scale[j] * ((v[j] - mean) / den) + bias[j];
                        }
                        break;
                    case FusedReduction.Softmax:
                        if (cached) {
                            for (int j = 0; j < w; j++) {
                                o[j] = v[j] / sum;
                            }
                        } else {
                            for (int j = 0; j < w; j++) {
                                o[j] = exp(v[j] - m) / sum;
                            }
                        }
                        break;
                    case FusedReduction.LogSoftmax:
                        for (int j = 0; j < w; j++) {
                            o[j] = v[j] - l;
                        }
                        break;
                }
                if (epilogue) {
                    RunInstructions(code.PrologueCount + 1, code.InstructionCount, regs, q, w, false);
                    Write(start + c0, w, regs, off, true);
                }
            }
        }

        /// <summary>Adds the statistics of <paramref name="n"/> values to the reduction's state, four values at a time.</summary>
        private static void Stats(FusedReduction kind, float* p, int n, ref float acc, ref float acc2) {
            float4 s1 = 0, s2 = 0, mx = float.NegativeInfinity, mn = float.PositiveInfinity;
            int j = 0;
            for (; j + 4 <= n; j += 4) {
                float4 v = *(float4*)(p + j);
                s1 += v;
                s2 += v * v;
                mx = max(mx, v);
                mn = min(mn, v);
            }
            float t1 = s1.x + s1.y + s1.z + s1.w, t2 = s2.x + s2.y + s2.z + s2.w, tm = cmax(mx), tn = cmin(mn);
            for (; j < n; j++) {
                t1 += p[j];
                t2 += p[j] * p[j];
                tm = max(tm, p[j]);
                tn = min(tn, p[j]);
            }
            switch (kind) {
                case FusedReduction.Softmax or FusedReduction.LogSoftmax or FusedReduction.Max: acc = max(acc, tm); break;
                case FusedReduction.Min: acc = min(acc, tn); break;
                case FusedReduction.RMSNorm: acc += t2; break;
                case FusedReduction.InstanceNorm:
                case FusedReduction.LayerNorm: acc += t1; acc2 += t2; break;
                default: acc += t1; break;
            }
        }

        /// <summary>Replaces each value v with exp(v - m), four at a time, and returns their sum.</summary>
        private static float ExpSum(float* p, int n, float m) {
            float4 acc = 0;
            int j = 0;
            for (; j + 4 <= n; j += 4) {
                float4 v = exp(*(float4*)(p + j) - m);
                *(float4*)(p + j) = v;
                acc += v;
            }
            float s = acc.x + acc.y + acc.z + acc.w;
            for (; j < n; j++) {
                float v = exp(p[j] - m);
                p[j] = v;
                s += v;
            }
            return s;
        }

        /// <summary>Instruction <paramref name="k"/> over the n positions of the block.</summary>
        private void Run(int k, float* regs, int* q, int n) {
            var op = (FusedOp)code.Op[k];
            float* d = regs + (code.InputCount + k) * Width;
            float* x = code.A[k] >= 0 ? regs + code.A[k] * Width : null;
            float* y = code.B[k] >= 0 ? regs + code.B[k] * Width : null;
            float* z = code.C[k] >= 0 ? regs + code.C[k] * Width : null;
            float p0 = code.P0[k], p1 = code.P1[k];
            int j;
            switch (op) {
                case FusedOp.Const: for (j = 0; j < n; j++) d[j] = p0; break;
                case FusedOp.RowValue: break; // the last pass of the row writes it
                case FusedOp.Add: for (j = 0; j < n; j++) d[j] = x[j] + y[j]; break;
                case FusedOp.Sub: for (j = 0; j < n; j++) d[j] = x[j] - y[j]; break;
                case FusedOp.Mul: for (j = 0; j < n; j++) d[j] = x[j] * y[j]; break;
                case FusedOp.Div: for (j = 0; j < n; j++) d[j] = x[j] / y[j]; break;
                case FusedOp.Pow: for (j = 0; j < n; j++) d[j] = pow(x[j], y[j]); break;
                case FusedOp.Min: for (j = 0; j < n; j++) d[j] = min(x[j], y[j]); break;
                case FusedOp.Max: for (j = 0; j < n; j++) d[j] = max(x[j], y[j]); break;
                // Inference Engine's CPU job: select(x * slope, x, x >= 0).
                case FusedOp.PRelu: for (j = 0; j < n; j++) d[j] = x[j] >= 0.0f ? x[j] : x[j] * y[j]; break;
                case FusedOp.Neg: for (j = 0; j < n; j++) d[j] = -x[j]; break;
                case FusedOp.Abs: for (j = 0; j < n; j++) d[j] = abs(x[j]); break;
                case FusedOp.Square: for (j = 0; j < n; j++) d[j] = x[j] * x[j]; break;
                case FusedOp.Sqrt: for (j = 0; j < n; j++) d[j] = sqrt(x[j]); break;
                case FusedOp.Rsqrt: for (j = 0; j < n; j++) d[j] = rsqrt(x[j]); break;
                case FusedOp.Exp: for (j = 0; j < n; j++) d[j] = exp(x[j]); break;
                case FusedOp.Log: for (j = 0; j < n; j++) d[j] = log(x[j]); break;
                case FusedOp.Reciprocal: for (j = 0; j < n; j++) d[j] = 1.0f / x[j]; break;
                case FusedOp.Relu: for (j = 0; j < n; j++) d[j] = 0.5f * (x[j] + abs(x[j])); break;
                case FusedOp.Relu6: for (j = 0; j < n; j++) d[j] = 0.5f * (-abs(x[j] - 6.0f) + abs(x[j]) + 6.0f); break;
                case FusedOp.LeakyRelu: {
                    float u = 0.5f * (1f + p0), v = 0.5f * (1f - p0);
                    for (j = 0; j < n; j++) d[j] = u * x[j] + v * abs(x[j]);
                    break;
                }
                case FusedOp.Elu: for (j = 0; j < n; j++) d[j] = x[j] <= 0.0f ? p0 * (exp(x[j]) - 1.0f) : x[j]; break;
                case FusedOp.Selu: for (j = 0; j < n; j++) d[j] = x[j] <= 0.0f ? p1 * (p0 * exp(x[j]) - p0) : p1 * x[j]; break;
                case FusedOp.Celu: for (j = 0; j < n; j++) d[j] = max(0.0f, x[j]) + min(0.0f, p0 * (exp(x[j] / p0) - 1.0f)); break;
                case FusedOp.Sigmoid: for (j = 0; j < n; j++) d[j] = 1.0f / (1.0f + exp(-x[j])); break;
                case FusedOp.Tanh: for (j = 0; j < n; j++) d[j] = tanh(clamp(x[j], -16.0f, 16.0f)); break;
                case FusedOp.Swish: for (j = 0; j < n; j++) d[j] = x[j] / (1.0f + exp(-(p0 * x[j]))); break;
                case FusedOp.Gelu: for (j = 0; j < n; j++) d[j] = Gelu(x[j]); break;
                case FusedOp.GeluFast:
                    for (j = 0; j < n; j++) {
                        float v = x[j];
                        d[j] = (v * 0.5f) * (tanh(clamp((v + (pow(v, 3.0f) * 0.044714998453855515f)) * 0.7978845834732056f, -16.0f, 16.0f)) + 1);
                    }
                    break;
                case FusedOp.Erf: for (j = 0; j < n; j++) d[j] = Erf(x[j]); break;
                case FusedOp.Softplus: for (j = 0; j < n; j++) d[j] = log(1 + exp(-abs(x[j]))) + max(x[j], 0); break;
                case FusedOp.Softsign: for (j = 0; j < n; j++) d[j] = x[j] / (1.0f + abs(x[j])); break;
                case FusedOp.HardSigmoid: for (j = 0; j < n; j++) d[j] = max(0.0f, min(1.0f, p0 * x[j] + p1)); break;
                case FusedOp.HardSwish: for (j = 0; j < n; j++) d[j] = x[j] * max(0, min(1, 0.16666667f * x[j] + 0.5f)); break;
                case FusedOp.Mish: for (j = 0; j < n; j++) d[j] = x[j] * tanh(log(1 + exp(x[j]))); break;
                case FusedOp.Sin: for (j = 0; j < n; j++) d[j] = sin(x[j]); break;
                case FusedOp.Cos: for (j = 0; j < n; j++) d[j] = cos(x[j]); break;
                case FusedOp.Floor: for (j = 0; j < n; j++) d[j] = floor(x[j]); break;
                case FusedOp.Ceil: for (j = 0; j < n; j++) d[j] = ceil(x[j]); break;
                case FusedOp.Round: for (j = 0; j < n; j++) d[j] = round(x[j]); break;
                case FusedOp.Sign: for (j = 0; j < n; j++) d[j] = sign(x[j]); break;
                case FusedOp.ScalarMad: for (j = 0; j < n; j++) d[j] = p0 * x[j] + p1; break;
                case FusedOp.HardTanh: for (j = 0; j < n; j++) d[j] = min(p1, max(x[j], p0)); break;
                case FusedOp.Clip: for (j = 0; j < n; j++) d[j] = min(max(x[j], y[j]), z[j]); break;
                case FusedOp.Concat2:
                case FusedOp.Concat3: {
                    int c = code.Concat[k];
                    int branch = Branches(q)[c];
                    if (branch >= 0) {
                        UnsafeUtility.MemCpy(d, branch == 0 ? x : branch == 1 ? y : z, n * sizeof(float));
                        break;
                    }
                    int* qc = q + c * Width;
                    int split1 = a.Splits[2 * c], split2 = a.Splits[2 * c + 1];
                    if (op == FusedOp.Concat2) {
                        for (j = 0; j < n; j++) d[j] = qc[j] < split1 ? x[j] : y[j];
                    } else {
                        for (j = 0; j < n; j++) d[j] = qc[j] < split1 ? x[j] : (qc[j] < split2 ? y[j] : z[j]);
                    }
                    break;
                }
            }
        }

        // Inference Engine's Erf and Gelu (PointwiseUnary), as in the generated kernels.
        private static float Erf(float v) {
            float x = abs(v);
            float p = 0.3275911f;
            float a1 = 0.254829592f; float a2 = -0.284496736f; float a3 = 1.421413741f;
            float a4 = -1.453152027f; float a5 = 1.061405429f;
            float t = 1.0f / (1.0f + p * x);
            float t2 = t * t;
            float t3 = t2 * t;
            float t4 = t3 * t;
            float t5 = t4 * t;
            return sign(v) * (1 - (a1 * t + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5) * exp(-x * x));
        }

        private static float Gelu(float v) {
            return (Erf(v / sqrt(2)) + 1) * v * 0.5f;
        }
    }
}
