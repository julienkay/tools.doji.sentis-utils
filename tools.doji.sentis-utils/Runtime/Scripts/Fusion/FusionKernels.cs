using System;
using System.Collections.Generic;
using Unity.Jobs;

namespace Doji.AI.Fusion {

    /// <summary>
    /// The arguments of a generated CPU kernel of a fused group: the buffers, the number of values, and the offsets
    /// of the reads, the outputs and the Concat positions.
    /// </summary>
    /// <remarks>
    /// Generated code reads it; do not fill it by hand. A form is a base plus strides over <see cref="Dims"/>: forms 0
    /// to 15 are the reads in register order, 16 to 23 the outputs, 24 to 27 the positions along the axis of each
    /// Concat. A full read or output (one value per output value, in order) uses value i; the others use
    /// <see cref="Offset"/>.
    /// </remarks>
    public unsafe struct FusedArgs {

        /// <summary>The most reads a kernel binds.</summary>
        public const int MaxInputs = 16;

        /// <summary>The most outputs a kernel writes.</summary>
        public const int MaxOutputs = 8;

        /// <summary>The most axes of the collapsed shape.</summary>
        public const int MaxRank = 8;

        /// <summary>The number of forms: reads, outputs, Concat positions and lookup positions.</summary>
        public const int Forms = MaxInputs + MaxOutputs + FusedProgram.MaxConcats + FusedProgram.MaxLookups;

        /// <summary>The values that one job iteration computes.</summary>
        public const int Block = 4096;

        /// <summary>The address of each buffer: reads at 0 to 15, outputs at 16 to 23.</summary>
        public fixed long Ptr[MaxInputs + MaxOutputs];

        /// <summary>The number of output values.</summary>
        public int Length;

        /// <summary>The number of axes of <see cref="Dims"/>.</summary>
        public int Rank;

        /// <summary>The collapsed output shape, outermost axis first.</summary>
        public fixed int Dims[MaxRank];

        /// <summary>The stride of each form along each axis of <see cref="Dims"/>: 0 where it broadcasts.</summary>
        public fixed int Strides[Forms * MaxRank];

        /// <summary>The base offset of each form.</summary>
        public fixed int Base[Forms];

        /// <summary>Where inputs 1 and 2 of each Concat start along its axis.</summary>
        public fixed int Splits[2 * FusedProgram.MaxConcats];

        /// <summary>The address of the table (int indices of a Gather) of each lookup.</summary>
        public fixed long Tables[FusedProgram.MaxLookups];

        /// <summary>The size of the gathered axis of each lookup: a negative table value counts from its end.</summary>
        public fixed int TableDim[FusedProgram.MaxLookups];

        /// <summary>The stride of each lookup term: the read's offset adds it times the table value.</summary>
        public fixed int TermStride[FusedProgram.MaxTerms];

        /// <summary>The side of a tile of a tiled kernel, in values.</summary>
        public const int Tile = 64;

        /// <summary>
        /// For a tiled kernel: the axis of <see cref="Dims"/> that tiles go along with the innermost axis. Each job
        /// iteration computes one tile of <see cref="Tile"/> by <see cref="Tile"/> values.
        /// </summary>
        public int TileAxis;

        /// <summary>For a tiled kernel: the number of tiles.</summary>
        public int Tiles;

        /// <summary>
        /// For a tiled kernel: 1 when the job iterations walk the tiles along <see cref="TileAxis"/> first, 0 when
        /// along the innermost axis first. Consecutive tiles of a thread then continue the rows of the forms that are
        /// contiguous along that axis, so the prefetcher sees streams: <see cref="ChooseTileOrder"/> picks the axis
        /// more forms are contiguous along.
        /// </summary>
        public int TileOrder;

        /// <summary>
        /// The <see cref="TileOrder"/> for forms with <paramref name="strides"/> (null for a form not used): 1 when
        /// more forms step by 1 along axis <paramref name="tileAxis"/> than along the innermost axis.
        /// </summary>
        public static int ChooseTileOrder(int[][] strides, int rank, int tileAxis) {
            int inner = 0, across = 0;
            foreach (var s in strides) {
                if (s == null) {
                    continue;
                }
                if (s[rank - 1] == 1) {
                    inner++;
                } else if (s[tileAxis] == 1) {
                    across++;
                }
            }
            return across > inner ? 1 : 0;
        }

        /// <summary>For a row kernel: the values of one row, the last axis of the reduction's input.</summary>
        public int RowLength;

        /// <summary>For a row kernel: the number of rows. Each job iteration computes one row.</summary>
        public int Rows;

        /// <summary>For a row kernel of a norm: its epsilon.</summary>
        public float Epsilon;

        /// <summary>The number of job iterations for <see cref="Length"/> values.</summary>
        public int Blocks => (Length + Block - 1) / Block;

        /// <summary>
        /// How much form <paramref name="slot"/> changes from the start of one run of the innermost axis to the start
        /// of the next, when <see cref="FusedRuns.Next"/> stepped outer axis <paramref name="axis"/> and set the axes
        /// after it back to 0.
        /// </summary>
        public int RunStep(int slot, int axis) {
            int step = Strides[slot * MaxRank + axis];
            for (int j = axis + 1; j < Rank - 1; j++) {
                step -= Strides[slot * MaxRank + j] * (Dims[j] - 1);
            }
            return step;
        }

        /// <summary>The value of form <paramref name="slot"/> at output value <paramref name="i"/>.</summary>
        public int Offset(int slot, int i) {
            int offset = Base[slot];
            for (int axis = Rank - 1; axis >= 0; axis--) {
                int d = Dims[axis];
                offset += i % d * Strides[slot * MaxRank + axis];
                i /= d;
            }
            return offset;
        }
    }

    /// <summary>
    /// The coordinates of the outer axes (all but the innermost) of a generated CPU kernel's span loop. Stepping them
    /// with a carry replaces a division by each axis at every span: with a short innermost axis (4 channels) those
    /// divisions were most of the kernel.
    /// </summary>
    public unsafe struct FusedRuns {
        private fixed int _x[FusedArgs.MaxRank];

        /// <summary>Starts at run <paramref name="run"/>: output value run * the innermost dimension.</summary>
        public void Start(in FusedArgs a, int run) {
            for (int axis = a.Rank - 2; axis >= 0; axis--) {
                int d = a.Dims[axis];
                _x[axis] = run % d;
                run /= d;
            }
        }

        /// <summary>Moves to the next run; returns the outer axis that stepped, or -1 past the last run.</summary>
        public int Next(in FusedArgs a) {
            for (int axis = a.Rank - 2; axis >= 0; axis--) {
                if (++_x[axis] < a.Dims[axis]) {
                    return axis;
                }
                _x[axis] = 0;
            }
            return -1;
        }
    }

    /// <summary>Schedules a generated CPU kernel after <paramref name="dependency"/>.</summary>
    public delegate JobHandle FusedCpuKernel(in FusedArgs args, JobHandle dependency);

    /// <summary>
    /// The registry of generated kernels for fused groups. Code generated in the Editor registers its
    /// kernels here at load; a fused layer looks up its key and runs the kernel, or falls back to its original layers.
    /// </summary>
    public static class FusionKernels {

        internal sealed class Entry {
            public string ShaderPath;
            public string KernelName;
            public FusedCpuKernel Cpu;
        }

        private static readonly Dictionary<string, Entry> s_Entries = new();
        private static readonly HashSet<string> s_Missing = new();

        /// <summary>
        /// Registers the kernels of one key: a compute shader kernel and a CPU kernel. Generated code calls it.
        /// </summary>
        /// <param name="key">The kernel key: the program text and the input modes.</param>
        /// <param name="shaderPath">The path of the compute shader under a Resources folder, without extension.</param>
        /// <param name="kernelName">The kernel's name in that shader.</param>
        /// <param name="cpu">The CPU kernel, or null.</param>
        public static void Register(string key, string shaderPath, string kernelName, FusedCpuKernel cpu) {
            lock (s_Entries) {
                s_Entries[key] = new Entry { ShaderPath = shaderPath, KernelName = kernelName, Cpu = cpu };
            }
        }

        /// <summary>The number of registered keys.</summary>
        public static int Count {
            get {
                lock (s_Entries) {
                    return s_Entries.Count;
                }
            }
        }

        /// <summary>
        /// The number of times a fused layer ran its original layers because no kernel was registered for its key, or
        /// because the backend had no kernel. On the CPU, a missing kernel runs the interpreter instead.
        /// </summary>
        public static int Fallbacks { get; private set; }

        /// <summary>
        /// Why fused layers ran their original layers, with the number of times: the reason, then the layer types of
        /// the group. For finding the groups a model loses.
        /// </summary>
        public static IReadOnlyDictionary<string, int> FallbackReasons {
            get {
                lock (s_Entries) {
                    return new Dictionary<string, int>(s_Reasons);
                }
            }
        }

        private static readonly Dictionary<string, int> s_Reasons = new();

        /// <summary>The number of times a fused layer ran its program in the CPU interpreter.</summary>
        public static int Interpreted { get; private set; }

        /// <summary>
        /// Whether fused layers on the CPU run their program in the interpreter even when a generated kernel is
        /// registered. For tests and benchmarks of the interpreter; false by default.
        /// </summary>
        public static bool PreferInterpreter { get; set; }

        /// <summary>The keys that fused layers looked up and did not find, so a test can list the kernels to generate.</summary>
        public static IReadOnlyCollection<string> MissingKeys {
            get {
                lock (s_Entries) {
                    return new List<string>(s_Missing);
                }
            }
        }

        /// <summary>Sets <see cref="Fallbacks"/> and <see cref="Interpreted"/> to 0 and clears <see cref="MissingKeys"/>.</summary>
        public static void ResetCounters() {
            lock (s_Entries) {
                Fallbacks = 0;
                Interpreted = 0;
                s_Reasons.Clear();
                s_Missing.Clear();
            }
        }

        internal static Entry Find(string key) {
            lock (s_Entries) {
                if (s_Entries.TryGetValue(key, out var entry)) {
                    return entry;
                }
                s_Missing.Add(key);
                return null;
            }
        }

        internal static void CountInterpreted() {
            lock (s_Entries) {
                Interpreted++;
            }
        }

        internal static void CountFallback(string reason) {
            lock (s_Entries) {
                Fallbacks++;
                s_Reasons.TryGetValue(reason, out int n);
                s_Reasons[reason] = n + 1;
            }
        }
    }
}
