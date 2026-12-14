using System;
using System.Collections.Generic;
using Unity.Jobs;

namespace Doji.AI.Fusion {

    /// <summary>
    /// The arguments of a generated CPU kernel of a fused elementwise group: the buffers, the number of values, and
    /// the shape and strides that broadcast inputs read with.
    /// </summary>
    /// <remarks>
    /// Generated code reads it; do not fill it by hand. Slots 0 to 15 are the inputs in register order, slots 16 to
    /// 23 the outputs. A full input (one value per output value) reads value i at i; a broadcast input reads at
    /// <see cref="Offset"/>.
    /// </remarks>
    public unsafe struct FusedArgs {

        /// <summary>The most inputs a kernel binds.</summary>
        public const int MaxInputs = 16;

        /// <summary>The most outputs a kernel writes.</summary>
        public const int MaxOutputs = 8;

        /// <summary>The most axes of the collapsed shape.</summary>
        public const int MaxRank = 8;

        /// <summary>The values that one job iteration computes.</summary>
        public const int Block = 4096;

        /// <summary>The address of each buffer: inputs at 0 to 15, outputs at 16 to 23.</summary>
        public fixed long Ptr[MaxInputs + MaxOutputs];

        /// <summary>The number of output values.</summary>
        public int Length;

        /// <summary>The number of axes of <see cref="Dims"/>.</summary>
        public int Rank;

        /// <summary>The collapsed output shape, outermost axis first.</summary>
        public fixed int Dims[MaxRank];

        /// <summary>The stride of each broadcast input along each axis of <see cref="Dims"/>: 0 where it broadcasts.</summary>
        public fixed int Strides[MaxInputs * MaxRank];

        /// <summary>The number of job iterations for <see cref="Length"/> values.</summary>
        public int Blocks => (Length + Block - 1) / Block;

        /// <summary>The offset in broadcast input <paramref name="slot"/> of output value <paramref name="i"/>.</summary>
        public int Offset(int slot, int i) {
            int offset = 0;
            for (int axis = Rank - 1; axis >= 0; axis--) {
                int d = Dims[axis];
                offset += i % d * Strides[slot * MaxRank + axis];
                i /= d;
            }
            return offset;
        }
    }

    /// <summary>Schedules a generated CPU kernel after <paramref name="dependency"/>.</summary>
    public delegate JobHandle FusedCpuKernel(in FusedArgs args, JobHandle dependency);

    /// <summary>
    /// The registry of generated kernels for fused elementwise groups. Code generated in the Editor registers its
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
        /// because the backend had no kernel.
        /// </summary>
        public static int Fallbacks { get; private set; }

        /// <summary>The keys that fused layers looked up and did not find, so a test can list the kernels to generate.</summary>
        public static IReadOnlyCollection<string> MissingKeys {
            get {
                lock (s_Entries) {
                    return new List<string>(s_Missing);
                }
            }
        }

        /// <summary>Sets <see cref="Fallbacks"/> to 0 and clears <see cref="MissingKeys"/>.</summary>
        public static void ResetCounters() {
            lock (s_Entries) {
                Fallbacks = 0;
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

        internal static void CountFallback() {
            lock (s_Entries) {
                Fallbacks++;
            }
        }
    }
}
