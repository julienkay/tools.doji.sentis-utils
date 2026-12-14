using System;
using System.Collections.Generic;
using System.Linq;
using SentisFlatBuffer;
using Unity.InferenceEngine;
using Unity.InferenceEngine.Google.FlatBuffers;
using Unity.Jobs;
using Unity.Profiling;
using UnityEngine;

namespace Doji.AI.Fusion {

    /// <summary>
    /// A group of elementwise layers that runs as one generated kernel: one pass over memory instead of one per layer.
    /// </summary>
    /// <remarks>
    /// <para>The layer holds the layers it replaces. At each run it computes the kernel key from its program and the
    /// shapes of its inputs, and looks the key up in <see cref="FusionKernels"/>. With no kernel for the key or the
    /// backend, or with shapes the program does not allow, it runs the original layers, so it never fails where they
    /// would not.</para>
    /// <para>Each bound input has a mode: F (full) has one value per output value and reads value i; S (scalar) has
    /// one value; B (broadcast) reads at an offset from the collapsed output shape and its strides. The modes are part
    /// of the key, the sizes and strides are kernel parameters, so a new size needs no new kernel.</para>
    /// <para>The layer is written by hand, without Inference Engine's source generator, and cannot be saved.</para>
    /// </remarks>
    internal sealed class FusedElementwise : Layer {

        private const int GpuThreads = 256;
        private const int GpuGroupsX = 32768;

        private static readonly Dictionary<string, ProfilerMarker> s_Markers = new();
        private static readonly int s_LengthID = Shader.PropertyToID("Length");
        private static readonly int s_GroupsXID = Shader.PropertyToID("GroupsX");
        private static readonly int s_RankID = Shader.PropertyToID("Rank");
        private static readonly int s_DimsID = Shader.PropertyToID("Dims");
        private static readonly int[] s_InputIDs = Enumerable.Range(0, FusedArgs.MaxInputs).Select(k => Shader.PropertyToID("X" + k)).ToArray();
        private static readonly int[] s_StrideIDs = Enumerable.Range(0, FusedArgs.MaxInputs).Select(k => Shader.PropertyToID("S" + k)).ToArray();
        private static readonly int[] s_OutputIDs = Enumerable.Range(0, FusedArgs.MaxOutputs).Select(k => Shader.PropertyToID("O" + k)).ToArray();

        /// <summary>The layers this layer replaces, in the order of the model.</summary>
        public readonly Layer[] sublayers;

        /// <summary>What the kernel computes.</summary>
        public readonly FusedProgram program;

        /// <summary>The number of <see cref="Layer.inputs"/> that the kernel binds; the rest are scalar constants it inlines.</summary>
        public readonly int boundInputs;

        /// <summary>The tensors to free after each sublayer when the sublayers run: those only the group reads.</summary>
        private readonly int[][] _freeAfter;

        private readonly ProfilerMarker _marker;
        private readonly Dictionary<string, (FusionKernels.Entry entry, ComputeFunction fn)> _kernels = new();

        /// <param name="sublayers">The layers of the group, in order.</param>
        /// <param name="program">The program of the group.</param>
        /// <param name="bound">The tensors the kernel binds, in register order.</param>
        /// <param name="inlined">The scalar constants the program inlines. They stay inputs of the layer, so the
        /// storage keeps them for the sublayers.</param>
        /// <param name="outputs">The tensors the group writes, in the order of the program's outputs.</param>
        public FusedElementwise(Layer[] sublayers, FusedProgram program, IReadOnlyList<int> bound, IReadOnlyList<int> inlined, int[] outputs)
            : base(outputs, bound.Concat(inlined).ToArray()) {
            this.sublayers = sublayers;
            this.program = program;
            boundInputs = bound.Count;
            _freeAfter = FreePlan(sublayers, outputs);
            string signature = FusionGrouping.Signature(sublayers);
            lock (s_Markers) {
                if (!s_Markers.TryGetValue(signature, out _marker)) {
                    _marker = new ProfilerMarker("Fused: " + signature);
                    s_Markers[signature] = _marker;
                }
            }
        }

        private static int[][] FreePlan(Layer[] sublayers, int[] outputs) {
            var written = new HashSet<int>(outputs);
            var lastReader = new Dictionary<int, int>();
            var internalTensors = new HashSet<int>();
            for (int i = 0; i < sublayers.Length; i++) {
                foreach (int t in sublayers[i].inputs) {
                    if (internalTensors.Contains(t)) {
                        lastReader[t] = i;
                    }
                }
                foreach (int t in sublayers[i].outputs) {
                    if (t >= 0 && !written.Contains(t)) {
                        internalTensors.Add(t);
                    }
                }
            }
            var plan = new List<int>[sublayers.Length];
            foreach (var (t, i) in lastReader) {
                (plan[i] ??= new List<int>()).Add(t);
            }
            return plan.Select(l => l?.ToArray()).ToArray();
        }

        public override ProfilerMarker profilerMarker => _marker;

        public override string opName => "FusedElementwise";

        internal override string category => "Custom";

        internal override int OutputCount => outputs.Length;

        internal override string[] GetInputNames() => Enumerable.Range(0, inputs.Length).Select(i => "input" + i).ToArray();

        internal override string[] GetOutputNames() => Enumerable.Range(0, outputs.Length).Select(i => "output" + i).ToArray();

        internal override void InferPartial(PartialInferenceContext ctx) {
            foreach (var layer in sublayers) {
                layer.InferPartial(ctx);
            }
        }

        internal override void SerializeFields(FlatBufferBuilder builder, List<Offset<EValue>> values) {
            throw new NotSupportedException("A model with FusedElementwise layers cannot be saved. Save the model before ElementwiseFusion.Apply.");
        }

        internal override void Execute(ExecutionContext ctx) {
            if (!TryRunKernel(ctx)) {
                FusionKernels.CountFallback();
                RunSublayers(ctx);
            }
        }

        /// <summary>Runs the original layers, and frees the tensors only they read.</summary>
        private void RunSublayers(ExecutionContext ctx) {
            for (int i = 0; i < sublayers.Length; i++) {
                sublayers[i].Execute(ctx);
                if (_freeAfter[i] == null) {
                    continue;
                }
                foreach (int t in _freeAfter[i]) {
                    ctx.storage.Dispose(ctx.storage.GetTensor(t));
                    ctx.storage.Store(t, null);
                }
            }
        }

        private bool TryRunKernel(ExecutionContext ctx) {
            bool gpu = ctx.backend is GPUComputeBackend;
            bool cpu = ctx.backend is CPUBackend;
            if (!gpu && !cpu) {
                return false;
            }
            var tensors = new Tensor<float>[boundInputs];
            var shapes = new TensorShape[program.RegisterCount];
            for (int k = 0; k < boundInputs; k++) {
                if (ctx.storage.GetTensor(inputs[k]) is not Tensor<float> t) {
                    return false;
                }
                tensors[k] = t;
                shapes[k] = t.shape;
            }
            if (!TryGetShapes(program, shapes, out var domain)) {
                return false;
            }
            string modes = Modes(program, shapes, domain);
            if (!_kernels.TryGetValue(modes, out var kernel)) {
                kernel = (FusionKernels.Find(program.Key(modes)), null);
                _kernels[modes] = kernel;
            }
            if (kernel.entry == null || cpu && kernel.entry.Cpu == null || gpu && kernel.entry.ShaderPath == null) {
                return false;
            }
            if (gpu && kernel.fn == null) {
                var shader = Resources.Load<ComputeShader>(kernel.entry.ShaderPath);
                if (shader == null || !shader.HasKernel(kernel.entry.KernelName)) {
                    return false;
                }
                kernel.fn = new ComputeFunction(shader, kernel.entry.KernelName);
                _kernels[modes] = kernel;
            }

            var backendType = ctx.backend.backendType;
            var outputTensors = new Tensor<float>[outputs.Length];
            for (int j = 0; j < outputs.Length; j++) {
                outputTensors[j] = ctx.storage.AllocateTensorAndStore(outputs[j], shapes[program.Outputs[j]], DataType.Float, backendType) as Tensor<float>;
            }
            if (domain.length == 0) {
                return true;
            }
            Span<int> dims = stackalloc int[FusedArgs.MaxRank];
            var strides = new int[boundInputs][];
            int rank = Collapse(domain, shapes, modes, dims, strides);

            if (gpu) {
                Dispatch((GPUComputeBackend)ctx.backend, kernel.fn, tensors, outputTensors, domain.length, rank, dims, strides);
            } else {
                Schedule(kernel.entry.Cpu, tensors, outputTensors, domain.length, rank, dims, strides);
            }
            return true;
        }

        /// <summary>
        /// Computes the shape of each register from the input shapes, as the layers would broadcast, and checks that
        /// every instruction has as many values as the output: otherwise a value would be computed more than once.
        /// </summary>
        internal static bool TryGetShapes(FusedProgram program, TensorShape[] shapes, out TensorShape domain) {
            domain = default;
            var scalar = new TensorShape();
            try {
                for (int k = 0; k < program.Instructions.Count; k++) {
                    var ins = program.Instructions[k];
                    var shape = scalar;
                    for (int o = 0; o < ins.Arity; o++) {
                        shape = o == 0 ? shapes[ins.A] : shape.Broadcast(shapes[ins.Operand(o)]);
                    }
                    shapes[program.InputCount + k] = shape;
                }
            } catch (Exception) {
                return false;
            }
            domain = shapes[program.Outputs[0]];
            foreach (int r in program.Outputs) {
                if (shapes[r].rank > domain.rank) {
                    domain = shapes[r];
                }
            }
            for (int k = 0; k < program.Instructions.Count; k++) {
                if (program.Instructions[k].Op != FusedOp.Const && shapes[program.InputCount + k].length != domain.length) {
                    return false;
                }
            }
            return true;
        }

        /// <summary>
        /// The mode of each bound input: F when it has one value per output value, S when it has one value, B when it
        /// broadcasts.
        /// </summary>
        internal static string Modes(FusedProgram program, TensorShape[] shapes, TensorShape domain) {
            var modes = new char[program.InputCount];
            for (int k = 0; k < modes.Length; k++) {
                modes[k] = shapes[k].length == domain.length ? 'F' : shapes[k].length == 1 ? 'S' : 'B';
            }
            return new string(modes);
        }

        /// <summary>
        /// Collapses the output shape for the broadcast inputs: drops axes of size 1 and merges neighbor axes that
        /// every broadcast input reads contiguously or not at all. Fills the strides of each broadcast input.
        /// </summary>
        /// <returns>The rank of the collapsed shape.</returns>
        private static int Collapse(TensorShape domain, TensorShape[] shapes, string modes, Span<int> dims, int[][] strides) {
            int rank = domain.rank;
            var broadcast = new List<int>();
            var full = new int[modes.Length][];
            for (int k = 0; k < modes.Length; k++) {
                if (modes[k] != 'B') {
                    continue;
                }
                broadcast.Add(k);
                var s = shapes[k];
                var e = new int[rank];
                int stride = 1;
                for (int a = rank - 1; a >= 0; a--) {
                    int ia = a - (rank - s.rank);
                    int size = ia >= 0 ? s[ia] : 1;
                    e[a] = size == 1 ? 0 : stride;
                    stride *= size;
                }
                full[k] = e;
            }
            // Inner axis first, then merge outward.
            var axes = new List<(int size, int[] stride)>();
            for (int a = rank - 1; a >= 0; a--) {
                if (domain[a] == 1) {
                    continue;
                }
                var st = broadcast.Select(k => full[k][a]).ToArray();
                if (axes.Count > 0) {
                    var (innerSize, innerStride) = axes[axes.Count - 1];
                    bool merge = true;
                    for (int j = 0; j < st.Length; j++) {
                        merge &= st[j] == innerStride[j] * innerSize;
                    }
                    if (merge) {
                        axes[axes.Count - 1] = (innerSize * domain[a], innerStride);
                        continue;
                    }
                }
                axes.Add((domain[a], st));
            }
            int collapsed = axes.Count;
            for (int a = 0; a < collapsed; a++) {
                dims[a] = axes[collapsed - 1 - a].size;
            }
            for (int j = 0; j < broadcast.Count; j++) {
                var s = new int[FusedArgs.MaxRank];
                for (int a = 0; a < collapsed; a++) {
                    s[a] = axes[collapsed - 1 - a].stride[j];
                }
                strides[broadcast[j]] = s;
            }
            return collapsed;
        }

        private static void Dispatch(GPUComputeBackend backend, ComputeFunction fn, Tensor<float>[] inputs, Tensor<float>[] outputs,
            int length, int rank, Span<int> dims, int[][] strides) {
            var cb = backend.GetCommandBuffer();
            int groups = (length + GpuThreads - 1) / GpuThreads;
            int groupsX = Math.Min(groups, GpuGroupsX);
            cb.SetComputeIntParam(fn.shader, s_LengthID, length);
            cb.SetComputeIntParam(fn.shader, s_GroupsXID, groupsX);
            cb.SetComputeIntParam(fn.shader, s_RankID, rank);
            cb.SetInt8(fn, s_DimsID, dims);
            for (int k = 0; k < inputs.Length; k++) {
                cb.SetTensorAsBuffer(fn, s_InputIDs[k], ComputeTensorData.Pin(inputs[k]));
                if (strides[k] != null) {
                    cb.SetInt8(fn, s_StrideIDs[k], strides[k]);
                }
            }
            for (int j = 0; j < outputs.Length; j++) {
                cb.SetTensorAsBuffer(fn, s_OutputIDs[j], ComputeTensorData.Pin(outputs[j], clearOnInit: false));
            }
            cb.Dispatch(fn, groupsX * GpuThreads, (groups + groupsX - 1) / groupsX, 1);
        }

        private static unsafe void Schedule(FusedCpuKernel kernel, Tensor<float>[] inputs, Tensor<float>[] outputs,
            int length, int rank, Span<int> dims, int[][] strides) {
            var args = new FusedArgs { Length = length, Rank = rank };
            for (int a = 0; a < rank; a++) {
                args.Dims[a] = dims[a];
            }
            var inputData = new CPUTensorData[inputs.Length];
            var outputData = new CPUTensorData[outputs.Length];
            JobHandle dependency = default;
            for (int k = 0; k < inputs.Length; k++) {
                var data = CPUTensorData.Pin(inputs[k]);
                inputData[k] = data;
                dependency = JobHandle.CombineDependencies(dependency, data.fence);
                args.Ptr[k] = (long)data.rawPtr;
                if (strides[k] != null) {
                    for (int a = 0; a < rank; a++) {
                        args.Strides[k * FusedArgs.MaxRank + a] = strides[k][a];
                    }
                }
            }
            for (int j = 0; j < outputs.Length; j++) {
                var data = CPUTensorData.Pin(outputs[j], clearOnInit: false);
                outputData[j] = data;
                dependency = JobHandle.CombineDependencies(dependency, data.reuse);
                args.Ptr[FusedArgs.MaxInputs + j] = (long)data.rawPtr;
            }
            var handle = kernel(in args, dependency);
            foreach (var data in inputData) {
                data.reuse = handle;
            }
            foreach (var data in outputData) {
                data.fence = handle;
            }
        }
    }
}
