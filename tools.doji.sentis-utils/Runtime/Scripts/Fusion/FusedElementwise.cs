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
    /// A group of elementwise and layout layers, optionally closed by a row reduction, that runs as one generated
    /// kernel: one pass over memory instead of one per layer, and no copies for the layout layers.
    /// </summary>
    /// <remarks>
    /// <para>The layer holds the layers it replaces. At each run it computes the shapes and the offsets of its reads
    /// and outputs (<see cref="FusedIndexing"/>), then the kernel key from its program and the modes of the reads and
    /// outputs, and looks the key up in <see cref="FusionKernels"/>. With no kernel for the key or the backend, or with
    /// shapes the index math cannot write, it runs the original layers, so it never fails where they would not.</para>
    /// <para>Each read and output has a mode: F (full) uses value i; S (scalar) uses one value; B (strided) uses a
    /// base plus strides over the collapsed output shape. The modes are part of the key, the sizes, strides and bases
    /// are kernel parameters, so a new size needs no new kernel.</para>
    /// <para>A group closed by a reduction over the last axis runs one row per GPU thread group (256 threads) or CPU
    /// job iteration, and computes the group's values again in each pass over the row.</para>
    /// <para>On the CPU, a key with no generated kernel runs in <see cref="FusedInterpreter"/>, a Burst job that runs
    /// the program as data.</para>
    /// <para>The layer is written by hand, without Inference Engine's source generator, and cannot be saved.</para>
    /// </remarks>
    internal sealed class FusedElementwise : Layer {

        private const int GpuThreads = 256;
        private const int GpuGroupsX = 32768;
        /// <summary>The side of a tile of a tiled GPU kernel: 16 by 16 values, one per thread.</summary>
        private const int GpuTile = 16;

        private static readonly Dictionary<string, ProfilerMarker> s_Markers = new();
        private static readonly int s_LengthID = Shader.PropertyToID("Length");
        private static readonly int s_GroupsXID = Shader.PropertyToID("GroupsX");
        private static readonly int s_RankID = Shader.PropertyToID("Rank");
        private static readonly int s_DimsID = Shader.PropertyToID("Dims");
        private static readonly int s_TileAxisID = Shader.PropertyToID("TileAxis");
        private static readonly int s_TilesID = Shader.PropertyToID("Tiles");
        private static readonly int s_RowLengthID = Shader.PropertyToID("RowLength");
        private static readonly int s_RowsID = Shader.PropertyToID("Rows");
        private static readonly int s_EpsilonID = Shader.PropertyToID("Epsilon");
        private static readonly int s_ChunksID = Shader.PropertyToID("Chunks");
        private static readonly int s_ChunkLengthID = Shader.PropertyToID("ChunkLength");
        private static readonly int s_PhaseID = Shader.PropertyToID("Phase");
        private static readonly int s_PartialsID = Shader.PropertyToID("FusedPartials");

        /// <summary>
        /// The values per thread group of a split row: a row normalization whose rows are longer splits them into
        /// chunks of this length on the GPU (see <see cref="FusedProgram.SplitsRows"/>). Such a row does not fit the
        /// kernel's groupshared cache, so the kernel reads it twice either way.
        /// </summary>
        private const int SplitChunk = 4096;
        private static readonly int[] s_InputIDs = Ids("X", FusedArgs.MaxInputs);
        private static readonly int[] s_StrideIDs = Ids("S", FusedArgs.MaxInputs);
        private static readonly int[] s_BaseIDs = Ids("B", FusedArgs.MaxInputs);
        private static readonly int[] s_OutputIDs = Ids("O", FusedArgs.MaxOutputs);
        private static readonly int[] s_OutputStrideIDs = Ids("W", FusedArgs.MaxOutputs);
        private static readonly int[] s_ConcatStrideIDs = Ids("C", FusedProgram.MaxConcats);
        private static readonly int[] s_ConcatBaseIDs = Ids("CB", FusedProgram.MaxConcats);
        private static readonly int[] s_ConcatSplit1IDs = Ids("CL", FusedProgram.MaxConcats);
        private static readonly int[] s_ConcatSplit2IDs = Ids("CM", FusedProgram.MaxConcats);
        private static readonly int[] s_TableIDs = Ids("T", FusedProgram.MaxLookups);
        private static readonly int[] s_LookupStrideIDs = Ids("G", FusedProgram.MaxLookups);
        private static readonly int[] s_LookupBaseIDs = Ids("GB", FusedProgram.MaxLookups);
        private static readonly int[] s_TableDimIDs = Ids("GD", FusedProgram.MaxLookups);
        private static readonly int[] s_TermStrideIDs = Ids("TS", FusedProgram.MaxTerms);

        private static int[] Ids(string prefix, int count) => Enumerable.Range(0, count).Select(k => Shader.PropertyToID(prefix + k)).ToArray();

        /// <summary>The layers this layer replaces, in the order of the model.</summary>
        public readonly Layer[] sublayers;

        /// <summary>What the kernel computes.</summary>
        public readonly FusedProgram program;

        /// <summary>How each register reaches its tensor.</summary>
        public readonly FusedGraph graph;

        /// <summary>The inputs from this index on are shape inputs of layout layers, read on the CPU.</summary>
        private readonly int _cpuReadStart;

        /// <summary>The tensors to free after each sublayer when the sublayers run: those only the group reads.</summary>
        private readonly int[][] _freeAfter;

        private readonly ProfilerMarker _marker;
        private readonly Dictionary<string, (FusionKernels.Entry entry, ComputeFunction fn)> _kernels = new();

        /// <summary>The program for the CPU interpreter, or null when it is too large.</summary>
        private readonly FusedCode? _code;

        private int[] _lastSignature;
        private FusedIndexing.Launch _lastLaunch;
        private bool _lastOk;
        private string _lastFailure;

        /// <param name="sublayers">The layers of the group, in order.</param>
        /// <param name="program">The program of the group.</param>
        /// <param name="graph">The graph of the program.</param>
        /// <param name="groupInputs">The data tensors the group reads. Those the program does not read (the scalar
        /// constants it inlines) stay inputs of the layer, so the storage keeps them for the sublayers.</param>
        /// <param name="outputs">The tensors the group writes, in the order of the program's outputs.</param>
        public FusedElementwise(Layer[] sublayers, FusedProgram program, FusedGraph graph, IReadOnlyList<int> groupInputs, int[] outputs)
            : base(outputs, Inputs(sublayers, graph, groupInputs, out int cpuReadStart)) {
            this.sublayers = sublayers;
            this.program = program;
            this.graph = graph;
            _cpuReadStart = cpuReadStart;
            _freeAfter = FreePlan(sublayers, outputs);
            _code = FusedCode.TryCreate(program, out var code) ? code : null;
            string signature = FusionGrouping.Signature(sublayers);
            lock (s_Markers) {
                if (!s_Markers.TryGetValue(signature, out _marker)) {
                    _marker = new ProfilerMarker("Fused: " + signature);
                    s_Markers[signature] = _marker;
                }
            }
        }

        /// <summary>The inputs of the layer: the data inputs, then the shape inputs of the layout layers.</summary>
        private static int[] Inputs(Layer[] sublayers, FusedGraph graph, IReadOnlyList<int> groupInputs, out int cpuReadStart) {
            var inputs = new List<int>();
            foreach (int node in graph.ReadNodes) {
                int t = graph.Nodes[node].Tensor;
                if (!inputs.Contains(t)) {
                    inputs.Add(t);
                }
            }
            foreach (int t in groupInputs) {
                if (!inputs.Contains(t)) {
                    inputs.Add(t);
                }
            }
            cpuReadStart = inputs.Count;
            foreach (var layer in sublayers) {
                for (int slot = 0; slot < layer.inputs.Length; slot++) {
                    int t = layer.inputs[slot];
                    if (t >= 0 && layer.IsInputCPURead(slot) && !inputs.Contains(t)) {
                        inputs.Add(t);
                    }
                }
            }
            return inputs.ToArray();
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

        internal override bool IsInputCPURead(int i) => i >= _cpuReadStart;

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
            if (!TryRunKernel(ctx, out string reason)) {
                if (reason == LayersFaster) {
                    RunSublayers(ctx);
                    return;
                }
                FusionKernels.CountFallback($"{reason}: {string.Join(", ", sublayers.Select(l => l.GetType().Name).Distinct())}");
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

        /// <summary>The shapes of the data inputs and the values of the shape inputs: what the index math depends on.</summary>
        private int[] Signature(ExecutionContext ctx) {
            var signature = new List<int>();
            for (int i = 0; i < inputs.Length; i++) {
                if (i < _cpuReadStart) {
                    var shape = ctx.storage.GetTensorShape(inputs[i]);
                    signature.Add(shape.rank);
                    for (int a = 0; a < shape.rank; a++) {
                        signature.Add(shape[a]);
                    }
                } else {
                    var values = ctx.storage.GetInts(inputs[i]);
                    signature.Add(values.Length);
                    foreach (int v in values) {
                        signature.Add(v);
                    }
                }
            }
            return signature.ToArray();
        }

        /// <summary>
        /// The reason for running the original layers where they are faster than the fused kernel, which is not a
        /// fallback: a reduction over inner axes with short rows on the CPU (Crisp's box downsample), which the row
        /// kernel runs one row per job iteration. A CPU kernel for short rows, one row after the other in a job of its
        /// own, passed its tests without Burst but hung the test run with Burst 2.0.0 (Unity 6000.6.4f1).
        /// </summary>
        private const string LayersFaster = "the layers are faster";

        private bool TryRunKernel(ExecutionContext ctx, out string reason) {
            bool gpu = ctx.backend is GPUComputeBackend;
            bool cpu = ctx.backend is CPUBackend;
            reason = null;
            if (!gpu && !cpu) {
                reason = $"backend {ctx.backend.backendType}";
                return false;
            }
            var reads = new Tensor<float>[program.InputCount];
            for (int k = 0; k < reads.Length; k++) {
                if (ctx.storage.GetTensor(graph.Nodes[graph.ReadNodes[k]].Tensor) is not Tensor<float> t) {
                    reason = "an input is not a float tensor";
                    return false;
                }
                reads[k] = t;
            }
            var tables = new Tensor<int>[program.LookupCount];
            for (int l = 0; l < tables.Length; l++) {
                if (ctx.storage.GetTensor(graph.LookupTables[l]) is not Tensor<int> t) {
                    reason = "a Gather's indices are not an int tensor";
                    return false;
                }
                tables[l] = t;
            }
            var signature = Signature(ctx);
            if (_lastSignature == null || !signature.AsSpan().SequenceEqual(_lastSignature)) {
                _lastOk = FusedIndexing.TryPlan(program, graph, sublayers, t => ctx.storage.GetTensorShape(t), t => ctx.storage.GetInts(t).ToArray(), out _lastLaunch);
                _lastFailure = FusedIndexing.Failure;
                _lastSignature = signature;
            }
            if (!_lastOk) {
                reason = _lastFailure;
                return false;
            }
            var launch = _lastLaunch;
            if (cpu && launch.InnerRows && launch.RowLength <= FusedProgram.ShortRow) {
                reason = LayersFaster;
                return false;
            }
            if (!_kernels.TryGetValue(launch.Modes, out var kernel)) {
                kernel = (launch.Length == 0 ? null : FusionKernels.Find(program.Key(launch.Modes)), null);
                _kernels[launch.Modes] = kernel;
            }
            bool interpret = false;
            if (launch.Length > 0 && cpu && (kernel.entry?.Cpu == null || FusionKernels.PreferInterpreter)) {
                if (_code == null) {
                    reason = "the program is too large for the interpreter";
                    return false;
                }
                interpret = true;
            } else if (launch.Length > 0) {
                if (kernel.entry == null || cpu && kernel.entry.Cpu == null || gpu && kernel.entry.ShaderPath == null) {
                    reason = "no kernel";
                    return false;
                }
                if (gpu && kernel.fn == null) {
                    var shader = Resources.Load<ComputeShader>(kernel.entry.ShaderPath);
                    if (shader == null || !shader.HasKernel(kernel.entry.KernelName)) {
                        reason = "the compute shader or kernel is missing";
                        return false;
                    }
                    kernel.fn = new ComputeFunction(shader, kernel.entry.KernelName);
                    _kernels[launch.Modes] = kernel;
                }
            }

            var backendType = ctx.backend.backendType;
            var outputTensors = new Tensor<float>[outputs.Length];
            for (int j = 0; j < outputs.Length; j++) {
                outputTensors[j] = ctx.storage.AllocateTensorAndStore(outputs[j], launch.Shapes[outputs[j]], DataType.Float, backendType) as Tensor<float>;
            }
            if (launch.Length == 0) {
                return true;
            }
            if (gpu) {
                Dispatch(ctx, (GPUComputeBackend)ctx.backend, kernel.fn, reads, tables, outputTensors, launch);
            } else if (interpret) {
                var code = _code.Value;
                code.SetModes(launch.Modes);
                Schedule((in FusedArgs args, JobHandle dependency) => FusedInterpreter.Schedule(code, args, dependency), reads, tables, outputTensors, launch);
                FusionKernels.CountInterpreted();
            } else {
                Schedule(kernel.entry.Cpu, reads, tables, outputTensors, launch);
            }
            return true;
        }

        private void Dispatch(ExecutionContext ctx, GPUComputeBackend backend, ComputeFunction fn, Tensor<float>[] reads, Tensor<int>[] tables,
            Tensor<float>[] outputTensors, FusedIndexing.Launch launch) {
            var cb = backend.GetCommandBuffer();
            bool tiled = launch.TileAxis >= 0;
            bool rows = program.HasRow;
            int chunks = program.SplitsRows && launch.RowLength > SplitChunk ? (launch.RowLength + SplitChunk - 1) / SplitChunk : 1;
            bool shortRows = program.ShortRows && launch.RowLength <= FusedProgram.ShortRow;
            int groups = shortRows ? (launch.Rows + GpuThreads - 1) / GpuThreads : rows ? launch.Rows * chunks : tiled ? FusedIndexing.Tiles(launch, GpuTile) : (launch.Length + GpuThreads - 1) / GpuThreads;
            int groupsX = Math.Min(groups, GpuGroupsX);
            cb.SetComputeIntParam(fn.shader, s_LengthID, launch.Length);
            cb.SetComputeIntParam(fn.shader, s_GroupsXID, groupsX);
            cb.SetComputeIntParam(fn.shader, s_RankID, launch.Rank);
            if (tiled) {
                cb.SetComputeIntParam(fn.shader, s_TileAxisID, launch.TileAxis);
                cb.SetComputeIntParam(fn.shader, s_TilesID, groups);
            }
            if (rows) {
                cb.SetComputeIntParam(fn.shader, s_RowLengthID, launch.RowLength);
                cb.SetComputeIntParam(fn.shader, s_RowsID, launch.Rows);
                cb.SetComputeFloatParam(fn.shader, s_EpsilonID, program.Row.Epsilon);
            }
            cb.SetInt8(fn, s_DimsID, launch.Dims);
            for (int k = 0; k < reads.Length; k++) {
                cb.SetTensorAsBuffer(fn, s_InputIDs[k], ComputeTensorData.Pin(reads[k]));
                char mode = launch.Modes[k];
                if (mode == 'B') {
                    cb.SetInt8(fn, s_StrideIDs[k], launch.Strides[k]);
                }
                if (mode != 'F') {
                    cb.SetComputeIntParam(fn.shader, s_BaseIDs[k], launch.Base[k]);
                }
            }
            for (int j = 0; j < outputTensors.Length; j++) {
                cb.SetTensorAsBuffer(fn, s_OutputIDs[j], ComputeTensorData.Pin(outputTensors[j], clearOnInit: false));
                if (launch.Modes[program.InputCount + 1 + j] == 'B') {
                    cb.SetInt8(fn, s_OutputStrideIDs[j], launch.Strides[FusedIndexing.OutputSlot + j]);
                }
            }
            for (int q = 0; q < graph.ConcatNodes.Length; q++) {
                cb.SetInt8(fn, s_ConcatStrideIDs[q], launch.Strides[FusedIndexing.ConcatSlot + q]);
                cb.SetComputeIntParam(fn.shader, s_ConcatBaseIDs[q], launch.Base[FusedIndexing.ConcatSlot + q]);
                cb.SetComputeIntParam(fn.shader, s_ConcatSplit1IDs[q], launch.Splits[2 * q]);
                cb.SetComputeIntParam(fn.shader, s_ConcatSplit2IDs[q], launch.Splits[2 * q + 1]);
            }
            for (int l = 0; l < tables.Length; l++) {
                cb.SetTensorAsBuffer(fn, s_TableIDs[l], ComputeTensorData.Pin(tables[l]));
                cb.SetInt8(fn, s_LookupStrideIDs[l], launch.Strides[FusedIndexing.LookupSlot + l]);
                cb.SetComputeIntParam(fn.shader, s_LookupBaseIDs[l], launch.Base[FusedIndexing.LookupSlot + l]);
                cb.SetComputeIntParam(fn.shader, s_TableDimIDs[l], launch.TableDim[l]);
            }
            for (int t = 0; t < program.Terms.Count; t++) {
                cb.SetComputeIntParam(fn.shader, s_TermStrideIDs[t], launch.TermStride[t]);
            }
            if (!program.SplitsRows) {
                cb.Dispatch(fn, groupsX * GpuThreads, (groups + groupsX - 1) / groupsX, 1);
                return;
            }
            // The kernel declares the partial sums: bind a buffer in both cases.
            var partials = ctx.storage.AllocateTensor(new TensorShape(Math.Max(2, launch.Rows * chunks * 2)), DataType.Float, Unity.InferenceEngine.BackendType.GPUCompute) as Tensor<float>;
            cb.SetTensorAsBuffer(fn, s_PartialsID, ComputeTensorData.Pin(partials, clearOnInit: false));
            cb.SetComputeIntParam(fn.shader, s_ChunksID, chunks);
            cb.SetComputeIntParam(fn.shader, s_ChunkLengthID, SplitChunk);
            if (chunks > 1) {
                cb.SetComputeIntParam(fn.shader, s_PhaseID, 0);
                cb.Dispatch(fn, groupsX * GpuThreads, (groups + groupsX - 1) / groupsX, 1);
                cb.SetComputeIntParam(fn.shader, s_PhaseID, 1);
            }
            cb.Dispatch(fn, groupsX * GpuThreads, (groups + groupsX - 1) / groupsX, 1);
            ctx.storage.Dispose(partials);
        }

        private unsafe void Schedule(FusedCpuKernel kernel, Tensor<float>[] reads, Tensor<int>[] tables, Tensor<float>[] outputTensors, FusedIndexing.Launch launch) {
            var args = new FusedArgs {
                Length = launch.Length, Rank = launch.Rank, TileAxis = launch.TileAxis,
                RowLength = launch.RowLength, Rows = launch.Rows, Epsilon = program.Row.Epsilon,
            };
            if (launch.TileAxis >= 0) {
                args.Tiles = FusedIndexing.Tiles(launch, FusedArgs.Tile);
            }
            for (int a = 0; a < launch.Rank; a++) {
                args.Dims[a] = launch.Dims[a];
            }
            for (int f = 0; f < FusedArgs.Forms; f++) {
                args.Base[f] = launch.Base[f];
                if (launch.Strides[f] == null) {
                    continue;
                }
                for (int a = 0; a < launch.Rank; a++) {
                    args.Strides[f * FusedArgs.MaxRank + a] = launch.Strides[f][a];
                }
            }
            for (int s = 0; s < launch.Splits.Length; s++) {
                args.Splits[s] = launch.Splits[s];
            }
            for (int l = 0; l < FusedProgram.MaxLookups; l++) {
                args.TableDim[l] = launch.TableDim[l];
            }
            for (int t = 0; t < FusedProgram.MaxTerms; t++) {
                args.TermStride[t] = launch.TermStride[t];
            }
            var inputData = new CPUTensorData[reads.Length + tables.Length];
            var outputData = new CPUTensorData[outputTensors.Length];
            JobHandle dependency = default;
            for (int k = 0; k < reads.Length; k++) {
                var data = CPUTensorData.Pin(reads[k]);
                inputData[k] = data;
                dependency = JobHandle.CombineDependencies(dependency, data.fence);
                args.Ptr[k] = (long)data.rawPtr;
            }
            for (int l = 0; l < tables.Length; l++) {
                var data = CPUTensorData.Pin(tables[l]);
                inputData[reads.Length + l] = data;
                dependency = JobHandle.CombineDependencies(dependency, data.fence);
                args.Tables[l] = (long)data.rawPtr;
            }
            for (int j = 0; j < outputTensors.Length; j++) {
                var data = CPUTensorData.Pin(outputTensors[j], clearOnInit: false);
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
