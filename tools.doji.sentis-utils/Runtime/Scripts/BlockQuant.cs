using System;
using Doji.AI;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.InferenceEngine;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using static Unity.InferenceEngine.ComputeTensorData;

// The layers are in the namespace of the Inference Engine layers: the source generator of Inference Engine then adds
// them to the model loader, the model writer and the functional API.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// <c>output = input @ Wᵀ</c> for a weight W (n rows of k values) kept in the blocks of
    /// <see cref="BlockQuantFormat"/>. The input is (..., k) float32, the output (..., n) float32. The weight is the
    /// int tensor that <see cref="BlockQuant.Pack"/> writes.
    /// </summary>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input", "weight" })]
    partial class BlockQuantMatMul : Layer {

        public int format;
        public int k;
        public int n;

        internal static PartialTensor InferPartial(PartialTensor input, PartialTensor weight, int format, int k, int n) {
            if (!input.shape.hasRank) {
                return PartialTensor.Create(DataType.Float);
            }
            var shape = new DynamicTensorShape(input.shape);
            shape[-1] = DynamicTensorDim.Int(n);
            return PartialTensor.Create(DataType.Float, shape);
        }

        internal override void Execute(ExecutionContext ctx) {
            var input = ctx.storage.GetTensor(inputs[0]) as Tensor<float>;
            var weight = ctx.storage.GetTensor(inputs[1]) as Tensor<int>;
            var fmt = (BlockQuantFormat)format;
            BlockQuant.Validate(fmt, weight, k, n);
            if (input.shape[-1] != k) {
                throw new ArgumentException($"BlockQuantMatMul: the input {input.shape} does not end in {k}.");
            }
            var shape = input.shape;
            shape[-1] = n;
            var output = ctx.storage.AllocateTensorAndStore(outputs[0], shape, DataType.Float, ctx.backend.backendType) as Tensor<float>;
            if (output.shape.HasZeroDims()) {
                return;
            }
            int m = input.shape.length / k;
            if (ctx.backend is GPUComputeBackend gpu) {
                BlockQuantKernels.MatMul(ctx, gpu, fmt, input, weight, output, m, k, n);
                return;
            }
            if (ctx.backend is CPUBackend) {
                BlockQuantKernels.MatMulOnCpu(fmt, input, weight, output, m, k, n);
                return;
            }
            throw new NotSupportedException($"BlockQuantMatMul does not support the {ctx.backend.backendType} backend.");
        }
    }

    /// <summary>
    /// The rows <c>indices</c> of a weight (n rows of k values) kept in the blocks of <see cref="BlockQuantFormat"/>,
    /// as float32: an embedding lookup. The output is (indices..., k).
    /// </summary>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "weight", "indices" })]
    partial class BlockQuantGather : Layer {

        public int format;
        public int k;
        public int n;

        internal static PartialTensor InferPartial(PartialTensor weight, PartialTensor indices, int format, int k, int n) {
            if (!indices.shape.hasRank) {
                return PartialTensor.Create(DataType.Float);
            }
            var shape = DynamicTensorShape.DynamicOfRank(indices.shape.rank + 1);
            for (int i = 0; i < indices.shape.rank; i++) {
                shape[i] = indices.shape[i];
            }
            shape[-1] = DynamicTensorDim.Int(k);
            return PartialTensor.Create(DataType.Float, shape);
        }

        internal override void Execute(ExecutionContext ctx) {
            var weight = ctx.storage.GetTensor(inputs[0]) as Tensor<int>;
            var indices = ctx.storage.GetTensor(inputs[1]) as Tensor<int>;
            var fmt = (BlockQuantFormat)format;
            BlockQuant.Validate(fmt, weight, k, n);
            var shape = indices.shape.Unsqueeze(indices.shape.rank);
            shape[-1] = k;
            var output = ctx.storage.AllocateTensorAndStore(outputs[0], shape, DataType.Float, ctx.backend.backendType) as Tensor<float>;
            if (output.shape.HasZeroDims()) {
                return;
            }
            if (ctx.backend is GPUComputeBackend gpu) {
                BlockQuantKernels.Gather(gpu, fmt, weight, indices, output, k, n);
                return;
            }
            if (ctx.backend is CPUBackend) {
                BlockQuantKernels.GatherOnCpu(fmt, weight, indices, output, k, n);
                return;
            }
            throw new NotSupportedException($"BlockQuantGather does not support the {ctx.backend.backendType} backend.");
        }
    }

    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input", "weight", "indices" })]
    partial class BlockQuantExpertMatMul : Layer {

        public int format;
        public int k;
        public int n;
        public int experts;

        internal static PartialTensor InferPartial(PartialTensor input, PartialTensor weight, PartialTensor indices, int format, int k, int n, int experts) {
            var shape = DynamicTensorShape.DynamicOfRank(3);
            shape[2] = DynamicTensorDim.Int(n);
            if (indices.shape.hasRank) {
                shape[0] = indices.shape[0];
                shape[1] = indices.shape[1];
            }
            return PartialTensor.Create(DataType.Float, shape);
        }

        internal override void Execute(ExecutionContext ctx) {
            var input = ctx.storage.GetTensor(inputs[0]) as Tensor<float>;
            var weight = ctx.storage.GetTensor(inputs[1]) as Tensor<int>;
            var indices = ctx.storage.GetTensor(inputs[2]) as Tensor<int>;
            var fmt = (BlockQuantFormat)format;
            BlockQuant.Validate(fmt, weight, k, checked(n * experts));
            if (indices.shape.rank != 2 || input.shape.rank != 3 || input.shape[0] != indices.shape[0] ||
                (input.shape[1] != 1 && input.shape[1] != indices.shape[1]) || input.shape[2] != k) {
                throw new ArgumentException($"Incompatible expert input {input.shape} and indices {indices.shape}.");
            }

            var shape = new TensorShape(indices.shape[0], indices.shape[1], n);
            var output = ctx.storage.AllocateTensorAndStore(outputs[0], shape, DataType.Float, ctx.backend.backendType) as Tensor<float>;
            if (shape.HasZeroDims()) {
                return;
            }
            int repeat = indices.shape[1] / input.shape[1];
            if (ctx.backend is GPUComputeBackend gpu) {
                BlockQuantKernels.ExpertMatMul(gpu, fmt, input, weight, indices, output, k, n, experts, repeat);
                return;
            }
            if (ctx.backend is CPUBackend) {
                BlockQuantKernels.ExpertMatMulOnCpu(fmt, input, weight, indices, output, k, n, experts, repeat);
                return;
            }
            throw new NotSupportedException($"BlockQuantExpertMatMul does not support the {ctx.backend.backendType} backend.");
        }
    }

    internal static unsafe class BlockQuantKernels {

        // Warps per thread group, and rows of the weight per warp in the Rows and ExpertMatMul kernels.
        private const int RowsPerGroup = 4, VecMatRowsPerWarp = 4, GatherThreads = 64, Tile = 64;

        /// <summary>The most rows of input for which the Rows kernels run (Rows16).</summary>
        internal const int RowsMaxRows = 16;

        /// <summary>The fewest rows of input for which the tiled kernels run instead of the Rows kernels.</summary>
        internal static int TiledMinRows = RowsMaxRows + 1;

        private const int FormatCount = (int)BlockQuantFormat.TQ2_0 + 1;

        private static ComputeShader s_Shader;
        private static readonly ComputeFunction[] s_VecMat4 = new ComputeFunction[FormatCount],
            s_VecMat8 = new ComputeFunction[FormatCount], s_VecMat16 = new ComputeFunction[FormatCount],
            s_Gather = new ComputeFunction[FormatCount], s_Tiled = new ComputeFunction[FormatCount],
            s_ExpertMatMul = new ComputeFunction[FormatCount], s_Rows4 = new ComputeFunction[FormatCount],
            s_Rows8 = new ComputeFunction[FormatCount], s_Rows16 = new ComputeFunction[FormatCount];
        private static readonly int XID = Shader.PropertyToID("Xptr"), WID = Shader.PropertyToID("Wptr"), OID = Shader.PropertyToID("Optr"),
            IID = Shader.PropertyToID("Iptr"), MID = Shader.PropertyToID("M"), KID = Shader.PropertyToID("K"), NID = Shader.PropertyToID("N"),
            GroupsXID = Shader.PropertyToID("GroupsX"), CountID = Shader.PropertyToID("Count"),
            ExpertRowsID = Shader.PropertyToID("ExpertRows"), RepeatID = Shader.PropertyToID("Repeat");

        private static ComputeFunction Function(ComputeFunction[] cache, string prefix, BlockQuantFormat format) {
            s_Shader ??= Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.BlockQuant");
            return cache[(int)format] ??= new ComputeFunction(s_Shader, prefix + format);
        }

        /// <summary>
        /// The rows of the weight that one group of the VecMat kernels computes, for one row of input. All threads of
        /// the group split the values of these rows, so more rows reuse each value of the input for more rows of the
        /// weight, and fewer rows give a small N more groups to fill the GPU. Formats with many instructions per byte
        /// (4 bits and fewer) gain from 8 rows; Q8_0, Q5_K and F16 read more bytes per value and have kernels of 4 rows.
        /// </summary>
        internal static int VecMatRows(BlockQuantFormat format, int n) {
            if (format is BlockQuantFormat.Q8_0 or BlockQuantFormat.Q5_K or BlockQuantFormat.F16 || n < 1024) {
                return 4;
            }
            return format == BlockQuantFormat.Q4_K && n >= 4096 ? 16 : 8;
        }

        private static (int x, int y) Groups(int groups) {
            int x = Math.Min(groups, 65535);
            return (x, (groups + x - 1) / x);
        }

        /// <summary>
        /// Whether the one-row kernels with integer dot products (Compute.Shaders.BlockQuantDp4a) may run. They run
        /// only where the GPU supports them (DXC: Direct3D 12, Vulkan), and only for the formats that have them.
        /// </summary>
        internal static bool UseDp4a = true;

        /// <summary>
        /// The fewest values of the weight (k * n) for which the integer kernels run. Below, the dispatch that
        /// quantizes the input costs more than the integer dot products save.
        /// </summary>
        internal static long Dp4aMinValues = 1L << 22;

        private static ComputeShader s_Dp4aShader;
        private static bool? s_Dp4aSupported;
        private static ComputeFunction s_Quantize;
        private static readonly ComputeFunction[] s_Dp4a4 = new ComputeFunction[FormatCount], s_Dp4a8 = new ComputeFunction[FormatCount];
        private static readonly int QXID = Shader.PropertyToID("QXptr"), QXOutID = Shader.PropertyToID("QXout");

        // Q8_0 reads one byte per value; its float kernels already read W at nearly the speed of the memory.
        private static bool HasDp4a(BlockQuantFormat format) => format is BlockQuantFormat.Q4_0 or BlockQuantFormat.IQ4_NL or
            BlockQuantFormat.IQ4_XS or BlockQuantFormat.Q4_K or BlockQuantFormat.Q5_K or BlockQuantFormat.Q6_K or
            BlockQuantFormat.Q2_K or BlockQuantFormat.Q3_K or BlockQuantFormat.IQ2_XXS;

        private static bool Dp4aSupported() {
            if (s_Dp4aSupported is bool supported) {
                return supported;
            }
            s_Dp4aShader = Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.BlockQuantDp4a");
            supported = s_Dp4aShader != null && s_Dp4aShader.HasKernel("QuantizeQ8_1") &&
                s_Dp4aShader.IsSupported(s_Dp4aShader.FindKernel("QuantizeQ8_1"));
            if (supported) {
                s_Quantize = new ComputeFunction(s_Dp4aShader, "QuantizeQ8_1");
            }
            s_Dp4aSupported = supported;
            return supported;
        }

        /// <summary>Whether MatMul with one row of input runs the integer kernels for this format and size.</summary>
        internal static bool UsesDp4a(BlockQuantFormat format, int k, int n) =>
            UseDp4a && HasDp4a(format) && k % 32 == 0 && (long)k * n >= Dp4aMinValues && Dp4aSupported();

        /// <summary>
        /// One row of input with integer dot products: X is quantized to int8 in blocks of 32 values (block_q8_1 of
        /// ggml) into a temporary tensor, then each block of W takes its dot product with them. As mul_mat_vec_q of
        /// llama.cpp.
        /// </summary>
        private static bool TryMatMulDp4a(ExecutionContext ctx, GPUComputeBackend gpu, BlockQuantFormat format, Tensor<float> input,
            Tensor<int> weight, Tensor<float> output, int k, int n) {
            if (!UsesDp4a(format, k, n)) {
                return false;
            }
            int rows = n < 1024 ? 4 : 8;
            var cache = rows == 4 ? s_Dp4a4 : s_Dp4a8;
            var fn = cache[(int)format] ??= new ComputeFunction(s_Dp4aShader, $"Dp4aVecMat{rows}{format}");
            var qx = ctx.storage.AllocateTensor(new TensorShape(k / 4 + 2 * (k / 32)), DataType.Int, BackendType.GPUCompute) as Tensor<int>;
            var cb = gpu.GetCommandBuffer();
            cb.SetComputeIntParam(s_Quantize.shader, KID, k);
            cb.SetTensorAsBuffer(s_Quantize, XID, Pin(input));
            cb.SetTensorAsBuffer(s_Quantize, QXOutID, Pin(qx));
            cb.DispatchCompute(s_Quantize.shader, s_Quantize.kernelIndex, (k / 32 + 63) / 64, 1, 1);
            var (groupsX, groupsY) = Groups((n + rows - 1) / rows);
            cb.SetComputeIntParam(fn.shader, NID, n);
            cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
            cb.SetTensorAsBuffer(fn, QXID, Pin(qx));
            cb.SetTensorAsBuffer(fn, WID, Pin(weight));
            cb.SetTensorAsBuffer(fn, OID, Pin(output));
            cb.DispatchCompute(fn.shader, fn.kernelIndex, groupsX, groupsY, 1);
            ctx.storage.Dispose(qx);
            return true;
        }

        /// <summary>
        /// Whether many rows of input run the tiled kernels with integer dot products (Dp4aTiled*), where the format has
        /// one and the GPU runs them. They quantize the input to int8 in blocks of 32 values, as the one-row integer
        /// kernels and the mul_mat_q kernels of llama.cpp do.
        /// </summary>
        internal static bool UseDp4aTiled = true;

        private static ComputeFunction s_QuantizeRows;
        private const int MaxGroupsPerAxis = 65535;
        private static readonly int RowsYID = Shader.PropertyToID("RowsY");
        private static readonly ComputeFunction[] s_Dp4aTiled = new ComputeFunction[FormatCount];
        private static readonly ComputeFunction[] s_Dp4aTiledTall = new ComputeFunction[FormatCount];

        /// <summary>
        /// Rows of the output tile of the tiled integer kernels, for more than 64 rows of input: 128 (Dp4aTiledTall*,
        /// which decode each column of the weight once for twice as many rows) or 64.
        /// </summary>
        internal static int Dp4aTileRows = 128;

        internal static bool UsesDp4aTiled(BlockQuantFormat format, int m, int k) =>
            UseDp4a && UseDp4aTiled && format is BlockQuantFormat.Q4_K or BlockQuantFormat.Q5_K or BlockQuantFormat.Q6_K or BlockQuantFormat.Q8_0 &&
            m >= TiledMinRows && k % 64 == 0 && Dp4aSupported();

        /// <summary>
        /// Many rows of input with integer dot products: the rows are quantized to int8 in blocks of 32 values into a
        /// temporary tensor (M x K / 4 words of values, then the scales and the scaled sums), then each group computes a
        /// tile of 128 (or 64) x 64 outputs. As mul_mat_q of llama.cpp.
        /// </summary>
        private static bool TryMatMulDp4aTiled(ExecutionContext ctx, GPUComputeBackend gpu, BlockQuantFormat format, Tensor<float> input,
            Tensor<int> weight, Tensor<float> output, int m, int k, int n) {
            if (!UsesDp4aTiled(format, m, k)) {
                return false;
            }
            s_QuantizeRows ??= new ComputeFunction(s_Dp4aShader, "QuantizeRowsQ8_1");
            bool tall = Dp4aTileRows == 128 && m > 64;
            var fn = tall
                ? s_Dp4aTiledTall[(int)format] ??= new ComputeFunction(s_Dp4aShader, $"Dp4aTiledTall{format}")
                : s_Dp4aTiled[(int)format] ??= new ComputeFunction(s_Dp4aShader, $"Dp4aTiled{format}");
            int tileRows = tall ? 128 : 64;
            var qx = ctx.storage.AllocateTensor(new TensorShape(m * (k / 4 + 2 * (k / 32))), DataType.Int, BackendType.GPUCompute) as Tensor<int>;
            var cb = gpu.GetCommandBuffer();
            cb.SetComputeIntParam(s_QuantizeRows.shader, MID, m);
            cb.SetComputeIntParam(s_QuantizeRows.shader, KID, k);
            // One group row per input row: above 65535 rows, the rows continue along z.
            int rowsY = Math.Min(m, MaxGroupsPerAxis);
            cb.SetComputeIntParam(s_QuantizeRows.shader, RowsYID, rowsY);
            cb.SetTensorAsBuffer(s_QuantizeRows, XID, Pin(input));
            cb.SetTensorAsBuffer(s_QuantizeRows, QXOutID, Pin(qx));
            // Each of the 128 threads packs four adjacent values.
            cb.DispatchCompute(s_QuantizeRows.shader, s_QuantizeRows.kernelIndex, (k / 4 + 127) / 128, rowsY, (m + rowsY - 1) / rowsY);
            cb.SetComputeIntParam(fn.shader, MID, m);
            cb.SetComputeIntParam(fn.shader, KID, k);
            cb.SetComputeIntParam(fn.shader, NID, n);
            cb.SetTensorAsBuffer(fn, QXID, Pin(qx));
            cb.SetTensorAsBuffer(fn, WID, Pin(weight));
            cb.SetTensorAsBuffer(fn, OID, Pin(output));
            cb.DispatchCompute(fn.shader, fn.kernelIndex, (n + 63) / 64, (m + tileRows - 1) / tileRows, 1);
            ctx.storage.Dispose(qx);
            return true;
        }

        public static void MatMul(ExecutionContext ctx, GPUComputeBackend gpu, BlockQuantFormat format, Tensor<float> input, Tensor<int> weight, Tensor<float> output, int m, int k, int n) {
            if (m == 1 && TryMatMulDp4a(ctx, gpu, format, input, weight, output, k, n)) {
                return;
            }
            if (m > 1 && TryMatMulDp4aTiled(ctx, gpu, format, input, weight, output, m, k, n)) {
                return;
            }
            if (m >= Math.Min(TiledMinRows, RowsMaxRows + 1)) {
                var tiled = Function(s_Tiled, "Tiled", format);
                var tcb = gpu.GetCommandBuffer();
                tcb.SetComputeIntParam(tiled.shader, MID, m);
                tcb.SetComputeIntParam(tiled.shader, KID, k);
                tcb.SetComputeIntParam(tiled.shader, NID, n);
                tcb.SetTensorAsBuffer(tiled, XID, Pin(input));
                tcb.SetTensorAsBuffer(tiled, WID, Pin(weight));
                tcb.SetTensorAsBuffer(tiled, OID, Pin(output));
                tcb.DispatchCompute(tiled.shader, tiled.kernelIndex, (n + Tile - 1) / Tile, (m + Tile - 1) / Tile, 1);
                return;
            }
            // The Rows kernel with the fewest sums per thread that holds m rows: unused sums take registers.
            int vecMatRows = m == 1 ? VecMatRows(format, n) : 0;
            var fn = m == 1 ? vecMatRows switch {
                    4 => Function(s_VecMat4, "VecMat4", format),
                    8 => Function(s_VecMat8, "VecMat8", format),
                    _ => Function(s_VecMat16, "VecMat16", format),
                }
                : m <= 4 ? Function(s_Rows4, "Rows4", format)
                : m <= 8 ? Function(s_Rows8, "Rows8", format)
                : Function(s_Rows16, "Rows16", format);
            int rows = m == 1 ? vecMatRows : RowsPerGroup * VecMatRowsPerWarp;
            var (groupsX, groupsY) = Groups((n + rows - 1) / rows);
            var cb = gpu.GetCommandBuffer();
            cb.SetComputeIntParam(fn.shader, MID, m);
            cb.SetComputeIntParam(fn.shader, KID, k);
            cb.SetComputeIntParam(fn.shader, NID, n);
            cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
            cb.SetTensorAsBuffer(fn, XID, Pin(input));
            cb.SetTensorAsBuffer(fn, WID, Pin(weight));
            cb.SetTensorAsBuffer(fn, OID, Pin(output));
            cb.DispatchCompute(fn.shader, fn.kernelIndex, groupsX, groupsY, 1);
        }

        public static void ExpertMatMul(GPUComputeBackend gpu, BlockQuantFormat format, Tensor<float> input, Tensor<int> weight,
            Tensor<int> indices, Tensor<float> output, int k, int n, int experts, int repeat) {
            var fn = Function(s_ExpertMatMul, "ExpertMatMul", format);
            int tiles = (n + RowsPerGroup * VecMatRowsPerWarp - 1) / (RowsPerGroup * VecMatRowsPerWarp);
            var (groupsX, groupsY) = Groups(checked(indices.shape.length * tiles));
            var cb = gpu.GetCommandBuffer();
            cb.SetComputeIntParam(fn.shader, KID, k);
            cb.SetComputeIntParam(fn.shader, NID, n * experts);
            cb.SetComputeIntParam(fn.shader, ExpertRowsID, n);
            cb.SetComputeIntParam(fn.shader, RepeatID, repeat);
            cb.SetComputeIntParam(fn.shader, CountID, indices.shape.length);
            cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
            cb.SetTensorAsBuffer(fn, XID, Pin(input));
            cb.SetTensorAsBuffer(fn, WID, Pin(weight));
            cb.SetTensorAsBuffer(fn, IID, Pin(indices));
            cb.SetTensorAsBuffer(fn, OID, Pin(output));
            cb.DispatchCompute(fn.shader, fn.kernelIndex, groupsX, groupsY, 1);
        }

        public static void Gather(GPUComputeBackend gpu, BlockQuantFormat format, Tensor<int> weight, Tensor<int> indices, Tensor<float> output, int k, int n) {
            var fn = Function(s_Gather, "Gather", format);
            int count = indices.shape.length;
            var (groupsX, groupsY) = Groups((count * k + GatherThreads - 1) / GatherThreads);
            var cb = gpu.GetCommandBuffer();
            cb.SetComputeIntParam(fn.shader, KID, k);
            cb.SetComputeIntParam(fn.shader, NID, n);
            cb.SetComputeIntParam(fn.shader, CountID, count);
            cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
            cb.SetTensorAsBuffer(fn, WID, Pin(weight));
            cb.SetTensorAsBuffer(fn, IID, Pin(indices));
            cb.SetTensorAsBuffer(fn, OID, Pin(output));
            cb.DispatchCompute(fn.shader, fn.kernelIndex, groupsX, groupsY, 1);
        }

        private static void* Data(Tensor tensor) {
            var data = CPUTensorData.Pin(tensor);
            data.CompleteAllPendingOperations();
            return data.rawPtr;
        }

        public static void MatMulOnCpu(BlockQuantFormat format, Tensor<float> input, Tensor<int> weight, Tensor<float> output, int m, int k, int n) {
            new MatMulJob {
                Format = format, X = (float*)Data(input), W = (byte*)Data(weight), O = (float*)Data(output), M = m, K = k, N = n,
            }.Schedule(n, 8).Complete();
        }

        public static void ExpertMatMulOnCpu(BlockQuantFormat format, Tensor<float> input, Tensor<int> weight,
            Tensor<int> indices, Tensor<float> output, int k, int n, int experts, int repeat) {
            new ExpertMatMulJob {
                Format = format, X = (float*)Data(input), W = (byte*)Data(weight), I = (int*)Data(indices),
                O = (float*)Data(output), K = k, N = n, Experts = experts, Repeat = repeat,
            }.Schedule(indices.shape.length, 1).Complete();
        }

        [BurstCompile]
        private struct ExpertMatMulJob : IJobParallelFor {
            public BlockQuantFormat Format;
            [NativeDisableUnsafePtrRestriction] public float* X;
            [NativeDisableUnsafePtrRestriction] public byte* W;
            [NativeDisableUnsafePtrRestriction] public int* I;
            [NativeDisableUnsafePtrRestriction] public float* O;
            public int K, N, Experts, Repeat;

            public void Execute(int route) {
                int expert = math.clamp(I[route], 0, Experts - 1);
                var x = X + (long)(route / Repeat) * K;
                var output = O + (long)route * N;
                var w = (float*)UnsafeUtility.Malloc(K * 4L, 16, Allocator.Temp);
                for (int row = 0; row < N; row++) {
                    BlockQuant.DequantizeRow(Format, W, K, N * Experts, expert * N + row, w);
                    float sum = 0;
                    for (int col = 0; col < K; col++) {
                        sum += x[col] * w[col];
                    }
                    output[row] = sum;
                }
                UnsafeUtility.Free(w, Allocator.Temp);
            }
        }

        public static void GatherOnCpu(BlockQuantFormat format, Tensor<int> weight, Tensor<int> indices, Tensor<float> output, int k, int n) {
            new GatherJob {
                Format = format, W = (byte*)Data(weight), I = (int*)Data(indices), O = (float*)Data(output), K = k, N = n,
            }.Schedule(indices.shape.length, 1).Complete();
        }

        /// <summary>One row of the weight against every row of the input.</summary>
        [BurstCompile]
        private struct MatMulJob : IJobParallelFor {
            public BlockQuantFormat Format;
            [NativeDisableUnsafePtrRestriction] public float* X;
            [NativeDisableUnsafePtrRestriction] public byte* W;
            [NativeDisableUnsafePtrRestriction] public float* O;
            public int M, K, N;

            public void Execute(int row) {
                float* w = (float*)UnsafeUtility.Malloc(K * 4L, 16, Allocator.Temp);
                BlockQuant.DequantizeRow(Format, W, K, N, row, w);
                for (int i = 0; i < M; i++) {
                    float* x = X + (long)i * K;
                    float sum = 0;
                    for (int c = 0; c < K; c++) {
                        sum += x[c] * w[c];
                    }
                    O[(long)i * N + row] = sum;
                }
                UnsafeUtility.Free(w, Allocator.Temp);
            }
        }

        [BurstCompile]
        private struct GatherJob : IJobParallelFor {
            public BlockQuantFormat Format;
            [NativeDisableUnsafePtrRestriction] public byte* W;
            [NativeDisableUnsafePtrRestriction] public int* I;
            [NativeDisableUnsafePtrRestriction] public float* O;
            public int K, N;

            public void Execute(int i) {
                int row = I[i];
                if (row < 0) {
                    row += N;
                }
                BlockQuant.DequantizeRow(Format, W, K, N, math.clamp(row, 0, N - 1), O + (long)i * K);
            }
        }
    }
}

namespace Doji.AI {

    /// <summary>
    /// The block formats of <see cref="BlockQuant"/>. They hold the values of the ggml types of the same name (the
    /// types of GGUF files).
    /// </summary>
    public enum BlockQuantFormat {
        /// <summary>Blocks of 32 values: a float16 scale and 32 int8 values.</summary>
        Q8_0 = 0,
        /// <summary>Super-blocks of 256 values: 8 blocks of 32 4-bit values with 6-bit scales and mins.</summary>
        Q4_K = 1,
        /// <summary>Super-blocks of 256 values: 16 blocks of 16 6-bit values with int8 scales.</summary>
        Q6_K = 2,
        /// <summary>Super-blocks of 256 values: 8 blocks of 32 5-bit values with 6-bit scales and mins.</summary>
        Q5_K = 3,
        /// <summary>
        /// float16 values, as the ggml type F16. A weight of another float type (F32, BF16) or of a quantized type
        /// without a format here becomes F16 when it is rounded to float16 first.
        /// </summary>
        F16 = 4,
        /// <summary>Blocks of 32 values: a float16 scale and 32 4-bit values, offset by 8.</summary>
        Q4_0 = 5,
        /// <summary>Blocks of 32 values: a float16 scale, a float16 min and 32 4-bit values.</summary>
        Q4_1 = 6,
        /// <summary>Blocks of 32 values: a float16 scale and 32 5-bit values, offset by 16.</summary>
        Q5_0 = 7,
        /// <summary>Blocks of 32 values: a float16 scale, a float16 min and 32 5-bit values.</summary>
        Q5_1 = 8,
        /// <summary>Super-blocks of 256 values: 16 blocks of 16 2-bit values with 4-bit scales and mins.</summary>
        Q2_K = 9,
        /// <summary>Super-blocks of 256 values: 16 blocks of 16 3-bit values with 6-bit scales.</summary>
        Q3_K = 10,
        /// <summary>Blocks of 32 values: a float16 scale and 32 4-bit indices into a table of 16 values.</summary>
        IQ4_NL = 11,
        /// <summary>Super-blocks of 256 values: 8 blocks of 32 values as IQ4_NL, with 6-bit scales.</summary>
        IQ4_XS = 12,
        /// <summary>Super-blocks of 256 values: groups of 8 values from a grid of 256 points, with signs and 4-bit scales.</summary>
        IQ2_XXS = 13,
        /// <summary>Super-blocks of 256 values: groups of 8 values from a grid of 512 points, with signs and 4-bit scales.</summary>
        IQ2_XS = 14,
        /// <summary>Super-blocks of 256 values: groups of 8 values from a grid of 1024 points, with signs and 4-bit scales.</summary>
        IQ2_S = 15,
        /// <summary>Super-blocks of 256 values: groups of 4 values from a grid of 256 points, with signs and 4-bit scales.</summary>
        IQ3_XXS = 16,
        /// <summary>Super-blocks of 256 values: groups of 4 values from a grid of 512 points, with signs and 4-bit scales.</summary>
        IQ3_S = 17,
        /// <summary>Super-blocks of 256 values: groups of 8 values from a grid of 2048 points of -1, 0 and 1, with a delta and 3-bit scales.</summary>
        IQ1_S = 18,
        /// <summary>As IQ1_S, with a scale per 16 values and a delta per 8 values.</summary>
        IQ1_M = 19,
        /// <summary>Blocks of 32 values: a power-of-two scale (E8M0) and 32 4-bit E2M1 values.</summary>
        MXFP4 = 20,
        /// <summary>Super-blocks of 256 ternary values (-1, 0, 1), 5 or 4 per byte in base 3, and a float16 scale.</summary>
        TQ1_0 = 21,
        /// <summary>Super-blocks of 256 ternary values (-1, 0, 1), 2 bits each, and a float16 scale.</summary>
        TQ2_0 = 22,
    }

    /// <summary>
    /// Linear and embedding weights that stay in quantized blocks on the device. A <c>BlockQuantMatMul</c> or
    /// <c>BlockQuantGather</c> layer reads the blocks directly, so the weight takes the memory of its blocks only.
    /// </summary>
    /// <remarks>
    /// A weight has n rows of k values, as a linear layer of n outputs and k inputs (the layout of GGUF files and of
    /// <c>torch.nn.Linear</c>). <see cref="Pack"/> turns ggml blocks into the int tensor of the layers:
    /// <list type="bullet">
    /// <item>Q8_0: the int8 values of all rows (n * k bytes), then the float16 scales of all blocks.</item>
    /// <item>Q4_0 and IQ4_NL: the 4-bit values of all blocks (16 bytes each), then the float16 scales of all blocks.</item>
    /// <item>MXFP4: the 4-bit values of all blocks (16 bytes each), then the E8M0 scales of all blocks (1 byte each).</item>
    /// <item>Q5_0: the 4-bit values of all blocks (16 bytes each), then the fifth bits of all blocks (4 bytes
    /// each), then the float16 scales of all blocks.</item>
    /// <item>Q4_1, Q5_1, Q2_K, Q4_K, Q5_K and IQ4_XS: the ggml blocks (20, 24, 84, 144, 176 and 136 bytes) as they are.</item>
    /// <item>Q3_K, Q6_K, TQ1_0 and TQ2_0: the ggml blocks (110, 210, 54 and 66 bytes), each followed by 2 zero bytes.</item>
    /// <item>IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ1_S: each ggml block (66, 74, 82, 98, 110 and 50 bytes) with its
    /// float16 scale d moved from the start to the end, followed by 2 zero bytes, so the other bytes start on a whole int.</item>
    /// <item>IQ1_M: the ggml blocks (56 bytes) as they are.</item>
    /// <item>F16: the float16 values of all rows, as they are. A block is a pair of values, so k is even.</item>
    /// </list>
    /// The kernels compute in float32, except the integer kernels of <see cref="IntegerDotProducts"/>.
    /// </remarks>
    public static unsafe class BlockQuant {

        /// <summary>
        /// Whether <see cref="MatMul"/> may use integer dot products on the GPU, as llama.cpp does. They run on
        /// Direct3D 12 and Vulkan: with one row of input (decoding one token), for large weights of Q4_0, IQ4_NL, IQ4_XS,
        /// Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and IQ2_XXS; with 17 rows or more, for Q4_K, Q5_K, Q6_K and Q8_0. They quantize the input to int8 in blocks of 32 values, so the result
        /// differs slightly from the product of the dequantized weight with the float input. True by default. Set it
        /// to false for the float kernels; the change applies to the layers that run after it.
        /// </summary>
        public static bool IntegerDotProducts {
            get => Unity.InferenceEngine.Layers.BlockQuantKernels.UseDp4a;
            set => Unity.InferenceEngine.Layers.BlockQuantKernels.UseDp4a = value;
        }

        /// <summary>The number of values in one block.</summary>
        public static int BlockSize(BlockQuantFormat format) => format switch {
            BlockQuantFormat.Q8_0 or BlockQuantFormat.Q4_0 or BlockQuantFormat.Q4_1 or BlockQuantFormat.Q5_0 or BlockQuantFormat.Q5_1 or BlockQuantFormat.IQ4_NL or BlockQuantFormat.MXFP4 => 32,
            BlockQuantFormat.F16 => 2,
            _ => 256,
        };

        /// <summary>The bytes of one block in a ggml tensor.</summary>
        public static int GgmlBlockBytes(BlockQuantFormat format) => format switch {
            BlockQuantFormat.Q8_0 => 34,
            BlockQuantFormat.Q4_K => 144,
            BlockQuantFormat.Q6_K => 210,
            BlockQuantFormat.Q5_K => 176,
            BlockQuantFormat.F16 => 4,
            BlockQuantFormat.Q4_0 => 18,
            BlockQuantFormat.Q4_1 => 20,
            BlockQuantFormat.Q5_0 => 22,
            BlockQuantFormat.Q5_1 => 24,
            BlockQuantFormat.Q2_K => 84,
            BlockQuantFormat.Q3_K => 110,
            BlockQuantFormat.IQ4_NL => 18,
            BlockQuantFormat.IQ4_XS => 136,
            BlockQuantFormat.IQ2_XXS => 66,
            BlockQuantFormat.IQ2_XS => 74,
            BlockQuantFormat.IQ2_S => 82,
            BlockQuantFormat.IQ3_XXS => 98,
            BlockQuantFormat.IQ3_S => 110,
            BlockQuantFormat.IQ1_S => 50,
            BlockQuantFormat.IQ1_M => 56,
            BlockQuantFormat.MXFP4 => 17,
            BlockQuantFormat.TQ1_0 => 54,
            BlockQuantFormat.TQ2_0 => 66,
            _ => throw new ArgumentOutOfRangeException(nameof(format)),
        };

        private static int PackedBlockBytes(BlockQuantFormat format) => format switch {
            BlockQuantFormat.Q6_K => 212,
            BlockQuantFormat.Q3_K => 112,
            BlockQuantFormat.TQ1_0 => 56,
            BlockQuantFormat.TQ2_0 => 68,
            BlockQuantFormat.IQ2_XXS or BlockQuantFormat.IQ2_XS or BlockQuantFormat.IQ2_S or BlockQuantFormat.IQ3_XXS or
                BlockQuantFormat.IQ3_S or BlockQuantFormat.IQ1_S => GgmlBlockBytes(format) + 2,
            _ => GgmlBlockBytes(format),
        };

        /// <summary>Whether a weight with rows of <paramref name="k"/> values can be kept in <paramref name="format"/>.</summary>
        public static bool Fits(BlockQuantFormat format, int k) => k > 0 && k % BlockSize(format) == 0;

        /// <summary>The bytes of the packed weight of <paramref name="n"/> rows of <paramref name="k"/> values, a multiple of 4.</summary>
        public static long PackedByteCount(BlockQuantFormat format, int k, int n) {
            long blocks = (long)n * (k / BlockSize(format));
            return (blocks * PackedBlockBytes(format) + 3) / 4 * 4;
        }

        /// <summary>The shape of the int tensor that holds the packed weight.</summary>
        public static TensorShape PackedShape(BlockQuantFormat format, int k, int n) {
            long ints = PackedByteCount(format, k, n) / 4;
            if (ints > int.MaxValue) {
                throw new ArgumentException($"A {format} weight of {n} x {k} values is too large for one tensor.");
            }
            return new TensorShape((int)ints);
        }

        /// <summary>
        /// Writes the packed weight of <paramref name="ggml"/>, a ggml tensor of <paramref name="format"/> with
        /// <paramref name="n"/> rows of <paramref name="k"/> values, to <paramref name="destination"/>
        /// (<see cref="PackedByteCount"/> bytes).
        /// </summary>
        public static JobHandle Pack(BlockQuantFormat format, byte* ggml, int k, int n, byte* destination, JobHandle dependsOn = default) {
            if (!Fits(format, k)) {
                throw new ArgumentException($"A row of {k} values is not a whole number of {format} blocks.");
            }
            return new PackJob { Format = format, Src = ggml, Dst = destination, K = k, N = n }.Schedule(n, 64, dependsOn);
        }

        /// <summary>
        /// The packed weight of <paramref name="ggml"/>, a ggml tensor of <paramref name="format"/> with
        /// <paramref name="n"/> rows of <paramref name="k"/> values, as the ints of the weight tensor.
        /// </summary>
        public static int[] Pack(BlockQuantFormat format, byte[] ggml, int k, int n) {
            if (!Fits(format, k)) {
                throw new ArgumentException($"A row of {k} values is not a whole number of {format} blocks.");
            }
            long bytes = (long)n * (k / BlockSize(format)) * GgmlBlockBytes(format);
            if (ggml.LongLength != bytes) {
                throw new ArgumentException($"A {format} tensor of {n} x {k} values has {bytes} bytes, not {ggml.LongLength}.");
            }
            var packed = new int[PackedShape(format, k, n).length];
            fixed (byte* source = ggml) {
                fixed (int* destination = packed) {
                    Pack(format, source, k, n, (byte*)destination).Complete();
                }
            }
            return packed;
        }

        /// <summary>
        /// Writes the packed weight of <paramref name="ggml"/>, a ggml tensor of <paramref name="format"/> with
        /// <paramref name="n"/> rows of <paramref name="k"/> values, to <paramref name="destination"/>
        /// (<see cref="PackedByteCount"/> bytes).
        /// </summary>
        public static void Pack(BlockQuantFormat format, NativeArray<byte> ggml, int k, int n, NativeArray<byte> destination) {
            long bytes = (long)n * (k / BlockSize(format)) * GgmlBlockBytes(format);
            if (ggml.Length != bytes || destination.Length != PackedByteCount(format, k, n)) {
                throw new ArgumentException($"A {format} weight of {n} x {k} values has {bytes} bytes in ggml and " +
                    $"{PackedByteCount(format, k, n)} packed, not {ggml.Length} and {destination.Length}.");
            }
            Pack(format, (byte*)ggml.GetUnsafeReadOnlyPtr(), k, n, (byte*)destination.GetUnsafePtr()).Complete();
        }

        /// <summary>Writes the <paramref name="k"/> values of row <paramref name="row"/> of a packed weight as float32.</summary>
        public static void DequantizeRow(BlockQuantFormat format, byte* packed, int k, int n, int row, float* destination) {
            switch (format) {
                case BlockQuantFormat.Q8_0: {
                    int blocks = k / 32;
                    sbyte* q = (sbyte*)packed + (long)row * k;
                    ushort* scales = (ushort*)(packed + (long)n * k) + (long)row * blocks;
                    for (int b = 0; b < blocks; b++) {
                        float d = math.f16tof32(scales[b]);
                        for (int i = 0; i < 32; i++) {
                            destination[b * 32 + i] = d * q[b * 32 + i];
                        }
                    }
                    break;
                }
                case BlockQuantFormat.Q4_K: {
                    int blocks = k / 256;
                    for (int b = 0; b < blocks; b++) {
                        DequantizeQ4K(packed + ((long)row * blocks + b) * 144, destination + b * 256);
                    }
                    break;
                }
                case BlockQuantFormat.Q6_K: {
                    int blocks = k / 256;
                    for (int b = 0; b < blocks; b++) {
                        DequantizeQ6K(packed + ((long)row * blocks + b) * 212, destination + b * 256);
                    }
                    break;
                }
                case BlockQuantFormat.Q5_K: {
                    int blocks = k / 256;
                    for (int b = 0; b < blocks; b++) {
                        DequantizeQ5K(packed + ((long)row * blocks + b) * 176, destination + b * 256);
                    }
                    break;
                }
                case BlockQuantFormat.F16: {
                    ushort* values = (ushort*)packed + (long)row * k;
                    for (int i = 0; i < k; i++) {
                        destination[i] = math.f16tof32(values[i]);
                    }
                    break;
                }
                case BlockQuantFormat.Q4_0:
                case BlockQuantFormat.Q5_0: {
                    int blocks = k / 32;
                    long total = (long)n * blocks;
                    bool q5 = format == BlockQuantFormat.Q5_0;
                    int offset = q5 ? 16 : 8;
                    byte* qs = packed + (long)row * blocks * 16;
                    uint* qh = (uint*)(packed + total * 16) + (long)row * blocks;
                    ushort* scales = (ushort*)(packed + total * (q5 ? 20 : 16)) + (long)row * blocks;
                    for (int b = 0; b < blocks; b++) {
                        float d = math.f16tof32(scales[b]);
                        uint high = q5 ? qh[b] : 0;
                        DequantizeBlock32(qs + b * 16, high, d, -offset * d, destination + b * 32);
                    }
                    break;
                }
                case BlockQuantFormat.Q4_1:
                case BlockQuantFormat.Q5_1: {
                    int blocks = k / 32;
                    bool q5 = format == BlockQuantFormat.Q5_1;
                    int bytes = q5 ? 24 : 20;
                    for (int b = 0; b < blocks; b++) {
                        byte* block = packed + ((long)row * blocks + b) * bytes;
                        float d = math.f16tof32(*(ushort*)block), m = math.f16tof32(*(ushort*)(block + 2));
                        uint high = q5 ? *(uint*)(block + 4) : 0;
                        DequantizeBlock32(block + (q5 ? 8 : 4), high, d, m, destination + b * 32);
                    }
                    break;
                }
                case BlockQuantFormat.Q2_K: {
                    int blocks = k / 256;
                    for (int b = 0; b < blocks; b++) {
                        DequantizeQ2K(packed + ((long)row * blocks + b) * 84, destination + b * 256);
                    }
                    break;
                }
                case BlockQuantFormat.Q3_K: {
                    int blocks = k / 256;
                    for (int b = 0; b < blocks; b++) {
                        DequantizeQ3K(packed + ((long)row * blocks + b) * 112, destination + b * 256);
                    }
                    break;
                }
                case BlockQuantFormat.TQ1_0: {
                    int blocks = k / 256;
                    for (int b = 0; b < blocks; b++) {
                        DequantizeTQ1(packed + ((long)row * blocks + b) * 56, destination + b * 256);
                    }
                    break;
                }
                case BlockQuantFormat.TQ2_0: {
                    int blocks = k / 256;
                    for (int b = 0; b < blocks; b++) {
                        DequantizeTQ2(packed + ((long)row * blocks + b) * 68, destination + b * 256);
                    }
                    break;
                }
                case BlockQuantFormat.IQ4_NL: {
                    int blocks = k / 32;
                    byte* qs = packed + (long)row * blocks * 16;
                    ushort* scales = (ushort*)(packed + (long)n * blocks * 16) + (long)row * blocks;
                    for (int b = 0; b < blocks; b++) {
                        DequantizeIQ4(qs + b * 16, math.f16tof32(scales[b]), destination + b * 32);
                    }
                    break;
                }
                case BlockQuantFormat.MXFP4: {
                    int blocks = k / 32;
                    byte* qs = packed + (long)row * blocks * 16;
                    byte* scales = packed + (long)n * blocks * 16 + (long)row * blocks;
                    for (int b = 0; b < blocks; b++) {
                        DequantizeMXFP4(qs + b * 16, scales[b], destination + b * 32);
                    }
                    break;
                }
                case BlockQuantFormat.IQ4_XS: {
                    int blocks = k / 256;
                    for (int b = 0; b < blocks; b++) {
                        byte* block = packed + ((long)row * blocks + b) * 136;
                        float d = math.f16tof32(*(ushort*)block);
                        int scalesH = *(ushort*)(block + 2);
                        for (int ib = 0; ib < 8; ib++) {
                            int ls = ((block[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scalesH >> (2 * ib)) & 3) << 4);
                            DequantizeIQ4(block + 8 + ib * 16, d * (ls - 32), destination + b * 256 + ib * 32);
                        }
                    }
                    break;
                }
                case BlockQuantFormat.IQ2_XXS:
                case BlockQuantFormat.IQ2_XS:
                case BlockQuantFormat.IQ2_S:
                case BlockQuantFormat.IQ3_XXS:
                case BlockQuantFormat.IQ3_S:
                case BlockQuantFormat.IQ1_S: {
                    // The ggml block again, with d at the start.
                    int blocks = k / 256, bytes = GgmlBlockBytes(format), packedBytes = bytes + 2;
                    byte* ggml = stackalloc byte[112];
                    for (int b = 0; b < blocks; b++) {
                        byte* block = packed + ((long)row * blocks + b) * packedBytes;
                        *(ushort*)ggml = *(ushort*)(block + bytes - 2);
                        UnsafeUtility.MemCpy(ggml + 2, block, bytes - 2);
                        float* y = destination + b * 256;
                        switch (format) {
                            case BlockQuantFormat.IQ2_XXS: IQDequantize.IQ2_XXS(ggml, y); break;
                            case BlockQuantFormat.IQ2_XS: IQDequantize.IQ2_XS(ggml, y); break;
                            case BlockQuantFormat.IQ2_S: IQDequantize.IQ2_S(ggml, y); break;
                            case BlockQuantFormat.IQ3_XXS: IQDequantize.IQ3_XXS(ggml, y); break;
                            case BlockQuantFormat.IQ1_S: IQDequantize.IQ1_S(ggml, y); break;
                            default: IQDequantize.IQ3_S(ggml, y); break;
                        }
                    }
                    break;
                }
                case BlockQuantFormat.IQ1_M: {
                    int blocks = k / 256;
                    for (int b = 0; b < blocks; b++) {
                        IQDequantize.IQ1_M(packed + ((long)row * blocks + b) * 56, destination + b * 256);
                    }
                    break;
                }
            }
        }

        // A block of 32 values of IQ4_NL: value j is the entry of the low nibble of byte j (j < 16) or of the high
        // nibble of byte j - 16 in kvalues_iq4nl, times d.
        private static void DequantizeIQ4(byte* qs, float d, float* y) {
            for (int j = 0; j < 16; j++) {
                y[j] = d * IQ4Value(qs[j] & 0xF);
                y[j + 16] = d * IQ4Value(qs[j] >> 4);
            }
        }

        // A block of 32 values of MXFP4: as IQ4_NL, with the entries of kvalues_mxfp4 (the E2M1 values, doubled) and
        // the scale 2^(e - 128), half of the E8M0 scale e (ggml_e8m0_to_fp32_half).
        private static void DequantizeMXFP4(byte* qs, int e, float* y) {
            float d = math.asfloat(e < 2 ? 0x00200000u << e : (uint)(e - 1) << 23);
            for (int j = 0; j < 16; j++) {
                y[j] = d * MXFP4Value(qs[j] & 0xF);
                y[j + 16] = d * MXFP4Value(qs[j] >> 4);
            }
        }

        // kvalues_mxfp4 of ggml.
        private static int MXFP4Value(int i) => i switch {
            0 => 0, 1 => 1, 2 => 2, 3 => 3, 4 => 4, 5 => 6, 6 => 8, 7 => 12,
            8 => 0, 9 => -1, 10 => -2, 11 => -3, 12 => -4, 13 => -6, 14 => -8, _ => -12,
        };

        // kvalues_iq4nl of ggml.
        private static int IQ4Value(int i) => i switch {
            0 => -127, 1 => -104, 2 => -83, 3 => -65, 4 => -49, 5 => -35, 6 => -22, 7 => -10,
            8 => 1, 9 => 13, 10 => 25, 11 => 38, 12 => 53, 13 => 69, 14 => 89, _ => 113,
        };

        // A block of 32 values of Q4_0, Q4_1, Q5_0 or Q5_1: value j is the low nibble of byte j (j < 16) or the high
        // nibble of byte j - 16, with bit j of high as its fifth bit, times d plus m.
        private static void DequantizeBlock32(byte* qs, uint high, float d, float m, float* y) {
            for (int j = 0; j < 16; j++) {
                int lo = (qs[j] & 0xF) | (int)((high >> j) & 1) << 4;
                int hi = (qs[j] >> 4) | (int)((high >> (j + 16)) & 1) << 4;
                y[j] = d * lo + m;
                y[j + 16] = d * hi + m;
            }
        }

        // The trit of a byte that holds trits in base 3 as a fixed-point fraction, after the byte is multiplied by 3^n
        // (mod 256) to bring trit n to the top: -1, 0 or 1.
        private static int Trit(int b, int pow3) => ((((b * pow3) & 0xFF) * 3) >> 8) - 1;

        // dequantize_row_tq1_0: qs[48] (5 trits per byte: the first 32 bytes give values n * 32 + m, the next 16 bytes
        // values 160 + n * 16 + m), qh[4] (4 trits per byte, values 240 + n * 4 + m), d.
        private static void DequantizeTQ1(byte* block, float* y) {
            float d = math.f16tof32(*(ushort*)(block + 52));
            int pow3 = 1;
            for (int n = 0; n < 5; n++, pow3 *= 3) {
                for (int m = 0; m < 32; m++) {
                    y[n * 32 + m] = d * Trit(block[m], pow3);
                }
                for (int m = 0; m < 16; m++) {
                    y[160 + n * 16 + m] = d * Trit(block[32 + m], pow3);
                }
                if (n < 4) {
                    for (int m = 0; m < 4; m++) {
                        y[240 + n * 4 + m] = d * Trit(block[48 + m], pow3);
                    }
                }
            }
        }

        // dequantize_row_tq2_0: qs[64] (value j * 128 + l * 32 + m is crumb l of byte j * 32 + m, minus 1), d.
        private static void DequantizeTQ2(byte* block, float* y) {
            float d = math.f16tof32(*(ushort*)(block + 64));
            for (int j = 0; j < 2; j++) {
                for (int l = 0; l < 4; l++) {
                    for (int m = 0; m < 32; m++) {
                        y[j * 128 + l * 32 + m] = d * (((block[j * 32 + m] >> (2 * l)) & 3) - 1);
                    }
                }
            }
        }

        private static void DequantizeQ2K(byte* block, float* y) {
            byte* scales = block, q = block + 16;
            float d = math.f16tof32(*(ushort*)(block + 80)), dmin = math.f16tof32(*(ushort*)(block + 82));
            for (int half = 0, s = 0; half < 2; half++, q += 32) {
                for (int shift = 0; shift < 8; shift += 2) {
                    for (int part = 0; part < 2; part++, s++) {
                        float dl = d * (scales[s] & 0xF), ml = dmin * (scales[s] >> 4);
                        for (int l = 0; l < 16; l++) {
                            *y++ = dl * ((q[part * 16 + l] >> shift) & 3) - ml;
                        }
                    }
                }
            }
        }

        private static void DequantizeQ3K(byte* block, float* y) {
            byte* hm = block, q = block + 32, scales = block + 96;
            float d = math.f16tof32(*(ushort*)(block + 108));
            int bit = 0;
            for (int half = 0, s = 0; half < 2; half++, q += 32) {
                for (int shift = 0; shift < 8; shift += 2, bit++) {
                    for (int part = 0; part < 2; part++, s++) {
                        float dl = d * (Q3Scale(scales, s) - 32);
                        for (int l = part * 16; l < part * 16 + 16; l++) {
                            *y++ = dl * (((q[l] >> shift) & 3) - (((hm[l] >> bit) & 1) != 0 ? 0 : 4));
                        }
                    }
                }
            }
        }

        // The 6-bit scale s (0 to 15) of a Q3_K block: the low 4 bits in bytes 0 to 7, the high 2 bits in bytes 8 to 11.
        private static int Q3Scale(byte* scales, int s) {
            int low = s < 8 ? scales[s] & 0xF : scales[s - 8] >> 4;
            return low | ((scales[8 + s % 4] >> (2 * (s / 4))) & 3) << 4;
        }

        private static void DequantizeQ4K(byte* block, float* y) {
            float d = math.f16tof32(*(ushort*)block), dmin = math.f16tof32(*(ushort*)(block + 2));
            byte* scales = block + 4, q = block + 16;
            for (int j = 0, s = 0; j < 256; j += 64, s += 2, q += 32) {
                ScaleMin(s, scales, out int sc0, out int m0);
                ScaleMin(s + 1, scales, out int sc1, out int m1);
                float d0 = d * sc0, min0 = dmin * m0, d1 = d * sc1, min1 = dmin * m1;
                for (int l = 0; l < 32; l++) {
                    y[j + l] = d0 * (q[l] & 0xF) - min0;
                    y[j + 32 + l] = d1 * (q[l] >> 4) - min1;
                }
            }
        }

        private static void DequantizeQ5K(byte* block, float* y) {
            float d = math.f16tof32(*(ushort*)block), dmin = math.f16tof32(*(ushort*)(block + 2));
            byte* scales = block + 4, qh = block + 16, ql = block + 48;
            for (int j = 0, s = 0; j < 256; j += 64, s += 2, ql += 32) {
                ScaleMin(s, scales, out int sc0, out int m0);
                ScaleMin(s + 1, scales, out int sc1, out int m1);
                float d0 = d * sc0, min0 = dmin * m0, d1 = d * sc1, min1 = dmin * m1;
                int lowBit = 1 << s, highBit = 2 << s;
                for (int l = 0; l < 32; l++) {
                    y[j + l] = d0 * ((ql[l] & 0xF) + ((qh[l] & lowBit) != 0 ? 16 : 0)) - min0;
                    y[j + 32 + l] = d1 * ((ql[l] >> 4) + ((qh[l] & highBit) != 0 ? 16 : 0)) - min1;
                }
            }
        }

        private static void ScaleMin(int j, byte* q, out int scale, out int min) {
            if (j < 4) {
                scale = q[j] & 63;
                min = q[j + 4] & 63;
            } else {
                scale = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
                min = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
            }
        }

        private static void DequantizeQ6K(byte* block, float* y) {
            byte* ql = block, qh = block + 128;
            sbyte* sc = (sbyte*)(block + 192);
            float d = math.f16tof32(*(ushort*)(block + 208));
            for (int half = 0; half < 2; half++, y += 128, ql += 64, qh += 32, sc += 8) {
                for (int l = 0; l < 32; l++) {
                    int s = l / 16;
                    int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l] = d * sc[s] * q1;
                    y[l + 32] = d * sc[s + 2] * q2;
                    y[l + 64] = d * sc[s + 4] * q3;
                    y[l + 96] = d * sc[s + 6] * q4;
                }
            }
        }

        /// <summary>
        /// <c>input @ Wᵀ</c> for a packed weight W of <paramref name="n"/> rows of <paramref name="k"/> values. The
        /// input is (..., k) float32.
        /// </summary>
        public static FunctionalTensor MatMul(FunctionalTensor input, FunctionalTensor weight, BlockQuantFormat format, int k, int n) {
            return FunctionalLayer.BlockQuantMatMul(input, weight, (int)format, k, n);
        }

        /// <summary>
        /// The rows <paramref name="indices"/> of a packed weight of <paramref name="n"/> rows of
        /// <paramref name="k"/> values, as float32 (indices..., k).
        /// </summary>
        public static FunctionalTensor Gather(FunctionalTensor weight, FunctionalTensor indices, BlockQuantFormat format, int k, int n) {
            return FunctionalLayer.BlockQuantGather(weight, indices, (int)format, k, n);
        }

        /// <summary>
        /// Applies one packed expert matrix to each selected route. The weight packs experts * n rows of k values
        /// in expert order. Indices have shape (tokens, routes). Input has shape (tokens, 1 or routes, k).
        /// The output has shape (tokens, routes, n).
        /// </summary>
        public static FunctionalTensor ExpertMatMul(FunctionalTensor input, FunctionalTensor weight, FunctionalTensor indices,
            BlockQuantFormat format, int k, int n, int experts) {
            return FunctionalLayer.BlockQuantExpertMatMul(input, weight, indices, (int)format, k, n, experts);
        }

        internal static void Validate(BlockQuantFormat format, Tensor<int> weight, int k, int n) {
            if (format < BlockQuantFormat.Q8_0 || format > BlockQuantFormat.TQ2_0) {
                throw new NotSupportedException($"Unknown block format {(int)format}.");
            }
            if (!Fits(format, k) || weight == null || weight.shape.length * 4L != PackedByteCount(format, k, n)) {
                throw new ArgumentException($"The weight {weight?.shape} is not a packed {format} weight of {n} x {k} values.");
            }
        }

        [BurstCompile]
        private struct PackJob : IJobParallelFor {
            public BlockQuantFormat Format;
            [NativeDisableUnsafePtrRestriction] public byte* Src;
            [NativeDisableUnsafePtrRestriction] public byte* Dst;
            public int K, N;

            public void Execute(int row) {
                int blocks = K / BlockSize(Format);
                switch (Format) {
                    case BlockQuantFormat.Q8_0: {
                        byte* q = Dst + (long)row * K;
                        ushort* scales = (ushort*)(Dst + (long)N * K) + (long)row * blocks;
                        for (int b = 0; b < blocks; b++) {
                            byte* block = Src + ((long)row * blocks + b) * 34;
                            scales[b] = *(ushort*)block;
                            UnsafeUtility.MemCpy(q + b * 32, block + 2, 32);
                        }
                        if (row == N - 1) {
                            // The padding to a whole int.
                            long end = (long)N * K + (long)N * blocks * 2;
                            for (long i = end; i < PackedByteCount(Format, K, N); i++) {
                                Dst[i] = 0;
                            }
                        }
                        break;
                    }
                    case BlockQuantFormat.Q4_0:
                    case BlockQuantFormat.IQ4_NL:
                    case BlockQuantFormat.Q5_0: {
                        bool q5 = Format == BlockQuantFormat.Q5_0;
                        int bytes = GgmlBlockBytes(Format);
                        long total = (long)N * blocks;
                        byte* qs = Dst + (long)row * blocks * 16;
                        uint* qh = (uint*)(Dst + total * 16) + (long)row * blocks;
                        ushort* scales = (ushort*)(Dst + total * (q5 ? 20 : 16)) + (long)row * blocks;
                        for (int b = 0; b < blocks; b++) {
                            byte* block = Src + ((long)row * blocks + b) * bytes;
                            scales[b] = *(ushort*)block;
                            if (q5) {
                                qh[b] = *(uint*)(block + 2);
                            }
                            UnsafeUtility.MemCpy(qs + b * 16, block + (q5 ? 6 : 2), 16);
                        }
                        if (row == N - 1) {
                            // The padding to a whole int.
                            for (long i = total * bytes; i < PackedByteCount(Format, K, N); i++) {
                                Dst[i] = 0;
                            }
                        }
                        break;
                    }
                    case BlockQuantFormat.MXFP4: {
                        long total = (long)N * blocks;
                        byte* qs = Dst + (long)row * blocks * 16;
                        byte* scales = Dst + total * 16 + (long)row * blocks;
                        for (int b = 0; b < blocks; b++) {
                            byte* block = Src + ((long)row * blocks + b) * 17;
                            scales[b] = block[0];
                            UnsafeUtility.MemCpy(qs + b * 16, block + 1, 16);
                        }
                        if (row == N - 1) {
                            // The padding to a whole int.
                            for (long i = total * 17; i < PackedByteCount(Format, K, N); i++) {
                                Dst[i] = 0;
                            }
                        }
                        break;
                    }
                    case BlockQuantFormat.Q4_K:
                    case BlockQuantFormat.Q5_K:
                    case BlockQuantFormat.Q4_1:
                    case BlockQuantFormat.Q5_1:
                    case BlockQuantFormat.Q2_K:
                    case BlockQuantFormat.IQ4_XS:
                    case BlockQuantFormat.IQ1_M:
                    case BlockQuantFormat.F16: {
                        int bytes = GgmlBlockBytes(Format);
                        UnsafeUtility.MemCpy(Dst + (long)row * blocks * bytes, Src + (long)row * blocks * bytes, (long)blocks * bytes);
                        break;
                    }
                    case BlockQuantFormat.IQ2_XXS:
                    case BlockQuantFormat.IQ2_XS:
                    case BlockQuantFormat.IQ2_S:
                    case BlockQuantFormat.IQ3_XXS:
                    case BlockQuantFormat.IQ3_S:
                    case BlockQuantFormat.IQ1_S: {
                        // d from the start of the block to its end, then 2 zero bytes.
                        int bytes = GgmlBlockBytes(Format);
                        for (int b = 0; b < blocks; b++) {
                            long i = (long)row * blocks + b;
                            byte* src = Src + i * bytes, dst = Dst + i * (bytes + 2);
                            UnsafeUtility.MemCpy(dst, src + 2, bytes - 2);
                            dst[bytes - 2] = src[0];
                            dst[bytes - 1] = src[1];
                            dst[bytes] = 0;
                            dst[bytes + 1] = 0;
                        }
                        break;
                    }
                    case BlockQuantFormat.Q6_K:
                    case BlockQuantFormat.Q3_K:
                    case BlockQuantFormat.TQ1_0:
                    case BlockQuantFormat.TQ2_0: {
                        int bytes = GgmlBlockBytes(Format);
                        for (int b = 0; b < blocks; b++) {
                            long i = (long)row * blocks + b;
                            UnsafeUtility.MemCpy(Dst + i * (bytes + 2), Src + i * bytes, bytes);
                            Dst[i * (bytes + 2) + bytes] = 0;
                            Dst[i * (bytes + 2) + bytes + 1] = 0;
                        }
                        break;
                    }
                }
            }
        }
    }
}
