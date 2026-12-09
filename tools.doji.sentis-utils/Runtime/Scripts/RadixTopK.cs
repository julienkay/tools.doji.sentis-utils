using System;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Rendering;
using static Unity.InferenceEngine.ComputeTensorData;

namespace Doji.AI {

    /// <summary>
    /// Runs the TopK layers of a model with a parallel GPU kernel.
    /// </summary>
    /// <remarks>
    /// On the GPU, Inference Engine's TopK runs one thread per row, and that thread keeps the top k values in a sorted list:
    /// O(n k) steps in one thread. A TopK over a large row, such as the 2048 best keypoints of a score map of 1024 x 752
    /// pixels, then takes seconds. <see cref="Apply"/> replaces each TopK with <c>RadixTopK</c>. On the GPU it runs one
    /// thread group per row: a radix select over the bytes of the keys finds the k-th largest value in a few passes over
    /// the row, the k selected elements go to groupshared memory, and a bitonic sort orders them. With more than
    /// <see cref="SharedSortMax"/> elements to keep, the sort runs in GPU memory. The output is the same as Inference
    /// Engine's: sorted, and among equal values the lower index first. On the CPU, and on the GPU for rows shorter than
    /// <see cref="MinLength"/>, it runs Inference Engine's TopK.
    /// </remarks>
    public static class RadixTopK {

        /// <summary>The shortest row that runs the parallel kernel; shorter rows run Inference Engine's TopK.</summary>
        public const int MinLength = 256;

        /// <summary>The most elements to keep that the kernel sorts in groupshared memory.</summary>
        public const int SharedSortMax = 2048;

        /// <summary>
        /// Replaces each TopK layer of <paramref name="model"/> with a layer that runs a parallel GPU kernel. Apply it
        /// before a worker is created. Do not save the model with <c>ModelWriter</c>.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public static int Apply(Model model) {
            int count = 0;
            for (int i = 0; i < model.layers.Count; i++) {
                if (model.layers[i] is Unity.InferenceEngine.Layers.TopK topK) {
                    model.layers[i] = new Unity.InferenceEngine.Layers.RadixTopK(topK.axis, topK.largest, topK.sorted) {
                        inputs = topK.inputs,
                        outputs = topK.outputs,
                    };
                    count++;
                }
            }
            return count;
        }
    }
}

// In the namespace of the Inference Engine layers, as the layers of Fused.cs: the source generator of Inference Engine
// then adds the layer to the graph (FunctionalLayer). Do not save models with it.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// The TopK layer of Inference Engine, with a parallel GPU kernel (see <see cref="Doji.AI.RadixTopK"/>).
    /// </summary>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input", "k" }, inputCPURead = new[] { 1 })]
    [Outputs(names = new[] { "values", "indices" })]
    partial class RadixTopK : Layer {

        public int axis;
        public bool largest;
        public bool sorted;

        internal override int OutputCount => 2;

        private const int Threads = 256, MaxGroups = 65535;

        private static ComputeFunction s_Select, s_Step, s_Write;
        private static LocalKeyword s_Int;
        private static readonly int XID = Shader.PropertyToID("Xptr"), ValuesID = Shader.PropertyToID("Valuesptr"),
            IndicesID = Shader.PropertyToID("Indicesptr"), ScratchID = Shader.PropertyToID("Scratchptr"),
            InnerLengthID = Shader.PropertyToID("InnerLength"), ReduceLengthID = Shader.PropertyToID("ReduceLength"),
            KID = Shader.PropertyToID("K"), RowsID = Shader.PropertyToID("Rows"), LargestID = Shader.PropertyToID("Largest"),
            LowDigitsID = Shader.PropertyToID("LowDigits"), SortSizeID = Shader.PropertyToID("SortSize"),
            SharedSortID = Shader.PropertyToID("SharedSort"), GroupsXID = Shader.PropertyToID("GroupsX"),
            ThreadsID = Shader.PropertyToID("Threads"), SizeID = Shader.PropertyToID("Size"), StrideID = Shader.PropertyToID("Stride");

        internal static PartialTensor[] InferPartial(PartialTensor input, PartialTensor k, int axis, bool largest, bool sorted) {
            return TopK.InferPartial(input, k, axis, largest, sorted);
        }

        internal override void Execute(ExecutionContext ctx) {
            var X = ctx.storage.GetTensor(inputs[0]);
            int k = ctx.storage.GetInt(inputs[1]);
            int ax = X.shape.Axis(axis);
            var outputShape = new TensorShape(X.shape);
            outputShape[ax] = k;

            var values = ctx.storage.AllocateTensorAndStore(outputs[0], outputShape, X.dataType, ctx.backend.backendType);
            var indices = ctx.storage.AllocateTensorAndStore(outputs[1], outputShape, DataType.Int, ctx.backend.backendType) as Tensor<int>;
            if (outputShape.HasZeroDims()) {
                return;
            }

            int n = X.shape[ax];
            if (ctx.backend is not GPUComputeBackend gpu || n < Doji.AI.RadixTopK.MinLength || k > n) {
                if (X is Tensor<int> xi) {
                    ctx.backend.TopK(xi, values as Tensor<int>, indices, k, ax, largest);
                } else {
                    ctx.backend.TopK(X as Tensor<float>, values as Tensor<float>, indices, k, ax, largest);
                }
                return;
            }

            if (s_Select == null) {
                var shader = Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.RadixTopK");
                s_Select = new ComputeFunction(shader, "TopKSelect");
                s_Step = new ComputeFunction(shader, "TopKBitonicStep");
                s_Write = new ComputeFunction(shader, "TopKWrite");
                s_Int = new LocalKeyword(shader, "INT");
            }

            int inner = X.shape.Strides(ax);
            int rows = X.shape.length / n;
            int sortSize = NextPowerOfTwo(Math.Max(k, 2));
            bool sharedSort = sortSize <= Doji.AI.RadixTopK.SharedSortMax;
            int lowDigits = 0;
            for (uint rest = (uint)(n - 1); rest != 0; rest >>= 8) {
                lowDigits++;
            }

            var cb = gpu.GetCommandBuffer();
            var shaderObj = s_Select.shader;
            cb.SetKeyword(shaderObj, s_Int, X.dataType == DataType.Int);
            cb.SetComputeIntParam(shaderObj, InnerLengthID, inner);
            cb.SetComputeIntParam(shaderObj, ReduceLengthID, n);
            cb.SetComputeIntParam(shaderObj, KID, k);
            cb.SetComputeIntParam(shaderObj, RowsID, rows);
            cb.SetComputeIntParam(shaderObj, LargestID, largest ? 1 : 0);
            cb.SetComputeIntParam(shaderObj, LowDigitsID, lowDigits);
            cb.SetComputeIntParam(shaderObj, SortSizeID, sortSize);
            cb.SetComputeIntParam(shaderObj, SharedSortID, sharedSort ? 1 : 0);

            // The kernel declares the scratch buffer in both modes; with the sort in groupshared memory it uses none of it.
            // It must be its own buffer: Direct3D 11 does not bind one buffer to two UAV slots of a dispatch.
            int scratchLength = sharedSort ? 1 : rows * sortSize * 2;
            var scratch = ctx.storage.AllocateTensor(new TensorShape(scratchLength), DataType.Int, BackendType.GPUCompute) as Tensor<int>;

            cb.SetTensorAsBuffer(s_Select, XID, Pin(X));
            cb.SetTensorAsBuffer(s_Select, ValuesID, Pin(values));
            cb.SetTensorAsBuffer(s_Select, IndicesID, Pin(indices));
            cb.SetTensorAsBuffer(s_Select, ScratchID, Pin(scratch));
            DispatchGroups(cb, s_Select, rows);
            if (sharedSort) {
                ctx.storage.Dispose(scratch);
                return;
            }

            cb.SetTensorAsBuffer(s_Step, ScratchID, Pin(scratch));
            int stepThreads = rows * (sortSize / 2);
            cb.SetComputeIntParam(shaderObj, ThreadsID, stepThreads);
            for (int size = 2; size <= sortSize; size <<= 1) {
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    cb.SetComputeIntParam(shaderObj, SizeID, size);
                    cb.SetComputeIntParam(shaderObj, StrideID, stride);
                    DispatchGroups(cb, s_Step, ComputeHelper.IDivC(stepThreads, Threads));
                }
            }

            int writeThreads = rows * k;
            cb.SetComputeIntParam(shaderObj, ThreadsID, writeThreads);
            cb.SetTensorAsBuffer(s_Write, XID, Pin(X));
            cb.SetTensorAsBuffer(s_Write, ValuesID, Pin(values));
            cb.SetTensorAsBuffer(s_Write, IndicesID, Pin(indices));
            cb.SetTensorAsBuffer(s_Write, ScratchID, Pin(scratch));
            DispatchGroups(cb, s_Write, ComputeHelper.IDivC(writeThreads, Threads));
            ctx.storage.Dispose(scratch);
        }

        /// <summary>Dispatches <paramref name="groups"/> thread groups as GroupsX x GroupsY, under the limit per axis.</summary>
        private static void DispatchGroups(CommandBuffer cb, ComputeFunction fn, int groups) {
            int groupsX = Math.Min(groups, MaxGroups);
            int groupsY = ComputeHelper.IDivC(groups, groupsX);
            if (groupsY > MaxGroups) {
                throw new NotSupportedException($"RadixTopK: {groups} thread groups are above the GPU dispatch limit.");
            }
            cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
            cb.DispatchCompute(fn.shader, fn.kernelIndex, groupsX, groupsY, 1);
        }

        private static int NextPowerOfTwo(int value) {
            int p = 1;
            while (p < value) {
                p <<= 1;
            }
            return p;
        }
    }
}
