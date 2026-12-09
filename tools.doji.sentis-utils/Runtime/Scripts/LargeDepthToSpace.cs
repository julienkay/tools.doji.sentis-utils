using System;
using Unity.InferenceEngine;
using UnityEngine;
using static Unity.InferenceEngine.ComputeTensorData;

// In the namespace of the Inference Engine layers, as the layers of Fused.cs: the source generator of Inference Engine
// then adds the layer to the graph (FunctionalLayer). Do not save models with it.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// The DepthToSpace layer of Inference Engine for outputs of any size.
    /// </summary>
    /// <remarks>
    /// Inference Engine's GPU DepthToSpace dispatches (output height x output width / 8) thread groups on one axis.
    /// Above 65535 groups, 524280 output pixels (for example 768 x 768), the dispatch does not run: the output is
    /// wrong, and the log shows only a warning ("Exceeded safe compute dispatch group count limit per dimension") and
    /// an error ("Thread group count is above the maximum allowed limit"). This layer spreads its thread groups over
    /// two axes. Same modes and same results as DepthToSpace.
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input" })]
    [Outputs(names = new[] { "output" })]
    partial class LargeDepthToSpace : Layer {

        public int blocksize;
        public DepthToSpaceMode mode;

        private const int Threads = 256;
        private const int GroupsX = 32768;

        private static ComputeFunction s_Function;
        private static readonly int XID = Shader.PropertyToID("Xptr"), OID = Shader.PropertyToID("Optr"),
            LengthID = Shader.PropertyToID("Length"), GroupsXID = Shader.PropertyToID("GroupsX"),
            BlocksizeID = Shader.PropertyToID("Blocksize"), CrdID = Shader.PropertyToID("ColumnRowDepth"),
            OutChannelsID = Shader.PropertyToID("OutChannels"), OutHeightID = Shader.PropertyToID("OutHeight"),
            OutWidthID = Shader.PropertyToID("OutWidth"), InHeightID = Shader.PropertyToID("InHeight"),
            InWidthID = Shader.PropertyToID("InWidth");

        internal static PartialTensor InferPartial(PartialTensor input, int blocksize, DepthToSpaceMode mode) {
            var shape = input.shape;
            shape.DeclareRank(4);
            return PartialTensor.Create(input.dataType, new DynamicTensorShape(shape[0], shape[1] / (blocksize * blocksize),
                shape[2] * blocksize, shape[3] * blocksize));
        }

        internal override void Execute(ExecutionContext ctx) {
            var x = ctx.storage.GetTensor(inputs[0]);
            if (x.shape.rank != 4 || blocksize < 1 || x.shape[1] % (blocksize * blocksize) != 0) {
                throw new ArgumentException($"LargeDepthToSpace needs (N, C r^2, H, W) for r = {blocksize}, not {x.shape}.");
            }
            var shape = new TensorShape(x.shape[0], x.shape[1] / (blocksize * blocksize), x.shape[2] * blocksize, x.shape[3] * blocksize);
            var backendType = ctx.backend.backendType;
            var output = ctx.storage.AllocateTensorAndStore(outputs[0], shape, x.dataType, backendType);
            int length = shape.length;
            if (length == 0) {
                return;
            }
            if (ctx.backend is GPUComputeBackend gpu) {
                s_Function ??= new ComputeFunction(Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.DepthToSpace"), "DepthToSpace");
                var fn = s_Function;
                int groups = (length + Threads - 1) / Threads;
                int groupsX = Math.Min(groups, GroupsX);
                var cb = gpu.GetCommandBuffer();
                cb.SetComputeIntParam(fn.shader, LengthID, length);
                cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
                cb.SetComputeIntParam(fn.shader, BlocksizeID, blocksize);
                cb.SetComputeIntParam(fn.shader, CrdID, mode == DepthToSpaceMode.ColumnRowDepth ? 1 : 0);
                cb.SetComputeIntParam(fn.shader, OutChannelsID, shape[1]);
                cb.SetComputeIntParam(fn.shader, OutHeightID, shape[2]);
                cb.SetComputeIntParam(fn.shader, OutWidthID, shape[3]);
                cb.SetComputeIntParam(fn.shader, InHeightID, x.shape[2]);
                cb.SetComputeIntParam(fn.shader, InWidthID, x.shape[3]);
                cb.SetTensorAsBuffer(fn, XID, Pin(x));
                cb.SetTensorAsBuffer(fn, OID, Pin(output));
                cb.Dispatch(fn, groupsX * Threads, (groups + groupsX - 1) / groupsX, 1);
                return;
            }
            // The CPU backend has no dispatch limit.
            ctx.backend.DepthToSpace(x, output, blocksize, mode);
        }
    }
}
