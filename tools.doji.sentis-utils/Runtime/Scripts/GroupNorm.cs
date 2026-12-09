using System;
using Unity.InferenceEngine;
using UnityEngine;
using static Unity.InferenceEngine.ComputeTensorData;

// In the namespace of the Inference Engine layers, as the layers of Fused.cs. Do not save models with it.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// <c>nn.GroupNorm</c>, optionally followed by SiLU, in one layer: the normalization over each group of channels
    /// and the affine per channel, as the norms of the resnet blocks of diffusion VAEs and UNets.
    /// </summary>
    /// <remarks>
    /// input is (N, C, ...), scale and bias are (C). Each group of C / groups channels is normalized by its mean and
    /// variance (biased) over the channels and all positions. Without this layer, a GroupNorm in Inference Engine is
    /// a Reshape, an InstanceNormalization, a Reshape, a Mul and an Add, and SiLU one more layer: five full passes over
    /// the tensor more than this layer's two reads and one write.
    /// </remarks>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input", "scale", "bias" })]
    [Outputs(names = new[] { "output" })]
    partial class FusedGroupNormalization : Layer {

        public int groups;
        public float epsilon;
        public bool silu;

        private const int Threads = 256;
        private const int ChunkLength = Threads * 16;
        private const int GroupsX = 32768;

        private static ComputeFunction s_Partial, s_Stats, s_Apply;
        private static readonly int XID = Shader.PropertyToID("Xptr"), SID = Shader.PropertyToID("Sptr"),
            BID = Shader.PropertyToID("Bptr"), OID = Shader.PropertyToID("Optr"), PID = Shader.PropertyToID("Pptr"),
            StatID = Shader.PropertyToID("Statptr"), SegmentLengthID = Shader.PropertyToID("SegmentLength"),
            ChunkLengthID = Shader.PropertyToID("ChunkLength"), ChunksID = Shader.PropertyToID("Chunks"),
            SegmentsID = Shader.PropertyToID("Segments"), LengthID = Shader.PropertyToID("Length"),
            SpatialID = Shader.PropertyToID("Spatial"), ChannelsID = Shader.PropertyToID("Channels"),
            GroupsXID = Shader.PropertyToID("GroupsX"), SiluID = Shader.PropertyToID("Silu"),
            EpsilonID = Shader.PropertyToID("Epsilon");

        internal static PartialTensor InferPartial(PartialTensor input, PartialTensor scale, PartialTensor bias, int groups, float epsilon, bool silu) {
            var shape = input.shape.hasRank ? new DynamicTensorShape(input.shape) : DynamicTensorShape.DynamicRank;
            return PartialTensor.Create(DataType.Float, shape);
        }

        internal override void Execute(ExecutionContext ctx) {
            var x = ctx.storage.GetTensor(inputs[0]) as Tensor<float>;
            var scale = ctx.storage.GetTensor(inputs[1]) as Tensor<float>;
            var bias = ctx.storage.GetTensor(inputs[2]) as Tensor<float>;
            if (x == null || scale == null || bias == null) {
                throw new ArgumentException("FusedGroupNormalization needs float inputs.");
            }
            if (x.shape.rank < 2 || groups < 1 || x.shape[1] % groups != 0) {
                throw new ArgumentException($"FusedGroupNormalization needs (N, C, ...) with C a multiple of {groups}, not {x.shape}.");
            }
            int channels = x.shape[1];
            if (scale.shape.length != channels || bias.shape.length != channels) {
                throw new ArgumentException($"FusedGroupNormalization needs a scale and a bias of {channels} values, not {scale.shape} and {bias.shape}.");
            }
            var backendType = ctx.backend.backendType;
            var output = ctx.storage.AllocateTensorAndStore(outputs[0], x.shape, DataType.Float, backendType) as Tensor<float>;
            int length = x.shape.length;
            if (length == 0) {
                return;
            }
            int spatial = length / (x.shape[0] * channels);
            int segments = x.shape[0] * groups;
            int segmentLength = length / segments;
            if (ctx.backend is GPUComputeBackend gpu) {
                ExecuteOnGpu(ctx, gpu, x, scale, bias, output, length, spatial, channels, segments, segmentLength);
                return;
            }
            if (ctx.backend is CPUBackend) {
                ExecuteOnCpu(x, scale, bias, output, spatial, channels, segments, segmentLength);
                return;
            }
            throw new NotSupportedException($"FusedGroupNormalization does not support the {backendType} backend.");
        }

        private void ExecuteOnGpu(ExecutionContext ctx, GPUComputeBackend gpu, Tensor<float> x, Tensor<float> scale, Tensor<float> bias,
            Tensor<float> output, int length, int spatial, int channels, int segments, int segmentLength) {
            const string shader = "ComputeShaders/Compute.Shaders.GroupNorm";
            s_Partial ??= new ComputeFunction(Resources.Load<ComputeShader>(shader), "GroupNormPartial");
            s_Stats ??= new ComputeFunction(Resources.Load<ComputeShader>(shader), "GroupNormStats");
            s_Apply ??= new ComputeFunction(Resources.Load<ComputeShader>(shader), "GroupNormApply");
            int chunks = (segmentLength + ChunkLength - 1) / ChunkLength;
            var partials = ctx.storage.AllocateTensor(new TensorShape(segments * chunks * 2), DataType.Float, BackendType.GPUCompute) as Tensor<float>;
            var stats = ctx.storage.AllocateTensor(new TensorShape(segments * 2), DataType.Float, BackendType.GPUCompute) as Tensor<float>;
            var cb = gpu.GetCommandBuffer();
            foreach (var fn in new[] { s_Partial, s_Stats, s_Apply }) {
                cb.SetComputeIntParam(fn.shader, SegmentLengthID, segmentLength);
                cb.SetComputeIntParam(fn.shader, ChunkLengthID, ChunkLength);
                cb.SetComputeIntParam(fn.shader, ChunksID, chunks);
                cb.SetComputeIntParam(fn.shader, SegmentsID, segments);
                cb.SetComputeIntParam(fn.shader, LengthID, length);
                cb.SetComputeIntParam(fn.shader, SpatialID, spatial);
                cb.SetComputeIntParam(fn.shader, ChannelsID, channels);
                cb.SetComputeIntParam(fn.shader, SiluID, silu ? 1 : 0);
                cb.SetComputeFloatParam(fn.shader, EpsilonID, epsilon);
            }

            Dispatch(cb, s_Partial, segments * chunks, (fn) => {
                cb.SetTensorAsBuffer(fn, XID, Pin(x));
                cb.SetTensorAsBuffer(fn, PID, Pin(partials));
            });
            Dispatch(cb, s_Stats, segments, (fn) => {
                cb.SetTensorAsBuffer(fn, PID, Pin(partials));
                cb.SetTensorAsBuffer(fn, StatID, Pin(stats));
            });
            Dispatch(cb, s_Apply, (length + Threads - 1) / Threads, (fn) => {
                cb.SetTensorAsBuffer(fn, XID, Pin(x));
                cb.SetTensorAsBuffer(fn, SID, Pin(scale));
                cb.SetTensorAsBuffer(fn, BID, Pin(bias));
                cb.SetTensorAsBuffer(fn, StatID, Pin(stats));
                cb.SetTensorAsBuffer(fn, OID, Pin(output));
            });
            ctx.storage.Dispose(partials);
            ctx.storage.Dispose(stats);
        }

        /// <summary>Dispatches <paramref name="groups"/> thread groups, spread over two axes.</summary>
        private static void Dispatch(UnityEngine.Rendering.CommandBuffer cb, ComputeFunction fn, int groups, Action<ComputeFunction> bind) {
            bind(fn);
            int groupsX = Math.Min(groups, GroupsX);
            cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
            cb.Dispatch(fn, groupsX * Threads, (groups + groupsX - 1) / groupsX, 1);
        }

        private unsafe void ExecuteOnCpu(Tensor<float> x, Tensor<float> scale, Tensor<float> bias, Tensor<float> output,
            int spatial, int channels, int segments, int segmentLength) {
            float* xp = Doji.AI.Fused.Data(x), s = Doji.AI.Fused.Data(scale), b = Doji.AI.Fused.Data(bias), o = Doji.AI.Fused.Data(output);
            for (int segment = 0; segment < segments; segment++) {
                long start = (long)segment * segmentLength;
                double sum = 0;
                for (int i = 0; i < segmentLength; i++) {
                    sum += xp[start + i];
                }
                double mean = sum / segmentLength, squares = 0;
                for (int i = 0; i < segmentLength; i++) {
                    double d = xp[start + i] - mean;
                    squares += d * d;
                }
                float m = (float)mean;
                float rstd = (float)(1.0 / Math.Sqrt(squares / segmentLength + epsilon));
                for (int i = 0; i < segmentLength; i++) {
                    long index = start + i;
                    int c = (int)(index / spatial % channels);
                    float y = (xp[index] - m) * rstd * s[c] + b[c];
                    o[index] = silu ? y / (1f + MathF.Exp(-y)) : y;
                }
            }
        }
    }
}
