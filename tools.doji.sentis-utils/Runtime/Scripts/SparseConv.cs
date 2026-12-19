using System;
using System.Collections.Generic;
using Unity.InferenceEngine;
using UnityEngine;
using static Unity.InferenceEngine.ComputeTensorData;

namespace Doji.AI {

    /// <summary>
    /// Submanifold sparse 3D convolution: the convolution of the features of the occupied voxels of a grid, read only
    /// at those voxels, as the sparse convolutions of the TRELLIS and TRELLIS.2 decoders (spconv's
    /// <c>SubMConv3d</c>, flex_gemm's <c>sparse_submanifold_conv3d</c>).
    /// </summary>
    /// <remarks>
    /// A sparse tensor is N voxels with integer coordinates (N, 3) and features (N, C). <see cref="NeighborMap"/>
    /// finds, for each voxel, the index of the voxel at each of the 27 offsets of a 3 x 3 x 3 kernel, or -1. A model
    /// computes it once per set of coordinates and passes it to every <see cref="Submanifold3x3x3"/> on them.
    /// </remarks>
    public static class SparseConv {

        /// <summary>The number of offsets of a 3 x 3 x 3 kernel.</summary>
        public const int KernelVolume = 27;

        /// <summary>
        /// The neighbor map of a set of voxels: (N, 27) int, the index of the voxel at offset v of each voxel, or -1
        /// where there is none. Offset v = 9 a + 3 b + c is (a - 1, b - 1, c - 1) on the three coordinates, as
        /// flex_gemm orders them.
        /// </summary>
        /// <param name="coords">(N, 3) int, the coordinates of the voxels, each in [0, <paramref name="resolution"/>).
        /// No two voxels may share coordinates.</param>
        /// <param name="resolution">The side of the grid, at most 1024.</param>
        public static FunctionalTensor NeighborMap(FunctionalTensor coords, int resolution) {
            if (resolution < 1 || resolution > SparseNeighborMapLimits.MaxResolution) {
                throw new ArgumentOutOfRangeException(nameof(resolution), $"The grid side must be in [1, {SparseNeighborMapLimits.MaxResolution}], not {resolution}.");
            }
            return FunctionalLayer.SparseNeighborMap(coords, resolution);
        }

        /// <summary>
        /// A submanifold 3 x 3 x 3 convolution: <c>output[n] = bias + sum over v of W[v] x[neighbor(n, v)]</c>, with 0
        /// for a missing neighbor. Cross-correlation, as torch's conv3d.
        /// </summary>
        /// <param name="input">(N, Ci) the features of the voxels.</param>
        /// <param name="neighbors">(N, 27) int from <see cref="NeighborMap"/>.</param>
        /// <param name="weight">(Co, 27 * Ci): the weight of flex_gemm, (Co, 3, 3, 3, Ci), with the kernel axes
        /// flattened. A torch Conv3d weight (Co, Ci, 3, 3, 3) is its permute(0, 2, 3, 4, 1).</param>
        /// <param name="bias">(Co), or null.</param>
        /// <returns>(N, Co).</returns>
        public static FunctionalTensor Submanifold3x3x3(FunctionalTensor input, FunctionalTensor neighbors, FunctionalTensor weight,
            FunctionalTensor bias = null) {
            return FunctionalLayer.SparseSubmanifoldConv3D(input, neighbors, weight, bias ?? Functional.Constant(new[] { 0f }), bias != null, -1, 0);
        }

        /// <summary>
        /// <see cref="Submanifold3x3x3(FunctionalTensor, FunctionalTensor, FunctionalTensor, FunctionalTensor)"/> with
        /// the weight packed by <see cref="BlockQuant"/>: the (Co, 27 Ci) weight in <see cref="BlockQuantFormat.F16"/>
        /// or <see cref="BlockQuantFormat.Q8_0"/>, as <see cref="BlockQuant.Pack(BlockQuantFormat, byte[], int, int)"/>
        /// packs it with rows of 27 Ci values. The kernel reads it as it is: the weight takes 2 or about 1.06 bytes per
        /// value on the GPU, and no float32 copy exists.
        /// </summary>
        /// <remarks>
        /// A ggml tensor of shape (Co, 3, 3, 3, Ci) packs to the same ints as one of (Co, 27 Ci), with rows of Ci
        /// values, when Ci is a multiple of the block size (2 for F16, 32 for Q8_0).
        /// </remarks>
        /// <param name="weight">The packed weight, of <see cref="BlockQuant.PackedShape"/>(format, 27 Ci, Co).</param>
        /// <param name="outChannels">Co.</param>
        public static FunctionalTensor Submanifold3x3x3(FunctionalTensor input, FunctionalTensor neighbors, FunctionalTensor weight,
            BlockQuantFormat format, int outChannels, FunctionalTensor bias = null) {
            if (format != BlockQuantFormat.F16 && format != BlockQuantFormat.Q8_0) {
                throw new ArgumentException($"The sparse convolution reads F16 and Q8_0 weights, not {format}.", nameof(format));
            }
            return FunctionalLayer.SparseSubmanifoldConv3D(input, neighbors, weight, bias ?? Functional.Constant(new[] { 0f }), bias != null,
                (int)format, outChannels);
        }

        /// <summary>Whether <see cref="Submanifold3x3x3(FunctionalTensor, FunctionalTensor, FunctionalTensor, BlockQuantFormat, int, FunctionalTensor)"/>
        /// reads weights of <paramref name="format"/> with <paramref name="inChannels"/> input channels.</summary>
        public static bool Supports(BlockQuantFormat format, int inChannels) =>
            (format == BlockQuantFormat.F16 || format == BlockQuantFormat.Q8_0) && BlockQuant.Fits(format, 27 * inChannels);
    }

    internal static class SparseNeighborMapLimits {
        /// <summary>Keys of (x R + y) R + z stay below 2^30 for R up to 1024, under the empty key 0xFFFFFFFF.</summary>
        public const int MaxResolution = 1024;
    }
}

// In the namespace of the Inference Engine layers: the source generator adds them to the functional API. Do not save
// models with them.
namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// The neighbor map of <see cref="Doji.AI.SparseConv.NeighborMap"/>: a GPU hash table of the coordinates (open
    /// addressing, linear probing, filled with atomic compare-exchange), then one lookup per voxel and offset.
    /// </summary>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "coords" })]
    [Outputs(names = new[] { "neighbors" })]
    partial class SparseNeighborMap : Layer {

        public int resolution;

        private const int Threads = 256, GroupsX = 32768;
        private static ComputeFunction s_Clear, s_Insert, s_Lookup;
        private static readonly int CoordsID = Shader.PropertyToID("Coordsptr"), KeysID = Shader.PropertyToID("Keysptr"),
            ValuesID = Shader.PropertyToID("Valuesptr"), NeighborsID = Shader.PropertyToID("Neighborsptr"),
            CountID = Shader.PropertyToID("Count"), TableMaskID = Shader.PropertyToID("TableMask"),
            ResolutionID = Shader.PropertyToID("Resolution"), GroupsXID = Shader.PropertyToID("GroupsX");

        internal static PartialTensor InferPartial(PartialTensor coords, int resolution) {
            if (!coords.shape.hasRank) {
                return PartialTensor.Create(DataType.Int);
            }
            var shape = new DynamicTensorShape(coords.shape);
            shape[-1] = DynamicTensorDim.Int(Doji.AI.SparseConv.KernelVolume);
            return PartialTensor.Create(DataType.Int, shape);
        }

        internal override void Execute(ExecutionContext ctx) {
            var coords = ctx.storage.GetTensor(inputs[0]) as Tensor<int>;
            if (coords == null || coords.shape.rank != 2 || coords.shape[1] != 3) {
                throw new ArgumentException($"SparseNeighborMap needs int coordinates (N, 3), not {ctx.storage.GetTensor(inputs[0])?.shape}.");
            }
            int count = coords.shape[0];
            var output = ctx.storage.AllocateTensorAndStore(outputs[0], new TensorShape(count, Doji.AI.SparseConv.KernelVolume),
                DataType.Int, ctx.backend.backendType) as Tensor<int>;
            if (count == 0) {
                return;
            }
            if (ctx.backend is GPUComputeBackend gpu) {
                ExecuteOnGpu(ctx, gpu, coords, output, count);
                return;
            }
            if (ctx.backend is CPUBackend) {
                ExecuteOnCpu(coords, output, count);
                return;
            }
            throw new NotSupportedException($"SparseNeighborMap does not support the {ctx.backend.backendType} backend.");
        }

        private void ExecuteOnGpu(ExecutionContext ctx, GPUComputeBackend gpu, Tensor<int> coords, Tensor<int> output, int count) {
            const string shader = "ComputeShaders/Compute.Shaders.SparseConv";
            s_Clear ??= new ComputeFunction(Resources.Load<ComputeShader>(shader), "HashClear");
            s_Insert ??= new ComputeFunction(Resources.Load<ComputeShader>(shader), "HashInsert");
            s_Lookup ??= new ComputeFunction(Resources.Load<ComputeShader>(shader), "HashLookup");
            // A load factor of at most 1/2 keeps the probes short.
            int table = 64;
            while (table < 2 * count) {
                table *= 2;
            }
            var keys = ctx.storage.AllocateTensor(new TensorShape(table), DataType.Int, BackendType.GPUCompute) as Tensor<int>;
            var values = ctx.storage.AllocateTensor(new TensorShape(table), DataType.Int, BackendType.GPUCompute) as Tensor<int>;
            var cb = gpu.GetCommandBuffer();
            foreach (var fn in new[] { s_Clear, s_Insert, s_Lookup }) {
                cb.SetComputeIntParam(fn.shader, CountID, count);
                cb.SetComputeIntParam(fn.shader, TableMaskID, table - 1);
                cb.SetComputeIntParam(fn.shader, ResolutionID, resolution);
            }
            Dispatch(cb, s_Clear, table, fn => cb.SetTensorAsBuffer(fn, KeysID, Pin(keys)));
            Dispatch(cb, s_Insert, count, fn => {
                cb.SetTensorAsBuffer(fn, CoordsID, Pin(coords));
                cb.SetTensorAsBuffer(fn, KeysID, Pin(keys));
                cb.SetTensorAsBuffer(fn, ValuesID, Pin(values));
            });
            Dispatch(cb, s_Lookup, count * Doji.AI.SparseConv.KernelVolume, fn => {
                cb.SetTensorAsBuffer(fn, CoordsID, Pin(coords));
                cb.SetTensorAsBuffer(fn, KeysID, Pin(keys));
                cb.SetTensorAsBuffer(fn, ValuesID, Pin(values));
                cb.SetTensorAsBuffer(fn, NeighborsID, Pin(output));
            });
            ctx.storage.Dispose(keys);
            ctx.storage.Dispose(values);
        }

        /// <summary>Dispatches one thread per item, in groups of <see cref="Threads"/> spread over two axes.</summary>
        private static void Dispatch(UnityEngine.Rendering.CommandBuffer cb, ComputeFunction fn, int items, Action<ComputeFunction> bind) {
            bind(fn);
            int groups = (items + Threads - 1) / Threads;
            int groupsX = Math.Min(groups, GroupsX);
            cb.SetComputeIntParam(fn.shader, GroupsXID, groupsX);
            cb.Dispatch(fn, groupsX * Threads, (groups + groupsX - 1) / groupsX, 1);
        }

        private void ExecuteOnCpu(Tensor<int> coords, Tensor<int> output, int count) {
            int[] c = coords.DownloadToArray();
            long Key(int x, int y, int z) => ((long)x * resolution + y) * resolution + z;
            var index = new Dictionary<long, int>(count);
            for (int n = 0; n < count; n++) {
                index[Key(c[3 * n], c[3 * n + 1], c[3 * n + 2])] = n;
            }
            var neighbors = new int[count * Doji.AI.SparseConv.KernelVolume];
            for (int n = 0; n < count; n++) {
                for (int v = 0; v < Doji.AI.SparseConv.KernelVolume; v++) {
                    int x = c[3 * n] + v / 9 - 1, y = c[3 * n + 1] + v / 3 % 3 - 1, z = c[3 * n + 2] + v % 3 - 1;
                    bool inside = x >= 0 && y >= 0 && z >= 0 && x < resolution && y < resolution && z < resolution;
                    neighbors[n * Doji.AI.SparseConv.KernelVolume + v] = inside && index.TryGetValue(Key(x, y, z), out int i) ? i : -1;
                }
            }
            output.Upload(neighbors);
        }
    }

    /// <summary>
    /// The convolution of <see cref="Doji.AI.SparseConv.Submanifold3x3x3"/>: a tiled matrix product of the (N, 27 Ci)
    /// matrix of the gathered neighbor features, which is never stored, with the transposed weight. Each group
    /// computes 64 voxels by 64 output channels; the tile of the gathered matrix is read through the neighbor map.
    /// With <see cref="format"/> -1 the weight is float (Co, 27 Ci); else it is packed by BlockQuant in that format
    /// (F16 or Q8_0), with <see cref="outChannels"/> rows of 27 Ci values.
    /// </summary>
    [Operator(category = "Custom")]
    [Inputs(names = new[] { "input", "neighbors", "weight", "bias" })]
    [Outputs(names = new[] { "output" })]
    partial class SparseSubmanifoldConv3D : Layer {

        public bool hasBias;
        public int format;
        public int outChannels;

        private const int Tile = 64, MaxGroups = 65535;
        private static ComputeFunction s_Conv, s_ConvF16, s_ConvQ8;
        private static readonly int XID = Shader.PropertyToID("Xptr"), NeighborsID = Shader.PropertyToID("Neighborsptr"),
            WID = Shader.PropertyToID("Wptr"), BID = Shader.PropertyToID("Bptr"), OID = Shader.PropertyToID("Optr"),
            CountID = Shader.PropertyToID("Count"), InChannelsID = Shader.PropertyToID("InChannels"),
            OutChannelsID = Shader.PropertyToID("OutChannels"), HasBiasID = Shader.PropertyToID("HasBias"),
            RowTilesYID = Shader.PropertyToID("RowTilesY"), FirstRowTileID = Shader.PropertyToID("FirstRowTile");

        /// <summary>
        /// The most multiply-adds in one dispatch, except that a dispatch computes at least 64 voxels. An RTX 3060
        /// computes about 10^12 per second, and Windows resets the GPU when it works on one submission for 2 seconds.
        /// </summary>
        internal static long MaxProductsPerDispatch { get; set; } = 250000000000;

        internal static PartialTensor InferPartial(PartialTensor input, PartialTensor neighbors, PartialTensor weight, PartialTensor bias,
            bool hasBias, int format, int outChannels) {
            if (!input.shape.hasRank || (format < 0 && !weight.shape.hasRank)) {
                return PartialTensor.Create(DataType.Float);
            }
            var shape = new DynamicTensorShape(input.shape);
            shape[-1] = format < 0 ? weight.shape[0] : DynamicTensorDim.Int(outChannels);
            return PartialTensor.Create(DataType.Float, shape);
        }

        internal override void Execute(ExecutionContext ctx) {
            var x = ctx.storage.GetTensor(inputs[0]) as Tensor<float>;
            var neighbors = ctx.storage.GetTensor(inputs[1]) as Tensor<int>;
            var weightTensor = ctx.storage.GetTensor(inputs[2]);
            var weight = weightTensor as Tensor<float>;
            var packed = weightTensor as Tensor<int>;
            var bias = ctx.storage.GetTensor(inputs[3]) as Tensor<float>;
            if (x == null || neighbors == null || (format < 0 ? weight == null : packed == null) || bias == null) {
                throw new ArgumentException("SparseSubmanifoldConv3D needs float features and bias, an int neighbor map, and a float weight or an int packed one.");
            }
            int volume = Doji.AI.SparseConv.KernelVolume;
            if (x.shape.rank != 2 || neighbors.shape.rank != 2 || neighbors.shape[0] != x.shape[0] || neighbors.shape[1] != volume) {
                throw new ArgumentException($"SparseSubmanifoldConv3D needs features (N, Ci) and a neighbor map (N, {volume}), not {x.shape} and {neighbors.shape}.");
            }
            int count = x.shape[0], inChannels = x.shape[1], outChannels = format < 0 ? weight.shape[0] : this.outChannels;
            if (format < 0) {
                if (weight.shape.rank != 2 || weight.shape[1] != volume * inChannels) {
                    throw new ArgumentException($"SparseSubmanifoldConv3D needs a weight ({outChannels}, {volume * inChannels}), not {weight.shape}.");
                }
            } else {
                var f = (Doji.AI.BlockQuantFormat)format;
                if (!Doji.AI.SparseConv.Supports(f, inChannels) ||
                    packed.shape != Doji.AI.BlockQuant.PackedShape(f, volume * inChannels, outChannels)) {
                    throw new ArgumentException($"SparseSubmanifoldConv3D needs a {f} weight of {outChannels} rows of {volume * inChannels} values, not {packed.shape} ints.");
                }
            }
            if (hasBias && bias.shape.length != outChannels) {
                throw new ArgumentException($"SparseSubmanifoldConv3D needs a bias of {outChannels} values, not {bias.shape}.");
            }
            var output = ctx.storage.AllocateTensorAndStore(outputs[0], new TensorShape(count, outChannels), DataType.Float,
                ctx.backend.backendType) as Tensor<float>;
            if (count == 0 || outChannels == 0) {
                return;
            }
            if (ctx.backend is GPUComputeBackend gpu) {
                int rowTiles = (count + Tile - 1) / Tile;
                long productsPerTile = (long)Tile * volume * inChannels * outChannels;
                int tilesPerDispatch = (int)Math.Clamp(MaxProductsPerDispatch / productsPerTile, 1, rowTiles);
                const string shader = "ComputeShaders/Compute.Shaders.SparseConv";
                ComputeFunction fn;
                switch ((Doji.AI.BlockQuantFormat)format) {
                    case Doji.AI.BlockQuantFormat.F16 when format >= 0:
                        fn = s_ConvF16 ??= new ComputeFunction(Resources.Load<ComputeShader>(shader), "SubmanifoldConvF16");
                        break;
                    case Doji.AI.BlockQuantFormat.Q8_0 when format >= 0:
                        fn = s_ConvQ8 ??= new ComputeFunction(Resources.Load<ComputeShader>(shader), "SubmanifoldConvQ8_0");
                        break;
                    default:
                        fn = s_Conv ??= new ComputeFunction(Resources.Load<ComputeShader>(shader), "SubmanifoldConv");
                        break;
                }
                var cb = gpu.GetCommandBuffer();
                for (int first = 0; first < rowTiles; first += tilesPerDispatch) {
                    int tiles = Math.Min(tilesPerDispatch, rowTiles - first), rowTilesY = Math.Min(tiles, MaxGroups);
                    if (tilesPerDispatch < rowTiles) {
                        Doji.AI.WorkerScheduling.SubmitWithinLayer(cb);
                    }
                    cb.SetComputeIntParam(fn.shader, CountID, count);
                    cb.SetComputeIntParam(fn.shader, InChannelsID, inChannels);
                    cb.SetComputeIntParam(fn.shader, OutChannelsID, outChannels);
                    cb.SetComputeIntParam(fn.shader, HasBiasID, hasBias ? 1 : 0);
                    cb.SetComputeIntParam(fn.shader, RowTilesYID, rowTilesY);
                    cb.SetComputeIntParam(fn.shader, FirstRowTileID, first);
                    cb.SetTensorAsBuffer(fn, XID, Pin(x));
                    cb.SetTensorAsBuffer(fn, NeighborsID, Pin(neighbors));
                    cb.SetTensorAsBuffer(fn, WID, format < 0 ? Pin(weight) : Pin(packed));
                    cb.SetTensorAsBuffer(fn, BID, Pin(bias));
                    cb.SetTensorAsBuffer(fn, OID, Pin(output));
                    cb.Dispatch(fn, (outChannels + Tile - 1) / Tile * 256, rowTilesY, (tiles + rowTilesY - 1) / rowTilesY);
                }
                return;
            }
            if (ctx.backend is CPUBackend) {
                ExecuteOnCpu(x, neighbors, format < 0 ? weight.DownloadToArray() : Dequantize(packed, volume * inChannels, outChannels),
                    bias, output, count, inChannels, outChannels);
                return;
            }
            throw new NotSupportedException($"SparseSubmanifoldConv3D does not support the {ctx.backend.backendType} backend.");
        }

        /// <summary>The packed weight as float32, (n, k) row by row.</summary>
        private unsafe float[] Dequantize(Tensor<int> packed, int k, int n) {
            int[] ints = packed.DownloadToArray();
            var w = new float[(long)n * k];
            fixed (int* p = ints) {
                fixed (float* d = w) {
                    for (int row = 0; row < n; row++) {
                        Doji.AI.BlockQuant.DequantizeRow((Doji.AI.BlockQuantFormat)format, (byte*)p, k, n, row, d + (long)row * k);
                    }
                }
            }
            return w;
        }

        private void ExecuteOnCpu(Tensor<float> x, Tensor<int> neighbors, float[] w, Tensor<float> bias, Tensor<float> output,
            int count, int inChannels, int outChannels) {
            float[] xs = x.DownloadToArray(), b = bias.DownloadToArray();
            int[] nb = neighbors.DownloadToArray();
            int volume = Doji.AI.SparseConv.KernelVolume, k = volume * inChannels;
            var o = new float[count * outChannels];
            for (int n = 0; n < count; n++) {
                for (int co = 0; co < outChannels; co++) {
                    float sum = hasBias ? b[co] : 0f;
                    for (int v = 0; v < volume; v++) {
                        int i = nb[n * volume + v];
                        if (i < 0) {
                            continue;
                        }
                        for (int ci = 0; ci < inChannels; ci++) {
                            sum += w[co * k + v * inChannels + ci] * xs[i * inChannels + ci];
                        }
                    }
                    o[n * outChannels + co] = sum;
                }
            }
            output.Upload(o);
        }
    }
}
