using System.Collections.Generic;
using Doji.Gguf;
using Unity.Collections;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI {

    /// <summary>
    /// The tensors of a GGUF file as weights of a <see cref="FunctionalGraph"/>. Each weight stays in the file until
    /// the <see cref="ModelFile"/> of <see cref="Compile"/> creates a worker, and is then converted straight into the
    /// staging memory of the upload.
    /// </summary>
    /// <remarks>
    /// <para>Linear and embedding weights of type Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, MXFP4, TQ1_0 or TQ2_0 stay in their blocks on the device
    /// (<see cref="BlockQuant"/>): <see cref="MatMul"/> and <see cref="Embedding"/> read them with the layers of
    /// BlockQuant, which compute with the values of the dequantization of ggml. Linear and embedding weights of other
    /// types except F32 (F16, BF16, other quantized types) become float16 in the F16 format of BlockQuant, so the
    /// layers read the float16 values directly.</para>
    /// <para>All other weights are converted. F32 tensors stay float32. Tensors of other types become float16, which
    /// the graph casts to float32 where a layer reads them. The float16 values are those of the dequantization of
    /// ggml, rounded to float16.</para>
    /// </remarks>
    public sealed class GgufWeights : IWeights {

        private readonly ExternalWeights _weights;
        private readonly Source _source;
        private readonly Dictionary<string, FunctionalTensor> _added = new();
        private readonly SortedSet<string> _converted = new();

        public GgufFile File { get; }

        public GgufWeights(GgufFile file, FunctionalGraph graph) {
            File = file;
            _source = new Source(file);
            _weights = new ExternalWeights(graph, _source);
        }

        /// <summary>
        /// The tensor <paramref name="name"/> in its row-major shape, or reshaped to <paramref name="shape"/>.
        /// </summary>
        public FunctionalTensor Weight(string name, params int[] shape) => Add(name, false, shape);

        /// <summary>
        /// <c>x @ Wᵀ</c> for the linear weight <paramref name="name"/> (out rows of in values in the file).
        /// </summary>
        public FunctionalTensor MatMul(FunctionalTensor x, string name) {
            var tensor = File.GetTensor(name);
            if (TryPacked(tensor, out var weight, out var format)) {
                return BlockQuant.MatMul(x, weight, format, (int)tensor.Columns, (int)tensor.Rows);
            }
            return F.MatMul(x, Add(name, true, null));
        }

        /// <summary>
        /// <see cref="MatMul"/> with the matrices that <paramref name="indices"/> selects for each token, for a mixture
        /// of experts.
        /// </summary>
        /// <param name="x">(tokens, in) float.</param>
        /// <param name="indices">(tokens, <paramref name="routes"/>) int: the experts of each token.</param>
        /// <param name="name">A tensor of shape (<paramref name="experts"/>, out, in).</param>
        /// <param name="experts">The number of experts in the tensor.</param>
        /// <param name="routes">The number of experts per token.</param>
        /// <returns>(tokens, <paramref name="routes"/>, out) float.</returns>
        public FunctionalTensor ExpertMatMul(FunctionalTensor x, FunctionalTensor indices, string name, int experts, int routes) {
            var shape = Shape(name);
            if (shape.Length != 3 || shape[0] != experts) {
                throw new System.ArgumentException($"{name} must have shape (experts, output, input).");
            }
            var tensor = File.GetTensor(name);
            if (TryPacked(tensor, out var weight, out var format, rank: 3)) {
                return BlockQuant.ExpertMatMul(x, weight, indices, format, shape[2], shape[1], experts);
            }
            var selected = Weight(name).IndexSelect(0, indices.Reshape(new[] { -1 }))
                .Reshape(new[] { -1, routes, shape[1], shape[2] }).Transpose(-1, -2);
            return F.MatMul(x.Unsqueeze(-2), selected).Reshape(new[] { -1, routes, shape[1] });
        }

        /// <summary>The rows <paramref name="ids"/> of the embedding table <paramref name="name"/>.</summary>
        public FunctionalTensor Embedding(string name, FunctionalTensor ids) {
            var tensor = File.GetTensor(name);
            if (TryPacked(tensor, out var weight, out var format)) {
                return BlockQuant.Gather(weight, ids, format, (int)tensor.Columns, (int)tensor.Rows);
            }
            return Add(name, false, null).IndexSelect(0, ids);
        }

        public bool Has(string name) => File.ContainsTensor(name);

        /// <summary>
        /// The tensor <paramref name="name"/> packed for <see cref="BlockQuant"/>, as rows of its innermost dimension,
        /// if it is in one of <paramref name="formats"/> (an F16 or BF16 tensor counts as
        /// <see cref="BlockQuantFormat.F16"/>); otherwise null. For layers outside <see cref="MatMul"/> that read packed
        /// weights, such as the sparse convolutions of sentis-utils.
        /// </summary>
        /// <remarks>
        /// The packed weight of a tensor of any rank is that of a matrix of its innermost dimension by the product of
        /// the others. With blocks along the innermost dimension, it is also the packed weight of the same values in
        /// fewer, longer rows (a (Co, 3, 3, 3, Ci) convolution is a (Co, 27 Ci) matrix).
        /// </remarks>
        public FunctionalTensor PackedWeight(string name, out BlockQuantFormat format, params BlockQuantFormat[] formats) {
            var tensor = File.GetTensor(name);
            bool half = tensor.Type == GgufType.F16 || tensor.Type == GgufType.BF16;
            if (!(half ? System.Array.IndexOf(formats, BlockQuantFormat.F16) >= 0
                       : TryFormat(tensor.Type, out format) && System.Array.IndexOf(formats, format) >= 0)) {
                format = default;
                return null;
            }
            return TryPacked(tensor, out var weight, out format, tensor.Dimensions.Length) ? weight : null;
        }

        /// <inheritdoc/>
        public int[] Shape(string name) => System.Array.ConvertAll(File.GetTensor(name).Shape, d => checked((int)d));

        /// <summary>
        /// Compiles the graph, as <see cref="ExternalWeights.Compile"/> does. Logs a warning for quantized tensors
        /// that became float16.
        /// </summary>
        public ModelFile Compile() {
            if (_converted.Count > 0) {
                UnityEngine.Debug.LogWarning($"{File.Path}: tensors of type {string.Join(", ", _converted)} load as float16, which takes more memory. " +
                    "Linear and embedding weights of type Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, MXFP4, TQ1_0 and TQ2_0 stay quantized on the device.");
            }
            return _weights.Compile();
        }

        private static bool TryFormat(GgufType type, out BlockQuantFormat format) {
            switch (type) {
                case GgufType.Q8_0: format = BlockQuantFormat.Q8_0; return true;
                case GgufType.Q4_K: format = BlockQuantFormat.Q4_K; return true;
                case GgufType.Q6_K: format = BlockQuantFormat.Q6_K; return true;
                case GgufType.Q5_K: format = BlockQuantFormat.Q5_K; return true;
                case GgufType.Q4_0: format = BlockQuantFormat.Q4_0; return true;
                case GgufType.Q4_1: format = BlockQuantFormat.Q4_1; return true;
                case GgufType.Q5_0: format = BlockQuantFormat.Q5_0; return true;
                case GgufType.Q5_1: format = BlockQuantFormat.Q5_1; return true;
                case GgufType.Q2_K: format = BlockQuantFormat.Q2_K; return true;
                case GgufType.Q3_K: format = BlockQuantFormat.Q3_K; return true;
                case GgufType.IQ4_NL: format = BlockQuantFormat.IQ4_NL; return true;
                case GgufType.IQ4_XS: format = BlockQuantFormat.IQ4_XS; return true;
                case GgufType.IQ2_XXS: format = BlockQuantFormat.IQ2_XXS; return true;
                case GgufType.IQ2_XS: format = BlockQuantFormat.IQ2_XS; return true;
                case GgufType.IQ2_S: format = BlockQuantFormat.IQ2_S; return true;
                case GgufType.IQ3_XXS: format = BlockQuantFormat.IQ3_XXS; return true;
                case GgufType.IQ3_S: format = BlockQuantFormat.IQ3_S; return true;
                case GgufType.IQ1_S: format = BlockQuantFormat.IQ1_S; return true;
                case GgufType.IQ1_M: format = BlockQuantFormat.IQ1_M; return true;
                case GgufType.MXFP4: format = BlockQuantFormat.MXFP4; return true;
                case GgufType.TQ1_0: format = BlockQuantFormat.TQ1_0; return true;
                case GgufType.TQ2_0: format = BlockQuantFormat.TQ2_0; return true;
                default: format = default; return false;
            }
        }

        private bool TryPacked(GgufTensorInfo tensor, out FunctionalTensor weight, out BlockQuantFormat format, int rank = 2) {
            weight = null;
            if (!TryFormat(tensor.Type, out format) || !BlockQuant.Fits(format, (int)tensor.Columns)) {
                // Rounded to float16, which the layers read without a cast of the whole weight to float32.
                format = BlockQuantFormat.F16;
            }
            if (tensor.Dimensions.Length != rank || tensor.Type == GgufType.F32 || !GgufConvert.IsSupported(tensor.Type) ||
                !BlockQuant.Fits(format, (int)tensor.Columns)) {
                format = default;
                return false;
            }
            if (format == BlockQuantFormat.F16 && tensor.Type != GgufType.F16 && tensor.Type != GgufType.BF16) {
                _converted.Add(tensor.Type.ToString());
            }
            string key = $"{tensor.Name}|{format}";
            if (!_added.TryGetValue(key, out weight)) {
                _source.Specs[key] = new Spec { Tensor = tensor, Packed = true, Format = format };
                weight = _weights.Add(key, DataType.Int, BlockQuant.PackedShape(format, (int)tensor.Columns, (int)tensor.Rows));
                _added[key] = weight;
            }
            return true;
        }

        private FunctionalTensor Add(string name, bool transpose, int[] shape) {
            var tensor = File.GetTensor(name);
            if (!GgufConvert.IsSupported(tensor.Type)) {
                throw new System.NotSupportedException($"Tensor {tensor} of {File.Path} has a type that tools.doji.formats.gguf does not convert.");
            }
            if (shape == null || shape.Length == 0) {
                long[] source = tensor.Shape;
                if (transpose) {
                    shape = new[] { (int)tensor.Columns, (int)tensor.Rows };
                } else {
                    shape = new int[source.Length];
                    for (int i = 0; i < source.Length; i++) {
                        shape[i] = checked((int)source[i]);
                    }
                }
            }
            var output = tensor.Type == GgufType.F32 ? GgufOutput.Float32 : GgufOutput.Float16;
            string key = $"{name}{(transpose ? "|T" : "")}|{string.Join(",", shape)}";
            if (_added.TryGetValue(key, out var added)) {
                return added;
            }
            if (tensor.Type != GgufType.F32 && tensor.Type != GgufType.F16 && tensor.Type != GgufType.BF16) {
                _converted.Add(tensor.Type.ToString());
            }
            _source.Specs[key] = new Spec { Tensor = tensor, Output = output, Transpose = transpose };
            var weight = _weights.Add(key, output == GgufOutput.Float32 ? DataType.Float : DataType.Short, new TensorShape(shape));
            // One cast for all the layers that read the weight.
            added = output == GgufOutput.Float32 ? weight : weight.Type(DataType.Float);
            _added[key] = added;
            return added;
        }

        private sealed class Spec {
            public GgufTensorInfo Tensor;
            public GgufOutput Output;
            public bool Transpose;
            public bool Packed;
            public BlockQuantFormat Format;
        }

        private sealed class Source : IWeightSource {

            private readonly GgufFile _file;
            public readonly Dictionary<string, Spec> Specs = new();

            public Source(GgufFile file) => _file = file;

            public void Read(string key, NativeArray<byte> destination) {
                var spec = Specs[key];
                if (spec.Packed && spec.Format == BlockQuantFormat.F16) {
                    // The packed F16 weight is the float16 values in their row-major order.
                    _file.ReadTensor(spec.Tensor, GgufOutput.Float16, false, destination);
                    return;
                }
                if (!spec.Packed) {
                    _file.ReadTensor(spec.Tensor, spec.Output, spec.Transpose, destination);
                    return;
                }
                using var blocks = new NativeArray<byte>(checked((int)spec.Tensor.ByteCount), Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
                _file.ReadTensor(spec.Tensor, blocks);
                BlockQuant.Pack(spec.Format, blocks, (int)spec.Tensor.Columns, (int)spec.Tensor.Rows, destination);
            }
        }
    }
}
