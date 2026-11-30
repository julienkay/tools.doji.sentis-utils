using System;
using System.Collections.Generic;
using Unity.Collections;
using Unity.InferenceEngine;

namespace Doji.AI {

    /// <summary>
    /// Gives the data of the weights of a model built with <see cref="ExternalWeights"/>, for example from a file
    /// format that Inference Engine does not read. A <see cref="ModelFile"/> asks for each weight when it needs it,
    /// and disposes the source with itself when the source is <see cref="IDisposable"/>.
    /// </summary>
    public interface IWeightSource {

        /// <summary>
        /// Writes the data of the weight <paramref name="key"/> into <paramref name="destination"/>, in the data type
        /// and shape it was added with: <c>destination.Length</c> bytes, row-major. A float16 weight
        /// (<see cref="DataType.Short"/>) is IEEE half precision.
        /// </summary>
        void Read(string key, NativeArray<byte> destination);
    }

    /// <summary>
    /// The tensors of a weights file as weights of a <see cref="FunctionalGraph"/>, whatever the file format
    /// (for example GGUF or safetensors). A model builder written against this interface loads from every format that
    /// implements it. Tensor names are those of the file: a builder maps them itself.
    /// </summary>
    public interface IWeights {

        /// <summary>Whether the file has the tensor <paramref name="name"/>.</summary>
        bool Has(string name);

        /// <summary>The row-major shape of the tensor <paramref name="name"/>, as PyTorch gives it.</summary>
        int[] Shape(string name);

        /// <summary>
        /// The tensor <paramref name="name"/> as float, in its row-major shape, or reshaped to <paramref name="shape"/>.
        /// </summary>
        FunctionalTensor Weight(string name, params int[] shape);

        /// <summary>
        /// <c>x @ Wᵀ</c> for the linear weight <paramref name="name"/> of shape [out, in], as PyTorch's
        /// <c>nn.Linear</c> stores it, or [out, in, 1, 1] of a 1x1 convolution. A format may keep the weight quantized
        /// on the device.
        /// </summary>
        FunctionalTensor MatMul(FunctionalTensor x, string name);

        /// <summary>The rows <paramref name="ids"/> of the embedding table <paramref name="name"/>.</summary>
        FunctionalTensor Embedding(string name, FunctionalTensor ids);

        /// <summary>
        /// Compiles the graph to a <see cref="ModelFile"/> whose weights come from the file, as
        /// <see cref="ExternalWeights.Compile"/> does. Add the outputs to the graph first.
        /// </summary>
        ModelFile Compile();
    }

    /// <summary>
    /// Weights of a <see cref="FunctionalGraph"/> whose data comes from an <see cref="IWeightSource"/> instead of
    /// managed arrays. Build the graph with <see cref="Add"/> for each weight, then <see cref="Compile"/> it to a
    /// <see cref="ModelFile"/>, which reads each weight from the source when it creates a worker.
    /// </summary>
    /// <remarks>
    /// While the graph is built and compiled, each weight is a graph input with a fixed shape. The optimizer sees
    /// only the shapes, so it neither folds nor copies weight data. A pass that would fold a weight (a Cast of a
    /// float16 weight, for example) leaves the layer in the model. <see cref="Compile"/> then makes each input a
    /// constant without data.
    /// </remarks>
    public sealed class ExternalWeights {

        private const string Prefix = "external_weight/";

        private readonly FunctionalGraph _graph;
        private readonly IWeightSource _source;
        private readonly List<(string Key, DataType DataType, TensorShape Shape)> _weights = new();
        private readonly Dictionary<string, FunctionalTensor> _byKey = new();

        public ExternalWeights(FunctionalGraph graph, IWeightSource source) {
            _graph = graph ?? throw new ArgumentNullException(nameof(graph));
            _source = source ?? throw new ArgumentNullException(nameof(source));
        }

        /// <summary>
        /// Adds the weight <paramref name="key"/> of the source to the graph. Adding a key again returns the same
        /// tensor.
        /// </summary>
        /// <param name="dataType"><see cref="DataType.Float"/>, <see cref="DataType.Short"/> (float16 data, to be
        /// cast to float with <see cref="FunctionalTensor.Type"/>), <see cref="DataType.Int"/> or
        /// <see cref="DataType.Byte"/>.</param>
        public FunctionalTensor Add(string key, DataType dataType, TensorShape shape) {
            if (_byKey.TryGetValue(key, out var existing)) {
                var (_, type, s) = _weights.Find(w => w.Key == key);
                if (type != dataType || s != shape) {
                    throw new ArgumentException($"Weight {key} was added as {type} {s}, not {dataType} {shape}.");
                }
                return existing;
            }
            var input = _graph.AddInput(dataType, shape, Prefix + _weights.Count);
            _weights.Add((key, dataType, shape));
            _byKey[key] = input;
            return input;
        }

        /// <summary>
        /// Compiles the graph, as <see cref="FunctionalGraph.Compile()"/> does, and returns a
        /// <see cref="ModelFile"/> whose weights come from the source. Add the outputs to the graph first.
        /// </summary>
        public ModelFile Compile() {
            Model model = _graph.Compile();
            var keys = new Dictionary<int, string>();
            var inputs = new List<Model.Input>();
            foreach (var input in model.inputs) {
                if (!input.name.StartsWith(Prefix, StringComparison.Ordinal)) {
                    inputs.Add(input);
                    continue;
                }
                var (key, dataType, shape) = _weights[int.Parse(input.name.Substring(Prefix.Length))];
                model.constants.Add(new Constant(input.index, shape, checked(shape.length * ElementSize(dataType)), dataType));
                keys[input.index] = key;
            }
            model.inputs = inputs;
            var keysByPosition = new string[model.constants.Count];
            for (int i = 0; i < model.constants.Count; i++) {
                keys.TryGetValue(model.constants[i].index, out keysByPosition[i]);
            }
            return new ModelFile(model, _source, keysByPosition);
        }

        private static int ElementSize(DataType dataType) => dataType switch {
            DataType.Float or DataType.Int => 4,
            DataType.Short => 2,
            DataType.Byte => 1,
            _ => throw new NotSupportedException($"Weights of type {dataType} are not supported."),
        };
    }
}
