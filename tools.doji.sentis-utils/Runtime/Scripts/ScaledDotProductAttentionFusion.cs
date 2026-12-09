using System;
using System.Collections.Generic;
using Unity.InferenceEngine;
using Layers = Unity.InferenceEngine.Layers;

namespace Doji.AI {

    public static partial class Attention {

        /// <summary>
        /// Replaces each attention of <paramref name="model"/> that an exported model spells out with
        /// <see cref="ScaledDotProductAttention"/>, as transformers' <c>attn_implementation="sdpa"</c> computes it:
        /// MatMul of the query and the transposed key (Transpose of the last two axes), optionally a ScalarMad that
        /// scales the scores and an Add of a mask, Softmax on the last axis, and MatMul with the value. A key and a
        /// value that the export repeats for grouped-query attention (<c>repeat_kv</c>: Unsqueeze on axis 2, Expand,
        /// Reshape) go into the layer before the repeat, which reads each key head for its query heads. The layers
        /// that only the attention used are removed. Create the workers of the model after this.
        /// </summary>
        /// <returns>The number of replaced attentions.</returns>
        public static int UseScaledDotProductAttention(Model model) {
            var graph = new GraphIndex(model);
            var replaced = new Dictionary<Layer, Layer>();
            foreach (var layer in model.layers) {
                if (layer is not Layers.Softmax softmax || softmax.axis != -1 && softmax.axis != 3 || graph.Readers(softmax.outputs[0]).Count != 1 ||
                    graph.Readers(softmax.outputs[0])[0] is not (Layers.MatMul values, 0) || graph.IsOutput(softmax.outputs[0])) {
                    continue;
                }
                int scores = softmax.inputs[0];
                int mask = -1;
                if (graph.Producer(scores) is Layers.Add add && graph.Internal(scores)) {
                    int side = IsScores(add.inputs[0]) ? 0 : IsScores(add.inputs[1]) ? 1 : -1;
                    if (side < 0) {
                        continue;
                    }
                    mask = add.inputs[1 - side];
                    scores = add.inputs[side];
                }
                float scale = 1;
                if (graph.Producer(scores) is Layers.ScalarMad mad && mad.dataType == DataType.Float && mad.bFloat == 0 && graph.Internal(scores)) {
                    scale = mad.sFloat;
                    scores = mad.inputs[0];
                }
                if (graph.Producer(scores) is not Layers.MatMul keys || !graph.Internal(scores) ||
                    !graph.Internal(keys.inputs[1]) || !SwapsLastTwoAxes(graph.Producer(keys.inputs[1]))) {
                    continue;
                }
                int key = graph.Producer(keys.inputs[1]).inputs[0];
                int value = values.inputs[1];
                // The layer reads each key head for its query heads, so a repeated key and value go in unrepeated.
                // Both or neither: the key and the value must have the same heads.
                if (RepeatKv(graph, key, out int keySource) && RepeatKv(graph, value, out int valueSource)) {
                    graph.RetargetShapes(key, keySource);
                    graph.RetargetShapes(value, valueSource);
                    key = keySource;
                    value = valueSource;
                }
                replaced[values] = new Layers.ScaledDotProductAttention(scale, false) {
                    outputs = new[] { values.outputs[0] },
                    inputs = new[] { keys.inputs[0], key, value, mask },
                };

                bool IsScores(int tensor) => graph.Producer(tensor) is Layers.MatMul ||
                    graph.Producer(tensor) is Layers.ScalarMad s && graph.Producer(s.inputs[0]) is Layers.MatMul;
            }
            if (replaced.Count == 0) {
                return 0;
            }
            for (int i = 0; i < model.layers.Count; i++) {
                if (replaced.TryGetValue(model.layers[i], out var fused)) {
                    model.layers[i] = fused;
                }
            }
            GraphIndex.RemoveUnusedLayers(model);
            return replaced.Count;
        }

        /// <summary>
        /// Whether <paramref name="layer"/> swaps the last two axes of a tensor of rank 4: a Transpose, as an ONNX
        /// import writes it, or a MoveDim, as <see cref="FunctionalTensor"/> writes it.
        /// </summary>
        private static bool SwapsLastTwoAxes(Layer layer) {
            static int Axis(int axis) => axis < 0 ? axis + 4 : axis;
            return layer switch {
                Layers.Transpose { permutations: { Length: 4 } p } => p[0] == 0 && p[1] == 1 && p[2] == 3 && p[3] == 2,
                Layers.MoveDim { source: { Length: 2 } from, destination: { Length: 2 } to } =>
                    Axis(from[0]) == Axis(to[1]) && Axis(from[1]) == Axis(to[0]) &&
                    (Axis(from[0]) == 2 && Axis(from[1]) == 3 || Axis(from[0]) == 3 && Axis(from[1]) == 2),
                _ => false,
            };
        }

        /// <summary>
        /// Whether <paramref name="tensor"/> is <c>repeat_kv</c> of transformers as an export writes it: Unsqueeze of
        /// <paramref name="source"/> (batch, key heads, length, size) on axis 2, Expand of the new axis to the
        /// repeats, and Reshape to (batch, key heads × repeats, length, size).
        /// </summary>
        private static bool RepeatKv(GraphIndex graph, int tensor, out int source) {
            source = -1;
            if (graph.Producer(tensor) is not Layers.Reshape reshape ||
                graph.Producer(reshape.inputs[0]) is not Layers.Expand expand || !graph.Internal(reshape.inputs[0]) ||
                graph.Producer(expand.inputs[0]) is not Layers.Unsqueeze unsqueeze || !graph.Internal(expand.inputs[0]) ||
                !graph.TryGetInts(unsqueeze.inputs[1], out var axes) || axes.Length != 1 || axes[0] != 2) {
                return false;
            }
            source = unsqueeze.inputs[0];
            return true;
        }
    }

    /// <summary>The producer and the readers of each tensor of a model, for the graph edits of this package.</summary>
    /// <remarks>
    /// For a <see cref="Layers.ZeroCopyView"/>, it gives the layer that the view wraps (a Reshape, Squeeze, ...), which
    /// shares its input and output arrays, so a pass finds the same patterns before and after
    /// <see cref="ZeroCopyReshape.Apply"/>. Edit a layer's arrays in place, or replace the layer in
    /// <see cref="Model.layers"/>; do not assign new arrays to a layer that <see cref="Producer"/> or
    /// <see cref="Readers"/> gave.
    /// </remarks>
    internal sealed class GraphIndex {

        private readonly Model _model;
        private readonly Dictionary<int, Layer> _producer = new();
        private readonly Dictionary<int, List<(Layer layer, int slot)>> _readers = new();
        private readonly HashSet<int> _outputs = new();
        private readonly Dictionary<int, Constant> _constants = new();
        private static readonly List<(Layer, int)> None = new();

        public GraphIndex(Model model) {
            _model = model;
            foreach (var modelLayer in model.layers) {
                var layer = Layers.ZeroCopyView.Unwrap(modelLayer);
                foreach (int output in layer.outputs) {
                    _producer[output] = layer;
                }
                for (int j = 0; j < layer.inputs.Length; j++) {
                    if (layer.inputs[j] < 0) {
                        continue;
                    }
                    if (!_readers.TryGetValue(layer.inputs[j], out var list)) {
                        _readers[layer.inputs[j]] = list = new List<(Layer, int)>();
                    }
                    list.Add((layer, j));
                }
            }
            foreach (var output in model.outputs) {
                _outputs.Add(output.index);
            }
            foreach (var constant in model.constants) {
                _constants[constant.index] = constant;
            }
        }

        public Layer Producer(int tensor) => _producer.GetValueOrDefault(tensor);

        public List<(Layer layer, int slot)> Readers(int tensor) => _readers.GetValueOrDefault(tensor) ?? None;

        public bool IsOutput(int tensor) => _outputs.Contains(tensor);

        /// <summary>Whether one layer reads <paramref name="tensor"/>, and it is not a model output.</summary>
        public bool Internal(int tensor) => Readers(tensor).Count == 1 && !IsOutput(tensor);

        /// <summary>The values of an int constant whose data is in memory.</summary>
        public bool TryGetInts(int tensor, out int[] values) {
            values = null;
            if (!_constants.TryGetValue(tensor, out var constant) || constant.dataType != DataType.Int ||
                constant.array.Array == null && constant.shape.length != 0) {
                return false;
            }
            values = constant.shape.length == 0 ? Array.Empty<int>() : constant.AsSpan<int>().ToArray();
            return true;
        }

        /// <summary>
        /// Makes each Shape layer that reads <paramref name="tensor"/> read <paramref name="source"/> instead, if its
        /// result is only read by Selects of axes on which the two have the same size: all axes but axis 1, the
        /// heads, which repeat_kv multiplies. So <paramref name="tensor"/> need not be computed for its shape.
        /// </summary>
        public void RetargetShapes(int tensor, int source) {
            foreach (var (layer, slot) in Readers(tensor).ToArray()) {
                if (layer is not Layers.Shape shape || shape.start != 0 || IsOutput(shape.outputs[0])) {
                    continue;
                }
                bool sameSizes = true;
                foreach (var (reader, readerSlot) in Readers(shape.outputs[0])) {
                    sameSizes &= reader is Layers.Select && readerSlot == 0 &&
                        TryGetInts(reader.inputs[1], out var dim) && dim.Length <= 1 && (dim.Length == 0 ? 0 : dim[0]) == 0 &&
                        TryGetInts(reader.inputs[2], out var index) && index.Length <= 1 &&
                        (index.Length == 0 ? 0 : index[0]) is int axis && axis != 1 && axis != -3;
                }
                if (sameSizes) {
                    shape.inputs[slot] = source;
                    Readers(tensor).Remove((layer, slot));
                }
            }
        }

        /// <summary>
        /// Adds an input to <paramref name="model"/> and returns its index. Inference Engine keeps the inputs at
        /// the indices 0 to count - 1, so the new input takes index count, and each tensor from that index on moves
        /// up by one.
        /// </summary>
        public static int AddInput(Model model, string name, DataType dataType, DynamicTensorShape shape) {
            int index = model.inputs.Count;
            for (int i = 0; i < model.inputs.Count; i++) {
                if (model.inputs[i].index != i) {
                    throw new NotSupportedException("The inputs of the model are not at the indices 0 to count - 1.");
                }
            }
            int Move(int tensor) => tensor >= index ? tensor + 1 : tensor;
            foreach (var layer in model.layers) {
                for (int j = 0; j < layer.inputs.Length; j++) {
                    layer.inputs[j] = Move(layer.inputs[j]);
                }
                for (int j = 0; j < layer.outputs.Length; j++) {
                    layer.outputs[j] = Move(layer.outputs[j]);
                }
            }
            foreach (var constant in model.constants) {
                constant.index = Move(constant.index);
            }
            for (int i = 0; i < model.outputs.Count; i++) {
                var output = model.outputs[i];
                output.index = Move(output.index);
                model.outputs[i] = output;
            }
            model.inputs.Add(new Model.Input { name = name, index = index, dataType = dataType, shape = shape });
            return index;
        }

        /// <summary>Removes the layers whose outputs no layer reads and that are not model outputs.</summary>
        public static void RemoveUnusedLayers(Model model) {
            var used = new HashSet<int>();
            foreach (var output in model.outputs) {
                used.Add(output.index);
            }
            var kept = new List<Layer>(model.layers.Count);
            for (int i = model.layers.Count - 1; i >= 0; i--) {
                var layer = model.layers[i];
                if (!Array.Exists(layer.outputs, used.Contains)) {
                    continue;
                }
                kept.Add(layer);
                foreach (int input in layer.inputs) {
                    if (input >= 0) {
                        used.Add(input);
                    }
                }
            }
            kept.Reverse();
            model.layers = kept;
        }
    }
}
