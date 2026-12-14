using System;
using System.Collections.Generic;
using System.Linq;
using SentisFlatBuffer;
using Unity.InferenceEngine;
using Unity.InferenceEngine.Google.FlatBuffers;
using Unity.Profiling;
using UnityEngine;
using L = Unity.InferenceEngine.Layers;

namespace Doji.AI.Fusion {

    /// <summary>
    /// A Shape layer that computes the shape of its tensor from the shapes of earlier tensors, through the
    /// elementwise and layout layers between them, without the tensor itself.
    /// </summary>
    /// <remarks>
    /// <c>ReshapeLike(x)</c> reads the shape of <c>x</c> with a Shape layer. When a fused kernel computes <c>x</c>
    /// and also reshapes with that shape, the Shape layer would need <c>x</c> before the kernel runs: a cycle, which
    /// splits the group at <c>x</c>. This layer reads the shapes of the tensors the chain starts from instead (no data
    /// dependency), so <c>x</c> can stay inside the kernel. It computes the shapes as <c>FusedIndexing</c> does, which
    /// follows each layer's Execute.
    /// </remarks>
    internal sealed class ShapeThrough : Layer {

        private static readonly ProfilerMarker s_Marker = new("Fused: ShapeThrough");

        /// <summary>The most layers between the tensor and the tensors its shape comes from.</summary>
        private const int MaxChain = 256;

        /// <summary>The layers from the source tensors to <see cref="_target"/>, in model order.</summary>
        private readonly Layer[] _chain;
        private readonly int _target;
        private readonly int _start, _end;
        /// <summary>Inputs from here on are shape inputs of the chain, read on the CPU; the ones before are sources.</summary>
        private readonly int _cpuReadStart;

        private ShapeThrough(L.Shape shape, Layer[] chain, List<int> sources, List<int> cpuReads) {
            _chain = chain;
            _target = shape.inputs[0];
            _start = shape.start;
            _end = shape.end;
            _cpuReadStart = sources.Count;
            inputs = sources.Concat(cpuReads).ToArray();
            outputs = new[] { shape.outputs[0] };
        }

        /// <summary>
        /// The layer that replaces <paramref name="shape"/>, or null: when the producer of its input is an
        /// elementwise or layout layer, the chain back to other layers' outputs, model inputs and constants has at most
        /// <see cref="MaxChain"/> layers, and the shapes along it follow from <paramref name="shapeOf"/> and
        /// <paramref name="intsOf"/>, the planning shapes.
        /// </summary>
        /// <param name="producerOf">The layer that writes a tensor, unwrapped from ZeroCopyView, or null.</param>
        /// <param name="positionOf">The position of a layer in the model.</param>
        public static ShapeThrough TryCreate(L.Shape shape, Func<int, Layer> producerOf, Func<Layer, int> positionOf,
            Func<int, TensorShape?> shapeOf, Func<int, int[]> intsOf) {
            var first = producerOf(shape.inputs[0]);
            if (first == null || !Forwards(first)) {
                return null;
            }
            var chain = new HashSet<Layer>();
            var sources = new List<int>();
            var cpuReads = new List<int>();
            var seen = new HashSet<int>();
            var stack = new Stack<int>();
            stack.Push(shape.inputs[0]);
            seen.Add(shape.inputs[0]);
            while (stack.Count > 0) {
                int t = stack.Pop();
                var p = producerOf(t);
                if (p == null || !Forwards(p)) {
                    sources.Add(t);
                    continue;
                }
                if (!chain.Add(p)) {
                    continue;
                }
                if (chain.Count > MaxChain) {
                    return null;
                }
                for (int slot = 0; slot < p.inputs.Length; slot++) {
                    int input = p.inputs[slot];
                    if (input < 0 || !seen.Add(input)) {
                        continue;
                    }
                    if (p.IsInputCPURead(slot)) {
                        cpuReads.Add(input);
                    } else {
                        stack.Push(input);
                    }
                }
            }
            var ordered = chain.OrderBy(positionOf).ToArray();
            var shapes = new Dictionary<int, TensorShape>();
            foreach (int t in sources) {
                if (shapeOf(t) is not { } s) {
                    return null;
                }
                shapes[t] = s;
            }
            if (!FusedIndexing.TryForward(ordered, shapes, intsOf) || !shapes.ContainsKey(shape.inputs[0])) {
                return null;
            }
            return new ShapeThrough(shape, ordered, sources, cpuReads);
        }

        /// <summary>Whether shapes can be computed through <paramref name="layer"/>: the float layers a fused kernel runs.</summary>
        private static bool Forwards(Layer layer) =>
            FusedProgram.TryGetOp(layer, out _, out _, out _) || OpClasses.Classify(layer) is OpClass.Layout or OpClass.Reduction;

        public override ProfilerMarker profilerMarker => s_Marker;

        public override string opName => "ShapeThrough";

        internal override string category => "Custom";

        internal override bool IsInputCPURead(int i) => i >= _cpuReadStart;

        internal override bool IsInputNoDataDependency(int i) => i < _cpuReadStart;

        internal override string[] GetInputNames() => Enumerable.Range(0, inputs.Length).Select(i => "input" + i).ToArray();

        internal override string[] GetOutputNames() => new[] { "output" };

        internal override void InferPartial(PartialInferenceContext ctx) {
            foreach (var layer in _chain) {
                layer.InferPartial(ctx);
            }
            ctx.AddPartialTensor(outputs[0], L.Shape.InferPartial(ctx.GetPartialTensor(_target), _start, _end));
        }

        internal override void SerializeFields(FlatBufferBuilder builder, List<Offset<EValue>> values) {
            throw new NotSupportedException("A model with ShapeThrough layers cannot be saved. Save the model before ElementwiseFusion.Apply.");
        }

        internal override void Execute(ExecutionContext ctx) {
            var shapes = new Dictionary<int, TensorShape>();
            for (int i = 0; i < _cpuReadStart; i++) {
                shapes[inputs[i]] = ctx.storage.GetTensorShape(inputs[i]);
            }
            if (!FusedIndexing.TryForward(_chain, shapes, t => ctx.storage.GetInts(t).ToArray()) || !shapes.TryGetValue(_target, out var shapeX)) {
                throw new InvalidOperationException(
                    $"ShapeThrough could not compute the shape of tensor {_target} through {string.Join(", ", _chain.Select(l => l.GetType().Name).Distinct())}.");
            }
            int startX = Mathf.Clamp(_start < 0 ? _start + shapeX.rank : _start, 0, shapeX.rank);
            int endX = Mathf.Clamp(_end < 0 ? _end + shapeX.rank : _end, 0, shapeX.rank);
            var o = ctx.storage.AllocateTensorAndStore(outputs[0], new TensorShape(Math.Max(0, endX - startX)), DataType.Int, Unity.InferenceEngine.BackendType.CPU) as Tensor<int>;
            if (o.shape.HasZeroDims()) {
                return;
            }
            var shape = TensorShape.Ones(endX - startX);
            for (int i = startX; i < endX; i++) {
                shape[i - startX] = shapeX[i];
            }
            ctx.cpuBackend.SetShape(o, shape);
        }
    }
}
