using System;
using System.Collections.Generic;
using SentisFlatBuffer;
using Unity.InferenceEngine.Google.FlatBuffers;
using Unity.Profiling;

namespace Unity.InferenceEngine.Layers {

    /// <summary>
    /// A Reshape, Flatten, Squeeze, Unsqueeze or Identity layer whose output takes the GPU buffer of its input
    /// instead of a copy, when that is safe: the layer is the last reader of the input, the storage owns the input
    /// (a tensor of the model, or an input given with <c>WorkerUtils.TryGiveInput</c>), and the input is on the
    /// GPU. Otherwise the wrapped layer runs as it is, with a copy.
    /// </summary>
    /// <remarks>
    /// Inference Engine's <c>GPUComputeBackend.Reshape</c> copies the tensor (<c>MemCopy</c>), because each tensor
    /// owns its buffer and the storage frees each one on its own. This layer moves the buffer instead: the input
    /// tensor loses it, so only the output frees it. No buffer has two owners, so there is no double release and
    /// no reuse while a tensor still reads the buffer.
    /// The layer is written by hand, without the source generator of Inference Engine's layers, so it can hold the
    /// layer it replaces: shape inference, CPU reads of inputs and the fallback run all go to that layer.
    /// </remarks>
    sealed class ZeroCopyView : Layer {

        /// <summary>The layer that this layer replaces.</summary>
        public readonly Layer original;

        public ZeroCopyView(Layer original) : base(original.outputs, original.inputs) {
            this.original = original;
        }

        /// <summary>
        /// The layer that <paramref name="layer"/> wraps if it is a <see cref="ZeroCopyView"/>, otherwise the layer
        /// itself. Graph edits match on this, so they find a Reshape whether or not it was replaced.
        /// </summary>
        internal static Layer Unwrap(Layer layer) {
            if (layer is not ZeroCopyView view) {
                return layer;
            }
            view.Sync();
            return view.original;
        }

        /// <summary>Whether <see cref="ZeroCopyView"/> can replace <paramref name="layer"/>.</summary>
        public static bool CanReplace(Layer layer) => layer is Reshape or Flatten or Squeeze or Unsqueeze or Identity;

        public override ProfilerMarker profilerMarker => original.profilerMarker;

        public override string opName => original.opName;

        internal override string category => original.category;

        internal override int OutputCount => original.OutputCount;

        internal override bool IsInputCPURead(int i) => original.IsInputCPURead(i);

        internal override bool IsInputNoDataDependency(int i) => original.IsInputNoDataDependency(i);

        internal override string[] GetInputNames() => original.GetInputNames();

        internal override string[] GetOutputNames() => original.GetOutputNames();

        internal override void InferPartial(PartialInferenceContext ctx) {
            Sync();
            original.InferPartial(ctx);
        }

        internal override void Execute(ExecutionContext ctx) {
            Sync();
            if (ctx.backend is GPUComputeBackend && ctx.storage is Doji.AI.FittedModelStorage storage &&
                ctx.storage.GetTensor(inputs[0]) is { dataOnBackend: ComputeTensorData } X &&
                storage.TryReshapeToOutput(inputs[0], outputs[0], OutputShape(ctx, X.shape))) {
                return;
            }
            original.Execute(ctx);
        }

        /// <summary>The output shape, as the wrapped layer computes it.</summary>
        private TensorShape OutputShape(ExecutionContext ctx, TensorShape shape) {
            switch (original) {
                case Reshape reshape:
                    return shape.Reshape(ctx.storage.GetInts(inputs[1]), reshape.allowZero);
                case Flatten flatten:
                    return shape.Flatten(flatten.axis);
                case Squeeze:
                    var axes = inputs.Length > 1 ? ctx.storage.GetInts(inputs[1], null) : null;
                    return axes != null ? shape.Squeeze(axes) : shape.Squeeze();
                case Unsqueeze:
                    return shape.Unsqueeze(ctx.storage.GetInts(inputs[1]));
                case Identity:
                    return shape;
                default:
                    throw new NotSupportedException($"ZeroCopyView cannot replace {original.opName}.");
            }
        }

        /// <summary>A graph edit can set the inputs and outputs of this layer: the wrapped layer reads the same.</summary>
        private void Sync() {
            original.inputs = inputs;
            original.outputs = outputs;
        }

        internal override void SerializeFields(FlatBufferBuilder builder, List<Offset<EValue>> values) {
            throw new NotSupportedException("A model with ZeroCopyView layers cannot be saved. Save the model before ZeroCopyReshape.Apply.");
        }
    }
}

namespace Doji.AI {

    using Unity.InferenceEngine;

    /// <summary>
    /// Reshapes without a copy on <see cref="BackendType.GPUCompute"/>.
    /// </summary>
    public static class ZeroCopyReshape {

        /// <summary>
        /// Replaces each Reshape, Flatten, Squeeze, Unsqueeze and Identity layer of <paramref name="model"/> with a
        /// layer whose output takes the GPU buffer of its input instead of a copy, when that is safe: in a worker of
        /// <see cref="ModelFile.CreateWorker"/> on <see cref="BackendType.GPUCompute"/>, when the layer is the last
        /// reader of its input and the input is not an input that the caller owns or a model output. In other
        /// workers and cases, the layer copies as before. The graph edits of this package see through these
        /// layers, so the order does not matter; <see cref="ModelOptimizations"/> applies it last. A model with these
        /// layers cannot be saved with <c>ModelWriter</c>.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public static int Apply(Model model) {
            int count = 0;
            for (int i = 0; i < model.layers.Count; i++) {
                if (Unity.InferenceEngine.Layers.ZeroCopyView.CanReplace(model.layers[i])) {
                    model.layers[i] = new Unity.InferenceEngine.Layers.ZeroCopyView(model.layers[i]);
                    count++;
                }
            }
            return count;
        }
    }
}
