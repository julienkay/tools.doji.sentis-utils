using System;
using System.Collections.Generic;
using Unity.InferenceEngine;

namespace Doji.AI.Fusion {

    /// <summary>
    /// The concrete shape and data type of each tensor of a model, from Inference Engine's partial shape inference with
    /// given input shapes. The weights are not read: a constant whose data is not in memory, or a large one, gives
    /// only its shape.
    /// </summary>
    internal sealed class TensorSizes {

        /// <summary>Int constants up to this many values keep their values, for the shape inputs of layers.</summary>
        private const int MaxConstantValues = 4096;

        private readonly PartialInferenceContext _ctx = new();

        /// <summary>The number of layers whose shape inference threw. Their outputs have no shape.</summary>
        public int FailedLayers { get; }

        /// <param name="inputShapes">The shape of each model input by name. An input not named here keeps the shape
        /// of the model, which may be dynamic.</param>
        public TensorSizes(Model model, IReadOnlyDictionary<string, TensorShape> inputShapes) {
            foreach (var constant in model.constants) {
                _ctx.AddPartialTensor(constant.index, FromConstant(constant));
            }
            foreach (var input in model.inputs) {
                var shape = inputShapes != null && inputShapes.TryGetValue(input.name, out var given)
                    ? new DynamicTensorShape(given)
                    : input.shape;
                _ctx.AddPartialTensor(input.index, PartialTensor.Create(input.dataType, shape));
            }
            foreach (var layer in model.layers) {
                try {
                    layer.InferPartial(_ctx);
                } catch (Exception) {
                    FailedLayers++;
                    foreach (int output in layer.outputs) {
                        if (output >= 0 && !_ctx.m_PartialTensors.ContainsKey(output)) {
                            _ctx.AddPartialTensor(output, PartialTensor.Create(DataType.Float));
                        }
                    }
                }
            }
        }

        private static PartialTensor FromConstant(Constant constant) {
            bool inMemory = constant.array.Array != null || constant.shape.length == 0;
            if (inMemory && constant.dataType == DataType.Int && constant.shape.length <= MaxConstantValues) {
                return constant.GetPartialTensor();
            }
            return PartialTensor.Create(constant.dataType, new DynamicTensorShape(constant.shape));
        }

        /// <summary>The number of values of <paramref name="tensor"/>, or -1 if its shape is not known.</summary>
        public long Elements(int tensor) {
            if (tensor < 0 || !_ctx.m_PartialTensors.TryGetValue(tensor, out var partial) || !partial.shape.IsStatic()) {
                return -1;
            }
            return partial.shape.ToTensorShape().length;
        }

        /// <summary>The shape of <paramref name="tensor"/>, if it is known.</summary>
        public bool TryGetShape(int tensor, out TensorShape shape) {
            shape = default;
            if (tensor < 0 || !_ctx.m_PartialTensors.TryGetValue(tensor, out var partial) || !partial.shape.IsStatic()) {
                return false;
            }
            shape = partial.shape.ToTensorShape();
            return true;
        }

        /// <summary>The rank of <paramref name="tensor"/>, or -1 if it is not known.</summary>
        public int Rank(int tensor) {
            if (tensor < 0 || !_ctx.m_PartialTensors.TryGetValue(tensor, out var partial) || partial.shape.isRankDynamic) {
                return -1;
            }
            return partial.shape.rank;
        }

        /// <summary>The data type of <paramref name="tensor"/>, or null if shape inference did not reach it.</summary>
        public DataType? DataTypeOf(int tensor) {
            if (tensor < 0 || !_ctx.m_PartialTensors.TryGetValue(tensor, out var partial)) {
                return null;
            }
            return partial.dataType;
        }

        /// <summary>
        /// Whether two tensors have the same shape for any input shapes: the same rank, and each axis the same fixed
        /// size or the same named dynamic size. An unknown axis matches nothing.
        /// </summary>
        public bool SameShape(int a, int b) {
            return SameShapeOf(a, b);
        }

        /// <summary>
        /// Whether broadcasting <paramref name="other"/> to <paramref name="tensor"/> cannot change the shape of
        /// <paramref name="tensor"/>, as far as the shapes are known: <paramref name="other"/> has no more axes, no
        /// known size differs from a known size of <paramref name="tensor"/> other than 1, and no axis of
        /// <paramref name="tensor"/> is known to be 1 unless <paramref name="other"/> is 1 there too. With unknown
        /// sizes, a broadcast can still change the shape when the model runs.
        /// </summary>
        public bool KeepsShape(int tensor, int other) {
            if (tensor < 0 || other < 0 || !_ctx.m_PartialTensors.TryGetValue(tensor, out var pt) || !_ctx.m_PartialTensors.TryGetValue(other, out var po)) {
                return false;
            }
            var st = pt.shape;
            var so = po.shape;
            if (st.isRankDynamic || so.isRankDynamic || so.rank > st.rank) {
                return false;
            }
            for (int i = 1; i <= so.rank; i++) {
                var dt = st[st.rank - i];
                var dO = so[so.rank - i];
                if (dt.isValue && dO.isValue && dt.value != dO.value && dO.value != 1) {
                    return false;
                }
                if (dt.isValue && dt.value == 1 && !(dO.isValue && dO.value == 1)) {
                    return false;
                }
            }
            return true;
        }

        private bool SameShapeOf(int a, int b) {
            if (a < 0 || b < 0 || !_ctx.m_PartialTensors.TryGetValue(a, out var pa) || !_ctx.m_PartialTensors.TryGetValue(b, out var pb)) {
                return false;
            }
            var sa = pa.shape;
            var sb = pb.shape;
            if (sa.isRankDynamic || sb.isRankDynamic || sa.rank != sb.rank) {
                return false;
            }
            for (int i = 0; i < sa.rank; i++) {
                var da = sa[i];
                var db = sb[i];
                bool same = da.isValue ? db.isValue && da.value == db.value : da.isParam && db.isParam && da.param == db.param;
                if (!same) {
                    return false;
                }
            }
            return true;
        }

        /// <summary>The bytes of one value of <paramref name="tensor"/>: 4 for float and int, 2 for short, 1 for byte.</summary>
        public int ElementBytes(int tensor) {
            if (tensor < 0 || !_ctx.m_PartialTensors.TryGetValue(tensor, out var partial)) {
                return 4;
            }
            return partial.dataType switch {
                DataType.Short => 2,
                DataType.Byte => 1,
                _ => 4,
            };
        }

        /// <summary>The bytes of <paramref name="tensor"/>, or 0 if its shape is not known.</summary>
        public long Bytes(int tensor) {
            long elements = Elements(tensor);
            return elements < 0 ? 0 : elements * ElementBytes(tensor);
        }

        /// <summary>The values of an int tensor that shape inference knows, such as the axes of a reduction.</summary>
        public bool TryGetInts(int tensor, out int[] values) {
            values = null;
            if (tensor < 0 || !_ctx.m_PartialTensors.TryGetValue(tensor, out var partial) || partial is not PartialTensor<int> ints ||
                !ints.IsStatic()) {
                return false;
            }
            values = new int[ints.length];
            for (int i = 0; i < values.Length; i++) {
                values[i] = ints[i].value;
            }
            return true;
        }
    }
}
