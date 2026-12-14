using Unity.InferenceEngine;
using L = Unity.InferenceEngine.Layers;

namespace Doji.AI.Fusion {

    /// <summary>
    /// The fusion class of a layer, after TVM's operator classes: which layers can share one kernel.
    /// </summary>
    public enum OpClass {
        /// <summary>One output value from the input values at the same position, with broadcast: Add, Mul, Tanh, Where, Cast.</summary>
        Elementwise,
        /// <summary>Moves or selects values without arithmetic: Reshape, Transpose, Slice, Concat, Expand.</summary>
        Layout,
        /// <summary>Reduces along axes: Reduce*, Softmax, RMSNormalization, LayerNormalization, InstanceNormalization.</summary>
        Reduction,
        /// <summary>Not fused: MatMul, Conv, Gather, attention, generators, every custom layer.</summary>
        Opaque,
        /// <summary>
        /// Computes a shape or another value that only layers read on the CPU (the shape input of a Reshape). Runs on
        /// the CPU and is not fused.
        /// </summary>
        ShapeComputation,
    }

    /// <summary>
    /// Sorts Inference Engine 2.6.1 layers into <see cref="OpClass"/> values.
    /// </summary>
    /// <remarks>
    /// The lists follow the op classes of the fusion plan: elementwise (unary, binary with broadcast, Where, Clip,
    /// casts, ScalarMad), layout (Reshape, Flatten, Squeeze, Unsqueeze, Transpose, MoveDim, Slice, Expand, Concat,
    /// Identity, and also Narrow, Select, Split and Tile, which are index math too), reduction, and opaque for all the
    /// rest. Gather stays opaque: its index is data, not a formula. Layers of sentis-utils are opaque, because each one
    /// already is a hand-written kernel.
    /// </remarks>
    public static class OpClasses {

        /// <summary>The class of <paramref name="layer"/> alone, without looking at its readers.</summary>
        public static OpClass Classify(Layer layer) {
            layer = Unity.InferenceEngine.Layers.ZeroCopyView.Unwrap(layer);
            if (IsElementwise(layer)) {
                return OpClass.Elementwise;
            }
            if (IsLayout(layer)) {
                return OpClass.Layout;
            }
            if (IsReduction(layer)) {
                return OpClass.Reduction;
            }
            if (layer is L.Shape or L.Size) {
                return OpClass.ShapeComputation;
            }
            return OpClass.Opaque;
        }

        /// <summary>
        /// The number of passes a row kernel makes over the input of the reduction <paramref name="layer"/>: 1 for a
        /// plain reduction, 2 for a norm (statistics, then the normalized values), 3 for Softmax (maximum, sum, values).
        /// A fused prologue is computed again in each pass.
        /// </summary>
        internal static int Passes(Layer layer) => layer switch {
            L.Softmax or L.LogSoftmax => 3,
            L.RMSNormalization or L.LayerNormalization or L.InstanceNormalization => 2,
            _ => 1,
        };

        /// <summary>
        /// Whether the reduction <paramref name="layer"/> writes a tensor the size of its input (a normalization), so
        /// elementwise layers after it can run in the same row kernel.
        /// </summary>
        internal static bool IsRowNormalization(Layer layer) => layer is L.Softmax or L.LogSoftmax or L.RMSNormalization or L.LayerNormalization or
            L.InstanceNormalization;

        /// <summary>Whether <paramref name="layer"/> only renames the axes of its input: its values keep their order.</summary>
        internal static bool KeepsOrder(Layer layer) => layer is L.Reshape or L.Flatten or L.Squeeze or L.Unsqueeze or L.Identity;

        /// <summary>
        /// A rough cost of one output value of an elementwise layer, in simple arithmetic operations: 4 for
        /// transcendental functions, 1 for the rest. Used to weigh values a fused kernel computes more than once.
        /// </summary>
        internal static int Cost(Layer layer) => layer switch {
            L.Exp or L.Expm1 or L.Log or L.Log10 or L.Log1p or L.Log2 or L.Pow or L.Tanh or L.Sigmoid or L.Erf or L.Gelu or
                L.GeluFast or L.Swish or L.Mish or L.Softplus or L.Elu or L.Celu or L.Selu or L.Sin or L.Cos or L.Tan or
                L.Asin or L.Acos or L.Atan or L.Atan2 or L.Sinh or L.Cosh or L.Asinh or L.Acosh or L.Atanh => 4,
            _ => 1,
        };

        private static bool IsElementwise(Layer layer) => layer is
            // Activations
            L.Celu or L.Elu or L.Gelu or L.GeluFast or L.Erf or L.HardSigmoid or L.HardSwish or L.HardTanh or L.LeakyRelu or
            L.Mish or L.PRelu or L.Relu or L.Relu6 or L.Selu or L.Sigmoid or L.Softplus or L.Softsign or L.Swish or L.Tanh or
            L.ThresholdedRelu or
            // Math
            L.Abs or L.Add or L.Atan2 or L.BitwiseAnd or L.BitwiseNot or L.BitwiseOr or L.BitwiseXor or L.Ceil or L.Clip or
            L.Div or L.Exp or L.Expm1 or L.Floor or L.FloorDiv or L.Log or L.Log10 or L.Log1p or L.Log2 or L.Min or L.Max or
            L.Mod or L.Mul or L.Neg or L.Pow or L.Reciprocal or L.Round or L.ScalarMad or L.Shrink or L.Sign or L.Rsqrt or
            L.Sqrt or L.Square or L.Sub or L.Trunc or L.TruncDiv or
            // Logical
            L.And or L.Equal or L.Greater or L.GreaterOrEqual or L.IsInf or L.IsNaN or L.Less or L.LessOrEqual or L.Not or
            L.NotEqual or L.Or or L.Xor or L.Where or
            // Trigonometric
            L.Acos or L.Acosh or L.Asin or L.Asinh or L.Atan or L.Atanh or L.Cos or L.Cosh or L.Sin or L.Sinh or L.Tan or
            // Casts and per-channel affine
            L.Cast or L.CastLike or L.ScaleBias or L.DequantizeUint8;

        private static bool IsLayout(Layer layer) => layer is
            L.Reshape or L.Flatten or L.Squeeze or L.Unsqueeze or L.Transpose or L.MoveDim or L.Slice or L.Expand or
            L.Concat or L.Identity or L.Narrow or L.Select or L.Split or L.Tile or L.Gather;

        private static bool IsReduction(Layer layer) => layer is
            L.ReduceL1 or L.ReduceL2 or L.ReduceLogSum or L.ReduceLogSumExp or L.ReduceMax or L.ReduceMean or L.ReduceMin or
            L.ReduceProd or L.ReduceSum or L.ReduceSumSquare or L.ReduceVariance or
            L.Softmax or L.LogSoftmax or L.RMSNormalization or L.LayerNormalization or L.InstanceNormalization;

        /// <summary>Whether <paramref name="layer"/> is one of the Reduce* layers, whose axes are its input 1.</summary>
        internal static bool IsReduce(Layer layer) => layer is
            L.ReduceL1 or L.ReduceL2 or L.ReduceLogSum or L.ReduceLogSumExp or L.ReduceMax or L.ReduceMean or L.ReduceMin or
            L.ReduceProd or L.ReduceSum or L.ReduceSumSquare or L.ReduceVariance;

        /// <summary>
        /// Whether <paramref name="layer"/> reads only part of its first input, as much as it writes: Slice, Narrow,
        /// Split, Select, Gather.
        /// </summary>
        internal static bool ReadsPart(Layer layer) => layer is L.Slice or L.Narrow or L.Split or L.Select or L.Gather;

        /// <summary>Whether <paramref name="layer"/> replicates its input: each input value goes to many outputs.</summary>
        internal static bool Replicates(Layer layer) => layer is L.Expand or L.Tile;
    }
}
