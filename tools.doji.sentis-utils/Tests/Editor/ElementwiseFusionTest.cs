using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Doji.AI.Fusion;
using NUnit.Framework;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;
using Random = System.Random;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// <see cref="ElementwiseFusion"/> and the kernels <see cref="FusionCodegen"/> generated for these graphs: each
    /// fused model gives the values of the model before the rewrite, on the CPU and the GPU, and runs the generated
    /// kernels, not the fallback.
    /// </summary>
    /// <remarks>
    /// The generated kernels of these tests are in <c>Generated/</c>. After a change to the graphs or the generator,
    /// set the environment variable <c>FUSION_REGENERATE=1</c> and run <see cref="GeneratedKernelsAreUpToDate"/>, then
    /// run the tests again in a new Editor session so Unity imports the files.
    /// </remarks>
    public class ElementwiseFusionTest {

        private const string SetName = "SentisUtilsTests";
        private static string GeneratedFolder => Path.GetFullPath("Packages/tools.doji.sentis-utils/Tests/Editor/Generated");

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };

        /// <summary>A graph to fuse, with the input shapes it runs with.</summary>
        public sealed class Case {
            public string Name;
            public Func<Model> Build;
            public TensorShape[] Shapes;
            /// <summary>Whether the generated set has its kernels.</summary>
            public bool Generated = true;
            /// <summary>The fused layers the rewrite should make.</summary>
            public int FusedLayers = 1;
            /// <summary>The fused layers the CPU runs in the interpreter even with a generated kernel (short rows over inner axes).</summary>
            public int CpuInterpreted;
            /// <summary>Whether a layer is fused alone, so the model keeps its number of layers.</summary>
            public bool Alone;
            public override string ToString() => Name;
        }

        private static readonly TensorShape Matrix = new(64, 96);

        public static readonly Case[] Cases = {
            new() {
                Name = "Chain",
                Shapes = new[] { Matrix, Matrix, Matrix },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(Matrix, "x");
                    var y = graph.AddInput<float>(Matrix, "y");
                    var z = graph.AddInput<float>(Matrix, "z");
                    return graph.Compile(F.Relu((x + y) * z));
                },
            },
            new() {
                Name = "BiasGeluTanh",
                Shapes = new[] { new TensorShape(33, 70), new TensorShape(70) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(33, 70), "x");
                    var b = graph.AddInput<float>(new TensorShape(70), "b");
                    var v = x + b;
                    var inner = (v + F.Pow(v, 3f) * 0.044715f) * 0.7978845608f;
                    return graph.Compile(v * 0.5f * (F.Tanh(inner) + 1f));
                },
            },
            new() {
                Name = "MiddleAxisBroadcastTwoOutputs",
                Shapes = new[] { new TensorShape(2, 3, 40), new TensorShape(2, 3, 1), new TensorShape(1, 3, 1) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 3, 40), "x");
                    var s = graph.AddInput<float>(new TensorShape(2, 3, 1), "s");
                    var c = graph.AddInput<float>(new TensorShape(1, 3, 1), "c");
                    var a = F.Sigmoid(x * s);
                    return graph.Compile(a, F.Exp(a) - c);
                },
            },
            new() {
                Name = "Activations",
                Shapes = new[] { new TensorShape(50, 37), new TensorShape(50, 37) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(50, 37), "x");
                    var y = graph.AddInput<float>(new TensorShape(50, 37), "y");
                    var positive = F.Abs(x) + 1f;
                    var terms = new[] {
                        F.Sigmoid(x), F.Tanh(x), F.Gelu(x), F.Erf(x), F.Softplus(x), F.Mish(x), F.HardSwish(x),
                        F.LeakyRelu(x, 0.1f), F.Elu(x, 0.7f), F.Selu(x), F.Celu(x, 1.3f), F.Softsign(x), F.HardSigmoid(x),
                        F.Sin(x) * F.Cos(y), -x, F.Square(y), F.Sqrt(positive), F.RSqrt(positive), F.Log(positive),
                        F.Exp(y), F.Reciprocal(positive), F.Floor(x * 3f), F.Ceil(y * 3f), F.Round(x * 3f), F.Sign(y),
                        F.Clamp(x, -0.5f, 0.7f), F.Max(x, y), F.Min(x, y), F.Pow(positive, y), x / (F.Abs(y) + 1f),
                        F.Relu(y) - x, F.Swish(y),
                    };
                    var sum = terms[0];
                    for (int i = 1; i < terms.Length; i++) {
                        sum += terms[i];
                    }
                    return graph.Compile(sum);
                },
            },
            new() {
                Name = "OutputReadByMatMul",
                Shapes = new[] { Matrix, Matrix, Matrix, new TensorShape(96, 96) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(Matrix, "x");
                    var y = graph.AddInput<float>(Matrix, "y");
                    var z = graph.AddInput<float>(Matrix, "z");
                    var w = graph.AddInput<float>(new TensorShape(96, 96), "w");
                    var a = x + y;
                    // The MatMul reads a, and the last Add reads the MatMul: the last Add cannot join (a cycle).
                    return graph.Compile(a * z + F.MatMul(a, w));
                },
            },
            new() {
                Name = "TransposeInChain",
                Shapes = new[] { new TensorShape(4, 16, 24), new TensorShape(16, 1), new TensorShape(4, 24, 16) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(4, 16, 24), "x");
                    var s = graph.AddInput<float>(new TensorShape(16, 1), "s");
                    var y = graph.AddInput<float>(new TensorShape(4, 24, 16), "y");
                    return graph.Compile(F.Relu((x * s).Transpose(1, 2) + y));
                },
            },
            new() {
                // Attention heads back to channels: (B, H, S, D) to (B, S, H * D), a Transpose then a Reshape that
                // merges two axes the Transpose separated.
                Name = "MergeHeads",
                Shapes = new[] { new TensorShape(2, 4, 6, 8), new TensorShape(32) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 4, 6, 8), "x");
                    var w = graph.AddInput<float>(new TensorShape(32), "w");
                    return graph.Compile(F.Sigmoid(x).Transpose(1, 2).Reshape(new[] { 2, 6, 32 }) * w);
                },
            },
            new() {
                // A gated unit: the two halves of the last axis.
                Name = "GatedHalves",
                Shapes = new[] { new TensorShape(3, 7, 64) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(3, 7, 64), "x");
                    return graph.Compile(x.Narrow(2, 0, 32) * F.Gelu(x.Narrow(2, 32, 32)));
                },
            },
            new() {
                // Rotary embedding with rotate_half: a Concat of the negated second half and the first half.
                Name = "RotateHalf",
                Shapes = new[] { new TensorShape(2, 5, 16), new TensorShape(5, 16), new TensorShape(5, 16) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 5, 16), "x");
                    var cos = graph.AddInput<float>(new TensorShape(5, 16), "cos");
                    var sin = graph.AddInput<float>(new TensorShape(5, 16), "sin");
                    var rotated = F.Concat(new[] { -x.Narrow(2, 8, 8), x.Narrow(2, 0, 8) }, 2);
                    return graph.Compile(x * cos + rotated * sin);
                },
            },
            new() {
                // Rows of 192: the interpreter's blocks of 64 lie wholly in one half, or cross the split at 96 within a row.
                Name = "WideRotateHalf",
                Shapes = new[] { new TensorShape(2, 3, 192), new TensorShape(3, 192), new TensorShape(3, 192) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 3, 192), "x");
                    var cos = graph.AddInput<float>(new TensorShape(3, 192), "cos");
                    var sin = graph.AddInput<float>(new TensorShape(3, 192), "sin");
                    var h = F.Exp(x * 0.5f) - 1f;
                    var rotated = F.Concat(new[] { -h.Narrow(2, 96, 96), h.Narrow(2, 0, 96) }, 2);
                    return graph.Compile(h * cos + rotated * sin);
                },
            },
            new() {
                // A Concat of three uneven parts of wide rows, each with its own chain.
                Name = "WideConcat3",
                Shapes = new[] { new TensorShape(4, 70), new TensorShape(4, 50), new TensorShape(4, 80) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var a = graph.AddInput<float>(new TensorShape(4, 70), "a");
                    var b = graph.AddInput<float>(new TensorShape(4, 50), "b");
                    var c = graph.AddInput<float>(new TensorShape(4, 80), "c");
                    return graph.Compile(F.Concat(new[] { F.Tanh(a) * 2f, b + 1f, F.Sigmoid(c) }, 1) * 3f);
                },
            },
            new() {
                // Partial rotary embedding: the rotate_half Concat inside the first input of the Concat that appends the
                // channels left as they are.
                Name = "NestedConcat",
                Shapes = new[] { new TensorShape(2, 5, 24), new TensorShape(5, 16), new TensorShape(5, 16) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 5, 24), "x");
                    var cos = graph.AddInput<float>(new TensorShape(5, 16), "cos");
                    var sin = graph.AddInput<float>(new TensorShape(5, 16), "sin");
                    var r = x.Narrow(2, 0, 16);
                    var rotated = F.Concat(new[] { -r.Narrow(2, 8, 8), r.Narrow(2, 0, 8) }, 2);
                    return graph.Compile(F.Concat(new[] { r * cos + rotated * sin, x.Narrow(2, 16, 8) }, 2));
                },
            },
            new() {
                // RoPE with neighbor pairs on the first 8 channels of (g, heads, n, 16), then the text tokens appended:
                // three Concats, one inside another's input, and Reshapes inside a Concat input.
                Name = "InterleavedRope",
                Shapes = new[] { new TensorShape(2, 3, 5, 16), new TensorShape(5, 8), new TensorShape(5, 8), new TensorShape(2, 3, 4, 16) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 3, 5, 16), "x");
                    var cos = graph.AddInput<float>(new TensorShape(5, 8), "cos");
                    var sin = graph.AddInput<float>(new TensorShape(5, 8), "sin");
                    var text = graph.AddInput<float>(new TensorShape(2, 3, 4, 16), "text");
                    var rot = x.Narrow(3, 0, 8);
                    var pairs = rot.Reshape(new[] { -1, 3, 5, 4, 2 });
                    var turned = F.Concat(new[] { -pairs.Narrow(4, 1, 1), pairs.Narrow(4, 0, 1) }, 4).Reshape(new[] { -1, 3, 5, 8 });
                    var rotated = F.Concat(new[] { rot * cos + turned * sin, x.Narrow(3, 8, 8) }, 3);
                    return graph.Compile(F.Concat(new[] { rotated, text }, 2));
                },
            },
            new() {
                // The same on windows of tokens: (g, n, heads, 16) to (g, heads, n, 16), and the text tokens broadcast
                // to every window, as the window attention of SeedVR2 builds its queries and keys.
                Name = "WindowRope",
                Shapes = new[] { new TensorShape(2, 5, 3, 16), new TensorShape(5, 8), new TensorShape(5, 8), new TensorShape(3, 4, 16) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 5, 3, 16), "x");
                    var cos = graph.AddInput<float>(new TensorShape(5, 8), "cos");
                    var sin = graph.AddInput<float>(new TensorShape(5, 8), "sin");
                    var text = graph.AddInput<float>(new TensorShape(3, 4, 16), "text");
                    FunctionalTensor Rope(FunctionalTensor w) {
                        var rot = w.Narrow(3, 0, 8);
                        var pairs = rot.Reshape(new[] { -1, 3, 5, 4, 2 });
                        var turned = F.Concat(new[] { -pairs.Narrow(4, 1, 1), pairs.Narrow(4, 0, 1) }, 4).Reshape(new[] { -1, 3, 5, 8 });
                        var rotated = F.Concat(new[] { rot * cos + turned * sin, w.Narrow(3, 8, 8) }, 3);
                        return F.Concat(new[] { rotated, text.Unsqueeze(0).BroadcastTo(new[] { 2, 1, 1, 1 }) }, 2);
                    }
                    // Queries and keys from one tensor: one group with two outputs, six Concats.
                    var w = x.Transpose(1, 2);
                    return graph.Compile(Rope(w), Rope(w * 2f));
                },
            },
            new() {
                // One broadcast text part appended to windows of two lengths: two outputs of different shapes, so the
                // rewrite splits the group in two, each with its own Expand.
                Name = "SharedExpandTwoConcats",
                Shapes = new[] { new TensorShape(1, 3, 8), new TensorShape(4, 5, 8), new TensorShape(4, 7, 8) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var t = graph.AddInput<float>(new TensorShape(1, 3, 8), "t");
                    var a = graph.AddInput<float>(new TensorShape(4, 5, 8), "a");
                    var b = graph.AddInput<float>(new TensorShape(4, 7, 8), "b");
                    var e = t.BroadcastTo(new[] { 4, 3, 8 });
                    return graph.Compile(F.Concat(new[] { a, e }, 1), F.Concat(new[] { b, e }, 1));
                },
                FusedLayers = 2,
            },
            new() {
                // An output read again by the group through Narrows that cover only part of it: the part that reads it
                // becomes a group of its own, and the Mul stays a layer.
                Name = "PartialOutput",
                Shapes = new[] { new TensorShape(6, 8) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(6, 8), "x");
                    var h = x * 2f;
                    return graph.Compile(h, F.Sigmoid(h.Narrow(0, 1, 4) + h.Narrow(0, 0, 4)));
                },
            },
            new() {
                // An output that the group also reads through a Transpose: written at strided offsets.
                Name = "TransposedOutput",
                Shapes = new[] { new TensorShape(12, 20), new TensorShape(12, 20), new TensorShape(1, 12) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(12, 20), "x");
                    var y = graph.AddInput<float>(new TensorShape(12, 20), "y");
                    var b = graph.AddInput<float>(new TensorShape(1, 12), "b");
                    var a = x * y;
                    return graph.Compile(a, F.Exp(a.Transpose(0, 1)) + b.BroadcastTo(new[] { 20, 12 }));
                },
            },
            new() {
                Name = "SelectUnsqueeze",
                Shapes = new[] { new TensorShape(3, 4, 10), new TensorShape(3, 1, 10) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(3, 4, 10), "x");
                    var y = graph.AddInput<float>(new TensorShape(3, 1, 10), "y");
                    return graph.Compile(F.Tanh(x.Select(1, 2).Unsqueeze(1) - y) * x.Select(1, 3).Unsqueeze(1));
                },
            },
            new() {
                // A residual add, then a norm: the sum is also an output, written in the first pass over each row.
                Name = "AddRMSNorm",
                Shapes = new[] { new TensorShape(5, 7, 96), new TensorShape(5, 7, 96), new TensorShape(96) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(5, 7, 96), "x");
                    var y = graph.AddInput<float>(new TensorShape(5, 7, 96), "y");
                    var w = graph.AddInput<float>(new TensorShape(96), "w");
                    var h = x + y;
                    return graph.Compile(h, F.RMSNorm(F.Gelu(h), w, 1e-5f));
                },
            },
            new() {
                // Attention scores: scale, add a mask that broadcasts, softmax over rows longer than a thread group.
                Name = "MaskedSoftmax",
                Shapes = new[] { new TensorShape(2, 3, 5, 300), new TensorShape(5, 300) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 3, 5, 300), "x");
                    var mask = graph.AddInput<float>(new TensorShape(5, 300), "mask");
                    return graph.Compile(F.Softmax(x * 0.125f + mask, -1));
                },
            },
            new() {
                // A norm of a transposed input: the rows read across the input's rows.
                Name = "TransposedLayerNorm",
                Shapes = new[] { new TensorShape(4, 24, 16), new TensorShape(24), new TensorShape(24), new TensorShape(24) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(4, 24, 16), "x");
                    var b = graph.AddInput<float>(new TensorShape(24), "b");
                    var s = graph.AddInput<float>(new TensorShape(24), "s");
                    var c = graph.AddInput<float>(new TensorShape(24), "c");
                    return graph.Compile(F.LayerNorm(x.Transpose(1, 2) + b, s, c, 1e-5f));
                },
            },
            new() {
                Name = "MeanOfSquares",
                Shapes = new[] { new TensorShape(6, 40, 33) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(6, 40, 33), "x");
                    return graph.Compile(F.ReduceMean(F.Square(x - 0.5f), -1, true));
                },
            },
            new() {
                Name = "SumOfExp",
                Shapes = new[] { new TensorShape(300, 70) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(300, 70), "x");
                    return graph.Compile(F.ReduceSum(F.Exp(x), -1));
                },
            },
            new() {
                Name = "MaxOfTanh",
                Shapes = new[] { new TensorShape(40, 3, 90) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(40, 3, 90), "x");
                    return graph.Compile(F.ReduceMax(F.Tanh(x) * 2f, -1, true));
                },
            },
            new() {
                Name = "MinOfAbs",
                Shapes = new[] { new TensorShape(30, 301) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(30, 301), "x");
                    return graph.Compile(F.ReduceMin(F.Abs(x - 0.25f), -1));
                },
            },
            new() {
                // Logits: a scale and a bias, then the log of the softmax.
                Name = "ScaledLogSoftmax",
                Shapes = new[] { new TensorShape(4, 7, 260), new TensorShape(260) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(4, 7, 260), "x");
                    var b = graph.AddInput<float>(new TensorShape(260), "b");
                    return graph.Compile(F.LogSoftmax(x * 0.5f + b, -1));
                },
            },
            new() {
                Name = "LongRowLogSoftmax",
                Shapes = new[] { new TensorShape(2, 4200) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 4200), "x");
                    return graph.Compile(F.LogSoftmax(x * 2f, -1));
                },
            },
            new() {
                // Heads back to channels, then a norm: a row spans the heads, so offsets step across axes inside it.
                Name = "MergeHeadsRMSNorm",
                Shapes = new[] { new TensorShape(2, 4, 6, 8), new TensorShape(32) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 4, 6, 8), "x");
                    var w = graph.AddInput<float>(new TensorShape(32), "w");
                    return graph.Compile(F.RMSNorm(F.Sigmoid(x).Transpose(1, 2).Reshape(new[] { 2, 6, 32 }), w, 1e-5f));
                },
            },
            new() {
                // Rows longer than the kernels keep between passes: each pass computes the values again.
                Name = "LongRowSoftmax",
                Shapes = new[] { new TensorShape(3, 5000) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(3, 5000), "x");
                    return graph.Compile(F.Softmax(x * 3f, -1));
                },
            },
            new() {
                Name = "LongRowLayerNorm",
                Shapes = new[] { new TensorShape(2, 4500), new TensorShape(2, 4500), new TensorShape(4500), new TensorShape(4500) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 4500), "x");
                    var y = graph.AddInput<float>(new TensorShape(2, 4500), "y");
                    var s = graph.AddInput<float>(new TensorShape(4500), "s");
                    var c = graph.AddInput<float>(new TensorShape(4500), "c");
                    return graph.Compile(F.LayerNorm(x * y, s, c, 1e-5f));
                },
            },
            new() {
                // A gated residual after the norm, as GatedAddRMSNorm: the epilogue runs in the last pass.
                Name = "GatedResidualRMSNorm",
                Shapes = new[] { new TensorShape(3, 10, 48), new TensorShape(48), new TensorShape(3, 1, 48) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(3, 10, 48), "x");
                    var w = graph.AddInput<float>(new TensorShape(48), "w");
                    var gate = graph.AddInput<float>(new TensorShape(3, 1, 48), "gate");
                    return graph.Compile(x + F.Sigmoid(gate) * F.RMSNorm(x * 2f, w, 1e-6f));
                },
            },
            new() {
                // A modulated LayerNorm (scale and shift per sample) that also writes the norm itself.
                Name = "ModulatedLayerNorm",
                Shapes = new[] { new TensorShape(2, 7, 40), new TensorShape(40), new TensorShape(40), new TensorShape(2, 1, 40), new TensorShape(2, 1, 40) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 7, 40), "x");
                    var s = graph.AddInput<float>(new TensorShape(40), "s");
                    var c = graph.AddInput<float>(new TensorShape(40), "c");
                    var scale = graph.AddInput<float>(new TensorShape(2, 1, 40), "scale");
                    var shift = graph.AddInput<float>(new TensorShape(2, 1, 40), "shift");
                    var norm = F.LayerNorm(x, s, c, 1e-5f);
                    return graph.Compile(norm * (scale + 1f) + shift, norm);
                },
            },
            new() {
                // An epilogue after a norm of a transposed input.
                Name = "TransposedLayerNormEpilogue",
                Shapes = new[] { new TensorShape(4, 24, 16), new TensorShape(24), new TensorShape(24), new TensorShape(16, 24) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(4, 24, 16), "x");
                    var s = graph.AddInput<float>(new TensorShape(24), "s");
                    var c = graph.AddInput<float>(new TensorShape(24), "c");
                    var b = graph.AddInput<float>(new TensorShape(16, 24), "b");
                    return graph.Compile(F.Gelu(F.LayerNorm(x.Transpose(1, 2), s, c, 1e-5f)) + b);
                },
            },
            new() {
                Name = "MaskedSoftmaxEpilogue",
                Shapes = new[] { new TensorShape(2, 3, 300), new TensorShape(3, 300) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 3, 300), "x");
                    var keep = graph.AddInput<float>(new TensorShape(3, 300), "keep");
                    return graph.Compile(F.Softmax(x, -1) * keep);
                },
            },
            new() {
                Name = "LogSoftmaxEpilogue",
                Shapes = new[] { new TensorShape(5, 130) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(5, 130), "x");
                    return graph.Compile(F.Exp(F.LogSoftmax(x, -1)) * -1f);
                },
            },
            new() {
                // Rows longer than the kernels keep: the last pass computes the values and the epilogue again.
                Name = "LongRowRMSNormEpilogue",
                Shapes = new[] { new TensorShape(2, 4300), new TensorShape(4300), new TensorShape(2, 4300) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 4300), "x");
                    var w = graph.AddInput<float>(new TensorShape(4300), "w");
                    var r = graph.AddInput<float>(new TensorShape(2, 4300), "r");
                    return graph.Compile(F.RMSNorm(x, w, 1e-6f) * 3f + r);
                },
            },
            new() {
                // GroupNorm as Crisp's VAE builds it without Fused.GroupNorm: Reshape to (1, groups, -1),
                // InstanceNorm, Reshape back, the channel scale and shift, SiLU. One kernel.
                Name = "GroupNormSilu",
                Shapes = new[] { new TensorShape(1, 16, 12, 10), new TensorShape(1, 16, 1, 1), new TensorShape(1, 16, 1, 1) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(1, 16, 12, 10), "x");
                    var scale = graph.AddInput<float>(new TensorShape(1, 16, 1, 1), "scale");
                    var bias = graph.AddInput<float>(new TensorShape(1, 16, 1, 1), "bias");
                    var ones = F.Constant(new Tensor<float>(new TensorShape(4), new[] { 1f, 1f, 1f, 1f }));
                    var zeros = F.Constant(new Tensor<float>(new TensorShape(4), new float[4]));
                    var normalized = F.InstanceNorm(x.Reshape(new[] { 1, 4, -1 }), ones, zeros, 1e-6f).Reshape(new[] { 1, 16, 12, 10 });
                    var y = normalized * scale + bias;
                    return graph.Compile(y * F.Sigmoid(y));
                },
            },
            new() {
                // GroupNorm of a sum, reshaped back with ReshapeLike as the VAE does: the Shape layer reads the sum,
                // which the kernel computes. A ShapeThrough layer computes the shape from a and b instead, so the sum
                // and the norm stay one kernel.
                Name = "GroupNormReshapeLike",
                Shapes = new[] { new TensorShape(1, 16, 12, 10), new TensorShape(1, 16, 12, 10) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var a = graph.AddInput<float>(DynamicTensorShape.DynamicOfRank(4), "a");
                    var b = graph.AddInput<float>(DynamicTensorShape.DynamicOfRank(4), "b");
                    var ones = F.Constant(new Tensor<float>(new TensorShape(4), new[] { 1f, 1f, 1f, 1f }));
                    var zeros = F.Constant(new Tensor<float>(new TensorShape(4), new float[4]));
                    var x = a + b;
                    var y = F.InstanceNorm(x.Reshape(new[] { 1, 4, -1 }), ones, zeros, 1e-6f).ReshapeLike(x);
                    return graph.Compile(y * F.Sigmoid(y));
                },
            },
            new() {
                // InstanceNorm over the spatial axes of a 4D input, after a chain, with a scale and bias per channel.
                Name = "InstanceNormChain",
                Shapes = new[] { new TensorShape(2, 6, 9, 7), new TensorShape(6), new TensorShape(6) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 6, 9, 7), "x");
                    var s = graph.AddInput<float>(new TensorShape(6), "s");
                    var b = graph.AddInput<float>(new TensorShape(6), "b");
                    return graph.Compile(F.InstanceNorm(x * 2f + 1f, s, b, 1e-5f));
                },
            },
            new() {
                // Groups longer than the kernels keep between passes, as in the VAE (rows of 32768 here).
                Name = "LongRowGroupNorm",
                Shapes = new[] { new TensorShape(1, 32, 64, 64), new TensorShape(1, 32, 1, 1) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(1, 32, 64, 64), "x");
                    var scale = graph.AddInput<float>(new TensorShape(1, 32, 1, 1), "scale");
                    var ones = F.Constant(new Tensor<float>(new TensorShape(4), new[] { 1f, 1f, 1f, 1f }));
                    var zeros = F.Constant(new Tensor<float>(new TensorShape(4), new float[4]));
                    var normalized = F.InstanceNorm(x.Reshape(new[] { 1, 4, -1 }), ones, zeros, 1e-6f).Reshape(new[] { 1, 32, 64, 64 });
                    return graph.Compile(normalized * scale);
                },
            },
            new() {
                // Crisp's box downsample: a ReduceMean over axes 1 and 3 of a Reshape of a band, then the difference
                // to the low image and a mask. Rows of 16 values, one thread each on the GPU, a block of rows per
                // job iteration in the CPU interpreter.
                Name = "BoxDownsample",
                Shapes = new[] { new TensorShape(16, 64, 4), new TensorShape(64, 256, 4) },
                FusedLayers = 2,
                CpuInterpreted = 1,
                Build = () => {
                    var graph = new FunctionalGraph();
                    var low = graph.AddInput<float>(new TensorShape(16, 64, 4), "low");
                    var high = graph.AddInput<float>(new TensorShape(64, 256, 4), "high");
                    var mask = F.Constant(new Tensor<float>(new TensorShape(1, 1, 4), new[] { 1f, 0f, 1f, 1f }));
                    var block = high.Narrow(0, 0, 32).Reshape(new[] { 8, 4, 64, 4, 4 });
                    var mean = F.ReduceMean(block * 2f, new[] { 1, 3 }, keepdim: false);
                    return graph.Compile((low.Narrow(0, 0, 8) - mean) * mask);
                },
            },
            new() {
                // Crisp's difference band at its size: 65536 rows of 16 values.
                Name = "BoxDownsampleBand",
                Shapes = new[] { new TensorShape(512, 512, 4), new TensorShape(2048, 2048, 4) },
                FusedLayers = 2,
                CpuInterpreted = 1,
                Build = () => {
                    var graph = new FunctionalGraph();
                    var low = graph.AddInput<float>(new TensorShape(512, 512, 4), "low");
                    var high = graph.AddInput<float>(new TensorShape(2048, 2048, 4), "high");
                    var mask = F.Constant(new Tensor<float>(new TensorShape(1, 1, 4), new[] { 1f, 1f, 1f, 1f }));
                    var block = high.Narrow(0, 0, 128).Reshape(new[] { 32, 4, 512, 4, 4 });
                    var mean = F.ReduceMean(block, new[] { 1, 3 }, keepdim: false);
                    return graph.Compile((low.Narrow(0, 0, 32) - mean) * mask);
                },
            },
            new() {
                // A ReduceMax over the first and third axes, kept, of a transposed input.
                Name = "MaxOverOuterAxes",
                Shapes = new[] { new TensorShape(5, 6, 7, 3) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(5, 6, 7, 3), "x");
                    return graph.Compile(F.ReduceMax(F.Tanh(x).Transpose(1, 3), new[] { 0, 2 }, keepdim: true));
                },
            },
            new() {
                // A ReduceSum over two inner axes with rows longer than one GPU thread takes (40 x 30 values).
                Name = "LongWindowSum",
                Shapes = new[] { new TensorShape(2, 40, 30, 3) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 40, 30, 3), "x");
                    return graph.Compile(F.ReduceSum(x * x, new[] { 1, 2 }, keepdim: false));
                },
            },
            new() {
                // Crisp's upsample: two Gathers of a band at i / 4 and at the next column, clamped, blended.
                Name = "UpsampleGather",
                Shapes = new[] { new TensorShape(6, 16, 3) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(6, 16, 3), "x");
                    var source = x.Narrow(0, 1, 4);
                    var left = source.IndexSelect(1, Ints(64, i => i / 4));
                    var right = source.IndexSelect(1, Ints(64, i => Math.Min(15, i / 4 + 1)));
                    return graph.Compile(left + (right - left) * 0.375f);
                },
            },
            new() {
                // Edge addressing over two axes, then a transpose and a reshape of the gathered tile.
                Name = "ClampedTile",
                Shapes = new[] { new TensorShape(10, 12, 3) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(10, 12, 3), "x");
                    var t = x.IndexSelect(0, Ints(14, i => Math.Clamp(i - 2, 0, 9))).IndexSelect(1, Ints(16, i => Math.Clamp(i - 2, 0, 11)));
                    return graph.Compile(t.Permute(new[] { 2, 0, 1 }).Reshape(new[] { 1, 3, 14, 16 }) * 2f + 1f);
                },
            },
            new() {
                // Negative indices count from the end; a Narrow between the Gather and its input.
                Name = "NegativeIndices",
                Shapes = new[] { new TensorShape(5, 7), new TensorShape(3, 4) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(5, 7), "x");
                    var y = graph.AddInput<float>(new TensorShape(3, 4), "y");
                    var picked = x.Narrow(0, 1, 3).IndexSelect(1, F.Constant(new Tensor<int>(new TensorShape(4), new[] { -1, -7, 3, 0 })));
                    return graph.Compile(F.Exp(picked) * y);
                },
            },
            new() {
                // A gathered block that three windows read: the Gathers write it in a group of their own.
                Name = "GatheredWindows",
                Shapes = new[] { new TensorShape(8, 3) },
                FusedLayers = 2,
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(8, 3), "x");
                    var block = x.IndexSelect(0, Ints(10, i => Math.Clamp(i - 1, 0, 7))).IndexSelect(1, Ints(3, i => 2 - i));
                    return graph.Compile(block.Narrow(0, 0, 8) * 0.25f + block.Narrow(0, 1, 8) * 0.5f + block.Narrow(0, 2, 8) * 0.25f);
                },
            },
            new() {
                // A PRelu alone, its slope per channel: a fused layer of one (Inference Engine's PRelu is slow).
                Name = "PReluAlone",
                Alone = true,
                Shapes = new[] { new TensorShape(2, 6, 9, 11), new TensorShape(6) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(2, 6, 9, 11), "x");
                    var slope = graph.AddInput<float>(new TensorShape(6), "slope");
                    return graph.Compile(F.PRelu(x, slope.Reshape(new[] { 1, -1, 1, 1 })));
                },
            },
            new() {
                // A PRelu inside a chain.
                Name = "PReluChain",
                Shapes = new[] { new TensorShape(3, 8, 10), new TensorShape(8) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(3, 8, 10), "x");
                    var slope = graph.AddInput<float>(new TensorShape(8), "slope");
                    return graph.Compile(F.PRelu(x * 1.5f - 0.25f, slope.Reshape(new[] { 1, -1, 1 })) + x);
                },
            },
            new() {
                // A blur's taps read a difference that the graph also outputs: the group reaches the difference first
                // at gathered positions and computes it once more at its own positions to write it.
                Name = "GatheredOutput",
                Shapes = new[] { new TensorShape(6, 8, 4), new TensorShape(6, 8, 4) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(6, 8, 4), "x");
                    var y = graph.AddInput<float>(new TensorShape(6, 8, 4), "y");
                    var difference = x - y;
                    FunctionalTensor blur = null;
                    for (int k = -1; k <= 1; k++) {
                        int kk = k;
                        var tap = difference.IndexSelect(1, Ints(8, i => Math.Clamp(i + kk, 0, 7))) * (k == 0 ? 0.5f : 0.25f);
                        blur = blur == null ? tap : blur + tap;
                    }
                    return graph.Compile(blur, difference);
                },
            },
            new() {
                // A Softmax over the gathered columns of a scaled input.
                Name = "GatheredSoftmax",
                Shapes = new[] { new TensorShape(5, 8) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(5, 8), "x");
                    return graph.Compile(F.Softmax((x * 0.5f).IndexSelect(1, Ints(12, i => Math.Clamp(i - 2, 0, 7))), -1));
                },
            },
            new() {
                // A LayerNorm of gathered rows (one counted from the end), then an epilogue.
                Name = "GatheredLayerNormEpilogue",
                Shapes = new[] { new TensorShape(4, 6, 16), new TensorShape(16), new TensorShape(16) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(4, 6, 16), "x");
                    var s = graph.AddInput<float>(new TensorShape(16), "s");
                    var c = graph.AddInput<float>(new TensorShape(16), "c");
                    var picked = x.IndexSelect(0, F.Constant(new Tensor<int>(new TensorShape(3), new[] { 3, 0, -1 })));
                    return graph.Compile(F.Tanh(F.LayerNorm(picked + 1f, s, c, 1e-5f)) * 2f);
                },
            },
            new() {
                // A mean over the middle axis of an upsampled band: Gathers before a reduction over an inner axis.
                Name = "GatheredInnerMean",
                Shapes = new[] { new TensorShape(8, 16, 3) },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(new TensorShape(8, 16, 3), "x");
                    var up = x.IndexSelect(0, Ints(32, i => i / 4)).IndexSelect(1, Ints(64, i => i / 4));
                    return graph.Compile(F.ReduceMean(up * up, new[] { 1 }, keepdim: false));
                },
            },
            new() {
                Name = "NotGenerated",
                Generated = false,
                Shapes = new[] { Matrix, Matrix },
                Build = () => {
                    var graph = new FunctionalGraph();
                    var x = graph.AddInput<float>(Matrix, "x");
                    var y = graph.AddInput<float>(Matrix, "y");
                    return graph.Compile(F.Exp(x - y) * x);
                },
            },
        };

        private static FunctionalTensor Ints(int count, Func<int, int> value) =>
            F.Constant(new Tensor<int>(new TensorShape(count), Enumerable.Range(0, count).Select(value).ToArray()));

        private static Dictionary<string, TensorShape> ShapesByName(Model model, TensorShape[] shapes) {
            var result = new Dictionary<string, TensorShape>();
            for (int i = 0; i < model.inputs.Count; i++) {
                result[model.inputs[i].name] = shapes[i];
            }
            return result;
        }

        private static float[] Values(TensorShape shape, int seed) {
            var random = new Random(seed);
            var values = new float[shape.length];
            for (int i = 0; i < values.Length; i++) {
                values[i] = (float)random.NextDouble() * 4 - 2;
            }
            return values;
        }

        private static List<float[]> Run(Model model, BackendType backend, TensorShape[] shapes) {
            using var worker = new Worker(model, backend);
            var inputs = shapes.Select((s, i) => new Tensor<float>(s, Values(s, 17 + i))).ToArray();
            try {
                worker.Schedule(inputs);
                var outputs = new List<float[]>();
                for (int o = 0; o < model.outputs.Count; o++) {
                    using var result = (worker.PeekOutput(o) as Tensor<float>).ReadbackAndClone();
                    outputs.Add(result.DownloadToArray());
                }
                return outputs;
            } finally {
                foreach (var t in inputs) {
                    t.Dispose();
                }
            }
        }

        private static void AssertClose(List<float[]> actual, List<float[]> expected) {
            Assert.That(actual, Has.Count.EqualTo(expected.Count));
            for (int o = 0; o < expected.Count; o++) {
                Assert.That(actual[o], Has.Length.EqualTo(expected[o].Length));
                for (int i = 0; i < expected[o].Length; i++) {
                    float e = expected[o][i];
                    Assert.That(actual[o][i], Is.EqualTo(e).Within(1e-5f + 1e-5f * Math.Abs(e)), $"output {o}, value {i}");
                }
            }
        }

        [Test]
        public void FusedModelGivesTheValuesOfTheModel([ValueSource(nameof(Backends))] BackendType backend, [ValueSource(nameof(Cases))] Case c) {
            var expected = Run(c.Build(), backend, c.Shapes);
            var model = c.Build();
            int layers = model.layers.Count;
            int fused = ElementwiseFusion.Apply(model, ShapesByName(model, c.Shapes));
            Assert.That(fused, Is.EqualTo(c.FusedLayers));
            Assert.That(model.layers.Count(l => l.opName == "FusedElementwise"), Is.EqualTo(c.FusedLayers));
            Assert.That(model.layers.Count, c.Alone ? Is.EqualTo(layers) : Is.LessThan(layers));

            FusionKernels.ResetCounters();
            var actual = Run(model, backend, c.Shapes);
            AssertClose(actual, expected);
            if (c.Generated) {
                Assert.That(FusionKernels.Fallbacks, Is.EqualTo(0), "a generated kernel is missing: " + string.Join("\n", FusionKernels.MissingKeys));
                Assert.That(FusionKernels.Interpreted, Is.EqualTo(backend == BackendType.CPU ? c.CpuInterpreted : 0));
            } else {
                // No kernel: the CPU runs the interpreter, the GPU runs the layers.
                Assert.That(FusionKernels.MissingKeys, Has.Count.GreaterThan(0));
                if (backend == BackendType.CPU) {
                    Assert.That(FusionKernels.Interpreted, Is.GreaterThan(0));
                    Assert.That(FusionKernels.Fallbacks, Is.EqualTo(0));
                } else {
                    Assert.That(FusionKernels.Fallbacks, Is.GreaterThan(0));
                }
            }
        }

        [Test]
        public void InterpreterGivesTheValuesOfTheModel([ValueSource(nameof(Cases))] Case c) {
            var expected = Run(c.Build(), BackendType.CPU, c.Shapes);
            var model = c.Build();
            ElementwiseFusion.Apply(model, ShapesByName(model, c.Shapes));
            FusionKernels.ResetCounters();
            FusionKernels.PreferInterpreter = true;
            try {
                AssertClose(Run(model, BackendType.CPU, c.Shapes), expected);
            } finally {
                FusionKernels.PreferInterpreter = false;
            }
            Assert.That(FusionKernels.Interpreted, Is.EqualTo(c.FusedLayers));
            Assert.That(FusionKernels.Fallbacks, Is.EqualTo(0));
        }

        [Test]
        public void NewSizesUseTheSameKernel([ValueSource(nameof(Backends))] BackendType backend) {
            // The model has dynamic sizes; the rewrite gets one set of sizes, the runs use others.
            Model Build() {
                var graph = new FunctionalGraph();
                var x = graph.AddInput<float>(new DynamicTensorShape(-1, 70), "x");
                var b = graph.AddInput<float>(new DynamicTensorShape(70), "b");
                var v = x + b;
                var inner = (v + F.Pow(v, 3f) * 0.044715f) * 0.7978845608f;
                return graph.Compile(v * 0.5f * (F.Tanh(inner) + 1f));
            }
            var model = Build();
            Assert.That(ElementwiseFusion.Apply(model, new Dictionary<string, TensorShape> { ["x"] = new(33, 70), ["b"] = new(70) }), Is.EqualTo(1));
            foreach (int rows in new[] { 1, 5, 300 }) {
                var shapes = new[] { new TensorShape(rows, 70), new TensorShape(70) };
                var expected = Run(Build(), backend, shapes);
                FusionKernels.ResetCounters();
                AssertClose(Run(model, backend, shapes), expected);
                // One row makes x as large as the output and b too: other modes, so no kernel and a fallback.
                if (rows > 1) {
                    Assert.That(FusionKernels.Fallbacks, Is.EqualTo(0), $"{rows} rows");
                }
            }
        }

        [Test]
        public void FusesAfterZeroCopyReshape([ValueSource(nameof(Backends))] BackendType backend) {
            // ZeroCopyReshape wraps the Reshape in a ZeroCopyView; the group holds the Reshape it wraps.
            var c = Cases.Single(x => x.Name == "MergeHeads");
            var expected = Run(c.Build(), backend, c.Shapes);
            var model = c.Build();
            Assert.That(ZeroCopyReshape.Apply(model), Is.GreaterThan(0));
            Assert.That(ElementwiseFusion.Apply(model, ShapesByName(model, c.Shapes)), Is.EqualTo(1));
            Assert.That(model.layers.Any(l => l is not null && l.GetType().Name == "ZeroCopyView"), Is.False);
            FusionKernels.ResetCounters();
            AssertClose(Run(model, backend, c.Shapes), expected);
            Assert.That(FusionKernels.Fallbacks, Is.EqualTo(0));
        }

        [Test]
        public void LayoutWithoutIndexMathStaysUnfused([ValueSource(nameof(Backends))] BackendType backend) {
            // (6, 4) transposed to (4, 6) and read as (3, 8): an output row of 8 crosses the rows of 6, and 8 is not a
            // multiple of 6, so no strides read it. With the shapes known, the rewrite leaves the group as layers.
            Model Build() {
                var graph = new FunctionalGraph();
                var x = graph.AddInput<float>(new TensorShape(6, 4), "x");
                return graph.Compile(F.Exp(F.Sigmoid(x).Transpose(0, 1).Reshape(new[] { 3, 8 })));
            }
            var shapes = new[] { new TensorShape(6, 4) };
            var model = Build();
            Assert.That(ElementwiseFusion.Apply(model, ShapesByName(model, shapes)), Is.EqualTo(0));
            Assert.That(ElementwiseFusion.LastSkipped.Keys, Has.Some.StartsWith("no index math"));
            Assert.That(FusionCodegen.Keys(Build(), ShapesByName(model, shapes)), Is.Empty);
            FusionKernels.ResetCounters();
            AssertClose(Run(model, backend, shapes), Run(Build(), backend, shapes));
            Assert.That(FusionKernels.Fallbacks, Is.EqualTo(0));
        }

        [Test]
        public void KeysOfTheCasesAreTheGeneratedOnes() {
            var keys = GeneratedKeys();
            Assert.That(keys, Is.Not.Empty);
            // The generated class registered its kernels at load.
            Assert.That(FusionKernels.Count, Is.GreaterThanOrEqualTo(keys.Count));
            var notGenerated = Cases.Single(c => !c.Generated);
            var model = notGenerated.Build();
            Assert.That(FusionCodegen.Keys(model, ShapesByName(model, notGenerated.Shapes)), Has.Count.EqualTo(1));
        }

        private static List<string> GeneratedKeys() {
            var keys = new List<string>();
            foreach (var c in Cases.Where(c => c.Generated)) {
                var model = c.Build();
                keys.AddRange(FusionCodegen.Keys(model, ShapesByName(model, c.Shapes)));
            }
            return keys.Distinct().ToList();
        }

        [Test]
        public void GeneratedKernelsAreUpToDate() {
            var keys = GeneratedKeys();
            if (Environment.GetEnvironmentVariable("FUSION_REGENERATE") == "1") {
                FusionCodegen.Write(keys, SetName, GeneratedFolder, "Doji.AI.Editor.Tests");
                Assert.Pass("Regenerated. Run the tests again in a new Editor session.");
            }
            var (compute, cs) = FusionCodegen.Emit(keys, SetName, "Doji.AI.Editor.Tests");
            string computePath = Path.Combine(GeneratedFolder, "Resources", "Fusion", SetName + ".compute");
            string csPath = Path.Combine(GeneratedFolder, SetName + ".FusedKernels.cs");
            Assert.That(File.Exists(computePath) ? Lf(File.ReadAllText(computePath)) : null, Is.EqualTo(compute), "regenerate with FUSION_REGENERATE=1");
            Assert.That(File.Exists(csPath) ? Lf(File.ReadAllText(csPath)) : null, Is.EqualTo(cs), "regenerate with FUSION_REGENERATE=1");
        }

        /// <summary>The text with LF line ends: git may check the generated files out with CRLF.</summary>
        private static string Lf(string text) => text.Replace("\r\n", "\n");
    }
}
