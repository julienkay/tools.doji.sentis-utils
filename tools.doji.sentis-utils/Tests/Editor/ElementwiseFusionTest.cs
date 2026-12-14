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
            Assert.That(model.layers.Count, Is.LessThan(layers));

            FusionKernels.ResetCounters();
            var actual = Run(model, backend, c.Shapes);
            AssertClose(actual, expected);
            if (c.Generated) {
                Assert.That(FusionKernels.Fallbacks, Is.EqualTo(0), "a generated kernel is missing: " + string.Join("\n", FusionKernels.MissingKeys));
            } else {
                Assert.That(FusionKernels.Fallbacks, Is.GreaterThan(0));
                Assert.That(FusionKernels.MissingKeys, Has.Count.GreaterThan(0));
            }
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
