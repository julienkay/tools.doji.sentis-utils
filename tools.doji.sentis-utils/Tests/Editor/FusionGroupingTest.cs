using System.Collections.Generic;
using System.Linq;
using Doji.AI.Fusion;
using NUnit.Framework;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// <see cref="FusionGrouping"/> on small functional graphs: chains, broadcast, layout layers inside a group,
    /// tensors with readers outside the group, and closing reductions.
    /// </summary>
    public class FusionGroupingTest {

        private static readonly TensorShape Shape = new TensorShape(4, 8);

        private static Layer Find(FusionPlan plan, string type, int nth = 0) =>
            plan.Layers.Where(l => l.GetType().Name == type).ElementAt(nth);

        private static string[] Types(FusionGroup group) => group.Layers.Select(l => l.GetType().Name).OrderBy(n => n).ToArray();

        [Test]
        public void ChainIsOneGroup() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(Shape, "x");
            var y = graph.AddInput<float>(Shape, "y");
            var z = graph.AddInput<float>(Shape, "z");
            graph.AddOutput(F.Relu((x + y) * z), "out");
            var model = graph.Compile();

            var plan = FusionGrouping.Plan(model);
            Assert.That(plan.Groups, Has.Count.EqualTo(1));
            var group = plan.Groups[0];
            Assert.That(Types(group), Is.EqualTo(new[] { "Add", "Mul", "Relu" }));
            Assert.That(group.Inputs, Has.Count.EqualTo(3));
            Assert.That(group.Outputs, Has.Count.EqualTo(1));
            // Alone: Add and Mul read two and write one tensor of 128 bytes, Relu reads one and writes one.
            Assert.That(group.BytesUnfused, Is.EqualTo(3 * 128 + 3 * 128 + 2 * 128));
            // Fused: three inputs, one output.
            Assert.That(group.BytesFused, Is.EqualTo(4 * 128));

            var census = FusionCensus.From("chain", plan);
            Assert.That(census.LayersAfterFusion, Is.EqualTo(1));
            Assert.That(census.Coverage, Is.EqualTo(1));
            Assert.That(census.FusibleBytesSaved, Is.EqualTo(0.5).Within(1e-9));
        }

        [Test]
        public void BroadcastInputIsReadButSmallProducerStaysOut() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(Shape, "x");
            var b = graph.AddInput<float>(new TensorShape(8), "b");
            var s = graph.AddInput<float>(Shape, "s");
            // b broadcasts over the rows: Exp(b) would run once per output value if it joined the Add.
            graph.AddOutput((x + F.Exp(b)) * s, "out");
            var model = graph.Compile();

            var plan = FusionGrouping.Plan(model);
            Assert.That(plan.Groups, Has.Count.EqualTo(1));
            Assert.That(Types(plan.Groups[0]), Is.EqualTo(new[] { "Add", "Mul" }));
            Assert.That(plan.GroupOf(Find(plan, "Exp")), Is.Null);
            // The group reads the result of Exp, 32 bytes, as a broadcast input.
            Assert.That(plan.Groups[0].Inputs.Count, Is.EqualTo(3));
        }

        [Test]
        public void LayoutLayersJoinTheGroup() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(Shape, "x");
            var y = graph.AddInput<float>(Shape, "y");
            var w = graph.AddInput<float>(new TensorShape(8, 4), "w");
            // (8, 4): swap the two halves of the rows, then add.
            var t = (x * y).Transpose(0, 1);
            var swapped = F.Concat(new[] { t[4..8], t[0..4] }, 0);
            graph.AddOutput(swapped + w, "out");
            var model = graph.Compile();

            var plan = FusionGrouping.Plan(model);
            Assert.That(plan.Groups, Has.Count.EqualTo(1));
            var group = plan.Groups[0];
            Assert.That(group.Layers, Has.Count.EqualTo(plan.Layers.Count), string.Join(" | ", plan.Layers));
            // Transpose(0, 1) compiles to MoveDim.
            Assert.That(Types(group), Is.EqualTo(new[] { "Add", "Concat", "MoveDim", "Mul", "Slice", "Slice" }));
            Assert.That(group.Inputs, Has.Count.EqualTo(3));
            Assert.That(group.Outputs, Has.Count.EqualTo(1));
        }

        [Test]
        public void SliceReadsOnlyItsPart() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new TensorShape(8, 8), "x");
            graph.AddOutput(F.Relu(x[0..2]), "out");
            var model = graph.Compile();

            var plan = FusionGrouping.Plan(model);
            Assert.That(plan.Groups, Has.Count.EqualTo(1));
            // Two rows of 8 floats: 64 bytes. Alone, the slice reads and writes them, and so does the Relu.
            Assert.That(plan.Groups[0].BytesUnfused, Is.EqualTo(4 * 64));
            Assert.That(plan.Groups[0].BytesFused, Is.EqualTo(2 * 64));
        }

        [Test]
        public void TensorReadOutsideIsAnExtraOutput() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(Shape, "x");
            var y = graph.AddInput<float>(Shape, "y");
            var w = graph.AddInput<float>(new TensorShape(8, 8), "w");
            var t = x + y;
            graph.AddOutput(F.Relu(t), "relu");
            graph.AddOutput(F.MatMul(t, w), "matmul");
            var model = graph.Compile();

            var plan = FusionGrouping.Plan(model);
            Assert.That(plan.Groups, Has.Count.EqualTo(1));
            var group = plan.Groups[0];
            Assert.That(Types(group), Is.EqualTo(new[] { "Add", "Relu" }));
            // The sum goes to the MatMul too: the group writes it and the Relu.
            Assert.That(group.Outputs, Has.Count.EqualTo(2));
            Assert.That(group.Outputs, Does.Contain(Find(plan, "Add").outputs[0]));
        }

        [Test]
        public void PathThroughAnOpaqueLayerSplitsTheGroup() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(Shape, "x");
            var y = graph.AddInput<float>(Shape, "y");
            var w = graph.AddInput<float>(new TensorShape(8, 8), "w");
            var a = x + y;
            // The Mul needs the MatMul, which needs the Add: one kernel cannot hold both.
            graph.AddOutput(a * F.MatMul(a, w), "out");
            var model = graph.Compile();

            var plan = FusionGrouping.Plan(model);
            Assert.That(plan.Groups, Is.Empty);
        }

        [Test]
        public void RmsNormClosesTheGroup() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(Shape, "x");
            var r = graph.AddInput<float>(Shape, "r");
            var scale = graph.AddInput<float>(new TensorShape(8), "scale");
            var g = graph.AddInput<float>(Shape, "g");
            var h = graph.AddInput<float>(Shape, "h");
            var sum = x + r;
            graph.AddOutput(sum, "sum");
            graph.AddOutput(F.RMSNorm(sum, scale, 1e-5f) * g + h, "out");
            var model = graph.Compile();

            var plan = FusionGrouping.Plan(model);
            var norm = Find(plan, "RMSNormalization");
            var group = plan.GroupOf(norm);
            Assert.That(group, Is.Not.Null);
            Assert.That(group.Reduction, Is.SameAs(norm));
            Assert.That(Types(group), Is.EqualTo(new[] { "Add", "RMSNormalization" }));
            // The sum is a model output: written next to the norm.
            Assert.That(group.Outputs, Has.Count.EqualTo(2));
            // The scale and shift after the norm make a group of their own.
            Assert.That(plan.Groups, Has.Count.EqualTo(2));

            var withEpilogue = FusionGrouping.Plan(model, null, new FusionOptions { NormEpilogue = true });
            Assert.That(withEpilogue.Groups, Has.Count.EqualTo(1));
            Assert.That(Types(withEpilogue.Groups[0]), Is.EqualTo(new[] { "Add", "Add", "Mul", "RMSNormalization" }));
        }

        [Test]
        public void SoftmaxClosesOnlyOnTheLastAxis() {
            Model Build(int dim) {
                var graph = new FunctionalGraph();
                var x = graph.AddInput<float>(Shape, "x");
                var y = graph.AddInput<float>(Shape, "y");
                var mask = graph.AddInput<float>(Shape, "mask");
                graph.AddOutput(F.Softmax(x * y + mask, dim), "out");
                return graph.Compile();
            }

            var last = FusionGrouping.Plan(Build(-1));
            Assert.That(last.Groups, Has.Count.EqualTo(1));
            Assert.That(Types(last.Groups[0]), Is.EqualTo(new[] { "Add", "Mul", "Softmax" }));
            Assert.That(last.Groups[0].Reduction, Is.Not.Null);

            var first = FusionGrouping.Plan(Build(0));
            Assert.That(first.Groups, Has.Count.EqualTo(1));
            Assert.That(Types(first.Groups[0]), Is.EqualTo(new[] { "Add", "Mul" }));
            Assert.That(first.GroupOf(Find(first, "Softmax")), Is.Null);
        }

        [Test]
        public void ConcreteInputShapesGiveTheBytes() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new DynamicTensorShape(-1, 8), "x");
            var y = graph.AddInput<float>(new DynamicTensorShape(-1, 8), "y");
            graph.AddOutput(F.Tanh(x + y), "out");
            var model = graph.Compile();

            var unknown = FusionGrouping.Plan(model);
            Assert.That(unknown.Groups, Is.Empty, "Without sizes, no merge.");
            Assert.That(unknown.UnknownShapes, Is.GreaterThan(0));

            var plan = FusionGrouping.Plan(model, new Dictionary<string, TensorShape> {
                ["x"] = new TensorShape(16, 8),
                ["y"] = new TensorShape(16, 8),
            });
            Assert.That(plan.Groups, Has.Count.EqualTo(1));
            Assert.That(plan.Groups[0].BytesFused, Is.EqualTo(3 * 16 * 8 * 4));
            Assert.That(plan.UnknownShapes, Is.Zero);
        }

        [Test]
        public void ClassifiesLayers() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(Shape, "x");
            var w = graph.AddInput<float>(new TensorShape(8, 8), "w");
            graph.AddOutput(F.ReduceSum(F.MatMul(x, w).Transpose(0, 1) + 1f, 1), "out");
            var model = graph.Compile();

            var plan = FusionGrouping.Plan(model);
            for (int i = 0; i < plan.Layers.Count; i++) {
                string type = plan.Layers[i].GetType().Name;
                var expected = type switch {
                    "MatMul" or "MatMul2D" or "Dense" => OpClass.Opaque,
                    "Transpose" or "MoveDim" => OpClass.Layout,
                    "ReduceSum" => OpClass.Reduction,
                    _ => OpClass.Elementwise,
                };
                Assert.That(plan.Classes[i], Is.EqualTo(expected), type);
            }
            // The ReduceSum over the last axis closes the group of the Transpose and the Add.
            var reduce = Find(plan, "ReduceSum");
            Assert.That(plan.GroupOf(reduce)?.Reduction, Is.SameAs(reduce));
        }
    }
}
