using System;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Editor.Tests {

    /// <summary><see cref="Attention.ProjectedHeads"/> against the layers that it replaces.</summary>
    public class ProjectedHeadsTest {

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };

        private static float[] Values(int count, int seed) {
            var random = new System.Random(seed);
            return Enumerable.Range(0, count).Select(_ => (float)random.NextDouble() * 2 - 1).ToArray();
        }

        private static float[] Run(bool fused, BackendType backend, int tokens, int heads, int size, int part, int parts, bool norm, bool rotary) {
            const int batch = 2;
            var graph = new FunctionalGraph();
            FunctionalTensor Constant(TensorShape shape, int seed) => F.Constant(new Tensor<float>(shape, Values(shape.length, seed)));
            var x = graph.AddInput<float>(new DynamicTensorShape(-1, -1, parts * heads * size));
            var bias = Constant(new TensorShape(parts * heads * size), 2);
            var scale = norm ? Constant(new TensorShape(heads, size), 3) : null;
            // cos and sin with one angle per pair of neighbors.
            float[] angles = Values(tokens * size, 4);
            FunctionalTensor Table(Func<float, float> f) => F.Constant(new Tensor<float>(new TensorShape(tokens, size),
                Enumerable.Range(0, tokens * size).Select(i => f(3 * angles[i / 2 * 2])).ToArray()));
            var cos = rotary ? Table(MathF.Cos) : null;
            var sin = rotary ? Table(MathF.Sin) : null;
            FunctionalTensor output;
            if (fused) {
                output = Attention.ProjectedHeads(x, bias, part, parts, heads, scale, cos, sin);
            } else {
                var h = (x + bias).Reshape(new[] { 0, 0, parts, heads, size })[.., .., part];
                if (norm) {
                    h = F.RMSNorm(h, F.Constant(new Tensor<float>(new TensorShape(size), Enumerable.Repeat(1f, size).ToArray())), 1e-12f) * scale;
                }
                output = rotary ? Attention.ApplyRotaryPosEmb(h, cos, sin, interleaved: true) : h.Transpose(1, 2);
            }
            using var worker = new Worker(graph.Compile(output), backend);
            using var input = new Tensor<float>(new TensorShape(batch, tokens, parts * heads * size), Values(batch * tokens * parts * heads * size, 1));
            worker.Schedule(input);
            using var result = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            Assert.That(result.shape, Is.EqualTo(new TensorShape(batch, heads, tokens, size)));
            return result.DownloadToArray();
        }

        [TestCase(0, 3, true, true)]
        [TestCase(1, 3, true, true)]
        [TestCase(2, 3, false, false)]
        [TestCase(0, 1, true, false)]
        [TestCase(1, 2, false, true)]
        public void ProjectedHeads_GivesTheSeparateLayers(int part, int parts, bool norm, bool rotary) {
            foreach (int size in new[] { 128, 12 }) {
                var expected = Run(false, BackendType.CPU, 7, 3, size, part, parts, norm, rotary);
                foreach (var backend in Backends) {
                    Assert.That(Run(true, backend, 7, 3, size, part, parts, norm, rotary), Is.EqualTo(expected).Within(1e-5f), $"{backend}, {size} per head");
                }
            }
        }

        /// <summary>More heads of all tokens (2 x 9000 x 4) than one axis of a dispatch takes.</summary>
        [Test]
        public void ProjectedHeads_TakesManyTokens() {
            var expected = Run(false, BackendType.CPU, 9000, 4, 8, 1, 3, true, true);
            Assert.That(Run(true, BackendType.GPUCompute, 9000, 4, 8, 1, 3, true, true), Is.EqualTo(expected).Within(1e-5f));
        }
    }
}
