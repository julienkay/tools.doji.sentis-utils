using System;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;
using Random = System.Random;

namespace Doji.AI.Editor.Tests {

    public class GroupNormTest {

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };

        private const float Epsilon = 1e-6f;

        private static float[] Values(int count, int seed, float offset) {
            var random = new Random(seed);
            var values = new float[count];
            for (int i = 0; i < count; i++) {
                values[i] = (float)random.NextDouble() * 4 - 2 + offset;
            }
            return values;
        }

        /// <summary>nn.GroupNorm (and SiLU) written out in double precision.</summary>
        private static float[] Reference(float[] x, TensorShape shape, float[] scale, float[] bias, int groups, bool silu) {
            int n = shape[0], c = shape[1], spatial = shape.length / (n * c), segment = c / groups * spatial;
            var output = new float[x.Length];
            for (int s = 0; s < n * groups; s++) {
                double sum = 0, squares = 0;
                for (int i = 0; i < segment; i++) {
                    sum += x[s * segment + i];
                }
                double mean = sum / segment;
                for (int i = 0; i < segment; i++) {
                    double d = x[s * segment + i] - mean;
                    squares += d * d;
                }
                double rstd = 1.0 / Math.Sqrt(squares / segment + Epsilon);
                for (int i = 0; i < segment; i++) {
                    int index = s * segment + i;
                    int channel = index / spatial % c;
                    double y = (x[index] - mean) * rstd * scale[channel] + bias[channel];
                    output[index] = (float)(silu ? y / (1 + Math.Exp(-y)) : y);
                }
            }
            return output;
        }

        private static float[] Run(TensorShape shape, int groups, bool silu, BackendType backend, float[] x, float[] scale, float[] bias) {
            int c = shape[1];
            var graph = new FunctionalGraph();
            var input = graph.AddInput<float>(shape);
            var s = graph.AddInput<float>(new TensorShape(c));
            var b = graph.AddInput<float>(new TensorShape(c));
            using var worker = new Worker(graph.Compile(Fused.GroupNorm(input, s, b, groups, Epsilon, silu)), backend);
            using var tx = new Tensor<float>(shape, x);
            using var ts = new Tensor<float>(new TensorShape(c), scale);
            using var tb = new Tensor<float>(new TensorShape(c), bias);
            worker.Schedule(tx, ts, tb);
            using var result = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            return result.DownloadToArray();
        }

        private static void AssertClose(float[] actual, float[] expected, float tolerance) {
            Assert.That(actual.Length, Is.EqualTo(expected.Length));
            float worst = 0;
            int at = 0;
            for (int i = 0; i < actual.Length; i++) {
                float d = Math.Abs(actual[i] - expected[i]);
                if (!(d <= worst)) {
                    worst = d;
                    at = i;
                }
            }
            Assert.That(worst, Is.LessThanOrEqualTo(tolerance), $"max difference {worst} at {at}: {actual[at]} vs {expected[at]}");
        }

        private static readonly (TensorShape, int)[] Cases = {
            (new TensorShape(1, 64, 17, 19), 32), (new TensorShape(2, 32, 8, 8), 8), (new TensorShape(1, 6, 5), 3),
            (new TensorShape(1, 4, 1, 1), 4),
        };

        [Test]
        public void GroupNorm_MatchesReference([ValueSource(nameof(Backends))] BackendType backend, [ValueSource(nameof(Cases))] (TensorShape, int) c,
            [Values(false, true)] bool silu) {
            var (shape, groups) = c;
            var x = Values(shape.length, 1, 0.5f);
            var scale = Values(shape[1], 2, 1f);
            var bias = Values(shape[1], 3, 0f);
            AssertClose(Run(shape, groups, silu, backend, x, scale, bias), Reference(x, shape, scale, bias, groups, silu), 2e-5f);
        }

        /// <summary>
        /// A VAE-sized tensor: each group has 262144 values (64 chunks of the GPU kernels), with a mean far from zero,
        /// where a sum of squares in float would lose the variance.
        /// </summary>
        [Test]
        public void GroupNorm_OfLargeTensorWithOffset_MatchesReference([Values(false, true)] bool silu) {
            var shape = new TensorShape(1, 128, 256, 256);
            var x = Values(shape.length, 4, 50f);
            var scale = Values(shape[1], 5, 1f);
            var bias = Values(shape[1], 6, 0f);
            AssertClose(Run(shape, 32, silu, BackendType.GPUCompute, x, scale, bias), Reference(x, shape, scale, bias, 32, silu), 2e-4f);
        }

        /// <summary>The fused layer against the GroupNorm that Inference Engine's layers build.</summary>
        [Test]
        public void GroupNorm_MatchesInstanceNormGraph([ValueSource(nameof(Backends))] BackendType backend) {
            var shape = new TensorShape(1, 64, 24, 20);
            const int groups = 32;
            var x = Values(shape.length, 7, 0f);
            var scale = Values(shape[1], 8, 1f);
            var bias = Values(shape[1], 9, 0f);
            var graph = new FunctionalGraph();
            var input = graph.AddInput<float>(shape);
            var s = graph.AddInput<float>(new TensorShape(shape[1]));
            var b = graph.AddInput<float>(new TensorShape(shape[1]));
            var ones = F.Constant(new Tensor<float>(new TensorShape(groups), Enumerable.Repeat(1f, groups).ToArray()));
            var zeros = F.Constant(new Tensor<float>(new TensorShape(groups), new float[groups]));
            var normed = F.InstanceNorm(input.Reshape(new[] { 1, groups, -1 }), ones, zeros, Epsilon).Reshape(new[] { 1, shape[1], shape[2], shape[3] });
            var y = normed * s.Reshape(new[] { 1, shape[1], 1, 1 }) + b.Reshape(new[] { 1, shape[1], 1, 1 });
            y = y * F.Sigmoid(y);
            using var worker = new Worker(graph.Compile(y), backend);
            using var tx = new Tensor<float>(shape, x);
            using var ts = new Tensor<float>(new TensorShape(shape[1]), scale);
            using var tb = new Tensor<float>(new TensorShape(shape[1]), bias);
            worker.Schedule(tx, ts, tb);
            using var result = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            AssertClose(Run(shape, groups, true, backend, x, scale, bias), result.DownloadToArray(), 1e-4f);
        }
    }
}
