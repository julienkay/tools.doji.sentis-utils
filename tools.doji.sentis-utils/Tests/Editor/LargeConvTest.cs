using System;
using System.Text.RegularExpressions;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.TestTools;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// <see cref="LargeConv"/> against the Conv of Inference Engine on the CPU, which has no dispatch limit. The large
    /// cases have just over 4194240 output positions (65535 thread groups of 64), the limit of the GPU Conv.
    /// </summary>
    public class LargeConvTest {

        private static float[] Values(int count, int seed) {
            var values = new float[count];
            for (int i = 0; i < count; i++) {
                values[i] = ((i + seed) * 7919 % 1000) * 0.002f - 1f;
            }
            return values;
        }

        private static Model Build(TensorShape input, TensorShape weight, bool bias, int stride, int padding,
            int dilation, int groups) {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var w = F.Constant(new Tensor<float>(weight, Values(weight.length, 1)));
            var b = bias ? F.Constant(new Tensor<float>(new TensorShape(weight[0]), Values(weight[0], 2))) : null;
            var y = input.rank switch {
                3 => F.Conv1D(x, w, b, stride, padding, dilation, groups),
                4 => F.Conv2D(x, w, b, stride, padding, dilation, groups),
                _ => F.Conv3D(x, w, b, stride, padding, dilation, groups),
            };
            return graph.Compile(F.Relu(y));
        }

        private static float[] Run(Model model, TensorShape input, BackendType backend) {
            using var worker = new Worker(model, backend);
            using var x = new Tensor<float>(input, Values(input.length, 3));
            worker.Schedule(x);
            using var result = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            return result.DownloadToArray();
        }

        private static void AssertClose(float[] expected, float[] actual) {
            Assert.That(actual.Length, Is.EqualTo(expected.Length));
            float largest = 0;
            int at = 0;
            for (int i = 0; i < expected.Length; i++) {
                float error = Math.Abs(expected[i] - actual[i]);
                if (error > largest) {
                    largest = error;
                    at = i;
                }
            }
            Assert.That(largest, Is.LessThan(1e-4f), $"largest error at {at}: expected {expected[at]}, got {actual[at]}");
        }

        private static readonly (TensorShape input, TensorShape weight, bool bias, int stride, int padding, int dilation, int groups)[] Large = {
            // 2049 x 2049 output: two bands.
            (new TensorShape(1, 4, 2049, 2049), new TensorShape(8, 4, 3, 3), true, 1, 1, 1, 1),
            // Stride and dilation: each band reads its rows with the kernel's extent around them.
            (new TensorShape(1, 2, 4100, 4100), new TensorShape(8, 2, 3, 3), true, 2, 2, 2, 1),
            // 1 x 1 to 32 channels: the band copy (65535 groups of 1024 values) limits the bands, three of them.
            (new TensorShape(1, 4, 2049, 2049), new TensorShape(32, 4, 1, 1), false, 1, 0, 1, 1),
            (new TensorShape(1, 4, 2049, 2049), new TensorShape(8, 2, 3, 3), true, 1, 1, 1, 2),
            (new TensorShape(1, 4, 4194300), new TensorShape(8, 4, 5), true, 1, 2, 1, 1),
            // 3D: the bands split the depth, two of them.
            (new TensorShape(1, 2, 3, 1200, 1200), new TensorShape(4, 2, 3, 3, 3), true, 1, 1, 1, 1),
        };

        [Test]
        public void Apply_AboveTheDispatchLimit_MatchesTheCpu(
            [ValueSource(nameof(Large))] (TensorShape, TensorShape, bool, int, int, int, int) c) {
            var (input, weight, bias, stride, padding, dilation, groups) = c;
            var expected = Run(Build(input, weight, bias, stride, padding, dilation, groups), input, BackendType.CPU);
            var model = Build(input, weight, bias, stride, padding, dilation, groups);
            Assert.That(LargeConv.Apply(model), Is.EqualTo(1));
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
        }

        /// <summary>
        /// Shows the bug that <see cref="LargeConv"/> works around. When this test fails, Inference Engine splits its
        /// Conv dispatch, and LargeConv is not needed anymore.
        /// </summary>
        [Test]
        public void InferenceEngineConv_AboveTheDispatchLimit_GivesAWrongOutput() {
            var (input, weight, bias, stride, padding, dilation, groups) = Large[0];
            var model = Build(input, weight, bias, stride, padding, dilation, groups);
            var expected = Run(model, input, BackendType.CPU);
            LogAssert.Expect(LogType.Error, new Regex("Thread group count is above the maximum allowed limit"));
            var actual = Run(model, input, BackendType.GPUCompute);
            float largest = 0;
            for (int i = 0; i < expected.Length; i++) {
                largest = Math.Max(largest, Math.Abs(expected[i] - actual[i]));
            }
            Assert.That(largest, Is.GreaterThan(1e-2f));
        }

        [Test]
        public void Apply_BelowTheDispatchLimit_KeepsTheOutput([Values(1, 4)] int groups) {
            var input = new TensorShape(2, 4, 37, 29);
            var weight = new TensorShape(8, 4 / groups, 3, 3);
            var model = Build(input, weight, true, 2, 1, 1, groups);
            var expected = Run(model, input, BackendType.GPUCompute);
            Assert.That(LargeConv.Apply(model), Is.EqualTo(1));
            Assert.That(LargeConv.Apply(model), Is.EqualTo(0), "a second call finds nothing to replace");
            Assert.That(Run(model, input, BackendType.GPUCompute), Is.EqualTo(expected));
            AssertClose(Run(model, input, BackendType.CPU), Run(Build(input, weight, true, 2, 1, 1, groups), input, BackendType.CPU));
        }

        [Test]
        public void Optimize_WithLargeConv_ReplacesTheConv() {
            var input = new TensorShape(1, 4, 9, 9);
            var model = Build(input, new TensorShape(8, 4, 3, 3), true, 1, 1, 1, 1);
            var result = new ModelOptimizations { LargeConv = true }.Apply(model);
            Assert.That(result.Convs, Is.EqualTo(1));
        }
    }
}
