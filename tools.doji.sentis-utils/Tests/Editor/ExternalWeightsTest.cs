using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using NUnit.Framework;
using Unity.Collections;
using Unity.InferenceEngine;
using UnityEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Editor.Tests {

    public class ExternalWeightsTest {

        private const int In = 6, Out = 5;

        /// <summary>A float16 matrix [In, Out], a float32 bias [Out], and int indices [2].</summary>
        private sealed class Source : IWeightSource, IDisposable {
            public readonly float[] Matrix = new float[In * Out];
            public readonly float[] Bias = new float[Out];
            public readonly int[] Indices = { 4, 1 };
            public readonly List<string> Reads = new();
            public bool Disposed;
            public Action OnRead;

            public Source() {
                var random = new System.Random(0);
                for (int i = 0; i < Matrix.Length; i++) {
                    // Values that float16 holds exactly.
                    Matrix[i] = Mathf.HalfToFloat(Mathf.FloatToHalf((float)random.NextDouble() * 2 - 1));
                }
                for (int i = 0; i < Bias.Length; i++) {
                    Bias[i] = (float)random.NextDouble();
                }
            }

            public void Read(string key, NativeArray<byte> destination) {
                Reads.Add(key);
                OnRead?.Invoke();
                switch (key) {
                    case "matrix":
                        var halves = destination.Reinterpret<ushort>(1);
                        for (int i = 0; i < Matrix.Length; i++) {
                            halves[i] = Mathf.FloatToHalf(Matrix[i]);
                        }
                        break;
                    case "bias":
                        destination.Reinterpret<float>(1).CopyFrom(Bias);
                        break;
                    case "indices":
                        destination.Reinterpret<int>(1).CopyFrom(Indices);
                        break;
                    default:
                        throw new KeyNotFoundException(key);
                }
            }

            public void Dispose() => Disposed = true;
        }

        private static ModelFile Build(Source source) {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new DynamicTensorShape(-1, In), "x");
            var weights = new ExternalWeights(graph, source);
            var matrix = weights.Add("matrix", DataType.Short, new TensorShape(In, Out)).Type(DataType.Float);
            var bias = weights.Add("bias", DataType.Float, new TensorShape(Out));
            var indices = weights.Add("indices", DataType.Int, new TensorShape(2));
            Assert.That(weights.Add("bias", DataType.Float, new TensorShape(Out)), Is.SameAs(bias));
            var y = F.MatMul(x, matrix) + bias;
            graph.AddOutput(y, "y");
            graph.AddOutput(y.IndexSelect(1, indices), "picked");
            return weights.Compile();
        }

        private static float[] Expected(Source source, float[] x, int rows) {
            var y = new float[rows * Out];
            for (int r = 0; r < rows; r++) {
                for (int o = 0; o < Out; o++) {
                    float sum = 0;
                    for (int i = 0; i < In; i++) {
                        sum += x[r * In + i] * source.Matrix[i * Out + o];
                    }
                    y[r * Out + o] = sum + source.Bias[o];
                }
            }
            return y;
        }

        private static void AssertRun(Worker worker, Source source) {
            float[] x = { 1, 2, 3, 4, 5, 6, -1, 0.5f, 0, 2, -3, 1 };
            using var input = new Tensor<float>(new TensorShape(2, In), x);
            worker.Schedule(input);
            using var y = (worker.PeekOutput("y") as Tensor<float>).ReadbackAndClone();
            using var picked = (worker.PeekOutput("picked") as Tensor<float>).ReadbackAndClone();
            float[] expected = Expected(source, x, 2);
            Assert.That(y.DownloadToArray(), Is.EqualTo(expected).Within(1e-4f));
            Assert.That(picked.DownloadToArray(), Is.EqualTo(new[] { expected[4], expected[1], expected[9], expected[6] }).Within(1e-4f));
        }

        [TestCase(BackendType.GPUCompute)]
        [TestCase(BackendType.CPU)]
        public void CreateWorker_ReadsTheWeightsFromTheSource(BackendType backend) {
            var source = new Source();
            using var file = Build(source);
            Assert.That(file.Path, Is.Null);
            Assert.That(file.Inputs, Has.Count.EqualTo(1));
            Assert.That(file.HasHalfPrecisionWeights, Is.True);
            using var worker = file.CreateWorker(backend);
            AssertRun(worker, source);
        }

        [Test]
        public async Task CreateWorkerAsync_CanRetryAfterCancellingAnUpload() {
            var source = new Source();
            using var file = Build(source);
            using var cancellation = new CancellationTokenSource();
            source.OnRead = cancellation.Cancel;
            try {
                using var unused = await file.CreateWorkerAsync(BackendType.GPUCompute, _ => Task.CompletedTask, cancellation.Token);
                Assert.Fail("Worker creation ignored cancellation.");
            } catch (OperationCanceledException) {
                Assert.That(cancellation.IsCancellationRequested, Is.True);
            }

            source.OnRead = null;
            using var worker = await file.CreateWorkerAsync(BackendType.GPUCompute, _ => Task.CompletedTask);
            AssertRun(worker, source);
            file.Dispose();
            Assert.That(source.Disposed, Is.True);
        }

        [Test]
        public void HasHalfPrecisionWeights_RecognizesPackedExperts() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new DynamicTensorShape(-1, 1, In), "x");
            var indices = graph.AddInput<int>(new DynamicTensorShape(-1, 1), "indices");
            var weights = new ExternalWeights(graph, new Source());
            var weight = weights.Add("matrix", DataType.Int, BlockQuant.PackedShape(BlockQuantFormat.F16, In, Out));
            graph.AddOutput(BlockQuant.ExpertMatMul(x, weight, indices, BlockQuantFormat.F16, In, Out, experts: 1), "y");

            using var file = weights.Compile();
            Assert.That(file.HasHalfPrecisionWeights, Is.True);
        }

        [Test]
        public void KeepWeightsInMemory_ReadsEachWeightOnce() {
            var source = new Source();
            using var file = Build(source);
            source.Reads.Clear();
            file.KeepWeightsInMemory = true;
            int reads = source.Reads.Count;
            using (var worker = file.CreateWorker(BackendType.GPUCompute)) {
                AssertRun(worker, source);
            }
            using (var worker = file.CreateWorker(BackendType.CPU)) {
                AssertRun(worker, source);
            }
            Assert.That(source.Reads, Has.Count.EqualTo(reads));
            Assert.That(source.Reads, Does.Contain("matrix").And.Contain("bias"));
        }

        [Test]
        public void StreamingWorker_ReadsTheWeightsFromTheSource() {
            var source = new Source();
            using var file = Build(source);
            using var streaming = file.CreateStreamingWorker();
            float[] x = { 1, 2, 3, 4, 5, 6 };
            using var input = new Tensor<float>(new TensorShape(1, In), x);
            streaming.Worker.SetInput("x", input);
            var run = streaming.ScheduleIterable();
            while (run.MoveNext()) { }
            using var y = (streaming.Worker.PeekOutput("y") as Tensor<float>).ReadbackAndClone();
            Assert.That(y.DownloadToArray(), Is.EqualTo(Expected(source, x, 1)).Within(1e-4f));
        }

        [Test]
        public void Dispose_DisposesTheSource() {
            var source = new Source();
            var file = Build(source);
            Assert.Throws<NotSupportedException>(() => file.LoadModel());
            file.Dispose();
            Assert.That(source.Disposed, Is.True);
            Assert.Throws<ObjectDisposedException>(() => file.CreateWorker(BackendType.CPU));
        }

        [Test]
        public void Add_WithAnotherShape_Throws() {
            var graph = new FunctionalGraph();
            var weights = new ExternalWeights(graph, new Source());
            weights.Add("bias", DataType.Float, new TensorShape(Out));
            Assert.Throws<ArgumentException>(() => weights.Add("bias", DataType.Float, new TensorShape(Out + 1)));
        }
    }
}
