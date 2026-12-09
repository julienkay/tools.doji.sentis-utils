using System;
using System.IO;
using NUnit.Framework;
using Unity.InferenceEngine;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// <see cref="ZeroCopyReshape.Apply"/>: the same outputs as the model without it, and no copy where it is safe.
    /// </summary>
    public class ZeroCopyReshapeTest {

        private static float[] Data(int length) {
            var data = new float[length];
            for (int i = 0; i < length; i++) {
                data[i] = i * 0.25f - 3f;
            }
            return data;
        }

        /// <summary>Runs <paramref name="model"/> on a plain worker, before <see cref="ZeroCopyReshape.Apply"/>.</summary>
        private static float[] Reference(Model model, Tensor<float> input) {
            using var worker = new Worker(model, BackendType.GPUCompute);
            worker.Schedule(input);
            using var cpu = ((Tensor<float>)worker.PeekOutput(0)).ReadbackAndClone();
            return cpu.DownloadToArray();
        }

        private static void WithFile(Model model, Action<ModelFile> test) {
            string path = Path.Combine(Path.GetTempPath(), $"ZeroCopyReshapeTest{Guid.NewGuid():N}.sentis");
            ModelWriter.Save(path, model);
            try {
                using var file = ModelFile.Open(path);
                test(file);
            } finally {
                File.Delete(path);
            }
        }

        [Test]
        public void GivenInput_TheOutputTakesItsBuffer() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new TensorShape(4, 6));
            var model = graph.Compile(x.Reshape(new[] { 2, 3, 4 }));
            var data = Data(24);
            WithFile(model, file => {
                Assert.That(file.UseZeroCopyReshape(), Is.GreaterThan(0));
                using var worker = file.CreateWorker(BackendType.GPUCompute);
                for (int run = 0; run < 2; run++) {
                    var input = new Tensor<float>(new TensorShape(4, 6), data);
                    var buffer = ComputeTensorData.Pin(input);
                    Assert.That(worker.TryGiveInput(0, input), Is.True);
                    worker.Schedule();
                    var output = (Tensor<float>)worker.PeekOutput(0);
                    Assert.That(output.shape, Is.EqualTo(new TensorShape(2, 3, 4)));
                    Assert.That(output.dataOnBackend, Is.SameAs(buffer), "The output is a copy.");
                    using var cpu = output.ReadbackAndClone();
                    Assert.That(cpu.DownloadToArray(), Is.EqualTo(data));
                }
            });
        }

        [Test]
        public void InputOfTheCaller_IsCopied() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new TensorShape(4, 6));
            var model = graph.Compile(x.Reshape(new[] { 2, 3, 4 }));
            var data = Data(24);
            WithFile(model, file => {
                file.UseZeroCopyReshape();
                using var worker = file.CreateWorker(BackendType.GPUCompute);
                using var input = new Tensor<float>(new TensorShape(4, 6), data);
                var buffer = ComputeTensorData.Pin(input);
                worker.Schedule(input);
                var output = (Tensor<float>)worker.PeekOutput(0);
                Assert.That(output.dataOnBackend, Is.Not.SameAs(buffer));
                Assert.That(input.dataOnBackend, Is.SameAs(buffer));
                using var cpu = output.ReadbackAndClone();
                Assert.That(cpu.DownloadToArray(), Is.EqualTo(data));
            });
        }

        /// <summary>
        /// Reshape, Unsqueeze and Squeeze of tensors of the model, one of them read again after the
        /// reshape, which must then copy.
        /// </summary>
        [Test]
        public void ChainOfViews_GivesTheSameOutputs() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new TensorShape(4, 6));
            var a = x * 2f;
            var b = (a + 1f).Reshape(new[] { 2, 12 }).Unsqueeze(0).Unsqueeze(3);
            var c = Functional.Squeeze(b * 3f, new[] { 0 });
            var d = Functional.Squeeze(c, new[] { 2 });
            var e = a.Reshape(new[] { 2, 12 });
            // a is read after its reshape e, so e copies.
            var model = graph.Compile(d + e + a.Reshape(new[] { 24 }).Reshape(new[] { 2, 12 }));
            using var input = new Tensor<float>(new TensorShape(4, 6), Data(24));
            var expected = Reference(model, input);
            WithFile(model, file => {
                Assert.That(file.UseZeroCopyReshape(), Is.GreaterThan(0));
                using var worker = file.CreateWorker(BackendType.GPUCompute);
                for (int run = 0; run < 2; run++) {
                    worker.Schedule(input);
                    using var cpu = ((Tensor<float>)worker.PeekOutput(0)).ReadbackAndClone();
                    Assert.That(cpu.DownloadToArray(), Is.EqualTo(expected));
                }
            });
        }

        [Test]
        public void ModelWithZeroCopyViews_CannotBeSaved() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new TensorShape(4, 6));
            var model = graph.Compile((x * 2f).Reshape(new[] { 24 }));
            Assert.That(ZeroCopyReshape.Apply(model), Is.EqualTo(1));
            Assert.That(ZeroCopyReshape.Apply(model), Is.EqualTo(0));
            string path = Path.Combine(Path.GetTempPath(), $"ZeroCopyReshapeSave{Guid.NewGuid():N}.sentis");
            try {
                Assert.Throws<NotSupportedException>(() => ModelWriter.Save(path, model));
            } finally {
                File.Delete(path);
            }
        }

        /// <summary>A plain worker copies, as without the edit.</summary>
        [Test]
        public void PlainWorker_GivesTheSameOutputs() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new TensorShape(4, 6));
            var model = graph.Compile((x * 2f).Reshape(new[] { 3, 8 }) + 1f);
            using var input = new Tensor<float>(new TensorShape(4, 6), Data(24));
            var expected = Reference(model, input);
            ZeroCopyReshape.Apply(model);
            Assert.That(Reference(model, input), Is.EqualTo(expected));
        }
    }
}
