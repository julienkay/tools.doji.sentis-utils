using System;
using System.Collections.Generic;
using System.IO;
using Doji.AI.Fusion;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Editor.Tests {
    public class FourierTest {
        private string path;
        private ComputeShader shader;

        [OneTimeSetUp]
        public void Generate() {
            path = AssetDatabase.GenerateUniqueAssetPath("Assets/FourierTest.compute");
            var keys = new HashSet<string>();
            foreach (int n in new[] { 32, 64 })
                foreach (bool inverse in new[] { false, true })
                    Assert.AreEqual(1, FourierCodegen.Plan(Build(n, inverse), keys));
            Assert.AreEqual(4, keys.Count);
            Assert.IsTrue(FourierCodegen.Write(keys, path));
            Assert.IsFalse(FourierCodegen.Write(keys, path));
            AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceSynchronousImport);
            shader = AssetDatabase.LoadAssetAtPath<ComputeShader>(path);
            Assert.IsNotNull(shader);
        }

        [OneTimeTearDown]
        public void Cleanup() {
            if (path != null) AssetDatabase.DeleteAsset(path);
        }

        private static TensorShape Input(int n, bool inverse, int channels) =>
            inverse ? new TensorShape(1, 2 * channels, n, n / 2 + 1) : new TensorShape(1, channels, n, n);

        private static Model Build(int n, bool inverse, bool corrupt = false, bool expose = false, int channels = 3, bool dynamicInput = false) {
            var graph = new FunctionalGraph();
            var x = dynamicInput ? graph.AddInput<float>(new DynamicTensorShape(-1, -1, n, n))
                : graph.AddInput<float>(Input(n, inverse, channels));
            int k = n / 2 + 1;
            FunctionalTensor Matrix(int rows, int cols, bool sine, bool weighted = false) {
                var values = new float[rows * cols];
                for (int i = 0; i < rows; i++)
                    for (int j = 0; j < cols; j++) {
                        double angle = 2 * Math.PI * i * j / n;
                        double scale = weighted && i != 0 && i < n/2 ? 2 : 1;
                        values[i*cols+j] = (float)(scale * (sine ? -Math.Sin(angle) : Math.Cos(angle)) / Math.Sqrt(n));
                    }
                if (corrupt && sine) values[3] += .01f;
                return F.Constant(new TensorShape(rows, cols), values);
            }
            var hc = Matrix(n, n, false);
            var hs = Matrix(n, n, true);
            FunctionalTensor result, intermediate;
            if (inverse) {
                var pair = x.Reshape(new[] { 1, channels, 2, n, k });
                var r = pair.Select(2, 0);
                var i = pair.Select(2, 1);
                var rh = F.MatMul(hc, r) + F.MatMul(hs, i);
                var ih = F.MatMul(hc, i) - F.MatMul(hs, r);
                result = F.MatMul(rh, Matrix(k, n, false, true)) + F.MatMul(ih, Matrix(k, n, true, true));
                intermediate = rh;
            } else {
                var wr = F.MatMul(x, Matrix(n, k, false));
                var wi = F.MatMul(x, Matrix(n, k, true));
                var r = F.MatMul(hc, wr) - F.MatMul(hs, wi);
                var i = F.MatMul(hs, wr) + F.MatMul(hc, wi);
                result = F.Concat(new[] { r.Unsqueeze(2), i.Unsqueeze(2) }, 2).Reshape(new[] { 1, 2*channels, n, k });
                intermediate = wr;
            }
            return expose ? graph.Compile(result, intermediate) : graph.Compile(result);
        }

        private static float[] Run(Worker worker, TensorShape shape) {
            var data = new float[shape.length];
            var random = new System.Random(712);
            for (int i = 0; i < data.Length; i++) data[i] = (float)(random.NextDouble() * 2 - 1);
            using var input = new Tensor<float>(shape, data);
            worker.Schedule(input);
            using var result = ((Tensor<float>)worker.PeekOutput()).ReadbackAndClone();
            return result.DownloadToArray();
        }

        private static void Compare(float[] expected, float[] actual) {
            Assert.AreEqual(expected.Length, actual.Length);
            float max = 0;
            for (int i = 0; i < expected.Length; i++) max = Math.Max(max, Math.Abs(expected[i] - actual[i]));
            Assert.Less(max, 1e-5f);
        }

        [TestCase(32, false)]
        [TestCase(32, true)]
        [TestCase(64, false)]
        [TestCase(64, true)]
        public void Parity(int n, bool inverse) {
            var shape = Input(n, inverse, 3);
            using var stock = new Worker(Build(n, inverse), BackendType.CPU);
            var expected = Run(stock, shape);
            var model = Build(n, inverse);
            Assert.AreEqual(1, new ModelOptimizations { FourierShader = shader }.Apply(model).FourierTransforms);
            Assert.AreEqual(0, Fourier.Apply(model, shader));
            using var gpu = new Worker(model, BackendType.GPUCompute);
            Compare(expected, Run(gpu, shape));
            using var cpu = new Worker(model, BackendType.CPU);
            Compare(expected, Run(cpu, shape));
            Compare(expected, Run(cpu, shape));
        }

        [TestCase(false)]
        [TestCase(true)]
        public void RejectsUnsupportedPatterns(bool inverse) {
            Assert.Zero(Fourier.Apply(Build(32, inverse, corrupt: true), shader));
            Assert.Zero(Fourier.Apply(Build(32, inverse, expose: true), shader));
            Assert.Zero(Fourier.Apply(Build(16, inverse), shader));
            Assert.Zero(Fourier.Apply(Build(32, inverse, channels: 65536), shader));
            Assert.Zero(Fourier.Apply(Build(32, inverse), null));
        }

        [Test]
        public void RecheckInputShapeBeforeDispatch() {
            // The element count still fits the final reshape, but the batch and channel axes differ.
            var shape = new TensorShape(3, 1, 32, 32);
            using var stock = new Worker(Build(32, false, dynamicInput: true), BackendType.CPU);
            var expected = Run(stock, shape);
            var model = Build(32, false, dynamicInput: true);
            Assert.AreEqual(1, Fourier.Apply(model, shader));
            using var gpu = new Worker(model, BackendType.GPUCompute);
            Fourier.ResetCounters();
            try {
                Compare(expected, Run(gpu, shape));
                Assert.AreEqual(1, Fourier.ShapeFallbacks);
                Run(gpu, Input(32, false, 3));
                Assert.AreEqual(1, Fourier.ShapeFallbacks);
            } finally {
                Fourier.ResetCounters();
            }
        }

        [Test]
        public void FileBackedWeights() {
            string file = Path.Combine(Application.temporaryCachePath, Guid.NewGuid() + ".sentis");
            try {
                ModelWriter.Save(file, Build(32, false));
                using var source = ModelFile.Open(file);
                Assert.AreEqual(1, source.Optimize(new ModelOptimizations { FourierShader = shader }).FourierTransforms);
                using var gpu = source.CreateWorker(BackendType.GPUCompute);
                using var stock = new Worker(Build(32, false), BackendType.CPU);
                var shape = Input(32, false, 3);
                Compare(Run(stock, shape), Run(gpu, shape));
            } finally {
                File.Delete(file);
            }
        }
    }
}
