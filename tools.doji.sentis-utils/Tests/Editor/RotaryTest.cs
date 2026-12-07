using System;
using System.IO;
using NUnit.Framework;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;
using Random = System.Random;

namespace Doji.AI.Editor.Tests {

    public class RotaryTest {

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };

        private const int Batch = 2, Heads = 3, HeadSize = 72;

        private static float[] Values(int count, int seed) {
            var random = new Random(seed);
            var values = new float[count];
            for (int i = 0; i < count; i++) {
                values[i] = (float)random.NextDouble() * 2 - 1;
            }
            return values;
        }

        /// <summary>
        /// The transpose and the rotary embedding with separate layers, as transformers' <c>rotate_half</c> and as
        /// the graphs of the GGUF models built them before the fused layer.
        /// </summary>
        private static FunctionalTensor Unfused(FunctionalTensor x, FunctionalTensor cos, FunctionalTensor sin, int rotary, bool interleaved) {
            x = x.Transpose(1, 2);
            var rotated = rotary == HeadSize ? x : x[.., .., .., ..rotary];
            FunctionalTensor turned;
            if (interleaved) {
                var pair = rotated.Reshape(new[] { Batch, Heads, -1, rotary / 2, 2 });
                turned = F.Concat(new[] { -pair[.., .., .., .., 1..], pair[.., .., .., .., ..1] }, -1).Reshape(new[] { Batch, Heads, -1, rotary });
            } else {
                turned = F.Concat(new[] { -rotated[.., .., .., (rotary / 2)..], rotated[.., .., .., ..(rotary / 2)] }, -1);
            }
            var result = rotated * cos + turned * sin;
            return rotary == HeadSize ? result : F.Concat(new[] { result, x[.., .., .., rotary..] }, -1);
        }

        private static float[] Run(int tokens, int rotary, bool interleaved, bool perBatch, bool fused, BackendType backend, string savePath = null) {
            int cosBatch = perBatch ? Batch : 1;
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new DynamicTensorShape(Batch, -1, Heads, HeadSize));
            var cos = graph.AddInput<float>(new DynamicTensorShape(cosBatch, 1, -1, rotary));
            var sin = graph.AddInput<float>(new DynamicTensorShape(cosBatch, 1, -1, rotary));
            var output = fused ? Attention.ApplyRotaryPosEmb(x, cos, sin, interleaved) : Unfused(x, cos, sin, rotary, interleaved);
            var model = graph.Compile(output);
            if (savePath != null) {
                ModelWriter.Save(savePath, model);
                model = ModelLoader.Load(savePath);
                Assert.That(model.layers.ConvertAll(l => l.opName), Does.Contain("Rotary"));
            }
            using var worker = new Worker(model, backend);
            using var tx = new Tensor<float>(new TensorShape(Batch, tokens, Heads, HeadSize), Values(Batch * tokens * Heads * HeadSize, 1));
            using var tc = new Tensor<float>(new TensorShape(cosBatch, 1, tokens, rotary), Values(cosBatch * tokens * rotary, 2));
            using var ts = new Tensor<float>(new TensorShape(cosBatch, 1, tokens, rotary), Values(cosBatch * tokens * rotary, 3));
            worker.Schedule(tx, tc, ts);
            using var result = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            Assert.That(result.shape, Is.EqualTo(new TensorShape(Batch, Heads, tokens, HeadSize)));
            return result.DownloadToArray();
        }

        [Test]
        public void Run_GivesTheUnfusedLayers([ValueSource(nameof(Backends))] BackendType backend, [Values(1, 5)] int tokens,
            [Values(72, 32)] int rotary, [Values] bool interleaved, [Values] bool perBatch) {
            var expected = Run(tokens, rotary, interleaved, perBatch, false, BackendType.CPU);
            var output = Run(tokens, rotary, interleaved, perBatch, true, backend);
            Assert.That(output, Is.EqualTo(expected).Within(1e-5f));
        }

        [Test]
        public void Save_KeepsTheLayer() {
            string path = Path.Combine(Path.GetTempPath(), "RotaryTest.sentis");
            try {
                var expected = Run(3, 32, true, false, false, BackendType.CPU);
                var output = Run(3, 32, true, false, true, BackendType.CPU, path);
                Assert.That(output, Is.EqualTo(expected).Within(1e-5f));
            } finally {
                File.Delete(path);
            }
        }
    }
}
