using System.IO;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Editor.Tests {

    public class HalfPrecisionTest {

        /// <summary>
        /// A model that reads a float16 input as float32, and writes a float32 result as a float16 output.
        /// Five values check the unpaired last value of an odd length.
        /// </summary>
        [Test]
        public void Apply_CastsInputsAndOutputs() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new DynamicTensorShape(-1));
            Model model = graph.Compile(x * 2f, x + 1f);
            string path = Path.Combine(Path.GetTempPath(), "HalfPrecisionTest.sentis");
            ModelWriter.Save(path, model);
            using var file = ModelFile.Open(path);
            int changed = file.UseHalfPrecision(new[] { model.inputs[0].name }, new[] { model.outputs[0].name });
            Assert.That(changed, Is.EqualTo(2));
            Assert.That(file.Inputs[0].dataType, Is.EqualTo(DataType.Short));

            float[] values = { 0.5f, -1.25f, 3f, 1000f, 0.1f };
            var halves = new short[values.Length];
            for (int i = 0; i < values.Length; i++) {
                halves[i] = (short)Mathf.FloatToHalf(values[i]);
            }
            using var input = new Tensor<short>(new TensorShape(values.Length), halves);
            using var worker = file.CreateWorker(BackendType.GPUCompute);
            worker.Schedule(input);

            using var doubled = (worker.PeekOutput(0) as Tensor<short>).ReadbackAndClone();
            using var added = (worker.PeekOutput(1) as Tensor<float>).ReadbackAndClone();
            short[] actual = doubled.DownloadToArray();
            float[] plusOne = added.DownloadToArray();
            for (int i = 0; i < values.Length; i++) {
                float expected = Mathf.HalfToFloat((ushort)halves[i]);
                Assert.That(Mathf.HalfToFloat((ushort)actual[i]), Is.EqualTo(2 * expected), $"output 0 at {i}");
                Assert.That(plusOne[i], Is.EqualTo(expected + 1), $"output 1 at {i}");
            }
            worker.Dispose();
            file.Dispose();
            File.Delete(path);
        }

        /// <summary>
        /// A float16 output rounds to the nearest float16, with ties to even, as torch's <c>.half()</c> does.
        /// <see cref="Mathf.FloatToHalf"/> gives the nearest float16 too, and rounds ties up.
        /// </summary>
        [Test]
        public void Apply_RoundsOutputsToTheNearestFloat16() {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(new DynamicTensorShape(-1));
            Model model = graph.Compile(x * 1f);
            string path = Path.Combine(Path.GetTempPath(), "HalfPrecisionTest.sentis");
            ModelWriter.Save(path, model);
            try {
                using var file = ModelFile.Open(path);
                Assert.That(file.UseHalfPrecision(new string[0], new[] { model.outputs[0].name }), Is.EqualTo(1));
                var random = new System.Random(5);
                var values = new float[1001];
                for (int i = 0; i < values.Length; i++) {
                    values[i] = (float)(random.NextDouble() * 200 - 100);
                }
                // Ties between two float16 values: 1 + 2^-11 rounds down to 1 (0x3C00), and 1 + 3 * 2^-11 up to
                // 1 + 2^-9 (0x3C02), as in torch.
                values[0] = 1f + 1f / 2048;
                values[1] = 1f + 3f / 2048;
                using var input = new Tensor<float>(new TensorShape(values.Length), values);
                using var worker = file.CreateWorker(BackendType.GPUCompute);
                worker.Schedule(input);
                using var output = (worker.PeekOutput(0) as Tensor<short>).ReadbackAndClone();
                short[] actual = output.DownloadToArray();
                Assert.That((ushort)actual[0], Is.EqualTo(0x3C00));
                Assert.That((ushort)actual[1], Is.EqualTo(0x3C02));
                for (int i = 2; i < values.Length; i++) {
                    Assert.That((ushort)actual[i], Is.EqualTo(Mathf.FloatToHalf(values[i])), $"value {values[i]} at {i}");
                }
            } finally {
                File.Delete(path);
            }
        }
    }
}
