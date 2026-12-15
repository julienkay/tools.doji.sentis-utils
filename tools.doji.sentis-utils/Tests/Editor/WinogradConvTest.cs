using System;
using NUnit.Framework;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Editor.Tests {

    /// <summary>
    /// <see cref="WinogradConv"/> on the GPU against the Conv of Inference Engine on the CPU.
    /// </summary>
    public class WinogradConvTest {

        private long _chunkBytes;

        [SetUp]
        public void SaveChunk() {
            _chunkBytes = WinogradConv.ChunkBytes;
        }

        [TearDown]
        public void Collect() {
            WinogradConv.ChunkBytes = _chunkBytes;
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
        }

        private static float[] Values(int count, int seed) {
            var values = new float[count];
            for (int i = 0; i < count; i++) {
                values[i] = ((i + seed) * 7919 % 1000) * 0.002f - 1f;
            }
            return values;
        }

        private static FunctionalTensor Conv(FunctionalTensor x, TensorShape weight, bool bias, int stride, int padding) {
            var w = F.Constant(new Tensor<float>(weight, Values(weight.length, 1)));
            var b = bias ? F.Constant(new Tensor<float>(new TensorShape(weight[0]), Values(weight[0], 2))) : null;
            return F.Conv2D(x, w, b, stride, padding);
        }

        private static Model Build(TensorShape input, TensorShape weight, bool bias, int padding, bool relu) {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var y = Conv(x, weight, bias, 1, padding);
            return graph.Compile(relu ? F.Relu(y) : y);
        }

        private static float[] Run(Model model, TensorShape input, BackendType backend) {
            using var worker = new Worker(model, backend);
            using var x = new Tensor<float>(input, Values(input.length, 3));
            worker.Schedule(x);
            var output = worker.PeekOutput() as Tensor<float>;
            if (output.dataOnBackend is ComputeTensorData gpu) {
                var values = new float[output.shape.length];
                gpu.buffer.GetData(values, 0, 0, values.Length);
                return values;
            }
            return output.DownloadToArray();
        }

        /// <summary>
        /// The transforms of F(4 x 4, 3 x 3) scale values by up to 8 and add them, so the rounding error scales with
        /// the largest values of the output, not with each value: the error is measured against the largest value.
        /// </summary>
        private static void AssertClose(float[] expected, float[] actual, float tolerance = 1e-4f) {
            Assert.That(actual.Length, Is.EqualTo(expected.Length));
            float scale = 1f;
            foreach (float v in expected) {
                scale = Math.Max(scale, Math.Abs(v));
            }
            float largest = 0;
            int at = 0;
            for (int i = 0; i < expected.Length; i++) {
                float error = Math.Abs(expected[i] - actual[i]) / scale;
                if (error > largest) {
                    largest = error;
                    at = i;
                }
            }
            Assert.That(largest, Is.LessThan(tolerance), $"largest error at {at}: expected {expected[at]}, got {actual[at]}, largest value {scale}");
        }

        private static readonly (string name, TensorShape input, TensorShape weight, bool bias, int padding, bool relu)[] Cases = {
            ("64 to 64, partial tiles", new TensorShape(1, 64, 37, 45), new TensorShape(64, 64, 3, 3), true, 1, false),
            ("32 to 48, no padding, relu", new TensorShape(1, 32, 30, 29), new TensorShape(48, 32, 3, 3), true, 0, true),
            ("batch 2, no bias", new TensorShape(2, 40, 20, 24), new TensorShape(36, 40, 3, 3), false, 1, false),
            ("256 to 128", new TensorShape(1, 256, 32, 32), new TensorShape(128, 256, 3, 3), true, 1, false),
            ("padding 2", new TensorShape(1, 32, 17, 19), new TensorShape(32, 32, 3, 3), true, 2, false),
        };

        private static string[] CaseNames() => Array.ConvertAll(Cases, c => c.name);

        [Test]
        public void WinogradConv_MatchesConv([ValueSource(nameof(CaseNames))] string name) {
            var c = Array.Find(Cases, x => x.name == name);
            var model = Build(c.input, c.weight, c.bias, c.padding, c.relu);
            var expected = Run(model, c.input, BackendType.CPU);
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(1));
            AssertClose(expected, Run(model, c.input, BackendType.GPUCompute));
            AssertClose(expected, Run(model, c.input, BackendType.CPU), 1e-6f);
        }

        /// <summary>Several chunks of tiles, the last one partly empty, over two images.</summary>
        [Test]
        public void WinogradConv_InChunks_MatchesConv() {
            var input = new TensorShape(2, 48, 41, 43);
            var model = Build(input, new TensorShape(40, 48, 3, 3), true, 1, false);
            var expected = Run(model, input, BackendType.CPU);
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(1));
            WinogradConv.ChunkBytes = 36L * 4 * (48 + 40) * 100;
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
        }

        /// <summary>Above the dispatch limit of Inference Engine's Conv (4194240 output positions).</summary>
        [Test]
        public void WinogradConv_AboveDispatchLimit_MatchesConv() {
            var input = new TensorShape(1, 32, 2049, 2049);
            var model = Build(input, new TensorShape(32, 32, 3, 3), true, 1, false);
            var expected = Run(model, input, BackendType.CPU);
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(1));
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
        }

        /// <summary>One tile for 64 channels: Inference Engine's Conv runs, with its exact output.</summary>
        [Test]
        public void WinogradConv_FewTiles_RunsConv() {
            var input = new TensorShape(1, 64, 4, 4);
            var model = Build(input, new TensorShape(64, 64, 3, 3), true, 1, false);
            var expected = Run(model, input, BackendType.GPUCompute);
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(1));
            Assert.That(Run(model, input, BackendType.GPUCompute), Is.EqualTo(expected));
        }

        /// <summary>Winograd goes before NarrowConv, so it takes the 3 x 3 Conv with 32 output channels.</summary>
        [Test]
        public void Optimize_WinogradBeforeNarrowConv() {
            var input = new TensorShape(1, 64, 24, 24);
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var model = graph.Compile(Conv(Conv(x, new TensorShape(32, 64, 3, 3), true, 1, 1), new TensorShape(3, 32, 3, 3), true, 1, 1));
            var expected = Run(model, input, BackendType.CPU);
            var result = new ModelOptimizations { WinogradConv = true, NarrowConv = true, LargeConv = true }.Apply(model);
            Assert.That(result.WinogradConvs, Is.EqualTo(1));
            Assert.That(result.NarrowConvs, Is.EqualTo(1));
            Assert.That(result.Convs, Is.EqualTo(0));
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
        }

        /// <summary>Weights quantized to uint8 reach the Conv through DequantizeUint8: Winograd and NarrowConv still apply.</summary>
        [Test]
        public void Apply_WeightsQuantizedToUint8() {
            var input = new TensorShape(1, 48, 20, 20);
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var model = graph.Compile(Conv(Conv(x, new TensorShape(48, 48, 3, 3), true, 1, 1), new TensorShape(3, 48, 3, 3), true, 1, 1));
            ModelQuantizer.QuantizeWeights(QuantizationType.Uint8, ref model);
            // As a model file of a package: the quantized constants run only after a save and a load.
            string path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "WinogradConvTest.sentis");
            ModelWriter.Save(path, model);
            model = ModelLoader.Load(path);
            System.IO.File.Delete(path);
            Assert.That(model.layers.Exists(l => l.GetType().Name == "DequantizeUint8"), Is.True);
            var expected = Run(model, input, BackendType.CPU);
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(1));
            Assert.That(NarrowConv.Apply(model), Is.EqualTo(1));
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
        }

        /// <summary>
        /// Cached transformed weights: the second and third runs reuse them, and a second worker of the same model keeps
        /// its own copy. A budget below the first layer's transformed weights caches only the layers that fit.
        /// </summary>
        [Test]
        public void CacheTransformedWeights_MatchesConv() {
            var input = new TensorShape(1, 64, 33, 35);
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var model = graph.Compile(Conv(Conv(x, new TensorShape(96, 64, 3, 3), true, 1, 1), new TensorShape(64, 96, 3, 3), false, 1, 1));
            var expected = Run(model, input, BackendType.CPU);
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(2));
            long one = 36L * 96 * 64 * sizeof(float);
            Assert.That(WinogradConv.CacheTransformedWeights(model, one), Is.EqualTo(one), "only one layer fits the budget");
            Assert.That(WinogradConv.CacheTransformedWeights(model, 2 * one), Is.EqualTo(one), "the other layer is cached by a second call");
            using var a = new Worker(model, BackendType.GPUCompute);
            using var b = new Worker(model, BackendType.GPUCompute);
            using var t = new Tensor<float>(input, Values(input.length, 3));
            for (int run = 0; run < 3; run++) {
                foreach (var worker in new[] { a, b }) {
                    worker.Schedule(t);
                    var output = worker.PeekOutput() as Tensor<float>;
                    var values = new float[output.shape.length];
                    ((ComputeTensorData)output.dataOnBackend).buffer.GetData(values, 0, 0, values.Length);
                    AssertClose(expected, values);
                }
            }
        }

        private static Model BuildReflect(TensorShape input, int pad, int convs, int channels) {
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var padded = x.Pad(new[] { pad, pad, pad, pad }, "reflect");
            FunctionalTensor y = null;
            for (int i = 0; i < convs; i++) {
                var w = F.Constant(new Tensor<float>(new TensorShape(channels, input[1], 3, 3), Values(channels * input[1] * 9, 10 + i)));
                var b = F.Constant(new Tensor<float>(new TensorShape(channels), Values(channels, 20 + i)));
                var c = F.Conv2D(padded, w, b, 1, 0);
                y = y == null ? c : y + c;
            }
            return graph.Compile(y);
        }

        /// <summary>A reflect Pad read by one or two Winograd convolutions, folded into them, on the GPU and in the fallbacks.</summary>
        [TestCase(1, 1, 1, 37, 45)]
        [TestCase(1, 2, 1, 37, 45)]
        [TestCase(2, 1, 1, 30, 29)]
        [TestCase(1, 2, 1, 4, 4)]
        public void FuseReflectPadding_MatchesPadAndConv(int pad, int convs, int batch, int height, int width) {
            var input = new TensorShape(batch, 48, height, width);
            var model = BuildReflect(input, pad, convs, 40);
            var expected = Run(model, input, BackendType.CPU);
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(convs));
            Assert.That(WinogradConv.FuseReflectPadding(model), Is.EqualTo(1));
            Assert.That(model.layers.Exists(l => l.GetType().Name == "Pad"), Is.False);
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
            AssertClose(expected, Run(model, input, BackendType.CPU), 1e-6f);
        }

        /// <summary>A reflect Pad that another layer reads too stays.</summary>
        [Test]
        public void FuseReflectPadding_KeepsPadWithOtherReaders() {
            var input = new TensorShape(1, 32, 20, 20);
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var padded = x.Pad(new[] { 1, 1, 1, 1 }, "reflect");
            var model = graph.Compile(Conv(padded, new TensorShape(32, 32, 3, 3), true, 1, 0), padded);
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(1));
            Assert.That(WinogradConv.FuseReflectPadding(model), Is.EqualTo(0));
        }

        private static FunctionalTensor ReflectConv(FunctionalTensor x, int inChannels, int outChannels, int seed, bool bias) {
            var w = F.Constant(new Tensor<float>(new TensorShape(outChannels, inChannels, 3, 3), Values(outChannels * inChannels * 9, seed)));
            var b = bias ? F.Constant(new Tensor<float>(new TensorShape(outChannels), Values(outChannels, seed + 1))) : null;
            return F.Conv2D(x.Pad(new[] { 1, 1, 1, 1 }, "reflect"), w, b, 1, 0);
        }

        /// <summary>
        /// The block of a fast Fourier convolution: out_l = conv(x_l) + conv(x_g), out_g = conv(x_l) + y, with reflect
        /// pads. The first sum becomes one layer over the channels of both inputs, the second adds y in the output transform.
        /// </summary>
        [TestCase(1, 37, 45, false)]
        [TestCase(2, 20, 24, false)]
        [TestCase(1, 37, 45, true)]
        [TestCase(1, 4, 4, false)]
        public void FuseOutputs_MatchesConvAndAdd(int batch, int height, int width, bool cache) {
            var local = new TensorShape(batch, 48, height, width);
            var global = new TensorShape(batch, 40, height, width);
            var graph = new FunctionalGraph();
            var xl = graph.AddInput<float>(local);
            var xg = graph.AddInput<float>(global);
            var outLocal = ReflectConv(xl, 48, 48, 1, true) + ReflectConv(xg, 40, 48, 3, false);
            var outGlobal = ReflectConv(xl, 48, 40, 5, true) + F.Sin(xg);
            var model = graph.Compile(outLocal, outGlobal);
            var expected = RunAll(model, local, global, BackendType.CPU);
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(3));
            Assert.That(WinogradConv.FuseReflectPadding(model), Is.EqualTo(2), "the graph shares the pad of x_l");
            Assert.That(WinogradConv.FuseOutputs(model), Is.EqualTo(2));
            Assert.That(model.layers.Exists(l => l.GetType().Name == "Add"), Is.False);
            if (cache) {
                Assert.That(WinogradConv.CacheTransformedWeights(model, long.MaxValue), Is.EqualTo(36L * 4 * (48 * 88 + 40 * 48)));
            }
            for (int run = 0; run < (cache ? 2 : 1); run++) {
                var gpu = RunAll(model, local, global, BackendType.GPUCompute);
                AssertClose(expected[0], gpu[0]);
                AssertClose(expected[1], gpu[1]);
            }
            var cpu = RunAll(model, local, global, BackendType.CPU);
            AssertClose(expected[0], cpu[0], 1e-6f);
            AssertClose(expected[1], cpu[1], 1e-6f);
        }

        /// <summary>A residual that broadcasts (one value per channel) is added in the fallback, with the same output.</summary>
        [Test]
        public void FuseOutputs_BroadcastResidual_MatchesConvAndAdd() {
            var input = new TensorShape(1, 32, 20, 20);
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var channels = new TensorShape(1, 48, 1, 1);
            var perChannel = graph.AddInput<float>(channels);
            var model = graph.Compile(Conv(x, new TensorShape(48, 32, 3, 3), true, 1, 1) + perChannel);
            var expected = RunAll(model, input, channels, BackendType.CPU);
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(1));
            Assert.That(WinogradConv.FuseOutputs(model), Is.EqualTo(1));
            AssertClose(expected[0], RunAll(model, input, channels, BackendType.GPUCompute)[0]);
            AssertClose(expected[0], RunAll(model, input, channels, BackendType.CPU)[0], 1e-6f);
        }

        /// <summary>A Winograd output that another layer reads too, or with an activation, keeps its Add.</summary>
        [Test]
        public void FuseOutputs_KeepsSharedOutputs() {
            var input = new TensorShape(1, 32, 16, 16);
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var shared = Conv(x, new TensorShape(32, 32, 3, 3), true, 1, 1);
            var relu = F.Relu(Conv(x, new TensorShape(32, 32, 3, 3), true, 1, 1));
            var model = graph.Compile(shared + x, shared, relu + x);
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(2));
            Assert.That(WinogradConv.FuseOutputs(model), Is.EqualTo(0));
        }

        private static float[][] RunAll(Model model, TensorShape a, TensorShape b, BackendType backend) {
            using var worker = new Worker(model, backend);
            using var x = new Tensor<float>(a, Values(a.length, 3));
            using var y = new Tensor<float>(b, Values(b.length, 4));
            worker.Schedule(x, y);
            var results = new float[model.outputs.Count][];
            for (int i = 0; i < results.Length; i++) {
                var output = worker.PeekOutput(model.outputs[i].name) as Tensor<float>;
                if (output.dataOnBackend is ComputeTensorData gpu) {
                    results[i] = new float[output.shape.length];
                    gpu.buffer.GetData(results[i], 0, 0, results[i].Length);
                } else {
                    results[i] = output.DownloadToArray();
                }
            }
            return results;
        }

        [Test]
        public void Apply_ReplacesOnly3x3Stride1() {
            var input = new TensorShape(1, 32, 16, 16);
            var graph = new FunctionalGraph();
            var x = graph.AddInput<float>(input);
            var winograd = Conv(x, new TensorShape(48, 32, 3, 3), true, 1, 1);
            var strided = Conv(winograd, new TensorShape(48, 48, 3, 3), true, 2, 1);
            var pointwise = Conv(strided, new TensorShape(40, 48, 1, 1), true, 1, 0);
            var narrow = Conv(pointwise, new TensorShape(16, 40, 3, 3), true, 1, 1);
            var model = graph.Compile(narrow);
            var expected = Run(model, input, BackendType.CPU);
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(1));
            Assert.That(WinogradConv.Apply(model), Is.EqualTo(0), "a second call finds nothing to replace");
            AssertClose(expected, Run(model, input, BackendType.GPUCompute));
        }
    }
}
