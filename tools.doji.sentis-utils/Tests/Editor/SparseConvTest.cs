using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.InferenceEngine;
using Random = System.Random;

namespace Doji.AI.Editor.Tests {

    public class SparseConvTest {

        private static readonly BackendType[] Backends = { BackendType.CPU, BackendType.GPUCompute };

        /// <summary>Distinct random voxels of a grid of side <paramref name="resolution"/>, as (N, 3) ints.</summary>
        private static int[] Voxels(int count, int resolution, int seed) {
            var random = new Random(seed);
            var seen = new HashSet<long>();
            var coords = new int[count * 3];
            for (int n = 0; n < count;) {
                int x = random.Next(resolution), y = random.Next(resolution), z = random.Next(resolution);
                if (seen.Add(((long)x * resolution + y) * resolution + z)) {
                    coords[3 * n] = x;
                    coords[3 * n + 1] = y;
                    coords[3 * n + 2] = z;
                    n++;
                }
            }
            return coords;
        }

        /// <summary>A shell of a sphere: surface voxels, as the sparse structures of TRELLIS.</summary>
        private static int[] Shell(int resolution) {
            var coords = new List<int>();
            float c = (resolution - 1) / 2f, r = resolution * 0.4f;
            for (int x = 0; x < resolution; x++) {
                for (int y = 0; y < resolution; y++) {
                    for (int z = 0; z < resolution; z++) {
                        float d = MathF.Sqrt((x - c) * (x - c) + (y - c) * (y - c) + (z - c) * (z - c));
                        if (Math.Abs(d - r) < 0.9f) {
                            coords.Add(x);
                            coords.Add(y);
                            coords.Add(z);
                        }
                    }
                }
            }
            return coords.ToArray();
        }

        private static float[] Values(int count, int seed) {
            var random = new Random(seed);
            var values = new float[count];
            for (int i = 0; i < count; i++) {
                values[i] = (float)random.NextDouble() * 2 - 1;
            }
            return values;
        }

        /// <summary>The submanifold convolution written out with a dictionary of the voxels, in double precision.</summary>
        private static float[] Reference(int[] coords, float[] x, float[] w, float[] bias, int ci, int co, int resolution) {
            int count = coords.Length / 3;
            var index = new Dictionary<(int, int, int), int>();
            for (int n = 0; n < count; n++) {
                index[(coords[3 * n], coords[3 * n + 1], coords[3 * n + 2])] = n;
            }
            var output = new float[count * co];
            for (int n = 0; n < count; n++) {
                for (int o = 0; o < co; o++) {
                    double sum = bias?[o] ?? 0;
                    for (int a = 0; a < 3; a++) {
                        for (int b = 0; b < 3; b++) {
                            for (int c = 0; c < 3; c++) {
                                var key = (coords[3 * n] + a - 1, coords[3 * n + 1] + b - 1, coords[3 * n + 2] + c - 1);
                                if (!index.TryGetValue(key, out int m)) {
                                    continue;
                                }
                                int v = 9 * a + 3 * b + c;
                                for (int i = 0; i < ci; i++) {
                                    sum += (double)w[(o * 27 + v) * ci + i] * x[m * ci + i];
                                }
                            }
                        }
                    }
                    output[n * co + o] = (float)sum;
                }
            }
            return output;
        }

        private static (int[] neighbors, float[] output) Run(int[] coords, float[] x, float[] w, float[] bias, int ci, int co,
            int resolution, BackendType backend) {
            int count = coords.Length / 3;
            var graph = new FunctionalGraph();
            var c = graph.AddInput<int>(new TensorShape(count, 3));
            var input = graph.AddInput<float>(new TensorShape(count, ci));
            var weight = graph.AddInput<float>(new TensorShape(co, 27 * ci));
            var b = bias == null ? null : graph.AddInput<float>(new TensorShape(co));
            var neighbors = SparseConv.NeighborMap(c, resolution);
            var output = SparseConv.Submanifold3x3x3(input, neighbors, weight, b);
            using var worker = new Worker(graph.Compile(neighbors, output), backend);
            using var tc = new Tensor<int>(new TensorShape(count, 3), coords);
            using var tx = new Tensor<float>(new TensorShape(count, ci), x);
            using var tw = new Tensor<float>(new TensorShape(co, 27 * ci), w);
            using var tb = bias == null ? null : new Tensor<float>(new TensorShape(co), bias);
            if (bias == null) {
                worker.Schedule(tc, tx, tw);
            } else {
                worker.Schedule(tc, tx, tw, tb);
            }
            using var n = (worker.PeekOutput(0) as Tensor<int>).ReadbackAndClone();
            using var o = (worker.PeekOutput(1) as Tensor<float>).ReadbackAndClone();
            return (n.DownloadToArray(), o.DownloadToArray());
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

        private static void CheckNeighbors(int[] coords, int[] neighbors, int resolution) {
            int count = coords.Length / 3;
            var index = new Dictionary<(int, int, int), int>();
            for (int n = 0; n < count; n++) {
                index[(coords[3 * n], coords[3 * n + 1], coords[3 * n + 2])] = n;
            }
            Assert.That(neighbors.Length, Is.EqualTo(count * 27));
            for (int n = 0; n < count; n++) {
                for (int v = 0; v < 27; v++) {
                    var key = (coords[3 * n] + v / 9 - 1, coords[3 * n + 1] + v / 3 % 3 - 1, coords[3 * n + 2] + v % 3 - 1);
                    int expected = index.TryGetValue(key, out int m) ? m : -1;
                    if (neighbors[n * 27 + v] != expected) {
                        Assert.Fail($"voxel {n}, offset {v}: neighbor {neighbors[n * 27 + v]}, expected {expected}");
                    }
                }
            }
        }

        private static readonly (int count, int resolution, int ci, int co, bool bias)[] Cases = {
            (1, 4, 3, 5, true), (200, 8, 7, 9, true), (500, 16, 32, 64, false), (1000, 32, 40, 130, true),
        };

        [Test]
        public void MatchesTheReference([ValueSource(nameof(Backends))] BackendType backend, [Values(0, 1, 2, 3)] int which) {
            var (count, resolution, ci, co, hasBias) = Cases[which];
            int[] coords = Voxels(count, resolution, 1 + which);
            float[] x = Values(count * ci, 10 + which), w = Values(co * 27 * ci, 20 + which);
            float[] bias = hasBias ? Values(co, 30 + which) : null;
            var (neighbors, output) = Run(coords, x, w, bias, ci, co, resolution, backend);
            CheckNeighbors(coords, neighbors, resolution);
            AssertClose(output, Reference(coords, x, w, bias, ci, co, resolution), 2e-4f);
        }

        /// <summary>A convolution with too many products for one dispatch computes 64 or more voxels in each of several.</summary>
        [TestCase(1L)]
        [TestCase(3L * 64 * 27 * 40 * 130)]
        public void InSeveralDispatches_MatchesTheReference(long productsPerDispatch) {
            var limit = typeof(SparseConv).Assembly.GetType("Unity.InferenceEngine.Layers.SparseSubmanifoldConv3D")
                .GetProperty("MaxProductsPerDispatch", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
            object before = limit.GetValue(null);
            limit.SetValue(null, productsPerDispatch);
            try {
                MatchesTheReference(BackendType.GPUCompute, 3);
            } finally {
                limit.SetValue(null, before);
            }
        }

        /// <summary>
        /// The ggml bytes of <paramref name="w"/> (n rows of k values) in <paramref name="format"/>, and the values they
        /// hold: F16 rounds each value to a half; Q8_0 keeps a half scale and 32 int8 values per block, as ggml's
        /// quantize_row_q8_0.
        /// </summary>
        private static (byte[] ggml, float[] values) Quantize(BlockQuantFormat format, float[] w) {
            var values = new float[w.Length];
            if (format == BlockQuantFormat.F16) {
                var bytes = new byte[w.Length * 2];
                for (int i = 0; i < w.Length; i++) {
                    ushort h = (ushort)Unity.Mathematics.math.f32tof16(w[i]);
                    bytes[2 * i] = (byte)h;
                    bytes[2 * i + 1] = (byte)(h >> 8);
                    values[i] = Unity.Mathematics.math.f16tof32(h);
                }
                return (bytes, values);
            }
            var q8 = new byte[w.Length / 32 * 34];
            for (int b = 0; b < w.Length / 32; b++) {
                float max = 0;
                for (int i = 0; i < 32; i++) {
                    max = Math.Max(max, Math.Abs(w[b * 32 + i]));
                }
                float d = max / 127f;
                ushort dh = (ushort)Unity.Mathematics.math.f32tof16(d);
                float dq = Unity.Mathematics.math.f16tof32(dh);
                q8[b * 34] = (byte)dh;
                q8[b * 34 + 1] = (byte)(dh >> 8);
                for (int i = 0; i < 32; i++) {
                    int q = d == 0 ? 0 : (int)MathF.Round(w[b * 32 + i] / d);
                    q8[b * 34 + 2 + i] = (byte)(sbyte)q;
                    values[b * 32 + i] = dq * q;
                }
            }
            return (q8, values);
        }

        private static float[] RunPacked(int[] coords, float[] x, int[] packed, BlockQuantFormat format, float[] bias, int ci, int co,
            int resolution, BackendType backend) {
            int count = coords.Length / 3;
            var graph = new FunctionalGraph();
            var c = graph.AddInput<int>(new TensorShape(count, 3));
            var input = graph.AddInput<float>(new TensorShape(count, ci));
            var weightShape = BlockQuant.PackedShape(format, 27 * ci, co);
            var weight = graph.AddInput<int>(weightShape);
            var b = graph.AddInput<float>(new TensorShape(co));
            var output = SparseConv.Submanifold3x3x3(input, SparseConv.NeighborMap(c, resolution), weight, format, co, b);
            using var worker = new Worker(graph.Compile(output), backend);
            using var tc = new Tensor<int>(new TensorShape(count, 3), coords);
            using var tx = new Tensor<float>(new TensorShape(count, ci), x);
            using var tw = new Tensor<int>(weightShape, packed);
            using var tb = new Tensor<float>(new TensorShape(co), bias);
            worker.Schedule(tc, tx, tw, tb);
            using var o = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
            return o.DownloadToArray();
        }

        /// <summary>
        /// Packed weights: the kernel reads F16 and Q8_0 blocks as they are, and matches the convolution with the values
        /// the blocks hold.
        /// </summary>
        [Test]
        public void PackedWeights_MatchTheReference([ValueSource(nameof(Backends))] BackendType backend,
            [Values(BlockQuantFormat.F16, BlockQuantFormat.Q8_0)] BlockQuantFormat format, [Values(32, 64)] int ci) {
            const int count = 700, resolution = 16, co = 72;
            int[] coords = Voxels(count, resolution, 11);
            float[] x = Values(count * ci, 12), bias = Values(co, 13);
            var (ggml, w) = Quantize(format, Values(co * 27 * ci, 14));
            int[] packed = BlockQuant.Pack(format, ggml, 27 * ci, co);
            float[] output = RunPacked(coords, x, packed, format, bias, ci, co, resolution, backend);
            AssertClose(output, Reference(coords, x, w, bias, ci, co, resolution), 2e-4f);
        }

        /// <summary>The surface of a sphere, where most voxels have 8 or 9 of their 26 neighbors.</summary>
        [Test]
        public void MatchesTheReferenceOnASurface([ValueSource(nameof(Backends))] BackendType backend) {
            const int resolution = 48, ci = 16, co = 24;
            int[] coords = Shell(resolution);
            int count = coords.Length / 3;
            float[] x = Values(count * ci, 4), w = Values(co * 27 * ci, 5), bias = Values(co, 6);
            var (neighbors, output) = Run(coords, x, w, bias, ci, co, resolution, backend);
            CheckNeighbors(coords, neighbors, resolution);
            AssertClose(output, Reference(coords, x, w, bias, ci, co, resolution), 1e-4f);
        }

        /// <summary>
        /// More voxels than one dispatch axis of the neighbor lookup holds (27 N threads over 65535 groups of 256),
        /// so the dispatches must spread over two axes.
        /// </summary>
        [Test]
        public void ManyVoxels_MatchTheCpu() {
            const int resolution = 256, ci = 2, co = 3, count = 700_000;
            int[] coords = Voxels(count, resolution, 7);
            float[] x = Values(count * ci, 8), w = Values(co * 27 * ci, 9), bias = Values(co, 10);
            var (gpuNeighbors, gpu) = Run(coords, x, w, bias, ci, co, resolution, BackendType.GPUCompute);
            var (cpuNeighbors, cpu) = Run(coords, x, w, bias, ci, co, resolution, BackendType.CPU);
            Assert.That(gpuNeighbors, Is.EqualTo(cpuNeighbors));
            AssertClose(gpu, cpu, 1e-5f);
        }
    }
}
