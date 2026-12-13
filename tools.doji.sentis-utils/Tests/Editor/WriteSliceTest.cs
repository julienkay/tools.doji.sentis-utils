using NUnit.Framework;
using System;
using Unity.InferenceEngine;

namespace Doji.AI.Editor.Tests {

    public class WriteSliceTest {

        private static float[] Range(int length, float offset) {
            var data = new float[length];
            for (int i = 0; i < length; i++) {
                data[i] = offset + i;
            }
            return data;
        }

        /// <summary>The target with values written at the given start of each axis, computed on the CPU.</summary>
        private static float[] Expected(float[] target, TensorShape t, float[] values, TensorShape v, int[] start) {
            var expected = (float[])target.Clone();
            var index = new int[t.rank];
            for (int i = 0; i < v.length; i++) {
                int rest = i, o = 0, stride = 1;
                for (int d = v.rank - 1; d >= 0; d--) {
                    index[d] = rest % v[d];
                    rest /= v[d];
                }
                for (int d = t.rank - 1; d >= 0; d--) {
                    o += (index[d] + start[d]) * stride;
                    stride *= t[d];
                }
                expected[o] = values[i];
            }
            return expected;
        }

        [TestCase(BackendType.CPU)]
        [TestCase(BackendType.GPUCompute)]
        public void WriteSlice_ATileOfAnImage_KeepsTheRest(BackendType backend) {
            using Ops ops = new Ops(backend);
            var t = new TensorShape(2, 3, 7, 9);
            var v = new TensorShape(2, 3, 4, 5);
            float[] target = Range(t.length, 0f), values = Range(v.length, 1000f);
            using var O = new Tensor<float>(t, target);
            using var X = new Tensor<float>(v, values);
            ops.WriteSlice(X, O, new[] { 2, 3 }, new[] { 2, 3 });
            ops.ExecuteCommandBufferAndClear();
            CollectionAssert.AreEqual(Expected(target, t, values, v, new[] { 0, 0, 2, 3 }), O.DownloadToArray());
        }

        [TestCase(BackendType.CPU)]
        [TestCase(BackendType.GPUCompute)]
        public void WriteSlice_NegativeAxes_AreCountedFromTheEnd(BackendType backend) {
            using Ops ops = new Ops(backend);
            var t = new TensorShape(3, 6, 8);
            var v = new TensorShape(3, 2, 8);
            float[] target = Range(t.length, 0f), values = Range(v.length, -500f);
            using var O = new Tensor<float>(t, target);
            using var X = new Tensor<float>(v, values);
            ops.WriteSlice(X, O, new[] { 4 }, new[] { -2 });
            ops.ExecuteCommandBufferAndClear();
            CollectionAssert.AreEqual(Expected(target, t, values, v, new[] { 0, 4, 0 }), O.DownloadToArray());
        }

        [TestCase(BackendType.CPU)]
        [TestCase(BackendType.GPUCompute)]
        public void WriteSlice_IntTensors_AreWritten(BackendType backend) {
            using Ops ops = new Ops(backend);
            using var O = new Tensor<int>(new TensorShape(2, 4), new[] { 0, 1, 2, 3, 4, 5, 6, 7 });
            using var X = new Tensor<int>(new TensorShape(1, 2), new[] { 90, 91 });
            ops.WriteSlice(X, O, new[] { 1, 1 }, new[] { 0, 1 });
            ops.ExecuteCommandBufferAndClear();
            CollectionAssert.AreEqual(new[] { 0, 1, 2, 3, 4, 90, 91, 7 }, O.DownloadToArray());
        }

        [Test]
        public void WriteSlice_Throws_ForARegionOutsideTheTarget() {
            using Ops ops = new Ops(BackendType.CPU);
            using var O = new Tensor<float>(new TensorShape(2, 4), new float[8]);
            using var X = new Tensor<float>(new TensorShape(2, 2), new float[4]);
            Assert.Throws<ArgumentOutOfRangeException>(() => ops.WriteSlice(X, O, new[] { 3 }, new[] { 1 }));
        }

        [Test]
        public void WriteSlice_Throws_For16BitTensors() {
            using Ops ops = new Ops(BackendType.CPU);
            using var O = new Tensor<short>(new TensorShape(2, 4), new short[8]);
            using var X = new Tensor<short>(new TensorShape(1, 4), new short[4]);
            Assert.Throws<NotSupportedException>(() => ops.WriteSlice(X, O, new[] { 0 }, new[] { 0 }));
        }
    }
}
