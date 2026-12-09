using System;
using UnityEngine;
using UnityEngine.Rendering;
using static Unity.InferenceEngine.ComputeTensorData;
using static Unity.InferenceEngine.ShaderPropertyID;

namespace Unity.InferenceEngine {

    /// <summary>
    /// The GPU Conv and ConvTranspose of Inference Engine 2.6.1 (<c>GPUComputeBackend.Conv</c>, <c>ConvGeneric</c>,
    /// <c>GroupedConvGeneric</c>, <c>ConvTranspose</c>, <c>ConvTransposeGeneric</c>), with copies of its kernels that
    /// take a thread group offset on the spatial axis. A dispatch with more than 65535 thread groups on that axis runs
    /// as several dispatches. The same kernels choice, parameters and math, so the same output.
    /// </summary>
    internal static class LargeConvKernels {

        /// <summary>The most thread groups on one axis of a dispatch.</summary>
        internal const int MaxGroups = 65535;

        /// <summary>The output positions per thread group on the spatial axis: 16 threads of 4.</summary>
        internal const int PositionsPerGroup = 64;

        private static readonly int GroupOffsetXID = Shader.PropertyToID("_GroupOffsetX"),
            WeightBatchStrideID = Shader.PropertyToID("_WeightBatchStride");

        private static ComputeShader s_Conv, s_ConvTranspose, s_Generic;
        private static ComputeFunction s_Conv2D_KxK, s_Conv2D_1x1, s_Conv1D_KxK, s_Conv1D_1x1;
        private static ComputeFunction s_ConvTranspose2D_KxK, s_ConvTranspose1D_KxK;
        private static ComputeFunction s_Conv3D_Generic, s_Conv2D_Generic, s_Conv1D_Generic;
        private static ComputeFunction s_Conv3D_1x1_Generic, s_Conv2D_1x1_Generic, s_Conv1D_1x1_Generic;
        private static ComputeFunction s_ConvTranspose3D_Generic, s_ConvTranspose2D_Generic, s_ConvTranspose1D_Generic;
        private static ComputeFunction s_ConvTranspose3D_1x1_Generic, s_ConvTranspose2D_1x1_Generic, s_ConvTranspose1D_1x1_Generic;
        private static LocalKeyword s_GroupsLowerThanAny, s_GroupsMinDiv64;

        private static void Load() {
            if (s_Conv != null) {
                return;
            }
            s_Conv = Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.LargeConv");
            s_ConvTranspose = Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.LargeConvTranspose");
            s_Generic = Resources.Load<ComputeShader>("ComputeShaders/Compute.Shaders.LargeConvGeneric");
            s_Conv2D_KxK = new ComputeFunction(s_Conv, "Conv2D_KxK");
            s_Conv2D_1x1 = new ComputeFunction(s_Conv, "Conv2D_1x1");
            s_Conv1D_KxK = new ComputeFunction(s_Conv, "Conv1D_KxK");
            s_Conv1D_1x1 = new ComputeFunction(s_Conv, "Conv1D_1x1");
            s_ConvTranspose2D_KxK = new ComputeFunction(s_ConvTranspose, "ConvTranspose2D_KxK");
            s_ConvTranspose1D_KxK = new ComputeFunction(s_ConvTranspose, "ConvTranspose1D_KxK");
            s_Conv3D_Generic = new ComputeFunction(s_Generic, "Conv3D_Generic");
            s_Conv2D_Generic = new ComputeFunction(s_Generic, "Conv2D_Generic");
            s_Conv1D_Generic = new ComputeFunction(s_Generic, "Conv1D_Generic");
            s_Conv3D_1x1_Generic = new ComputeFunction(s_Generic, "Conv3D_1x1_Generic");
            s_Conv2D_1x1_Generic = new ComputeFunction(s_Generic, "Conv2D_1x1_Generic");
            s_Conv1D_1x1_Generic = new ComputeFunction(s_Generic, "Conv1D_1x1_Generic");
            s_ConvTranspose3D_Generic = new ComputeFunction(s_Generic, "ConvTranspose3D_Generic");
            s_ConvTranspose2D_Generic = new ComputeFunction(s_Generic, "ConvTranspose2D_Generic");
            s_ConvTranspose1D_Generic = new ComputeFunction(s_Generic, "ConvTranspose1D_Generic");
            s_ConvTranspose3D_1x1_Generic = new ComputeFunction(s_Generic, "ConvTranspose3D_1x1_Generic");
            s_ConvTranspose2D_1x1_Generic = new ComputeFunction(s_Generic, "ConvTranspose2D_1x1_Generic");
            s_ConvTranspose1D_1x1_Generic = new ComputeFunction(s_Generic, "ConvTranspose1D_1x1_Generic");
            s_GroupsLowerThanAny = new LocalKeyword(s_Generic, "GROUP_OC_PER_GROUP_LT_ANYVARIANTS");
            s_GroupsMinDiv64 = new LocalKeyword(s_Generic, "GROUP_OC_PER_GROUP_MINDIV_64");
        }

        /// <summary>Whether the GPU dispatch of a Conv or ConvTranspose with this output has more than 65535 thread groups on one axis.</summary>
        /// <summary>
        /// Whether <paramref name="backend"/> runs a Conv with Unity's machine learning API (DirectML on Direct3D 12)
        /// instead of Inference Engine's compute shaders. Inference Engine's <c>GfxDeviceBackend</c> does so on devices with
        /// <see cref="SystemInfo.supportsMachineLearning"/>, for a Conv without fused activation and with dilation 1 on the
        /// first spatial axis. That path is about twice as fast as the compute shaders, but gives a wrong output above the
        /// dispatch limit, as the compute shaders do.
        /// </summary>
        internal static bool UsesMachineLearningConv(IBackend backend, Layers.FusableActivation fusedActivation, ReadOnlySpan<int> dilations) {
#if UNITY_6000_1_OR_NEWER
            return backend is GfxDeviceBackend && fusedActivation == Layers.FusableActivation.None && dilations[0] == 1;
#else
            return false;
#endif
        }

        internal static bool ExceedsDispatchLimit(TensorShape output) {
            return (long)output.Length(2) > (long)MaxGroups * PositionsPerGroup;
        }

        /// <summary>
        /// Dispatches <paramref name="fn"/> in parts of at most 65535 thread groups on X, with the offset of each part
        /// in <c>_GroupOffsetX</c>. Batch z reads its weights at z * <paramref name="weightBatchStride"/>.
        /// </summary>
        private static void Dispatch(CommandBuffer cb, ComputeFunction fn, int workItemsX, int workItemsY, int workItemsZ, int weightBatchStride = 0) {
            int x = ComputeHelper.IDivC(workItemsX, (int)fn.threadGroupSizeX);
            int y = ComputeHelper.IDivC(workItemsY, (int)fn.threadGroupSizeY);
            int z = ComputeHelper.IDivC(workItemsZ, (int)fn.threadGroupSizeZ);
            if (y > MaxGroups || z > MaxGroups) {
                throw new NotSupportedException($"LargeConv: {y} thread groups of output channels or {z} of batches is above the GPU dispatch limit of {MaxGroups}.");
            }
            cb.SetComputeIntParam(fn.shader, WeightBatchStrideID, weightBatchStride);
            cb.BeginSample(fn.profilerMarker);
            for (int offset = 0; offset < x; offset += MaxGroups) {
                cb.SetComputeIntParam(fn.shader, GroupOffsetXID, offset);
                cb.DispatchCompute(fn.shader, fn.kernelIndex, Math.Min(MaxGroups, x - offset), y, z);
            }
            cb.EndSample(fn.profilerMarker);
        }

        private static void SetGroupKeywords(CommandBuffer cb, int groups, int outputChannelsPerGroup) {
            // As GroupedConvGenericSetGroupMinDivVariantKeyword of Inference Engine: the variants 1 and 64.
            bool grouped = groups > 1;
            bool minDiv64 = grouped && outputChannelsPerGroup >= 64 && outputChannelsPerGroup % 64 == 0;
            cb.SetKeyword(s_Generic, s_GroupsLowerThanAny, grouped && !minDiv64);
            cb.SetKeyword(s_Generic, s_GroupsMinDiv64, minDiv64);
        }

        /// <summary>As <c>GPUComputeBackend.Conv</c>, for any output size. Not for a depthwise Conv.</summary>
        internal static void Conv(GPUComputeBackend backend, Tensor<float> X, Tensor<float> K, Tensor<float> B, Tensor<float> O,
            int groups, Span<int> strides, Span<int> pads, Span<int> dilations, Layers.FusableActivation fusedActivation) {
            Conv(backend, X, K, B, O, X.shape, K.shape, O.shape, groups, strides, pads, dilations, fusedActivation, 0);
        }

        /// <summary>
        /// A batch of matrix products, as a 1 x 1 Conv: O[z] (output channels x positions) = K[z] (output channels x
        /// input channels) X[z] (input channels x positions), with the shapes (batch, input channels, 1, positions),
        /// (output channels, input channels, 1, 1) and (batch, output channels, 1, positions), and weights of batch z
        /// at z * output channels * input channels in <paramref name="K"/>. The tensors only give the buffers.
        /// </summary>
        internal static void BatchedMatMul(GPUComputeBackend backend, Tensor<float> X, Tensor<float> K, Tensor<float> O,
            int batch, int inChannels, int outChannels, int positions) {
            Span<int> ones = stackalloc int[2] { 1, 1 };
            Span<int> zeros = stackalloc int[4] { 0, 0, 0, 0 };
            Conv(backend, X, K, null, O, new TensorShape(batch, inChannels, 1, positions), new TensorShape(outChannels, inChannels, 1, 1),
                new TensorShape(batch, outChannels, 1, positions), 1, ones, zeros, ones, Layers.FusableActivation.None, outChannels * inChannels);
        }

        private static void Conv(GPUComputeBackend backend, Tensor<float> X, Tensor<float> K, Tensor<float> B, Tensor<float> O,
            TensorShape xs, TensorShape ks, TensorShape os, int groups, Span<int> strides, Span<int> pads, Span<int> dilations,
            Layers.FusableActivation fusedActivation, int weightBatchStride) {
            Load();
            var cb = backend.GetCommandBuffer();
            if (groups != 1 || !ComputeInfo.IsDirect3DAPI || xs.rank == 5) {
                ConvGeneric(cb, X, K, B, O, xs, ks, os, groups, strides, pads, dilations, fusedActivation, weightBatchStride);
                return;
            }

            ComputeFunction fn;
            int workItemsX, workItemsY, workItemsZ;
            if (xs.rank == 4) {
                workItemsX = ComputeHelper.IDivC(os[2] * os[3], 4);
                workItemsY = ComputeHelper.IDivC(os[1], 8);
                workItemsZ = os[0];
                fn = ks.Length(2) == 1 ? s_Conv2D_1x1 : s_Conv2D_KxK;
                SetBuffers(cb, fn, X, K, B, O);
                cb.SetComputeIntParam(fn.shader, k_ID_inputChannels, xs[1]);
                cb.SetComputeIntParam(fn.shader, k_ID_inputHeight, xs[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_inputWidth, xs[3]);
                cb.SetComputeIntParam(fn.shader, k_ID_kernelHeight, ks[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_kernelWidth, ks[3]);
                cb.SetComputeIntParam(fn.shader, k_ID_outputChannels, os[1]);
                cb.SetComputeIntParam(fn.shader, k_ID_outputHeight, os[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_outputWidth, os[3]);
                cb.SetComputeIntParam(fn.shader, k_ID_strideHeight, strides[0]);
                cb.SetComputeIntParam(fn.shader, k_ID_strideWidth, strides[1]);
                cb.SetComputeIntParam(fn.shader, k_ID_padHeight, pads[0]);
                cb.SetComputeIntParam(fn.shader, k_ID_padWidth, pads[1]);
                cb.SetComputeIntParam(fn.shader, k_ID_dilationHeight, dilations != null ? dilations[0] : 1);
                cb.SetComputeIntParam(fn.shader, k_ID_dilationWidth, dilations != null ? dilations[1] : 1);
                cb.SetComputeIntParam(fn.shader, k_ID_inputChannelsSize, xs[1] * xs[2] * xs[3]);
                cb.SetComputeIntParam(fn.shader, k_ID_outputChannelsSize, os[1] * os[2] * os[3]);
                cb.SetComputeIntParam(fn.shader, k_ID_kernelChannelSize, ks[1] * ks[2] * ks[3]);
                cb.SetComputeIntParam(fn.shader, k_ID_inputSize, xs[2] * xs[3]);
                cb.SetComputeIntParam(fn.shader, k_ID_outputSize, os[2] * os[3]);
            } else {
                workItemsX = ComputeHelper.IDivC(os[2], 4);
                workItemsY = ComputeHelper.IDivC(os[1], 8);
                workItemsZ = os[0];
                fn = ks.Length(2) == 1 ? s_Conv1D_1x1 : s_Conv1D_KxK;
                SetBuffers(cb, fn, X, K, B, O);
                cb.SetComputeIntParam(fn.shader, k_ID_inputChannels, xs[1]);
                cb.SetComputeIntParam(fn.shader, k_ID_inputHeight, xs[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_kernelHeight, ks[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_outputChannels, os[1]);
                cb.SetComputeIntParam(fn.shader, k_ID_outputHeight, os[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_strideHeight, strides[0]);
                cb.SetComputeIntParam(fn.shader, k_ID_padHeight, pads[0]);
                cb.SetComputeIntParam(fn.shader, k_ID_dilationHeight, dilations[0]);
                cb.SetComputeIntParam(fn.shader, k_ID_inputChannelsSize, xs[1] * xs[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_outputChannelsSize, os[1] * os[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_kernelChannelSize, ks[1] * ks[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_inputSize, xs[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_outputSize, os[2]);
            }
            cb.SetComputeIntParam(fn.shader, k_ID_kernelLength, ks.length);
            cb.SetComputeFloatParam(fn.shader, k_ID__MinValue, MinValue(fusedActivation));
            Dispatch(cb, fn, workItemsX, workItemsY, workItemsZ, weightBatchStride);
        }

        private static void SetBuffers(CommandBuffer cb, ComputeFunction fn, Tensor<float> X, Tensor<float> W, Tensor<float> B, Tensor<float> O) {
            cb.SetTensorAsBuffer(fn, k_ID_Xptr, Pin(X));
            cb.SetTensorAsBuffer(fn, k_ID_Wptr, Pin(W));
            if (B != null) {
                cb.EnableKeyword(fn.shader, new LocalKeyword(fn.shader, "USEBIAS"));
                cb.SetTensorAsBuffer(fn, k_ID_Bptr, Pin(B));
            } else {
                cb.DisableKeyword(fn.shader, new LocalKeyword(fn.shader, "USEBIAS"));
            }
            cb.SetTensorAsBuffer(fn, k_ID_Optr, Pin(O));
        }

        private static float MinValue(Layers.FusableActivation fusedActivation) {
            return fusedActivation == Layers.FusableActivation.Relu ? 0.0f : float.MinValue;
        }

        /// <summary>As <c>ConvGeneric</c> and <c>GroupedConvGeneric</c> of Inference Engine.</summary>
        private static void ConvGeneric(CommandBuffer cb, Tensor<float> X, Tensor<float> K, Tensor<float> B, Tensor<float> O,
            TensorShape xs, TensorShape ks, TensorShape os, int groups, Span<int> strides, Span<int> pads, Span<int> dilations,
            Layers.FusableActivation fusedActivation, int weightBatchStride) {
            bool unitStrides;
            ComputeFunction fn;
            if (xs.rank == 5) {
                unitStrides = strides[0] * strides[1] * strides[2] == 1;
                fn = ks.Length(2) == 1 ? s_Conv3D_1x1_Generic : s_Conv3D_Generic;
                cb.SetComputeIntParam(fn.shader, k_ID_O_depth, os[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_O_height, os[3]);
                cb.SetComputeIntParam(fn.shader, k_ID_O_width, os[4]);
                cb.SetComputeIntParam(fn.shader, k_ID_X_depth, xs[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_X_height, xs[3]);
                cb.SetComputeIntParam(fn.shader, k_ID_X_width, xs[4]);
                cb.SetComputeIntParam(fn.shader, k_ID_K_depth, ks[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_K_height, ks[3]);
                cb.SetComputeIntParam(fn.shader, k_ID_K_width, ks[4]);
            } else if (xs.rank == 4) {
                unitStrides = strides[0] * strides[1] == 1;
                fn = ks.Length(2) == 1 ? s_Conv2D_1x1_Generic : s_Conv2D_Generic;
                cb.SetComputeIntParam(fn.shader, k_ID_O_height, os[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_O_width, os[3]);
                cb.SetComputeIntParam(fn.shader, k_ID_X_height, xs[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_X_width, xs[3]);
                cb.SetComputeIntParam(fn.shader, k_ID_K_height, ks[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_K_width, ks[3]);
            } else {
                unitStrides = strides[0] == 1;
                fn = ks.Length(2) == 1 ? s_Conv1D_1x1_Generic : s_Conv1D_Generic;
                cb.SetComputeIntParam(fn.shader, k_ID_O_width, os[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_X_width, xs[2]);
                cb.SetComputeIntParam(fn.shader, k_ID_K_width, ks[2]);
            }

            int outputChannelsPerGroup = os[1] / groups;
            SetGroupKeywords(cb, groups, outputChannelsPerGroup);
            cb.SetTensorAsBuffer(fn, k_ID_Xptr, Pin(X));
            cb.SetTensorAsBuffer(fn, k_ID_Kptr, Pin(K));
            if (B != null) {
                cb.EnableKeyword(fn.shader, new LocalKeyword(fn.shader, "USEBIAS"));
                cb.SetTensorAsBuffer(fn, k_ID_Bptr, Pin(B));
            } else {
                cb.DisableKeyword(fn.shader, new LocalKeyword(fn.shader, "USEBIAS"));
            }
            cb.SetKeyword(fn.shader, new LocalKeyword(fn.shader, "UNIT_STRIDES"), unitStrides);
            cb.SetTensorAsBuffer(fn, k_ID_Optr, Pin(O));
            cb.SetComputeIntParam(fn.shader, k_ID_O_batch, os[0]);
            cb.SetComputeIntParam(fn.shader, k_ID_O_channels, os[1]);
            cb.SetComputeIntParam(fn.shader, k_ID_X_channels, xs[1]);
            cb.SetInt4(fn, k_ID__Stride, strides);
            cb.SetInt4(fn, k_ID__Pad, pads);
            cb.SetInt4(fn, k_ID__Dilation, dilations);
            if (groups > 1) {
                cb.SetComputeIntParam(fn.shader, k_ID__Groups, groups);
                cb.SetComputeIntParam(fn.shader, k_ID_X_channelsPerGroup, xs[1] / groups);
                cb.SetComputeIntParam(fn.shader, k_ID_O_channelsPerGroup, outputChannelsPerGroup);
            }
            cb.SetComputeFloatParam(fn.shader, k_ID__MinValue, MinValue(fusedActivation));
            Dispatch(cb, fn, ComputeHelper.IDivC(os.Length(2), 4), ComputeHelper.IDivC(os[1], 8), os[0], weightBatchStride);
            if (groups > 1) {
                SetGroupKeywords(cb, 1, 0);
            }
        }

        /// <summary>As <c>GPUComputeBackend.ConvTranspose</c>, for any output size.</summary>
        internal static void ConvTranspose(GPUComputeBackend backend, Tensor<float> X, Tensor<float> W, Tensor<float> B, Tensor<float> O,
            int groups, Span<int> strides, Span<int> pads, Span<int> dilations, Span<int> outputPadding, Layers.FusableActivation fusedActivation) {
            Load();
            var cb = backend.GetCommandBuffer();
            bool generic = groups > 1 || !ComputeInfo.IsDirect3DAPI || X.shape.rank > 4;
            for (int i = 0; !generic && i < dilations.Length; i++) {
                generic = dilations[i] != 1;
            }
            if (X.shape.rank > 5) {
                throw new NotImplementedException();
            }
            if (generic) {
                ConvTransposeGeneric(cb, X, W, B, O, groups, strides, pads, dilations, fusedActivation);
                return;
            }

            int numSpatialDims = X.shape.rank - 2;
            var fn = numSpatialDims == 1 ? s_ConvTranspose1D_KxK : s_ConvTranspose2D_KxK;
            SetBuffers(cb, fn, X, W, B, O);
            cb.SetComputeIntParam(fn.shader, k_ID_inputChannels, X.shape[1]);
            cb.SetComputeIntParam(fn.shader, k_ID_outputChannels, O.shape[1]);
            cb.SetComputeIntParam(fn.shader, k_ID_dilationHeight, 1);
            cb.SetComputeIntParam(fn.shader, k_ID_dilationWidth, 1);
            int kernelSize = W.shape.Length(2);
            int inputSize = X.shape.Length(2);
            int outputSize = O.shape.Length(2);
            cb.SetComputeIntParam(fn.shader, k_ID_kernelLength, W.shape.length);
            cb.SetComputeIntParam(fn.shader, k_ID_kernelSize, kernelSize);
            cb.SetComputeIntParam(fn.shader, k_ID_inputSize, inputSize);
            cb.SetComputeIntParam(fn.shader, k_ID_outputSize, outputSize);
            cb.SetComputeIntParam(fn.shader, k_ID_inputChannelsSize, X.shape[1] * inputSize);
            cb.SetComputeIntParam(fn.shader, k_ID_outputChannelsSize, O.shape[1] * outputSize);
            cb.SetComputeIntParam(fn.shader, k_ID_kernelChannelSize, W.shape[0] * kernelSize);
            cb.SetComputeIntParam(fn.shader, k_ID_inputWidth, X.shape[-1]);
            cb.SetComputeIntParam(fn.shader, k_ID_kernelWidth, W.shape[-1]);
            cb.SetComputeIntParam(fn.shader, k_ID_outputWidth, O.shape[-1]);
            cb.SetComputeIntParam(fn.shader, k_ID_padWidth, W.shape[-1] - pads[numSpatialDims - 1] - 1);
            cb.SetComputeIntParam(fn.shader, k_ID_strideWidth, strides[numSpatialDims - 1]);
            if (numSpatialDims > 1) {
                cb.SetComputeIntParam(fn.shader, k_ID_inputHeight, X.shape[-2]);
                cb.SetComputeIntParam(fn.shader, k_ID_kernelHeight, W.shape[-2]);
                cb.SetComputeIntParam(fn.shader, k_ID_outputHeight, O.shape[-2]);
                cb.SetComputeIntParam(fn.shader, k_ID_padHeight, W.shape[-2] - pads[numSpatialDims - 2] - 1);
                cb.SetComputeIntParam(fn.shader, k_ID_strideHeight, strides[numSpatialDims - 2]);
            }
            cb.SetComputeFloatParam(fn.shader, k_ID__MinValue, MinValue(fusedActivation));
            Dispatch(cb, fn, ComputeHelper.IDivC(outputSize, 4), ComputeHelper.IDivC(O.shape[1], 8), O.shape[0]);
        }

        /// <summary>As <c>ConvTransposeGeneric</c> of Inference Engine.</summary>
        private static void ConvTransposeGeneric(CommandBuffer cb, Tensor<float> X, Tensor<float> W, Tensor<float> B, Tensor<float> O,
            int groups, Span<int> strides, Span<int> pads, Span<int> dilations, Layers.FusableActivation fusedActivation) {
            int numSpatialDims = X.shape.rank - 2;
            Span<int> paddings = stackalloc int[4] { 0, 0, 0, 0 };
            ComputeFunction fn;
            if (numSpatialDims == 1) {
                fn = W.shape.Length(2) == 1 ? s_ConvTranspose1D_1x1_Generic : s_ConvTranspose1D_Generic;
                paddings[0] = dilations[0] * (W.shape[-1] - 1) + 1 - pads[numSpatialDims - 1] - 1;
            } else if (numSpatialDims == 2) {
                fn = W.shape.Length(2) == 1 ? s_ConvTranspose2D_1x1_Generic : s_ConvTranspose2D_Generic;
                paddings[0] = dilations[0] * (W.shape[-2] - 1) + 1 - pads[numSpatialDims - 2] - 1;
                paddings[1] = dilations[1] * (W.shape[-1] - 1) + 1 - pads[numSpatialDims - 1] - 1;
            } else {
                fn = W.shape.Length(2) == 1 ? s_ConvTranspose3D_1x1_Generic : s_ConvTranspose3D_Generic;
                paddings[0] = dilations[0] * (W.shape[-3] - 1) + 1 - pads[numSpatialDims - 3] - 1;
                paddings[1] = dilations[1] * (W.shape[-2] - 1) + 1 - pads[numSpatialDims - 2] - 1;
                paddings[2] = dilations[2] * (W.shape[-1] - 1) + 1 - pads[numSpatialDims - 1] - 1;
            }

            cb.SetComputeIntParam(fn.shader, k_ID_O_channels, O.shape[1]);
            cb.SetComputeIntParam(fn.shader, k_ID_X_channels, X.shape[1]);
            cb.SetComputeIntParam(fn.shader, k_ID_maxXIndex, X.shape.length - 1);
            cb.SetComputeIntParam(fn.shader, k_ID_maxKIndex, W.shape.length - 1);
            cb.SetInt4(fn, k_ID__Pad, paddings);
            cb.SetInt4(fn, k_ID__Stride, strides);
            cb.SetInt4(fn, k_ID__Dilation, dilations);
            cb.SetComputeIntParam(fn.shader, k_ID_O_batch, O.shape[0]);
            cb.SetComputeIntParam(fn.shader, k_ID_O_width, O.shape[-1]);
            cb.SetComputeIntParam(fn.shader, k_ID_X_width, X.shape[-1]);
            cb.SetComputeIntParam(fn.shader, k_ID_K_width, W.shape[-1]);
            bool unitStrides = strides[0] == 1;
            if (numSpatialDims > 1) {
                unitStrides = strides[0] * strides[1] == 1;
                cb.SetComputeIntParam(fn.shader, k_ID_O_height, O.shape[-2]);
                cb.SetComputeIntParam(fn.shader, k_ID_X_height, X.shape[-2]);
                cb.SetComputeIntParam(fn.shader, k_ID_K_height, W.shape[-2]);
            }
            if (numSpatialDims > 2) {
                unitStrides = strides[0] * strides[1] * strides[2] == 1;
                cb.SetComputeIntParam(fn.shader, k_ID_O_depth, O.shape[-3]);
                cb.SetComputeIntParam(fn.shader, k_ID_X_depth, X.shape[-3]);
                cb.SetComputeIntParam(fn.shader, k_ID_K_depth, W.shape[-3]);
            }

            cb.SetTensorAsBuffer(fn, k_ID_Xptr, Pin(X));
            cb.SetTensorAsBuffer(fn, k_ID_Kptr, Pin(W));
            if (B != null) {
                cb.SetTensorAsBuffer(fn, k_ID_Bptr, Pin(B));
                cb.SetComputeIntParam(fn.shader, k_ID_maxBIndex, B.shape.length - 1);
                cb.EnableKeyword(fn.shader, new LocalKeyword(fn.shader, "USEBIAS"));
            } else {
                cb.DisableKeyword(fn.shader, new LocalKeyword(fn.shader, "USEBIAS"));
            }
            cb.SetKeyword(fn.shader, new LocalKeyword(fn.shader, "UNIT_STRIDES"), unitStrides);

            int outputChannelsPerGroup = O.shape[1] / groups;
            SetGroupKeywords(cb, groups, outputChannelsPerGroup);
            if (groups > 1) {
                cb.SetComputeIntParam(fn.shader, k_ID__Groups, groups);
                cb.SetComputeIntParam(fn.shader, k_ID_X_channelsPerGroup, X.shape[1] / groups);
                cb.SetComputeIntParam(fn.shader, k_ID_O_channelsPerGroup, outputChannelsPerGroup);
            }
            cb.SetTensorAsBuffer(fn, k_ID_Optr, Pin(O));
            cb.SetComputeFloatParam(fn.shader, k_ID__MinValue, MinValue(fusedActivation));
            Dispatch(cb, fn, ComputeHelper.IDivC(O.shape.Length(2), 4), ComputeHelper.IDivC(O.shape[1], 8), O.shape[0]);
            if (groups > 1) {
                SetGroupKeywords(cb, 1, 0);
            }
        }
    }
}
