using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.InferenceEngine;
using Unity.IO.LowLevel.Unsafe;

namespace Doji.AI {

    /// <summary>
    /// An open .sentis file whose weights stay in the file until a worker needs them, or a model whose weights come
    /// from an <see cref="IWeightSource"/> (see <see cref="ExternalWeights"/>). On
    /// <see cref="BackendType.GPUCompute"/> and <see cref="BackendType.CPU"/>, <see cref="CreateWorker"/> reads each
    /// weight into native memory, and uploads it to the GPU, so the weights are never in managed memory. The file stays open until the handle is disposed, so on
    /// Windows it cannot be deleted or moved meanwhile. A uint8 embedding table dequantizes only the rows it reads, as
    /// <see cref="QuantizedGather.Fuse"/> does.
    /// </summary>
    public sealed unsafe partial class ModelFile : IDisposable {

        /// <summary>
        /// ModelLoader's private LoadModelDescription(byte[], Model), which returns the offset of each constant in
        /// its weights chunk.
        /// </summary>
        private static readonly MethodInfo LoadModelDescription = typeof(ModelLoader).GetMethod("LoadModelDescription",
            BindingFlags.NonPublic | BindingFlags.Static, null, new[] { typeof(byte[]), typeof(Model) }, null);

        /// <summary>
        /// The model without the weights that go to the GPU. Layers read its other constants on the CPU.
        /// </summary>
        private readonly Model _model;
        /// <summary>The .sentis file, or null when the weights come from <see cref="_source"/>.</summary>
        private readonly FileStream _stream;
        /// <summary>The file offset of each constant, by its position in <see cref="Model.constants"/>.</summary>
        private readonly long[] _offsets;
        /// <summary>The source of the weights, or null for a .sentis file.</summary>
        private readonly IWeightSource _source;
        /// <summary>The key in <see cref="_source"/> of each constant, by its position in <see cref="Model.constants"/>.</summary>
        private readonly string[] _keys;
        private bool _disposed;
        private readonly int _largest;

        /// <summary>The copy of the weights in native memory, or null.</summary>
        private byte* _weights;
        /// <summary>The offset of each constant in <see cref="_weights"/>, by its position in <see cref="Model.constants"/>.</summary>
        private long[] _weightOffsets;

        /// <summary>The path of the .sentis file, or null when the weights come from an <see cref="IWeightSource"/>.</summary>
        public string Path { get; }
        public IReadOnlyList<Model.Input> Inputs => _model.inputs;
        public IReadOnlyList<Model.Output> Outputs => _model.outputs;

        private ModelFile(string path) {
            Path = path;
            _model = new Model();
            _stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            try {
                byte[] description = ReadSized(_stream);
                var chunkOffsets = (List<(int constant, int offset)>[])LoadModelDescription.Invoke(null, new object[] { description, _model });
                QuantizedGather.Fuse(_model);
                Readbacks.Avoid(_model);
                _offsets = new long[_model.constants.Count];
                foreach (var chunk in chunkOffsets) {
                    long storageStart = FindStorage(_stream);
                    foreach (var (constant, offset) in chunk) {
                        _offsets[constant] = storageStart + offset;
                    }
                }

                _largest = ReadCpuWeights();
            } catch {
                _stream.Dispose();
                throw;
            }
        }

        /// <summary>
        /// A model whose constants without data come from <paramref name="source"/>, by the key of each one in
        /// <paramref name="keys"/>.
        /// </summary>
        internal ModelFile(Model model, IWeightSource source, string[] keys) {
            _model = model;
            _source = source;
            _keys = keys;
            QuantizedGather.Fuse(_model);
            Readbacks.Avoid(_model);
            _largest = ReadCpuWeights();
        }

        /// <summary>
        /// Reads the weights that layers read on the CPU into managed arrays, and returns the padded size of the
        /// largest weight.
        /// </summary>
        private int ReadCpuWeights() {
            int largest = 0;
            var readOnCpu = CPUFallbackCalculator.Calculate(_model, BackendType.GPUCompute, out _);
            for (int i = 0; i < _model.constants.Count; i++) {
                var constant = _model.constants[i];
                largest = Math.Max(largest, Padded(constant.lengthBytes));
                if (OnGpu(constant) && readOnCpu.Contains(constant.index)) {
                    var bytes = new byte[Padded(constant.lengthBytes)];
                    fixed (byte* pointer = bytes) {
                        ReadWeight(i, pointer);
                    }
                    constant.array = new ArraySegment<byte>(bytes, 0, constant.lengthBytes);
                }
            }
            return largest;
        }

        /// <summary>
        /// Opens the .sentis file at <paramref name="path"/> and reads its model description.
        /// </summary>
        public static ModelFile Open(string path) => new ModelFile(path);

        /// <summary>
        /// Loads the whole model with its weights, for example to change or save it.
        /// </summary>
        /// <exception cref="NotSupportedException">The weights come from an <see cref="IWeightSource"/>.</exception>
        public Model LoadModel() {
            if (_source != null) {
                throw new NotSupportedException("A ModelFile whose weights come from an IWeightSource has no .sentis file to load.");
            }
            return ModelLoader.Load(Path);
        }

        /// <summary>
        /// Slices the attention of the workers created after this, as <see cref="Attention.Slice"/> does.
        /// </summary>
        /// <returns>The number of sliced attentions.</returns>
        public int SliceAttention(long maxScoreBytes = Attention.DefaultSliceBytes) => Attention.Slice(_model, maxScoreBytes);

        /// <summary>
        /// Runs the attention of the workers created after this with a flash attention kernel, as
        /// <see cref="Attention.UseFlashAttention"/> does.
        /// </summary>
        /// <returns>The number of replaced attentions.</returns>
        public int UseFlashAttention() => Attention.UseFlashAttention(_model);

        /// <summary>
        /// Runs each attention of the workers created after this with one <c>ScaledDotProductAttention</c> layer, as
        /// <see cref="Attention.UseScaledDotProductAttention"/> does.
        /// </summary>
        /// <returns>The number of replaced attentions.</returns>
        public int UseScaledDotProductAttention() => Attention.UseScaledDotProductAttention(_model);

        /// <summary>
        /// Writes the named cache inputs of the workers created after this with <c>UpdateCache</c> at the positions
        /// of a new input, as <see cref="Attention.UseUpdateCache"/> does.
        /// </summary>
        /// <returns>The number of replaced Concats.</returns>
        public int UseUpdateCache(ICollection<string> pastInputs, string cachePositionInput) =>
            Attention.UseUpdateCache(_model, pastInputs, cachePositionInput);

        /// <summary>
        /// Makes the Reshape, Flatten, Squeeze, Unsqueeze and Identity layers of the workers created after this take
        /// the GPU buffer of their input instead of a copy where that is safe, as <see cref="ZeroCopyReshape.Apply"/>
        /// does.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public int UseZeroCopyReshape() {
            ThrowIfDisposed();
            return ZeroCopyReshape.Apply(_model);
        }

        /// <summary>
        /// Replaces the Resize layers of the workers created after this with the faster GPU kernel, as
        /// <see cref="FunctionalResize.UseFastResize"/> does.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public int UseFastResize() {
            ThrowIfDisposed();
            return FunctionalResize.UseFastResize(_model);
        }

        /// <summary>
        /// Runs the 3 x 3 Conv layers with stride 1 of the workers created after this as Winograd F(4 x 4, 3 x 3) on
        /// the GPU, as <see cref="WinogradConv.Apply"/> does.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public int UseWinogradConv() {
            ThrowIfDisposed();
            return WinogradConv.Apply(_model);
        }

        /// <summary>
        /// Runs the Conv layers with 1 to 32 output channels of the workers created after this with GPU kernels made
        /// for them, as <see cref="NarrowConv.Apply"/> does.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public int UseNarrowConv() {
            ThrowIfDisposed();
            return NarrowConv.Apply(_model);
        }

        /// <summary>
        /// Lets the Conv and ConvTranspose layers of the workers created after this run on the GPU at any output size, as
        /// <see cref="LargeConv.Apply"/> does.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public int UseLargeConv() {
            ThrowIfDisposed();
            return LargeConv.Apply(_model);
        }

        /// <summary>
        /// Lets the Transpose layers of the workers created after this run on the GPU at any size, as
        /// <see cref="LargeTranspose.Apply"/> does.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public int UseLargeTranspose() {
            ThrowIfDisposed();
            return LargeTranspose.Apply(_model);
        }

        /// <summary>
        /// Runs the TopK layers of the workers created after this with a parallel GPU kernel, as
        /// <see cref="RadixTopK.Apply"/> does.
        /// </summary>
        /// <returns>The number of replaced layers.</returns>
        public int UseRadixTopK() {
            ThrowIfDisposed();
            return RadixTopK.Apply(_model);
        }

        /// <summary>
        /// Applies the chosen graph edits to the workers created after this, in the order that lets each one find
        /// its pattern, as <see cref="ModelOptimizations.Apply"/> does.
        /// </summary>
        public ModelOptimizationResult Optimize(ModelOptimizations optimizations) {
            ThrowIfDisposed();
            return optimizations.Apply(_model, ReadMatrix);
        }

        // Only the small Fourier basis matrices selected by the matcher are needed for validation.
        private byte[] ReadMatrix(int index) {
            var bytes = new byte[Padded(_model.constants[index].lengthBytes)];
            fixed (byte* pointer = bytes) {
                Copy(index, pointer);
            }
            return bytes;
        }

        /// <summary>
        /// Changes the model description of the workers created after this, for example to reconnect layers or add
        /// inputs. The weights stay in the file, so <paramref name="edit"/> must not add, remove or change
        /// constants.
        /// </summary>
        /// <exception cref="InvalidOperationException"><paramref name="edit"/> changed the constants.</exception>
        public void EditModel(Action<Model> edit) {
            ThrowIfDisposed();
            var constants = _model.constants.ToArray();
            edit(_model);
            bool same = _model.constants.Count == constants.Length;
            for (int i = 0; same && i < constants.Length; i++) {
                same = ReferenceEquals(_model.constants[i], constants[i]);
            }
            if (!same) {
                throw new InvalidOperationException("The edit changed the constants of the model, whose weights are in the file.");
            }
        }

        /// <summary>
        /// Makes the named inputs and outputs of the workers created after this float16, as
        /// <see cref="HalfPrecision.Apply"/> does.
        /// </summary>
        /// <returns>The number of inputs and outputs it changed.</returns>
        public int UseHalfPrecision(ICollection<string> inputs, ICollection<string> outputs) => HalfPrecision.Apply(_model, inputs, outputs);

        /// <summary>
        /// Whether the model has float16 weights: float16 constants, or weights in the F16 format of
        /// <see cref="BlockQuant"/>.
        /// </summary>
        public bool HasHalfPrecisionWeights => _model.constants.Exists(c => c.dataType == DataType.Short) ||
            _model.layers.Exists(l => l is Unity.InferenceEngine.Layers.BlockQuantMatMul { format: (int)BlockQuantFormat.F16 } or
                Unity.InferenceEngine.Layers.BlockQuantGather { format: (int)BlockQuantFormat.F16 } or
                Unity.InferenceEngine.Layers.BlockQuantExpertMatMul { format: (int)BlockQuantFormat.F16 });

        /// <summary>
        /// Whether a copy of the weights stays in native memory, so <see cref="CreateWorker"/> uploads them from
        /// RAM instead of reading the file. Setting it reads or frees the copy.
        /// </summary>
        public bool KeepWeightsInMemory {
            get => _weights != null;
            set {
                if (value == KeepWeightsInMemory) {
                    return;
                }
                if (!value) {
                    FreeWeights();
                    return;
                }
                _weightOffsets = new long[_model.constants.Count];
                long size = 0;
                for (int i = 0; i < _model.constants.Count; i++) {
                    if (OnGpu(_model.constants[i])) {
                        _weightOffsets[i] = size;
                        size += Padded(_model.constants[i].lengthBytes);
                    }
                }
                _weights = (byte*)UnsafeUtility.Malloc(Math.Max(size, 1), 16, Allocator.Persistent);
                for (int i = 0; i < _model.constants.Count; i++) {
                    if (OnGpu(_model.constants[i])) {
                        ReadWeight(i, _weights + _weightOffsets[i]);
                    }
                }
            }
        }

        /// <summary>
        /// Creates a worker. On <see cref="BackendType.GPUCompute"/>, the weights go from the file, the
        /// <see cref="IWeightSource"/>, or the copy in memory, to the GPU. On <see cref="BackendType.CPU"/>, they go
        /// into native memory. Other backends load the whole model, which needs a .sentis file.
        /// </summary>
        public Worker CreateWorker(BackendType backendType) {
            Worker worker = BeginWorker(backendType, out var loadWeights);
            try {
                foreach (var _ in loadWeights) { }
                return worker;
            } catch {
                worker.Dispose();
                throw;
            }
        }

        private Worker BeginWorker(BackendType backendType, out IEnumerable<int> loadWeights) {
            ThrowIfDisposed();
            if (backendType != BackendType.GPUCompute && backendType != BackendType.CPU) {
                loadWeights = Array.Empty<int>();
                return new Worker(LoadModel(), backendType);
            }

            var storage = new FittedModelStorage();
            var weights = new List<int>();
            Worker worker = CreatePlaceholderWorker(backendType, storage, weights);
            loadWeights = backendType == BackendType.GPUCompute ? Upload(storage, weights) : LoadCpuWeights(storage, weights);
            return worker;
        }

        private void LoadCpuWeight(IModelStorage storage, int i) {
            Tensor tensor = storage.GetTensor(_model.constants[i].index);
            var data = new CPUTensorData(tensor.count);
            tensor.AdoptTensorData(data, disposePrevious: true, disposeIsDelayed: false);
            Copy(i, data.array.RawPtr);
        }

        /// <summary>
        /// Creates a worker whose weights that are not read on the CPU are a placeholder, and adds their positions in
        /// the constants to <paramref name="weights"/>. Replace each placeholder before a layer reads it.
        /// </summary>
        private Worker CreatePlaceholderWorker(BackendType backendType, IModelStorage storage, List<int> weights) {
            // The storage wraps the CPU data of each constant when the worker is created.
            var placeholder = new byte[_largest];
            for (int i = 0; i < _model.constants.Count; i++) {
                if (OnGpu(_model.constants[i])) {
                    _model.constants[i].array = new ArraySegment<byte>(placeholder, 0, _model.constants[i].lengthBytes);
                    weights.Add(i);
                }
            }
            IBackend backend = null;
            try {
                backend = BackendFactory.CreateBackend(backendType);
                return new Worker(_model, backend, storage);
            } catch {
                try {
                    storage.Dispose();
                } finally {
                    backend?.Dispose();
                }
                throw;
            } finally {
                foreach (int i in weights) {
                    _model.constants[i].array = default;
                }
            }
        }

        private bool HasNativeWeightCopy => _weights != null;

        private NativeArray<int> WeightView(int i, int length) => View(_weights + _weightOffsets[i], length);

        private void ReadWeight(int i, NativeArray<int> destination) => ReadWeight(i, destination.GetUnsafePtr());

        private static void UploadWeight(GpuUpload upload, NativeArray<int> source, UnityEngine.ComputeBuffer destination, int ints) =>
            upload.Upload(source.GetUnsafeReadOnlyPtr(), destination, ints);

        /// <summary>
        /// Copies the constant at position <paramref name="i"/> to <paramref name="destination"/>, from the copy in
        /// memory, the file, or the <see cref="IWeightSource"/>.
        /// </summary>
        private void Copy(int i, void* destination) {
            if (_weights != null) {
                UnsafeUtility.MemCpy(destination, _weights + _weightOffsets[i], _model.constants[i].lengthBytes);
                return;
            }
            ReadWeight(i, destination);
        }

        /// <summary>
        /// Reads the constant at position <paramref name="i"/> from the file or the <see cref="IWeightSource"/> into
        /// <paramref name="destination"/>, which has room for its length.
        /// </summary>
        private void ReadWeight(int i, void* destination) {
            int length = _model.constants[i].lengthBytes;
            if (_source == null) {
                Read(_offsets[i], destination, length);
                return;
            }
            var view = NativeArrayUnsafeUtility.ConvertExistingDataToNativeArray<byte>(destination, length, Allocator.None);
#if ENABLE_UNITY_COLLECTIONS_CHECKS
            NativeArrayUnsafeUtility.SetAtomicSafetyHandle(ref view, AtomicSafetyHandle.GetTempMemoryHandle());
#endif
            _source.Read(_keys[i], view);
        }

        private void ThrowIfDisposed() {
            if (_disposed) {
                throw new ObjectDisposedException(nameof(ModelFile));
            }
        }

        /// <summary>
        /// Starts to read the constant at position <paramref name="i"/> from the file, like <see cref="Read"/>. The
        /// command stays in <paramref name="commands"/> until the read is finished.
        /// </summary>
        private ReadHandle StartRead(int i, NativeArray<int> buffer, NativeArray<ReadCommand> commands, int slot) {
            var command = (ReadCommand*)commands.GetUnsafePtr() + slot;
            *command = new ReadCommand { Offset = _offsets[i], Size = _model.constants[i].lengthBytes, Buffer = buffer.GetUnsafePtr() };
            return AsyncReadManager.Read(Path, command, 1);
        }

        private void Finish(ref ReadHandle handle, int i) {
            handle.JobHandle.Complete();
            ReadStatus status = handle.Status;
            handle.Dispose();
            handle = default;
            if (status != ReadStatus.Complete) {
                throw new IOException($"Could not read {_model.constants[i].lengthBytes} bytes at {_offsets[i]} of {Path}: {status}");
            }
        }

        /// <summary>
        /// A NativeArray over native memory that this class owns.
        /// </summary>
        private static NativeArray<int> View(void* pointer, int length) {
            var array = NativeArrayUnsafeUtility.ConvertExistingDataToNativeArray<int>(pointer, length, Allocator.None);
#if ENABLE_UNITY_COLLECTIONS_CHECKS
            NativeArrayUnsafeUtility.SetAtomicSafetyHandle(ref array, AtomicSafetyHandle.GetTempMemoryHandle());
#endif
            return array;
        }

        public void Dispose() {
            if (_disposed) {
                return;
            }
            _disposed = true;
            FreeWeights();
            _stream?.Dispose();
            (_source as IDisposable)?.Dispose();
        }

        private void FreeWeights() {
            if (_weights != null) {
                UnsafeUtility.Free(_weights, Allocator.Persistent);
                _weights = null;
                _weightOffsets = null;
            }
        }

        private static bool OnGpu(Constant constant) => constant.shape.length != 0 && constant.array.Array == null;

        private static int Padded(int bytes) => (bytes + sizeof(int) - 1) / sizeof(int) * sizeof(int);

        /// <summary>
        /// Reads with AsyncReadManager, because a FileStream copies through a managed array to read into native memory.
        /// </summary>
        private void Read(long offset, void* buffer, int bytes) {
            var command = new ReadCommand { Offset = offset, Size = bytes, Buffer = buffer };
            ReadHandle handle = AsyncReadManager.Read(Path, &command, 1);
            handle.JobHandle.Complete();
            ReadStatus status = handle.Status;
            handle.Dispose();
            if (status != ReadStatus.Complete) {
                throw new IOException($"Could not read {bytes} bytes at {offset} of {Path}: {status}");
            }
        }

        /// <summary>
        /// Reads a block that starts with its size as an int, and returns it with the size.
        /// </summary>
        private static byte[] ReadSized(Stream stream) {
            var size = new byte[sizeof(int)];
            ReadExactly(stream, size, 0, size.Length);
            var block = new byte[sizeof(int) + BitConverter.ToInt32(size)];
            Buffer.BlockCopy(size, 0, block, 0, size.Length);
            ReadExactly(stream, block, sizeof(int), block.Length - sizeof(int));
            return block;
        }

        /// <summary>
        /// Returns the file offset of the storage of the weights chunk at the position of the stream, and moves the
        /// stream past the chunk. A chunk is its size as an int, then a flatbuffer Buffer whose first field is the
        /// storage vector. The flatbuffer offsets count from the size.
        /// </summary>
        private static long FindStorage(Stream stream) {
            long start = stream.Position;
            var head = new byte[Math.Min(4096, stream.Length - start)];
            ReadExactly(stream, head, 0, head.Length);
            int size = BitConverter.ToInt32(head, 0);
            int table = sizeof(int) + BitConverter.ToInt32(head, sizeof(int));
            int vtable = table - BitConverter.ToInt32(head, table);
            int field = BitConverter.ToUInt16(head, vtable + 4);
            int vectorRef = table + field;
            int vector = vectorRef + BitConverter.ToInt32(head, vectorRef);
            int length = BitConverter.ToInt32(head, vector);
            if (vector + sizeof(int) + (long)length > sizeof(int) + (long)size) {
                throw new InvalidDataException($"The weights chunk at {start} has a storage of {length} bytes, more than its {size} bytes.");
            }
            stream.Position = start + sizeof(int) + size;
            return start + vector + sizeof(int);
        }

        private static void ReadExactly(Stream stream, byte[] buffer, int offset, int count) {
            while (count > 0) {
                int read = stream.Read(buffer, offset, count);
                if (read == 0) {
                    throw new EndOfStreamException();
                }
                offset += read;
                count -= read;
            }
        }
    }
    public sealed partial class ModelFile {

        /// <summary>
        /// Creates a worker on the Unity thread, yielding between batches of weights so the Editor or player can
        /// keep updating. A cancelled load disposes the partial worker and finishes its outstanding GPU uploads.
        /// </summary>
        /// <param name="nextFrame">Waits for the next update on the Unity thread.</param>
        public async Task<Worker> CreateWorkerAsync(BackendType backendType, Func<CancellationToken, Task> nextFrame,
            CancellationToken cancellationToken = default) {
            if (nextFrame == null) {
                throw new ArgumentNullException(nameof(nextFrame));
            }
            cancellationToken.ThrowIfCancellationRequested();
            Worker worker = BeginWorker(backendType, out var loadWeights);
            try {
                var budget = System.Diagnostics.Stopwatch.StartNew();
                foreach (var _ in loadWeights) {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (budget.Elapsed.TotalMilliseconds >= 8) {
                        await nextFrame(cancellationToken);
                        cancellationToken.ThrowIfCancellationRequested();
                        budget.Restart();
                    }
                }
                return worker;
            } catch {
                worker.Dispose();
                throw;
            }
        }

        private IEnumerable<int> LoadCpuWeights(IModelStorage storage, List<int> weights) {
            foreach (int i in weights) {
                LoadCpuWeight(storage, i);
                yield return i;
            }
        }

        /// <summary>
        /// Uploads the weights to the GPU. From the file, it reads the next weight while it uploads one. From an
        /// <see cref="IWeightSource"/>, it reads each weight into a staging buffer, then uploads it.
        /// </summary>
        private IEnumerable<int> Upload(IModelStorage storage, List<int> weights) {
            using var upload = new GpuUpload();
            var staging = new NativeArray<int>[_source == null ? 2 : 1];
            NativeArray<ReadCommand> commands = default;
            ReadHandle pending = default;
            try {
                if (!HasNativeWeightCopy) {
                    for (int b = 0; b < staging.Length; b++) {
                        staging[b] = new NativeArray<int>(_largest / sizeof(int), Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
                    }
                    if (weights.Count > 0 && _source == null) {
                        commands = new NativeArray<ReadCommand>(2, Allocator.Persistent);
                        pending = StartRead(weights[0], staging[0], commands, 0);
                    }
                }
                for (int k = 0; k < weights.Count; k++) {
                    int i = weights[k];
                    var constant = _model.constants[i];
                    int ints = Padded(constant.lengthBytes) / sizeof(int);
                    NativeArray<int> source;
                    if (HasNativeWeightCopy) {
                        source = WeightView(i, ints);
                    } else if (_source != null) {
                        source = staging[0];
                        ReadWeight(i, source);
                    } else {
                        Finish(ref pending, i);
                        if (k + 1 < weights.Count) {
                            int next = (k + 1) % 2;
                            pending = StartRead(weights[k + 1], staging[next], commands, next);
                        }
                        source = staging[k % 2];
                    }
                    Tensor tensor = storage.GetTensor(constant.index);
                    var data = new ComputeTensorData(tensor.count);
                    tensor.AdoptTensorData(data, disposePrevious: true, disposeIsDelayed: false);
                    UploadWeight(upload, source, data.buffer, ints);
                    yield return i;
                }
            } finally {
                if (pending.IsValid()) {
                    pending.JobHandle.Complete();
                    pending.Dispose();
                }
                if (commands.IsCreated) {
                    commands.Dispose();
                }
                foreach (var buffer in staging) {
                    if (buffer.IsCreated) {
                        buffer.Dispose();
                    }
                }
            }
        }

    }

}
