using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using Unity.InferenceEngine;
using L = Unity.InferenceEngine.Layers;

namespace Doji.AI.Fusion {

    /// <summary>The operations of a fused kernel. Each one matches one Inference Engine layer on floats.</summary>
    internal enum FusedOp : byte {
        /// <summary>A constant value, <see cref="FusedInstruction.P0"/>: a scalar constant of the model.</summary>
        Const,
        Add, Sub, Mul, Div, Pow, Min, Max,
        /// <summary>PRelu of a with the slope b, with the formula of each backend's kernel.</summary>
        PRelu,
        Neg, Abs, Square, Sqrt, Rsqrt, Exp, Log, Reciprocal,
        Relu, Relu6, LeakyRelu, Elu, Selu, Celu, Sigmoid, Tanh, Swish, Gelu, GeluFast, Erf, Softplus, Softsign,
        HardSigmoid, HardSwish, Mish, Sin, Cos, Floor, Ceil, Round, Sign,
        /// <summary>P0 * a + P1.</summary>
        ScalarMad,
        /// <summary>min(P1, max(a, P0)).</summary>
        HardTanh,
        /// <summary>min(max(a, b), c), as Clip with a min and a max tensor.</summary>
        Clip,
        /// <summary>a or b, by the position along the axis of a Concat of two tensors.</summary>
        Concat2,
        /// <summary>a, b or c, by the position along the axis of a Concat of three tensors.</summary>
        Concat3,
        /// <summary>
        /// The result of the closing row normalization, at the position. The instructions after it are the epilogue:
        /// they run in the last pass of the row kernel.
        /// </summary>
        RowValue,
    }

    /// <summary>The closing row reduction of a fused group: over the last axis of its input.</summary>
    internal enum FusedReduction : byte {
        None,
        /// <summary>ReduceSum: one value per row.</summary>
        Sum,
        /// <summary>ReduceMean: one value per row.</summary>
        Mean,
        /// <summary>Softmax: exp(x - max) / sum, the size of the input.</summary>
        Softmax,
        /// <summary>RMSNormalization: scale * (x / sqrt(mean(x * x) + epsilon)).</summary>
        RMSNorm,
        /// <summary>LayerNormalization: scale * ((x - mean) / sqrt(variance + epsilon)) + bias.</summary>
        LayerNorm,
        /// <summary>ReduceMax: one value per row.</summary>
        Max,
        /// <summary>ReduceMin: one value per row.</summary>
        Min,
        /// <summary>LogSoftmax: x - (max + log(sum(exp(x - max)))), the size of the input.</summary>
        LogSoftmax,
        /// <summary>
        /// InstanceNormalization: LayerNorm's formula over each channel's values (axes 2 and on, one row), with the
        /// scale and bias of the channel. GroupNorm is one over a (N, groups, -1) reshape.
        /// </summary>
        InstanceNorm,
    }

    /// <summary>
    /// The closing reduction of a <see cref="FusedProgram"/>: its kind and the registers it reads. Its result is the
    /// register <see cref="FusedProgram.ReductionRegister"/>.
    /// </summary>
    internal readonly struct FusedRow {
        public readonly FusedReduction Kind;
        /// <summary>The register of the reduced values.</summary>
        public readonly int Input;
        /// <summary>The register of the scale of a norm, or -1.</summary>
        public readonly int Scale;
        /// <summary>The register of the bias of a LayerNormalization, or -1.</summary>
        public readonly int Bias;
        public readonly float Epsilon;

        public FusedRow(FusedReduction kind, int input, int scale = -1, int bias = -1, float epsilon = 0) {
            Kind = kind;
            Input = input;
            Scale = scale;
            Bias = bias;
            Epsilon = epsilon;
        }

        /// <summary>Whether the reduction writes one value per row (a Reduce layer) instead of one per input value.</summary>
        public bool PerRow => Kind is FusedReduction.Sum or FusedReduction.Mean or FusedReduction.Max or FusedReduction.Min;
    }

    /// <summary>
    /// One operation of a <see cref="FusedProgram"/>. Its operands are registers: the reads first, then the result of
    /// each instruction before it.
    /// </summary>
    internal readonly struct FusedInstruction {
        public readonly FusedOp Op;
        public readonly int A, B, C;
        public readonly float P0, P1;

        public FusedInstruction(FusedOp op, int a = -1, int b = -1, int c = -1, float p0 = 0, float p1 = 0) {
            Op = op;
            A = a;
            B = b;
            C = c;
            P0 = p0;
            P1 = p1;
        }

        /// <summary>The number of register operands.</summary>
        public int Arity => Op switch {
            FusedOp.Const or FusedOp.RowValue => 0,
            FusedOp.Add or FusedOp.Sub or FusedOp.Mul or FusedOp.Div or FusedOp.Pow or FusedOp.Min or FusedOp.Max or FusedOp.PRelu or FusedOp.Concat2 => 2,
            FusedOp.Clip or FusedOp.Concat3 => 3,
            _ => 1,
        };

        /// <summary>The register of operand <paramref name="k"/>.</summary>
        public int Operand(int k) => k switch { 0 => A, 1 => B, _ => C };

        public bool IsConcat => Op is FusedOp.Concat2 or FusedOp.Concat3;

        public FusedInstruction WithOperands(int a, int b, int c) => new(Op, a, b, c, P0, P1);
    }

    /// <summary>
    /// The computation of a fused group as a list of instructions, with a canonical text that the Editor code
    /// generator and the load-time rewrite compute the same way. The text is the kernel key without the modes.
    /// </summary>
    /// <remarks>
    /// Registers 0 to <see cref="InputCount"/> - 1 are reads: each one reads a tensor at an offset that the fused layer
    /// computes at run time from the layout layers between the tensor and the output (see <c>FusedIndexing</c>). The
    /// kernel does not know the layout layers; it only knows each read's mode (full, scalar or strided) and its guard: a
    /// read inside one input of a Concat reads only where the output position falls in that input.
    /// <para>A Gather on the path of a read is a lookup: the read's offset along the gathered axis is a value of the
    /// Gather's indices, a table the kernel reads at a position of its own. <see cref="Terms"/> says which lookups
    /// each read adds.</para>
    /// <para>A program with a <see cref="Row"/> reduction runs one row of the reduction's input at a time, and computes
    /// the instructions again in each pass over the row (statistics, then the values).</para>
    /// </remarks>
    internal sealed class FusedProgram {

        /// <summary>The version of the text format. Change it when the meaning of an instruction changes.</summary>
        public const string Version = "e1";

        /// <summary>The most Concat instructions of one program.</summary>
        public const int MaxConcats = 8;

        /// <summary>The most lookups (Gathers on the paths of the reads) of one program.</summary>
        public const int MaxLookups = 16;

        /// <summary>The most lookup terms (a read and a lookup on its path) of one program.</summary>
        public const int MaxTerms = 32;

        /// <summary>The number of reads: registers 0 to InputCount - 1.</summary>
        public int InputCount { get; }

        /// <summary>
        /// The guard of each read: 0 for none, or the Concat inputs the read is in, one per Concat at most (a Concat
        /// inside an input of another Concat adds its own): bits 2q and 2q + 1 hold b + 1 when the read is in input b
        /// of the Concat instruction q (the q-th Concat instruction of the program). The value is read only where every
        /// one holds.
        /// </summary>
        public IReadOnlyList<int> Guards { get; }

        /// <summary>The input of Concat <paramref name="q"/> that <paramref name="guard"/> requires, or -1.</summary>
        public static int GuardBranch(int guard, int q) => ((guard >> (2 * q)) & 3) - 1;

        /// <summary>The guard of input <paramref name="b"/> of Concat <paramref name="q"/>, added to <paramref name="guard"/>.</summary>
        public static int WithGuard(int guard, int q, int b) => guard | (b + 1) << (2 * q);

        /// <summary>The instructions. Instruction k writes register InputCount + k.</summary>
        public IReadOnlyList<FusedInstruction> Instructions { get; }

        /// <summary>
        /// The register of each output, in the order of the fused layer's outputs. <see cref="ReductionRegister"/> is
        /// the result of the closing reduction.
        /// </summary>
        public IReadOnlyList<int> Outputs { get; }

        /// <summary>The closing reduction; its kind is <see cref="FusedReduction.None"/> for a group without one.</summary>
        public FusedRow Row { get; }

        /// <summary>The canonical text: the version, the reads, the instructions, the outputs and the lookups.</summary>
        public string Text { get; }

        /// <summary>The number of lookups: the Gathers on the paths of the reads, each with its table.</summary>
        public int LookupCount { get; }

        /// <summary>
        /// The lookup terms: each read adds, for each lookup on its path, a multiple of the lookup's table value to its
        /// offset. A read with terms is always strided.
        /// </summary>
        public IReadOnlyList<(int read, int lookup)> Terms { get; }

        public FusedProgram(int inputCount, IReadOnlyList<int> guards, IReadOnlyList<FusedInstruction> instructions, IReadOnlyList<int> outputs,
            FusedRow row = default, int lookupCount = 0, IReadOnlyList<(int read, int lookup)> terms = null) {
            InputCount = inputCount;
            Guards = guards;
            Instructions = instructions;
            Outputs = outputs;
            Row = row;
            LookupCount = lookupCount;
            Terms = terms ?? Array.Empty<(int, int)>();
            Text = BuildText();
        }

        /// <summary>Whether read <paramref name="m"/> adds lookup terms.</summary>
        public bool HasTerms(int m) => Terms.Any(t => t.read == m);

        public int RegisterCount => InputCount + Instructions.Count;

        /// <summary>
        /// The register of the closing reduction's result: the <see cref="FusedOp.RowValue"/> instruction, or after
        /// the instructions for a program without an epilogue.
        /// </summary>
        public int ReductionRegister => InputCount + EpilogueStart - (HasEpilogue ? 1 : 0);

        /// <summary>Whether elementwise instructions follow the closing row normalization.</summary>
        public bool HasEpilogue => Instructions.Any(i => i.Op == FusedOp.RowValue);

        /// <summary>
        /// The first instruction of the epilogue: after the <see cref="FusedOp.RowValue"/> instruction, or the number of
        /// instructions without one. The instructions before the <see cref="FusedOp.RowValue"/> instruction run in the
        /// first pass of a row kernel.
        /// </summary>
        public int EpilogueStart {
            get {
                for (int k = 0; k < Instructions.Count; k++) {
                    if (Instructions[k].Op == FusedOp.RowValue) {
                        return k + 1;
                    }
                }
                return Instructions.Count;
            }
        }

        /// <summary>The number of instructions before the epilogue, the <see cref="FusedOp.RowValue"/> instruction excluded.</summary>
        public int PrologueCount => HasEpilogue ? EpilogueStart - 1 : Instructions.Count;

        /// <summary>Whether the program ends with a row reduction.</summary>
        public bool HasRow => Row.Kind != FusedReduction.None;

        /// <summary>
        /// Whether the GPU kernel can split a long row over many thread groups: the row normalizations, whose
        /// statistics are sums that add up from parts. Such a kernel runs in two dispatches: partial sums per chunk,
        /// then the values of each chunk.
        /// </summary>
        public bool SplitsRows => Row.Kind is FusedReduction.RMSNorm or FusedReduction.LayerNorm or FusedReduction.InstanceNorm;

        /// <summary>
        /// The longest row that a GPU kernel of a <see cref="FusedRow.PerRow"/> reduction gives one thread instead of
        /// a group of 256: the small windows of a reduction over inner axes (a box downsample of 4 x 4 values).
        /// </summary>
        public const int ShortRow = 32;

        /// <summary>Whether the GPU kernel runs rows of up to <see cref="ShortRow"/> values one thread each.</summary>
        public bool ShortRows => Row.PerRow;

        /// <summary>The number of Concat instructions.</summary>
        public int ConcatCount => Instructions.Count(i => i.IsConcat);

        private string BuildText() {
            var sb = new StringBuilder();
            sb.Append(Version).Append('|').Append(InputCount).Append('|');
            for (int k = 0; k < Guards.Count; k++) {
                if (k > 0) {
                    sb.Append(',');
                }
                sb.Append(GuardText(Guards[k]));
            }
            sb.Append('|');
            for (int k = 0; k < Instructions.Count; k++) {
                var ins = Instructions[k];
                if (k > 0) {
                    sb.Append(';');
                }
                sb.Append(ins.Op);
                for (int o = 0; o < ins.Arity; o++) {
                    sb.Append(' ').Append(ins.Operand(o));
                }
                if (HasParameters(ins.Op)) {
                    sb.Append(' ').Append(Hex(ins.P0)).Append(' ').Append(Hex(ins.P1));
                }
            }
            sb.Append('|');
            if (HasRow) {
                sb.Append(Row.Kind).Append(' ').Append(Row.Input).Append(' ').Append(Row.Scale).Append(' ').Append(Row.Bias)
                    .Append(' ').Append(Hex(Row.Epsilon));
            } else {
                sb.Append('-');
            }
            sb.Append('|');
            for (int k = 0; k < Outputs.Count; k++) {
                if (k > 0) {
                    sb.Append(',');
                }
                sb.Append(Outputs[k]);
            }
            sb.Append('|');
            if (LookupCount == 0) {
                sb.Append('-');
            } else {
                sb.Append(LookupCount).Append(':').Append(string.Join(",", Terms.Select(t => $"{t.read}.{t.lookup}")));
            }
            return sb.ToString();
        }

        /// <summary>A guard as text: "-", or "q.b" for each Concat, joined by "&amp;".</summary>
        public static string GuardText(int guard) {
            if (guard == 0) {
                return "-";
            }
            var parts = new List<string>();
            for (int q = 0; q < MaxConcats; q++) {
                int b = GuardBranch(guard, q);
                if (b >= 0) {
                    parts.Add($"{q}.{b}");
                }
            }
            return string.Join("&", parts);
        }

        /// <summary>Whether <paramref name="op"/> uses <see cref="FusedInstruction.P0"/> and <see cref="FusedInstruction.P1"/>.</summary>
        public static bool HasParameters(FusedOp op) => op is FusedOp.Const or FusedOp.LeakyRelu or FusedOp.Elu or FusedOp.Selu or
            FusedOp.Celu or FusedOp.Swish or FusedOp.HardSigmoid or FusedOp.ScalarMad or FusedOp.HardTanh;

        /// <summary>The bits of <paramref name="value"/> in hexadecimal, so the text keeps the exact value.</summary>
        public static string Hex(float value) => BitConverter.SingleToInt32Bits(value).ToString("x8", CultureInfo.InvariantCulture);

        /// <summary>
        /// The key of a kernel: the program text and the modes, one letter per read, a slash, and one letter per
        /// output: "FBS/F". The result of a closing reduction has the letter R.
        /// </summary>
        public string Key(string modes) => Text + "|" + modes;

        /// <summary>
        /// Whether <paramref name="layer"/> can join a fused group: an elementwise layer of <see cref="FusedOp"/> or a
        /// layout layer that <c>FusedIndexing</c> maps, with its data inputs and outputs float.
        /// </summary>
        public static bool Supports(Layer layer, TensorSizes sizes) {
            bool layout = FusedIndexing.IsLayout(layer) || TryGetReduction(layer, out _, out _);
            if (!layout && !TryGetOp(layer, out _, out _, out _)) {
                return false;
            }
            for (int slot = 0; slot < layer.inputs.Length; slot++) {
                int t = layer.inputs[slot];
                if (t < 0 || layout && layer.IsInputCPURead(slot)) {
                    continue;
                }
                if (layer is L.Gather && slot == 1) {
                    // The indices: a table of ints the kernel reads.
                    if (sizes.DataTypeOf(t) != DataType.Int) {
                        return false;
                    }
                    continue;
                }
                if (layer.IsInputCPURead(slot) || sizes.DataTypeOf(t) != DataType.Float) {
                    return false;
                }
            }
            foreach (int t in layer.outputs) {
                if (t >= 0 && sizes.DataTypeOf(t) != DataType.Float) {
                    return false;
                }
            }
            if (layer is L.Concat concat && (concat.inputs.Length < 2 || concat.inputs.Length > 3)) {
                return false;
            }
            return layout || layer.outputs.Length == 1;
        }

        /// <summary>
        /// The kind of the reduction <paramref name="layer"/>, if a fused kernel can close a group with it. Whether it
        /// reduces over the last axis is the grouping's check.
        /// </summary>
        public static bool TryGetReduction(Layer layer, out FusedReduction kind, out float epsilon) {
            epsilon = 0;
            switch (layer) {
                case L.ReduceSum: kind = FusedReduction.Sum; return true;
                case L.ReduceMean: kind = FusedReduction.Mean; return true;
                case L.ReduceMax: kind = FusedReduction.Max; return true;
                case L.ReduceMin: kind = FusedReduction.Min; return true;
                case L.Softmax: kind = FusedReduction.Softmax; return true;
                case L.LogSoftmax: kind = FusedReduction.LogSoftmax; return true;
                case L.RMSNormalization r: kind = FusedReduction.RMSNorm; epsilon = r.epsilon; return true;
                case L.LayerNormalization l: kind = FusedReduction.LayerNorm; epsilon = l.epsilon; return true;
                case L.InstanceNormalization i: kind = FusedReduction.InstanceNorm; epsilon = i.epsilon; return true;
                default: kind = FusedReduction.None; return false;
            }
        }

        /// <summary>
        /// Whether <paramref name="layer"/> becomes a fused layer even alone, in a group of one. Inference Engine's
        /// PRelu kernel reads its slope through a broadcast and runs at about a third of a generated kernel's speed;
        /// a network of convolutions with PRelu between them (Real-ESRGAN General) spends a quarter of its time there.
        /// </summary>
        public static bool FusesAlone(Layer layer) => layer is L.PRelu;

        /// <summary>The operation of the elementwise <paramref name="layer"/> and its parameters.</summary>
        public static bool TryGetOp(Layer layer, out FusedOp op, out float p0, out float p1) {
            p0 = 0;
            p1 = 0;
            switch (layer) {
                case L.Add: op = FusedOp.Add; return true;
                case L.Sub: op = FusedOp.Sub; return true;
                case L.Mul: op = FusedOp.Mul; return true;
                case L.Div: op = FusedOp.Div; return true;
                case L.Pow: op = FusedOp.Pow; return true;
                case L.Min: op = FusedOp.Min; return true;
                case L.Max: op = FusedOp.Max; return true;
                case L.PRelu: op = FusedOp.PRelu; return true;
                case L.Neg: op = FusedOp.Neg; return true;
                case L.Abs: op = FusedOp.Abs; return true;
                case L.Square: op = FusedOp.Square; return true;
                case L.Sqrt: op = FusedOp.Sqrt; return true;
                case L.Rsqrt: op = FusedOp.Rsqrt; return true;
                case L.Exp: op = FusedOp.Exp; return true;
                case L.Log: op = FusedOp.Log; return true;
                case L.Reciprocal: op = FusedOp.Reciprocal; return true;
                case L.Relu: op = FusedOp.Relu; return true;
                case L.Relu6: op = FusedOp.Relu6; return true;
                case L.LeakyRelu l: op = FusedOp.LeakyRelu; p0 = l.alpha; return true;
                case L.Elu l: op = FusedOp.Elu; p0 = l.alpha; return true;
                case L.Selu l: op = FusedOp.Selu; p0 = l.alpha; p1 = l.gamma; return true;
                case L.Celu l: op = FusedOp.Celu; p0 = l.alpha; return true;
                case L.Sigmoid: op = FusedOp.Sigmoid; return true;
                case L.Tanh: op = FusedOp.Tanh; return true;
                case L.Swish l: op = FusedOp.Swish; p0 = l.alpha; return true;
                case L.Gelu: op = FusedOp.Gelu; return true;
                case L.GeluFast: op = FusedOp.GeluFast; return true;
                case L.Erf: op = FusedOp.Erf; return true;
                case L.Softplus: op = FusedOp.Softplus; return true;
                case L.Softsign: op = FusedOp.Softsign; return true;
                case L.HardSigmoid l: op = FusedOp.HardSigmoid; p0 = l.alpha; p1 = l.beta; return true;
                case L.HardSwish: op = FusedOp.HardSwish; return true;
                case L.Mish: op = FusedOp.Mish; return true;
                case L.Sin: op = FusedOp.Sin; return true;
                case L.Cos: op = FusedOp.Cos; return true;
                case L.Floor: op = FusedOp.Floor; return true;
                case L.Ceil: op = FusedOp.Ceil; return true;
                case L.Round: op = FusedOp.Round; return true;
                case L.Sign: op = FusedOp.Sign; return true;
                case L.ScalarMad l when l.dataType == DataType.Float: op = FusedOp.ScalarMad; p0 = l.sFloat; p1 = l.bFloat; return true;
                case L.HardTanh l: op = FusedOp.HardTanh; p0 = l.minVal; p1 = l.maxVal; return true;
                case L.Clip: op = FusedOp.Clip; return true;
                default: op = default; return false;
            }
        }

        /// <summary>
        /// Reads a kernel key back: the program of its text and its modes. The Editor code generator reads the keys
        /// that a run looked up and did not find.
        /// </summary>
        public static FusedProgram Parse(string key, out string modes) {
            var parts = key.Split('|');
            if (parts.Length != 8 || parts[0] != Version) {
                throw new FormatException($"Not a fused kernel key of version {Version}: {key}");
            }
            int inputCount = int.Parse(parts[1], CultureInfo.InvariantCulture);
            var guards = new List<int>();
            if (parts[2].Length > 0) {
                foreach (var g in parts[2].Split(',')) {
                    int guard = 0;
                    if (g != "-") {
                        foreach (var term in g.Split('&')) {
                            var qb = term.Split('.');
                            guard = WithGuard(guard, int.Parse(qb[0], CultureInfo.InvariantCulture), int.Parse(qb[1], CultureInfo.InvariantCulture));
                        }
                    }
                    guards.Add(guard);
                }
            }
            var instructions = new List<FusedInstruction>();
            if (parts[3].Length > 0) {
                foreach (var text in parts[3].Split(';')) {
                    var f = text.Split(' ');
                    var op = (FusedOp)Enum.Parse(typeof(FusedOp), f[0]);
                    int arity = new FusedInstruction(op).Arity;
                    var operands = new int[3] { -1, -1, -1 };
                    for (int o = 0; o < arity; o++) {
                        operands[o] = int.Parse(f[1 + o], CultureInfo.InvariantCulture);
                    }
                    float p0 = 0, p1 = 0;
                    if (HasParameters(op)) {
                        p0 = FromHex(f[1 + arity]);
                        p1 = FromHex(f[2 + arity]);
                    }
                    instructions.Add(new FusedInstruction(op, operands[0], operands[1], operands[2], p0, p1));
                }
            }
            var row = default(FusedRow);
            if (parts[4] != "-") {
                var f = parts[4].Split(' ');
                row = new FusedRow((FusedReduction)Enum.Parse(typeof(FusedReduction), f[0]), int.Parse(f[1], CultureInfo.InvariantCulture),
                    int.Parse(f[2], CultureInfo.InvariantCulture), int.Parse(f[3], CultureInfo.InvariantCulture), FromHex(f[4]));
            }
            var outputs = parts[5].Split(',').Select(o => int.Parse(o, CultureInfo.InvariantCulture)).ToList();
            int lookupCount = 0;
            var terms = new List<(int, int)>();
            if (parts[6] != "-") {
                var lt = parts[6].Split(':');
                lookupCount = int.Parse(lt[0], CultureInfo.InvariantCulture);
                foreach (var term in lt[1].Split(',')) {
                    var ml = term.Split('.');
                    terms.Add((int.Parse(ml[0], CultureInfo.InvariantCulture), int.Parse(ml[1], CultureInfo.InvariantCulture)));
                }
            }
            modes = parts[7];
            var program = new FusedProgram(inputCount, guards, instructions, outputs, row, lookupCount, terms);
            if (program.Key(modes) != key) {
                throw new FormatException($"The key does not read back the same: {key}");
            }
            return program;
        }

        private static float FromHex(string hex) => BitConverter.Int32BitsToSingle(int.Parse(hex, NumberStyles.HexNumber, CultureInfo.InvariantCulture));

        /// <summary>A 64-bit FNV-1a hash of <paramref name="key"/> in hexadecimal: the same in every process.</summary>
        public static string Hash(string key) {
            ulong h = 14695981039346656037UL;
            foreach (byte b in Encoding.UTF8.GetBytes(key)) {
                h ^= b;
                h *= 1099511628211UL;
            }
            return h.ToString("x16", CultureInfo.InvariantCulture);
        }
    }
}
