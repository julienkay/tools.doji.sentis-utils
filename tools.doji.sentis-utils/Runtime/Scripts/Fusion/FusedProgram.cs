using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using Unity.InferenceEngine;
using L = Unity.InferenceEngine.Layers;

namespace Doji.AI.Fusion {

    /// <summary>The operations of a fused elementwise kernel. Each one matches one Inference Engine layer on floats.</summary>
    internal enum FusedOp : byte {
        /// <summary>A constant value, <see cref="FusedInstruction.P0"/>: a scalar constant of the model.</summary>
        Const,
        Add, Sub, Mul, Div, Pow, Min, Max,
        Neg, Abs, Square, Sqrt, Rsqrt, Exp, Log, Reciprocal,
        Relu, Relu6, LeakyRelu, Elu, Selu, Celu, Sigmoid, Tanh, Swish, Gelu, GeluFast, Erf, Softplus, Softsign,
        HardSigmoid, HardSwish, Mish, Sin, Cos, Floor, Ceil, Round, Sign,
        /// <summary>P0 * a + P1.</summary>
        ScalarMad,
        /// <summary>min(P1, max(a, P0)).</summary>
        HardTanh,
        /// <summary>min(max(a, b), c), as Clip with a min and a max tensor.</summary>
        Clip,
    }

    /// <summary>
    /// One operation of a <see cref="FusedProgram"/>. Its operands are registers: the bound inputs first, then the
    /// result of each instruction before it.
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
            FusedOp.Const => 0,
            FusedOp.Add or FusedOp.Sub or FusedOp.Mul or FusedOp.Div or FusedOp.Pow or FusedOp.Min or FusedOp.Max => 2,
            FusedOp.Clip => 3,
            _ => 1,
        };

        /// <summary>The register of operand <paramref name="k"/>.</summary>
        public int Operand(int k) => k switch { 0 => A, 1 => B, _ => C };
    }

    /// <summary>
    /// The computation of a group of elementwise layers as a list of instructions, with a canonical text that the
    /// Editor code generator and the load-time rewrite compute the same way. The text is the kernel key without the
    /// input modes.
    /// </summary>
    internal sealed class FusedProgram {

        /// <summary>The version of the text format. Change it when the meaning of an instruction changes.</summary>
        public const string Version = "e1";

        /// <summary>The number of inputs that a kernel binds as buffers: registers 0 to InputCount - 1.</summary>
        public int InputCount { get; }

        /// <summary>The instructions. Instruction k writes register InputCount + k.</summary>
        public IReadOnlyList<FusedInstruction> Instructions { get; }

        /// <summary>The register of each output, in the order of the fused layer's outputs.</summary>
        public IReadOnlyList<int> Outputs { get; }

        /// <summary>The canonical text: the version, the instructions and the outputs.</summary>
        public string Text { get; }

        public FusedProgram(int inputCount, IReadOnlyList<FusedInstruction> instructions, IReadOnlyList<int> outputs) {
            InputCount = inputCount;
            Instructions = instructions;
            Outputs = outputs;
            Text = BuildText();
        }

        public int RegisterCount => InputCount + Instructions.Count;

        private string BuildText() {
            var sb = new StringBuilder();
            sb.Append(Version).Append('|').Append(InputCount).Append('|');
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
            for (int k = 0; k < Outputs.Count; k++) {
                if (k > 0) {
                    sb.Append(',');
                }
                sb.Append(Outputs[k]);
            }
            return sb.ToString();
        }

        /// <summary>Whether <paramref name="op"/> uses <see cref="FusedInstruction.P0"/> and <see cref="FusedInstruction.P1"/>.</summary>
        public static bool HasParameters(FusedOp op) => op is FusedOp.Const or FusedOp.LeakyRelu or FusedOp.Elu or FusedOp.Selu or
            FusedOp.Celu or FusedOp.Swish or FusedOp.HardSigmoid or FusedOp.ScalarMad or FusedOp.HardTanh;

        /// <summary>The bits of <paramref name="value"/> in hexadecimal, so the text keeps the exact value.</summary>
        public static string Hex(float value) => BitConverter.SingleToInt32Bits(value).ToString("x8", CultureInfo.InvariantCulture);

        /// <summary>The key of a kernel: the program text and one mode letter per bound input.</summary>
        public string Key(string modes) => Text + "|" + modes;

        /// <summary>
        /// Whether <paramref name="layer"/> can be an instruction: a layer type of <see cref="FusedOp"/> on floats, with
        /// its data inputs and outputs float.
        /// </summary>
        public static bool Supports(Layer layer, TensorSizes sizes) {
            if (!TryGetOp(layer, out _, out _, out _)) {
                return false;
            }
            for (int slot = 0; slot < layer.inputs.Length; slot++) {
                int t = layer.inputs[slot];
                if (t >= 0 && (layer.IsInputCPURead(slot) || sizes.DataTypeOf(t) != DataType.Float)) {
                    return false;
                }
            }
            foreach (int t in layer.outputs) {
                if (t >= 0 && sizes.DataTypeOf(t) != DataType.Float) {
                    return false;
                }
            }
            return layer.outputs.Length == 1;
        }

        /// <summary>The operation of <paramref name="layer"/> and its parameters.</summary>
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
        /// Builds the program of a group. <paramref name="inputs"/> are the tensors the group reads, in order; a scalar
        /// float constant among them becomes a <see cref="FusedOp.Const"/> instruction, the others are bound inputs.
        /// </summary>
        /// <param name="bound">The tensors that the kernel binds, in register order.</param>
        public static FusedProgram Build(IReadOnlyList<Layer> layers, IReadOnlyList<int> inputs, IReadOnlyList<int> outputs,
            Func<int, float?> scalarConstant, out List<int> bound) {
            var boundList = new List<int>();
            bound = boundList;
            var constants = new Dictionary<int, float>();
            foreach (int t in inputs) {
                if (scalarConstant(t) is { } value) {
                    constants[t] = value;
                } else {
                    bound.Add(t);
                }
            }
            var register = new Dictionary<int, int>();
            for (int k = 0; k < bound.Count; k++) {
                register[bound[k]] = k;
            }
            var instructions = new List<FusedInstruction>();
            int Emit(FusedInstruction ins) {
                instructions.Add(ins);
                return boundList.Count + instructions.Count - 1;
            }
            int Operand(int tensor, float absent) {
                if (tensor < 0) {
                    return Emit(new FusedInstruction(FusedOp.Const, p0: absent));
                }
                if (register.TryGetValue(tensor, out int r)) {
                    return r;
                }
                if (constants.TryGetValue(tensor, out float value)) {
                    return register[tensor] = Emit(new FusedInstruction(FusedOp.Const, p0: value));
                }
                throw new InvalidOperationException($"Tensor {tensor} is read before the group computes it.");
            }
            foreach (var layer in layers) {
                if (!TryGetOp(layer, out var op, out float p0, out float p1)) {
                    throw new NotSupportedException($"{layer.opName} cannot be fused.");
                }
                int a = Operand(layer.inputs[0], 0);
                int b = -1, c = -1;
                if (op == FusedOp.Clip) {
                    b = Operand(layer.inputs.Length > 1 ? layer.inputs[1] : -1, float.NegativeInfinity);
                    c = Operand(layer.inputs.Length > 2 ? layer.inputs[2] : -1, float.PositiveInfinity);
                } else if (new FusedInstruction(op).Arity == 2) {
                    b = Operand(layer.inputs[1], 0);
                }
                register[layer.outputs[0]] = Emit(new FusedInstruction(op, a, b, c, p0, p1));
            }
            var outputRegisters = new List<int>();
            foreach (int t in outputs) {
                outputRegisters.Add(register[t]);
            }
            return new FusedProgram(bound.Count, instructions, outputRegisters);
        }

        /// <summary>
        /// Reads a kernel key back: the program of its text and its input modes. The Editor code generator reads the
        /// keys that a run looked up and did not find.
        /// </summary>
        public static FusedProgram Parse(string key, out string modes) {
            var parts = key.Split('|');
            if (parts.Length != 5 || parts[0] != Version) {
                throw new FormatException($"Not a fused kernel key of version {Version}: {key}");
            }
            int inputCount = int.Parse(parts[1], CultureInfo.InvariantCulture);
            var instructions = new List<FusedInstruction>();
            foreach (var text in parts[2].Split(';')) {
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
            var outputs = parts[3].Split(',').Select(o => int.Parse(o, CultureInfo.InvariantCulture)).ToList();
            modes = parts[4];
            var program = new FusedProgram(inputCount, instructions, outputs);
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
