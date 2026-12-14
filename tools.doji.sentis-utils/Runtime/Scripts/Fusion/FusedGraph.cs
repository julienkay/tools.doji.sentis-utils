using System;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;
using L = Unity.InferenceEngine.Layers;

namespace Doji.AI.Fusion {

    /// <summary>
    /// One tensor of a fused group as one register sees it: the tensor and the layer through which its reader reaches
    /// it. The same tensor reached through different layout layers is a different node, because it is read at
    /// different positions.
    /// </summary>
    internal sealed class FusedNode {

        /// <summary>The tensor.</summary>
        public int Tensor;

        /// <summary>The node of the tensor that <see cref="Step"/> writes; -1 for a sink of the group.</summary>
        public int Parent;

        /// <summary>The layer that reads <see cref="Tensor"/> and writes the parent's tensor; null for a sink.</summary>
        public Layer Step;

        /// <summary>The input slot of <see cref="Step"/> that reads <see cref="Tensor"/>.</summary>
        public int Slot;

        /// <summary>For the data input of a Gather: the lookup it makes; otherwise -1.</summary>
        public int Lookup = -1;
    }

    /// <summary>
    /// How each register of a <see cref="FusedProgram"/> reaches its tensor from the output of the group: a tree of
    /// <see cref="FusedNode"/> from the sinks down to the reads. <c>FusedIndexing</c> walks it at run time to turn the
    /// layout layers into the offsets of each read.
    /// </summary>
    internal sealed class FusedGraph {

        /// <summary>The nodes, each after its parent.</summary>
        public FusedNode[] Nodes;

        /// <summary>The node of each read register.</summary>
        public int[] ReadNodes;

        /// <summary>The node of each output, in the order of the program's outputs.</summary>
        public int[] OutputNodes;

        /// <summary>The node of the output of each Concat instruction, in the order of the Concat instructions.</summary>
        public int[] ConcatNodes;

        /// <summary>The Concat layer of each Concat instruction.</summary>
        public L.Concat[] ConcatLayers;

        /// <summary>
        /// The nodes of the sinks: the outputs that no layer of the group reads. With a closing reduction, the first
        /// sink is the reduction's input, whose shape is the index space of the kernel.
        /// </summary>
        public int[] Sinks;

        /// <summary>The closing reduction layer of the group, or null.</summary>
        public Layer Reduction;

        /// <summary>The indices tensor (the table) of each lookup.</summary>
        public int[] LookupTables = Array.Empty<int>();

        /// <summary>
        /// The nodes where the epilogue reads the result of the closing normalization. Its value there is the value at
        /// the same position of the row, so their maps must be the identity of the index space.
        /// </summary>
        public int[] RowValueNodes = Array.Empty<int>();

        /// <summary>
        /// Builds the program of a group and its graph. The program starts from the sinks and follows each data
        /// input: an elementwise layer becomes an instruction, a layout layer becomes a step of the path to its input,
        /// and a tensor the group does not compute becomes a read, or a <see cref="FusedOp.Const"/> for a scalar
        /// constant.
        /// </summary>
        /// <param name="layers">The layers of the group, in the order of the model.</param>
        /// <param name="outputs">The tensors the group writes.</param>
        /// <param name="scalarConstant">The value of a scalar float constant, or null.</param>
        /// <param name="reduction">The closing reduction of the group, or null. Its input is the first sink; its scale
        /// and bias are read at the position of each value along the row.</param>
        /// <exception cref="NotSupportedException">The group needs what the kernels cannot do: more than
        /// <see cref="FusedProgram.MaxConcats"/> Concats, an output inside a Concat input, a reduction the kernels do not
        /// have, or a layer after the reduction.</exception>
        public static FusedProgram Build(IReadOnlyList<Layer> layers, IReadOnlyList<int> outputs, Func<int, float?> scalarConstant, out FusedGraph graph,
            Layer reduction = null) {
            var b = new Builder(layers, scalarConstant, reduction);
            var program = b.Run(outputs);
            graph = b.Graph;
            return program;
        }

        private sealed class Builder {

            private const int InstructionBase = 1 << 24;

            private readonly Dictionary<int, Layer> _producer = new();
            private readonly HashSet<int> _readInGroup = new();
            private readonly Func<int, float?> _scalarConstant;
            private readonly List<FusedNode> _nodes = new();
            private readonly List<int> _readNodes = new();
            private readonly List<int> _guards = new();
            private readonly List<FusedInstruction> _instructions = new();
            private readonly Dictionary<int, int> _concatNodes = new();
            private readonly Dictionary<int, L.Concat> _concatLayers = new();
            private readonly Dictionary<int, int> _concatInstructions = new();
            private readonly Dictionary<string, int> _memo = new();
            private readonly Dictionary<int, int> _constants = new();
            private readonly Dictionary<int, (int register, int node, int guard)> _first = new();
            private readonly Layer _reduction;
            private readonly List<int> _rowValueNodes = new();
            private readonly List<int> _lookupTables = new();
            private int _rowValue = -1;
            private int _concats;

            public FusedGraph Graph { get; private set; }

            public Builder(IReadOnlyList<Layer> layers, Func<int, float?> scalarConstant, Layer reduction) {
                _scalarConstant = scalarConstant;
                _reduction = reduction;
                foreach (var layer in layers) {
                    foreach (int t in layer.outputs) {
                        if (t >= 0) {
                            _producer[t] = layer;
                        }
                    }
                    for (int slot = 0; slot < layer.inputs.Length; slot++) {
                        if (layer.inputs[slot] >= 0 && !layer.IsInputCPURead(slot)) {
                            _readInGroup.Add(layer.inputs[slot]);
                        }
                    }
                }
            }

            public FusedProgram Run(IReadOnlyList<int> outputs) {
                var sinks = new List<int>();
                var row = default(FusedRow);
                int reductionOutput = -1;
                if (_reduction != null) {
                    if (!FusedProgram.TryGetReduction(_reduction, out var kind, out float epsilon)) {
                        throw new NotSupportedException($"No fused kernel for the reduction {_reduction.GetType().Name}.");
                    }
                    reductionOutput = _reduction.outputs[0];
                    if (_readInGroup.Contains(reductionOutput) && !OpClasses.IsRowNormalization(_reduction)) {
                        throw new NotSupportedException("A layer of the group reads the reduction.");
                    }
                    int root = _nodes.Count;
                    sinks.Add(root);
                    int input = Visit(_reduction.inputs[0], -1, null, 0, "", 0);
                    int scale = -1, bias = -1;
                    if (kind is FusedReduction.RMSNorm or FusedReduction.LayerNorm or FusedReduction.InstanceNorm) {
                        scale = Visit(_reduction.inputs[1], root, _reduction, 1, "", 0);
                    }
                    if (kind is FusedReduction.LayerNorm or FusedReduction.InstanceNorm) {
                        bias = Visit(_reduction.inputs[2], root, _reduction, 2, "", 0);
                    }
                    row = new FusedRow(kind, input, scale, bias, epsilon);
                    // An epilogue: the layers that read the normalized values run in the last pass, after this
                    // instruction.
                    if (_readInGroup.Contains(reductionOutput)) {
                        _rowValue = Emit(new FusedInstruction(FusedOp.RowValue));
                    }
                }
                foreach (int t in outputs) {
                    if (!_readInGroup.Contains(t) && t != reductionOutput) {
                        sinks.Add(_nodes.Count);
                        Visit(t, -1, null, 0, "", 0);
                    }
                }
                if (sinks.Count == 0) {
                    throw new NotSupportedException("The group has no sink.");
                }
                // An output that the group reached first at gathered positions (a value that a Gather of the group
                // reads, such as the input of a blur's taps) is written at its own positions: compute it once more
                // there, as one more sink.
                foreach (int t in outputs) {
                    if (t != reductionOutput && _first.TryGetValue(t, out var first) && first.guard == 0 && Gathered(first.node) &&
                        !_memo.ContainsKey(t + "@")) {
                        int node = _nodes.Count;
                        sinks.Add(node);
                        int register = Visit(t, -1, null, 0, "", 0);
                        _first[t] = (register, node, 0);
                    }
                }
                var outputNodes = new List<int>();
                var outputRegisters = new List<int>();
                foreach (int t in outputs) {
                    if (t == reductionOutput && _rowValue < 0) {
                        outputNodes.Add(-1);
                        outputRegisters.Add(int.MaxValue);
                        continue;
                    }
                    var (register, node, guard) = _first[t];
                    if (guard != 0) {
                        throw new NotSupportedException("An output of the group is inside a Concat input.");
                    }
                    outputNodes.Add(node);
                    outputRegisters.Add(Final(register));
                }
                var instructions = _instructions.Select(i => i.WithOperands(Final(i.A), Final(i.B), Final(i.C))).ToList();
                // Concats are numbered as they are reached, outer first, but a kernel numbers them in the order of their
                // instructions, where an inner Concat comes first: number the guards and nodes as the kernel does.
                var byInstruction = Enumerable.Range(0, _concats).OrderBy(q => _concatInstructions[q]).ToArray();
                var renumber = new int[_concats];
                for (int n = 0; n < _concats; n++) {
                    renumber[byInstruction[n]] = n;
                }
                int Renumber(int guard) {
                    int result = 0;
                    for (int q = 0; q < _concats; q++) {
                        int b = FusedProgram.GuardBranch(guard, q);
                        if (b >= 0) {
                            result = FusedProgram.WithGuard(result, renumber[q], b);
                        }
                    }
                    return result;
                }
                int reductionRegister = _readNodes.Count + instructions.Count;
                for (int j = 0; j < outputRegisters.Count; j++) {
                    if (outputRegisters[j] == int.MaxValue) {
                        outputRegisters[j] = reductionRegister;
                    }
                }
                if (_reduction != null) {
                    row = new FusedRow(row.Kind, Final(row.Input), Final(row.Scale), Final(row.Bias), row.Epsilon);
                }
                Graph = new FusedGraph {
                    Nodes = _nodes.ToArray(),
                    ReadNodes = _readNodes.ToArray(),
                    OutputNodes = outputNodes.ToArray(),
                    ConcatNodes = byInstruction.Select(q => _concatNodes[q]).ToArray(),
                    ConcatLayers = byInstruction.Select(q => _concatLayers[q]).ToArray(),
                    Sinks = sinks.ToArray(),
                    Reduction = _reduction,
                    RowValueNodes = _rowValueNodes.ToArray(),
                    LookupTables = _lookupTables.ToArray(),
                };
                // The lookups on the path of each read, from the read up.
                var terms = new List<(int read, int lookup)>();
                for (int m = 0; m < _readNodes.Count; m++) {
                    for (int n = _readNodes[m]; n >= 0; n = _nodes[n].Parent) {
                        if (_nodes[n].Lookup >= 0) {
                            terms.Add((m, _nodes[n].Lookup));
                        }
                    }
                }
                if (terms.Count > FusedProgram.MaxTerms) {
                    throw new NotSupportedException($"More than {FusedProgram.MaxTerms} lookup terms in one group.");
                }
                return new FusedProgram(_readNodes.Count, _guards.Select(Renumber).ToArray(), instructions, outputRegisters, row, _lookupTables.Count, terms);
            }

            /// <summary>Whether a Gather is on the path from a sink to <paramref name="node"/>.</summary>
            private bool Gathered(int node) {
                for (int n = node; n >= 0; n = _nodes[n].Parent) {
                    if (_nodes[n].Lookup >= 0) {
                        return true;
                    }
                }
                return false;
            }

            /// <summary>Reads are registers 0 to R - 1; instructions follow.</summary>
            private int Final(int register) => register < 0 ? -1 : register >= InstructionBase ? _readNodes.Count + register - InstructionBase : register;

            private int Emit(FusedInstruction ins) {
                _instructions.Add(ins);
                return InstructionBase + _instructions.Count - 1;
            }

            private int Const(float value) => Emit(new FusedInstruction(FusedOp.Const, p0: value));

            /// <summary>The register of <paramref name="tensor"/> as reached by <paramref name="path"/>.</summary>
            /// <param name="path">The layout layers between the sink and the tensor, by the tensors they write.</param>
            /// <param name="guard">The Concat inputs the tensor is in (<see cref="FusedProgram.Guards"/>), or 0.</param>
            private int Visit(int tensor, int parent, Layer step, int slot, string path, int guard) {
                string key = tensor + "@" + path;
                if (_memo.TryGetValue(key, out int known)) {
                    return known;
                }
                int node = _nodes.Count;
                _nodes.Add(new FusedNode { Tensor = tensor, Parent = parent, Step = step, Slot = slot });
                int register;
                if (!_producer.TryGetValue(tensor, out var layer)) {
                    if (_scalarConstant(tensor) is { } value) {
                        if (!_constants.TryGetValue(tensor, out register)) {
                            register = _constants[tensor] = Const(value);
                        }
                    } else {
                        register = _readNodes.Count;
                        _readNodes.Add(node);
                        _guards.Add(guard);
                    }
                } else if (FusedProgram.TryGetOp(layer, out var op, out float p0, out float p1)) {
                    int a = Visit(layer.inputs[0], node, layer, 0, path, guard);
                    int b = -1, c = -1;
                    if (op == FusedOp.Clip) {
                        b = layer.inputs.Length > 1 && layer.inputs[1] >= 0 ? Visit(layer.inputs[1], node, layer, 1, path, guard) : Const(float.NegativeInfinity);
                        c = layer.inputs.Length > 2 && layer.inputs[2] >= 0 ? Visit(layer.inputs[2], node, layer, 2, path, guard) : Const(float.PositiveInfinity);
                    } else if (new FusedInstruction(op).Arity == 2) {
                        b = Visit(layer.inputs[1], node, layer, 1, path, guard);
                    }
                    register = Emit(new FusedInstruction(op, a, b, c, p0, p1));
                } else if (layer == _reduction) {
                    if (_rowValue < 0 || guard != 0) {
                        throw new NotSupportedException("A layer of the group reads the reduction.");
                    }
                    register = _rowValue;
                    _rowValueNodes.Add(node);
                } else if (layer is L.Concat) {
                    if (_concats == FusedProgram.MaxConcats) {
                        throw new NotSupportedException($"More than {FusedProgram.MaxConcats} Concats in one group.");
                    }
                    int q = _concats++;
                    _concatNodes[q] = node;
                    _concatLayers[q] = (L.Concat)layer;
                    var branches = new int[3] { -1, -1, -1 };
                    for (int i = 0; i < layer.inputs.Length; i++) {
                        branches[i] = Visit(layer.inputs[i], node, layer, i, $"{path}/{tensor}:{i}", FusedProgram.WithGuard(guard, q, i));
                    }
                    var concatOp = layer.inputs.Length == 2 ? FusedOp.Concat2 : FusedOp.Concat3;
                    register = Emit(new FusedInstruction(concatOp, branches[0], branches[1], branches[2]));
                    _concatInstructions[q] = _instructions.Count - 1;
                } else if (layer is L.Gather) {
                    // A lookup: the data input is read at the positions the indices give.
                    if (_lookupTables.Count == FusedProgram.MaxLookups) {
                        throw new NotSupportedException($"More than {FusedProgram.MaxLookups} Gathers in one group.");
                    }
                    int child = _nodes.Count;
                    int lookup = _lookupTables.Count;
                    _lookupTables.Add(layer.inputs[1]);
                    register = Visit(layer.inputs[0], node, layer, 0, $"{path}/{tensor}", guard);
                    if (child >= _nodes.Count || _nodes[child].Step != layer) {
                        throw new NotSupportedException("A Gather input reached twice.");
                    }
                    _nodes[child].Lookup = lookup;
                } else {
                    register = Visit(layer.inputs[0], node, layer, 0, $"{path}/{tensor}", guard);
                }
                _memo[key] = register;
                if (!_first.TryGetValue(tensor, out var first) || first.guard != 0 && guard == 0) {
                    _first[tensor] = (register, node, guard);
                }
                return register;
            }
        }
    }
}
