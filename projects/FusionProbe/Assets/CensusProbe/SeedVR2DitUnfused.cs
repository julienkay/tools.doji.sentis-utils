using System;
using System.Collections.Generic;
using System.Linq;
using Doji.Gguf;
using Unity.Collections;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Crisp {

    /// <summary>
    /// The NaDiT transformer of SeedVR2-7B (ByteDance Seed) from a GGUF file, for one image (one frame) at a latent
    /// size fixed when the graph is built. The reference is <c>src/models/dit_7b</c> of the ComfyUI port
    /// numz/ComfyUI-SeedVR2_VideoUpscaler. See <c>internal-docs/seedvr2-port.md</c>.
    /// </summary>
    /// <remarks>
    /// Inputs: <c>vid</c> (latent height * latent width, 33), the noise, the condition latent and the mask per latent
    /// pixel, channels last; <c>txt</c> (text tokens, 5120), the prompt embedding. Output: <c>out</c>
    /// (latent height * latent width, 16), the predicted velocity. The timestep is fixed at 1000 (one step).
    /// </remarks>
    internal static class SeedVR2DitUnfused {

        public const int InChannels = 33;
        public const int OutChannels = 16;
        public const int TextChannels = 5120;
        public const float Timestep = 1000f;

        private const int Dim = 3072;
        private const int Heads = 24;
        private const int HeadDim = 128;
        private const int Patch = 2;
        private const int SinusoidalDim = 256;
        private const float Eps = 1e-5f;
        // window = (4, 3, 3) of configs_7b/main.yaml: windows per axis (t, h, w) at 720p.
        private const int WindowsH = 3, WindowsW = 3;
        // 10 frequencies per axis: rotary_embedding_torch with dim 128 / 2 / 3 = 21.
        private const int RopeFrequencies = 10;

        /// <summary>
        /// Runs the vid MLP in parts of this many tokens, so its hidden layer (tokens x 12288) never exists whole.
        /// 0 runs it in one part. At 2048 x 2048 (16384 tokens), parts of 4096 lowered the GPU peak of the transformer
        /// from 10.1 to 7.4 GB above idle, at the same speed.
        /// </summary>
        internal static int MlpChunkTokens = 4096;

        /// <summary>The number of transformer blocks in <paramref name="file"/>.</summary>
        public static int BlockCount(GgufFile file) {
            int count = 0;
            while (file.ContainsTensor($"blocks.{count}.attn.proj_qkv.vid.weight")) {
                count++;
            }
            return count;
        }

        /// <summary>
        /// Builds the transformer for a latent of <paramref name="latentHeight"/> x <paramref name="latentWidth"/>
        /// (even sizes). With <paramref name="blocks"/> less than all, the graph stops after that many blocks.
        /// With <paramref name="debugOutputs"/>, it also outputs <c>txt_in</c>, <c>vid_in</c>, <c>emb</c> and
        /// <c>block{i}_vid</c>, <c>block{i}_txt</c> of each block, as <c>tools/seedvr2/reference_dumps.py</c> records them.
        /// </summary>
        public static ModelFile Build(GgufFile file, int latentHeight, int latentWidth, int blocks = -1, bool debugOutputs = false) {
            if (latentHeight % Patch != 0 || latentWidth % Patch != 0) {
                throw new ArgumentException($"The latent size {latentHeight} x {latentWidth} must be even.");
            }
            if (!file.ContainsTensor("vid_in.proj.weight") || !file.ContainsTensor("blocks.0.attn.proj_qkv.vid.weight")) {
                throw new ArgumentException($"{file.Path} does not hold a SeedVR2 NaDiT transformer.");
            }
            int total = BlockCount(file);
            if (blocks < 0 || blocks > total) {
                blocks = total;
            }
            int h = latentHeight / Patch, w = latentWidth / Patch;

            var graph = new FunctionalGraph();
            var weights = new GgufGraphWeights(file, graph);
            var vid = graph.AddInput<float>(new TensorShape(latentHeight * latentWidth, InChannels), "vid");
            var txt = graph.AddInput<float>(new DynamicTensorShape(-1, TextChannels), "txt");

            txt = weights.Linear(txt, "txt_in");
            // "(H h) (W w) c -> H W (h w c)"
            vid = vid.Reshape(new[] { h, Patch, w, Patch * InChannels }).Transpose(1, 2).Reshape(new[] { h * w, Patch * Patch * InChannels });
            vid = weights.Linear(vid, "vid_in.proj");
            var emb = TimeEmbedding(weights);
            if (debugOutputs) {
                graph.AddOutput(txt, "txt_in");
                graph.AddOutput(vid, "vid_in");
                graph.AddOutput(emb, "emb");
            }

            // emb (d l g): 2 layers (attn, mlp) of 3 (shift, scale, gate) per channel. Row l * 3 + g of (6, Dim).
            var modulation = emb.Reshape(new[] { Dim, 6 }).Transpose(0, 1);
            var mod = Enumerable.Range(0, 6).Select(i => modulation[i..(i + 1), ..]).ToArray();

            var ropeFrequencies = ReadVector(file, "blocks.0.attn.rope.rope.freqs");
            var ones = F.Constant(new Tensor<float>(new TensorShape(Dim), Enumerable.Repeat(1f, Dim).ToArray()));
            var zeros = F.Constant(new Tensor<float>(new TensorShape(Dim), new float[Dim]));
            var ropeCache = new Dictionary<(int, int), (FunctionalTensor, FunctionalTensor)>();

            // The modulation of sublayer layer (0 attention, 1 MLP) of block b: shift, scale or gate (0, 1, 2), (Dim).
            FunctionalTensor Mod(int b, string stream, int layer, int part) {
                string name = $"blocks.{b}.ada.{stream}.{(layer == 0 ? "attn" : "mlp")}_{(part == 0 ? "shift" : part == 1 ? "scale" : "gate")}";
                return (mod[layer * 3 + part] + weights.Weight(name)).Reshape(new[] { Dim });
            }
            // After the last block, the norm of the fused layer is not used.
            FunctionalTensor NextScale(int b, string stream) => b + 1 < blocks ? Mod(b + 1, stream, 0, 1) : ones;
            FunctionalTensor NextShift(int b, string stream) => b + 1 < blocks ? Mod(b + 1, stream, 0, 0) : zeros;
            // The residual addition of each sublayer and the modulated norm of the next one are one layer
            // (Fused.GatedAddRMSNorm): residual + gate * (output + bias), then RMSNorm * scale + shift.
            var vidNorm = F.RMSNorm(vid, Mod(0, "vid", 0, 1), Eps) + Mod(0, "vid", 0, 0);
            var txtNorm = F.RMSNorm(txt, Mod(0, "txt", 0, 1), Eps) + Mod(0, "txt", 0, 0);

            for (int b = 0; b < blocks; b++) {
                string p = $"blocks.{b}.";
                bool shifted = b % 2 == 1;
                var (rows, columns) = shifted ? ShiftedWindows(h, w) : Windows(h, w);

                int bb = b;
                (FunctionalTensor, FunctionalTensor) Residual(FunctionalTensor output, FunctionalTensor residual, string stream, int layer,
                    string bias, FunctionalTensor scale, FunctionalTensor shift) {
                    var gate = Mod(bb, stream, layer, 2);
                    var sum = residual + gate * (output + weights.Weight(bias));
                    return (sum, F.RMSNorm(sum, scale, Eps) + shift);
                }

                var (vidAttn, txtAttn) = Attention(weights, p, vidNorm, txtNorm, h, w, rows, columns, ropeFrequencies, ropeCache);
                (vid, vidNorm) = Residual(weights.MatMul(vidAttn, p + "attn.proj_out.vid.weight"), vid, "vid", 0, p + "attn.proj_out.vid.bias",
                    Mod(b, "vid", 1, 1), Mod(b, "vid", 1, 0));
                (txt, txtNorm) = Residual(weights.MatMul(txtAttn, p + "attn.proj_out.txt.weight"), txt, "txt", 0, p + "attn.proj_out.txt.bias",
                    Mod(b, "txt", 1, 1), Mod(b, "txt", 1, 0));
                (vid, vidNorm) = Residual(ChunkedMlp(weights, vidNorm, p + "mlp.vid", h * w), vid, "vid", 1, p + "mlp.vid.proj_out.bias",
                    NextScale(b, "vid"), NextShift(b, "vid"));
                (txt, txtNorm) = Residual(Mlp(weights, txtNorm, p + "mlp.txt"), txt, "txt", 1, p + "mlp.txt.proj_out.bias",
                    NextScale(b, "txt"), NextShift(b, "txt"));
                if (debugOutputs) {
                    graph.AddOutput(vid, $"block{b}_vid");
                    graph.AddOutput(txt, $"block{b}_txt");
                }
            }

            if (blocks == total) {
                // "H W (h w c) -> (H h) (W w) c"
                var output = weights.Linear(vid, "vid_out.proj");
                output = output.Reshape(new[] { h, w, Patch, Patch * OutChannels }).Transpose(1, 2).Reshape(new[] { latentHeight * latentWidth, OutChannels });
                graph.AddOutput(output, "out");
            }
            return weights.Compile();
        }

        /// <summary>
        /// The windows of <c>make_720Pwindows_bysize</c> for a token grid of <paramref name="h"/> x <paramref name="w"/>
        /// (one frame): the row ranges and the column ranges. Each window is a row range with a column range.
        /// </summary>
        internal static (List<(int, int)>, List<(int, int)>) Windows(int h, int w) {
            var (wh, ww) = WindowSize(h, w);
            return (Ranges(h, wh, false), Ranges(w, ww, false));
        }

        /// <summary>The shifted windows of <c>make_shifted_720Pwindows_bysize</c>, as <see cref="Windows"/>.</summary>
        internal static (List<(int, int)>, List<(int, int)>) ShiftedWindows(int h, int w) {
            var (wh, ww) = WindowSize(h, w);
            return (Ranges(h, wh, wh < h), Ranges(w, ww, ww < w));
        }

        private static (int, int) WindowSize(int h, int w) {
            double scale = Math.Sqrt(45.0 * 80.0 / (h * w));
            // Python's round: half to even.
            int resizedH = (int)Math.Round(h * scale, MidpointRounding.ToEven);
            int resizedW = (int)Math.Round(w * scale, MidpointRounding.ToEven);
            return ((resizedH + WindowsH - 1) / WindowsH, (resizedW + WindowsW - 1) / WindowsW);
        }

        private static List<(int, int)> Ranges(int size, int window, bool shift) {
            var ranges = new List<(int, int)>();
            if (!shift) {
                int count = (size + window - 1) / window;
                for (int i = 0; i < count; i++) {
                    int start = i * window, end = Math.Min((i + 1) * window, size);
                    if (end > start) {
                        ranges.Add((start, end));
                    }
                }
                return ranges;
            }
            int shifted = (int)Math.Ceiling((size - 0.5) / window) + 1;
            for (int i = 0; i < shifted; i++) {
                int start = Math.Max((int)((i - 0.5) * window), 0), end = Math.Min((int)((i - 0.5 + 1) * window), size);
                if (end > start) {
                    ranges.Add((start, end));
                }
            }
            return ranges;
        }

        /// <summary>
        /// <c>NaSwinAttention</c>: per window, the window's vid tokens and all txt tokens attend to each other. The vid
        /// outputs go back to their place; the txt outputs are averaged over the windows.
        /// </summary>
        private static (FunctionalTensor, FunctionalTensor) Attention(GgufGraphWeights weights, string p, FunctionalTensor vid, FunctionalTensor txt,
            int h, int w, List<(int, int)> rows, List<(int, int)> columns, float[] ropeFrequencies,
            Dictionary<(int, int), (FunctionalTensor, FunctionalTensor)> ropeCache) {
            var vidQkv = weights.MatMul(vid, p + "attn.proj_qkv.vid.weight");
            var txtQkv = weights.MatMul(txt, p + "attn.proj_qkv.txt.weight");
            // "l (o h d) -> l o h d", o = 3. QK RMSNorm per head.
            FunctionalTensor Part(FunctionalTensor qkv, int o) => qkv[.., (o * Dim)..((o + 1) * Dim)].Reshape(new[] { -1, Heads, HeadDim });
            // (h * w, heads, head size)
            var vq = F.RMSNorm(Part(vidQkv, 0), weights.Weight(p + "attn.norm_q.vid.weight"), Eps);
            var vk = F.RMSNorm(Part(vidQkv, 1), weights.Weight(p + "attn.norm_k.vid.weight"), Eps);
            var vv = Part(vidQkv, 2);
            // (heads, txt tokens, head size)
            var tq = F.RMSNorm(Part(txtQkv, 0), weights.Weight(p + "attn.norm_q.txt.weight"), Eps).Transpose(0, 1);
            var tk = F.RMSNorm(Part(txtQkv, 1), weights.Weight(p + "attn.norm_k.txt.weight"), Eps).Transpose(0, 1);
            var tv = Part(txtQkv, 2).Transpose(0, 1);

            float scale = 1f / MathF.Sqrt(HeadDim);
            return BatchedWindows(vq, vk, vv, tq, tk, tv, h, w, rows, columns, ropeFrequencies, ropeCache, scale);
        }

        /// <summary>
        /// The window attention of <see cref="Attention"/> with one attention call per window size instead of one per
        /// window: the tokens of the windows of one size are gathered into a batch, and the outputs are put back in
        /// place with the inverse order. <paramref name="vq"/>, <paramref name="vk"/> and <paramref name="vv"/> are
        /// (h * w, heads, head size); <paramref name="tq"/>, <paramref name="tk"/> and <paramref name="tv"/> are
        /// (heads, txt tokens, head size). Each window size takes its tokens with one Gather of a (windows, tokens)
        /// index, which gives (windows, tokens, heads, head size) without a Slice or Reshape (each a copy).
        /// </summary>
        private static (FunctionalTensor, FunctionalTensor) BatchedWindows(FunctionalTensor vq, FunctionalTensor vk, FunctionalTensor vv,
            FunctionalTensor tq, FunctionalTensor tk, FunctionalTensor tv, int h, int w, List<(int, int)> rows, List<(int, int)> columns,
            float[] ropeFrequencies, Dictionary<(int, int), (FunctionalTensor, FunctionalTensor)> ropeCache, float scale) {
            // Windows grouped by size, in order of first appearance.
            var groups = new List<((int, int) size, List<(int, int)> origins)>();
            foreach (var (r0, r1) in rows) {
                foreach (var (c0, c1) in columns) {
                    var size = (r1 - r0, c1 - c0);
                    int g = groups.FindIndex(x => x.size == size);
                    if (g < 0) {
                        groups.Add((size, new List<(int, int)>()));
                        g = groups.Count - 1;
                    }
                    groups[g].origins.Add((r0, c0));
                }
            }
            // order[i]: the grid token at position i of the window-major layout.
            var order = new int[h * w];
            var inverse = new int[h * w];
            int position = 0;
            foreach (var ((wh, ww), origins) in groups) {
                foreach (var (r0, c0) in origins) {
                    for (int y = 0; y < wh; y++) {
                        for (int x = 0; x < ww; x++) {
                            order[position] = (r0 + y) * w + c0 + x;
                            inverse[order[position]] = position;
                            position++;
                        }
                    }
                }
            }
            FunctionalTensor txtSum = null;
            var vidParts = new List<FunctionalTensor>();
            int start = 0, windowCount = 0;
            foreach (var ((wh, ww), origins) in groups) {
                int g = origins.Count, n = wh * ww, end = start + g * n;
                windowCount += g;
                if (!ropeCache.TryGetValue((wh, ww), out var rope)) {
                    rope = Rope(wh, ww, ropeFrequencies);
                    ropeCache[(wh, ww)] = rope;
                }
                var index = F.Constant(new Tensor<int>(new TensorShape(g, n), order.AsSpan(start, end - start).ToArray()));
                // (g, n, heads, head size): the tokens of the g windows of this size.
                FunctionalTensor Window(FunctionalTensor x) => x.IndexSelect(0, index);
                // To (g, heads, n, head size), rotated per window: one layer (Attention.ApplyRotaryPosEmb), neighbor
                // pairs as rotate_half of rotary_embedding_torch.
                FunctionalTensor Rotate(FunctionalTensor x) =>
                    TurnPairs(Window(x).Transpose(1, 2), rope.Item1, rope.Item2, n);
                FunctionalTensor Text(FunctionalTensor t) => t.Unsqueeze(0).BroadcastTo(new[] { g, 1, 1, 1 });
                var bq = F.Concat(new[] { Rotate(vq), Text(tq) }, 2);
                var bk = F.Concat(new[] { Rotate(vk), Text(tk) }, 2);
                var bv = F.Concat(new[] { Window(vv).Transpose(1, 2), Text(tv) }, 2);
                // (g, tokens, heads * head size): the kernel writes the merged heads.
                var o = Doji.AI.Attention.ScaledDotProductAttention(bq, bk, bv, null, scale, mergeHeads: true);
                vidParts.Add(o[.., ..n].Reshape(new[] { g * n, Dim }));
                var t = F.ReduceSum(o[.., n..], 0);
                txtSum = txtSum == null ? t : txtSum + t;
                start = end;
            }
            var vidOut = (vidParts.Count == 1 ? vidParts[0] : F.Concat(vidParts.ToArray(), 0)).IndexSelect(0, F.Constant(inverse));
            return (vidOut, txtSum / windowCount);
        }

        /// <summary>
        /// cos and sin of the rotary angles of a window of <paramref name="wh"/> x <paramref name="ww"/> tokens (one
        /// frame), (tokens, 60): <c>get_axial_freqs(1, wh, ww)</c> of rotary_embedding_torch with pixel frequencies.
        /// Positions are <c>linspace(-1, 1, n)</c> per axis; the axes t, h and w take 20 channels each, one frequency
        /// per adjacent pair. The other 68 channels of a head do not rotate. The angles stay float32, as in the
        /// reference: rounding them to bfloat16 made the blocks differ five times more.
        /// </summary>
        private static (FunctionalTensor, FunctionalTensor) Rope(int wh, int ww, float[] frequencies) {
            int n = wh * ww;
            const int rotary = 3 * 2 * RopeFrequencies;
            var cos = new float[n * rotary];
            var sin = new float[n * rotary];
            for (int i = 0; i < wh; i++) {
                for (int j = 0; j < ww; j++) {
                    int token = i * ww + j;
                    float[] positions = { -1f, Linspace(i, wh), Linspace(j, ww) };
                    for (int c = 0; c < rotary; c++) {
                        int axis = c / (2 * RopeFrequencies);
                        int frequency = (c % (2 * RopeFrequencies)) / 2;
                        float angle = positions[axis] * frequencies[frequency];
                        cos[token * rotary + c] = MathF.Cos(angle);
                        sin[token * rotary + c] = MathF.Sin(angle);
                    }
                }
            }
            var shape = new TensorShape(n, rotary);
            return (F.Constant(new Tensor<float>(shape, cos)), F.Constant(new Tensor<float>(shape, sin)));
        }

        // torch.linspace(-1, 1, steps): the first half counts up from start, the second half down from end.
        private static float Linspace(int i, int steps) {
            if (steps == 1) {
                return -1f;
            }
            float step = 2f / (steps - 1);
            return i < steps / 2 ? -1f + step * i : 1f - step * (steps - 1 - i);
        }

        private static FunctionalTensor ChunkedMlp(GgufGraphWeights weights, FunctionalTensor x, string name, int tokens) {
            if (MlpChunkTokens <= 0 || tokens <= MlpChunkTokens) {
                return Mlp(weights, x, name);
            }
            var parts = new List<FunctionalTensor>();
            for (int start = 0; start < tokens; start += MlpChunkTokens) {
                parts.Add(Mlp(weights, x[start..Math.Min(start + MlpChunkTokens, tokens)], name));
            }
            return F.Concat(parts.ToArray(), 0);
        }

        /// <summary><c>mlp_type</c> "normal": Linear, GELU (tanh), Linear.</summary>
        private static FunctionalTensor Mlp(GgufGraphWeights weights, FunctionalTensor x, string name) {
            var y = GeluTanh(weights.MatMul(x, name + ".proj_in.weight") + weights.Weight(name + ".proj_in.bias"));
            // Without the bias of proj_out: Fused.GatedAddRMSNorm adds it.
            return weights.MatMul(y, name + ".proj_out.weight");
        }

        /// <summary>
        /// <c>TimeEmbedding</c> of timestep 1000: diffusers' <c>get_timestep_embedding</c> (sin first, shift 0), then
        /// Linear, SiLU, Linear, SiLU, Linear. (1, 6 * Dim).
        /// </summary>
        private static FunctionalTensor TimeEmbedding(GgufGraphWeights weights) {
            int half = SinusoidalDim / 2;
            var sinusoid = new float[SinusoidalDim];
            for (int i = 0; i < half; i++) {
                // float32, as torch computes it: exp(-ln(10000) * i / half) * t.
                float frequency = MathF.Exp(-MathF.Log(10000f) * i / half);
                float angle = Timestep * frequency;
                sinusoid[i] = MathF.Sin(angle);
                sinusoid[half + i] = MathF.Cos(angle);
            }
            var emb = F.Constant(new Tensor<float>(new TensorShape(1, SinusoidalDim), sinusoid));
            emb = Silu(weights.Linear(emb, "emb_in.proj_in"));
            emb = Silu(weights.Linear(emb, "emb_in.proj_hid"));
            return weights.Linear(emb, "emb_in.proj_out");
        }

        private static FunctionalTensor Silu(FunctionalTensor x) => x * F.Sigmoid(x);

        // Census probe: the chains that the hand-fused layers replaced.

        /// <summary>gelu(approximate="tanh") from Inference Engine ops.</summary>
        private static FunctionalTensor GeluTanh(FunctionalTensor x) {
            var inner = (x + x * x * x * 0.044715f) * MathF.Sqrt(2f / MathF.PI);
            return x * 0.5f * (F.Tanh(inner) + 1f);
        }

        /// <summary>
        /// RoPE with neighbor pairs on the first 60 channels of (g, heads, n, 128): Slice, Reshape, Neg, Concat, Mul,
        /// Add, as rotate_half of rotary_embedding_torch.
        /// </summary>
        private static FunctionalTensor TurnPairs(FunctionalTensor x, FunctionalTensor cos, FunctionalTensor sin, int n) {
            const int rotary = 3 * 2 * RopeFrequencies;
            var rot = x.Narrow(3, 0, rotary);
            var pass = x.Narrow(3, rotary, HeadDim - rotary);
            var pairs = rot.Reshape(new[] { -1, Heads, n, rotary / 2, 2 });
            var x1 = pairs.Narrow(4, 0, 1);
            var x2 = pairs.Narrow(4, 1, 1);
            var turned = F.Concat(new[] { -x2, x1 }, 4).Reshape(new[] { -1, Heads, n, rotary });
            return F.Concat(new[] { rot * cos + turned * sin, pass }, 3);
        }

        private static float[] ReadVector(GgufFile file, string name) {
            var tensor = file.GetTensor(name);
            using var data = new NativeArray<byte>(checked((int)tensor.ElementCount * 4), Allocator.Temp);
            file.ReadTensor(tensor, GgufOutput.Float32, false, data);
            return data.Reinterpret<float>(1).ToArray();
        }
    }
}
