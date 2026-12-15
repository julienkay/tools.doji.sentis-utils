using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using Doji.AI.Fusion;
using Doji.Gguf;
using Doji.Safetensors;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Crisp.CensusProbe {

    /// <summary>
    /// Runs the fusion census (sentis-utils Doji.AI.Fusion) on the SeedVR2 models of Crisp and on the image operations
    /// of Crisp c13b47d. CENSUS_CASE: dit, dit-unfused, vae, crisp. CENSUS_OUT: the Markdown file to append to.
    /// Builds graphs only: no worker, no weights on the GPU.
    /// </summary>
    public static class CensusProbe {

        private static readonly string Gguf = ProbePaths.Hub("models--AInVFX--SeedVR2_comfyUI/snapshots/d815ba1097e3bb6afb121f961545782ae0bbdaa8/seedvr2_ema_7b-Q4_K_M.gguf");
        private static readonly string Vae = ProbePaths.Hub("models--numz--SeedVR2_comfyUI/snapshots/09ced71023636e9bc8cdf9cdecfb2625d1e691e8/ema_vae_fp16.safetensors");
        private const int TextTokens = 58;

        public static void Run() {
            string which = Environment.GetEnvironmentVariable("CENSUS_CASE") ?? "crisp";
            string output = Environment.GetEnvironmentVariable("CENSUS_OUT") ?? "census.md";
            var report = new StringBuilder();
            int exit = 0;
            try {
                Log($"start {which}");
                switch (which) {
                    case "dit": Dit(report, false); break;
                    case "dit-unfused": Dit(report, true); break;
                    case "vae": VaeCensus(report); break;
                    case "crisp": Crisp(report); break;
                    default: throw new ArgumentException(which);
                }
                Log("done");
            } catch (Exception e) {
                Debug.LogException(e);
                report.AppendLine($"FAILED {which}: {e}");
                exit = 1;
            }
            File.AppendAllText(output, report.ToString());
            EditorApplicationExit(exit);
        }

        private static void EditorApplicationExit(int code) => UnityEditor.EditorApplication.Exit(code);

        private static void Log(string message) => Debug.Log($"CENSUS {DateTime.Now:HH:mm:ss} {message}");

        private static void Census(StringBuilder report, string name, ModelFile file, Dictionary<string, TensorShape> shapes) {
            file.EditModel(model => Census(report, name, model, shapes));
        }

        private static void Census(StringBuilder report, string name, Model model, Dictionary<string, TensorShape> shapes) {
            var census = FusionCensus.Run(name, model, shapes);
            report.AppendLine(census.ToMarkdown());
            var epilogue = FusionCensus.Run(name + ", NormEpilogue", model, shapes, new FusionOptions { NormEpilogue = true });
            report.AppendLine($"With NormEpilogue: {epilogue.Plan.Groups.Count} groups, layers after fusion {epilogue.LayersAfterFusion}, " +
                $"fusible bytes {FusionCensus.Size(epilogue.FusibleBytesUnfused)} to {FusionCensus.Size(epilogue.FusibleBytesFused)} " +
                $"({epilogue.FusibleBytesSaved * 100:0.0} % saved), coverage {epilogue.Coverage * 100:0.0} %.");
            report.AppendLine();
            report.AppendLine(ProfiledTypes(census));
            report.AppendLine();
            Log($"{name}: {census.Layers} layers, {census.Plan.Groups.Count} groups");
        }

        /// <summary>
        /// The layer types that the profile at 2048 px counted as elementwise and copies, with how many of each are in a
        /// group.
        /// </summary>
        private static string ProfiledTypes(FusionCensus census) {
            var types = new[] { "Mul", "Add", "Reshape", "Slice", "ScalarMad", "Concat", "MoveDim", "Gather", "Tanh", "Neg", "Expand", "Narrow", "Split", "Transpose", "Sub", "Div" };
            var grouped = new HashSet<Layer>(census.Plan.Groups.SelectMany(g => g.Layers));
            var sb = new StringBuilder("Elementwise and copy types (in groups / all): ");
            int all = 0, inGroups = 0;
            foreach (var type in types) {
                var layers = census.Plan.Layers.Where(l => l.GetType().Name == type).ToList();
                if (layers.Count == 0) {
                    continue;
                }
                int g = layers.Count(grouped.Contains);
                all += layers.Count;
                inGroups += g;
                sb.Append($"{type} {g}/{layers.Count}, ");
            }
            sb.Append($"total {inGroups}/{all}.");
            return sb.ToString();
        }

        private static void Dit(StringBuilder report, bool unfused) {
            var gguf = GgufFile.Open(Gguf);
            const int latent = 2048 / SeedVR2Vae.Scale;
            Log("build");
            using var file = unfused ? SeedVR2DitUnfused.Build(gguf, latent, latent) : SeedVR2Dit.Build(gguf, latent, latent);
            Log("built");
            var shapes = new Dictionary<string, TensorShape> {
                ["vid"] = new TensorShape(latent * latent, SeedVR2Dit.InChannels),
                ["txt"] = new TensorShape(TextTokens, SeedVR2Dit.TextChannels),
            };
            string name = unfused
                ? "SeedVR2 7B DiT, unfused (hand-fused layers replaced by their op chains), 2048 px, 16384 tokens"
                : "SeedVR2 7B DiT, hand-fused (Crisp 41d3b74), 2048 px, 16384 tokens";
            Census(report, name, file, shapes);
        }

        private static void VaeCensus(StringBuilder report) {
            var vae = SafetensorsFile.Open(Vae);
            foreach (bool fused in new[] { false, true }) {
                SeedVR2Vae.FusedGroupNorm = fused;
                string gn = fused ? "Fused.GroupNorm" : "GroupNorm chain (FusedGroupNorm = false)";
                using (var encoder = SeedVR2Vae.BuildEncoder(vae)) {
                    encoder.SliceAttention();
                    Census(report, $"SeedVR2 VAE encoder, {gn}, tile 512 x 512 px", encoder,
                        new Dictionary<string, TensorShape> { ["sample"] = new TensorShape(1, 3, 512, 512) });
                }
                using (var decoder = SeedVR2Vae.BuildDecoder(vae)) {
                    decoder.SliceAttention();
                    Census(report, $"SeedVR2 VAE decoder, {gn}, tile 64 x 64 latent (512 px)", decoder,
                        new Dictionary<string, TensorShape> { ["latent"] = new TensorShape(1, SeedVR2Vae.LatentChannels, 64, 64) });
                }
            }
            SeedVR2Vae.FusedGroupNorm = true;
        }

        private static void Crisp(StringBuilder report) {
            var rows = new List<string>();
            long layers = 0, after = 0, unfused = 0, fused = 0, fusible = 0, covered = 0;
            foreach (var (name, build, count) in CrispImageOpsGraphs.All()) {
                Model model;
                try {
                    model = build();
                } catch (Exception e) {
                    report.AppendLine($"### {name}\n\nFunctionalGraph.Compile threw: {e.GetType().Name} {e.Message}\n\n{e.StackTrace?.Split('\n').FirstOrDefault()}\n");
                    rows.Add($"| {name} | {count} | Compile threw ({e.GetType().Name}) | | | | | |");
                    continue;
                }
                var census = FusionCensus.Run(name, model);
                report.AppendLine(census.ToMarkdown(6));
                rows.Add($"| {name} | {count} | {census.Layers} | {census.LayersAfterFusion} | {census.FusibleLayersInGroups}/{census.FusibleLayers} | " +
                    $"{FusionCensus.Size(census.FusibleBytesUnfused)} | {FusionCensus.Size(census.FusibleBytesFused)} | {census.FusibleBytesSaved * 100:0} % |");
                layers += census.Layers * (long)count;
                after += census.LayersAfterFusion * (long)count;
                unfused += census.FusibleBytesUnfused * count;
                fused += census.FusibleBytesFused * count;
                fusible += census.FusibleLayers * (long)count;
                covered += census.FusibleLayersInGroups * (long)count;
            }
            report.AppendLine("### Crisp image ops (c13b47d), one 512 to 2048 px upscale");
            report.AppendLine();
            report.AppendLine("| Operation (one band) | Runs | Layers | After fusion | Fusible in groups | Fusible bytes | Fused | Saved |");
            report.AppendLine("|---|---|---|---|---|---|---|---|");
            foreach (var row in rows) {
                report.AppendLine(row);
            }
            report.AppendLine($"| Whole upscale | | {layers} | {after} | {covered}/{fusible} | {FusionCensus.Size(unfused)} | {FusionCensus.Size(fused)} | " +
                $"{(1 - (double)fused / unfused) * 100:0} % |");
            report.AppendLine();
        }
    }
}
