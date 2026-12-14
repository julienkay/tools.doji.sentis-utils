using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using Unity.InferenceEngine;

namespace Doji.AI.Fusion {

    /// <summary>
    /// The census of one model for the fusion compiler: how many layers fall in each class, how many groups the
    /// grouping finds, and the bytes moved with and without fusion. Phase 1 of the compiler; it changes nothing.
    /// </summary>
    public sealed class FusionCensus {

        /// <summary>The name of the census, for the report.</summary>
        public string Name { get; private set; }

        /// <summary>The plan the census counts.</summary>
        public FusionPlan Plan { get; private set; }

        /// <summary>The number of layers of the model.</summary>
        public int Layers => Plan.Layers.Count;

        /// <summary>The number of layers per class.</summary>
        public IReadOnlyDictionary<OpClass, int> LayersPerClass { get; private set; }

        /// <summary>The number of elementwise and layout layers: the layers a group can hold.</summary>
        public int FusibleLayers { get; private set; }

        /// <summary>The number of elementwise and layout layers in a group of two or more.</summary>
        public int FusibleLayersInGroups { get; private set; }

        /// <summary>The number of reductions that close a group.</summary>
        public int ClosingReductions { get; private set; }

        /// <summary>The number of layers when each group runs as one layer.</summary>
        public int LayersAfterFusion { get; private set; }

        /// <summary>
        /// The bytes that the elementwise and layout layers, and the reductions that close a group, read and write
        /// when each runs alone.
        /// </summary>
        public long FusibleBytesUnfused { get; private set; }

        /// <summary>The same bytes when each group runs as one kernel and the layers in no group run alone.</summary>
        public long FusibleBytesFused { get; private set; }

        /// <summary>The bytes all layers of the model read and write, each alone.</summary>
        public long ModelBytesUnfused { get; private set; }

        /// <summary>The fraction of <see cref="FusibleBytesUnfused"/> that fusion saves.</summary>
        public double FusibleBytesSaved => FusibleBytesUnfused == 0 ? 0 : 1 - (double)FusibleBytesFused / FusibleBytesUnfused;

        /// <summary>The fraction of <see cref="FusibleLayers"/> that are in a group.</summary>
        public double Coverage => FusibleLayers == 0 ? 0 : (double)FusibleLayersInGroups / FusibleLayers;

        /// <summary>
        /// Counts <paramref name="model"/>.
        /// </summary>
        /// <param name="name">A name for the report.</param>
        /// <param name="model">The model; not changed.</param>
        /// <param name="inputShapes">The concrete shape of each input by name, for the bytes.</param>
        /// <param name="options">The limits of the grouping, or null for the defaults.</param>
        public static FusionCensus Run(string name, Model model, IReadOnlyDictionary<string, TensorShape> inputShapes = null,
            FusionOptions options = null) {
            return From(name, FusionGrouping.Plan(model, inputShapes, options));
        }

        /// <summary>Counts an existing plan.</summary>
        public static FusionCensus From(string name, FusionPlan plan) {
            var census = new FusionCensus { Name = name, Plan = plan };
            var perClass = new Dictionary<OpClass, int>();
            foreach (OpClass c in Enum.GetValues(typeof(OpClass))) {
                perClass[c] = 0;
            }
            foreach (var c in plan.Classes) {
                perClass[c]++;
            }
            census.LayersPerClass = perClass;

            var grouped = new HashSet<Layer>(plan.Groups.SelectMany(g => g.Layers));
            long ungroupedBytes = 0, unfused = 0;
            for (int i = 0; i < plan.Layers.Count; i++) {
                var layer = plan.Layers[i];
                bool fusible = plan.Classes[i] is OpClass.Elementwise or OpClass.Layout;
                census.ModelBytesUnfused += plan.LayerBytes[i];
                if (fusible) {
                    census.FusibleLayers++;
                    if (grouped.Contains(layer)) {
                        census.FusibleLayersInGroups++;
                    } else {
                        ungroupedBytes += plan.LayerBytes[i];
                    }
                }
                if (fusible || grouped.Contains(layer)) {
                    unfused += plan.LayerBytes[i];
                }
            }
            census.ClosingReductions = plan.Groups.Count(g => g.Reduction != null);
            census.LayersAfterFusion = plan.Layers.Count - plan.Groups.Sum(g => g.Layers.Count - 1);
            census.FusibleBytesUnfused = unfused;
            census.FusibleBytesFused = ungroupedBytes + plan.Groups.Sum(g => g.BytesFused);
            return census;
        }

        /// <summary>The report as Markdown: totals, group sizes, the most common groups, and the fusible layers left alone.</summary>
        public string ToMarkdown(int topGroups = 12) {
            var sb = new StringBuilder();
            var plan = Plan;
            sb.AppendLine($"### {Name}");
            sb.AppendLine();
            sb.AppendLine("| | |");
            sb.AppendLine("|---|---|");
            sb.AppendLine($"| Layers | {Layers} |");
            sb.AppendLine($"| Elementwise / layout / reduction / opaque / shape | {LayersPerClass[OpClass.Elementwise]} / {LayersPerClass[OpClass.Layout]} / " +
                $"{LayersPerClass[OpClass.Reduction]} / {LayersPerClass[OpClass.Opaque]} / {LayersPerClass[OpClass.ShapeComputation]} |");
            sb.AppendLine($"| Fusible layers in groups | {FusibleLayersInGroups} of {FusibleLayers} ({Percent(Coverage)}) |");
            sb.AppendLine($"| Groups (2+ layers) | {plan.Groups.Count}, {ClosingReductions} closed by a reduction |");
            sb.AppendLine($"| Layers after fusion | {LayersAfterFusion} |");
            sb.AppendLine($"| Fusible bytes, unfused to fused | {Size(FusibleBytesUnfused)} to {Size(FusibleBytesFused)} ({Percent(FusibleBytesSaved)} saved) |");
            sb.AppendLine($"| All layers' bytes, unfused | {Size(ModelBytesUnfused)} |");
            if (plan.UnknownShapes > 0) {
                sb.AppendLine($"| Tensors without a concrete shape (0 bytes) | {plan.UnknownShapes} |");
            }
            sb.AppendLine();

            sb.AppendLine("Group sizes: " + string.Join(", ", SizeHistogram(plan.Groups).Select(kv => $"{kv.Key}: {kv.Value}")));
            sb.AppendLine();

            sb.AppendLine("| Groups | Layers each | Layer types | Bytes unfused | Bytes fused |");
            sb.AppendLine("|---|---|---|---|---|");
            foreach (var g in plan.Groups.GroupBy(g => g.Signature).OrderByDescending(g => g.Sum(x => x.BytesUnfused - x.BytesFused))
                         .ThenByDescending(g => g.Count()).Take(topGroups)) {
                var first = g.First();
                sb.AppendLine($"| {g.Count()} | {first.Layers.Count} | {first.Signature} | {Size(g.Sum(x => x.BytesUnfused))} | {Size(g.Sum(x => x.BytesFused))} |");
            }
            sb.AppendLine();

            var grouped = new HashSet<Layer>(plan.Groups.SelectMany(g => g.Layers));
            var alone = plan.Layers.Where((l, i) => plan.Classes[i] is OpClass.Elementwise or OpClass.Layout && !grouped.Contains(l)).ToList();
            sb.AppendLine("Fusible layers in no group: " + (alone.Count == 0 ? "none" : FusionGrouping.Signature(alone)));
            sb.AppendLine();
            var opaque = plan.Layers.Where((l, i) => plan.Classes[i] == OpClass.Opaque).ToList();
            sb.AppendLine("Opaque layers: " + (opaque.Count == 0 ? "none" : FusionGrouping.Signature(opaque)));
            sb.AppendLine();
            var reductions = plan.Layers.Where((l, i) => plan.Classes[i] == OpClass.Reduction).ToList();
            if (reductions.Count > 0) {
                sb.AppendLine("Reductions: " + FusionGrouping.Signature(reductions) + "; closing a group: " +
                    (ClosingReductions == 0 ? "none" : FusionGrouping.Signature(plan.Groups.Where(g => g.Reduction != null).Select(g => g.Reduction))));
                sb.AppendLine();
            }
            return sb.ToString();
        }

        private static SortedDictionary<string, int> SizeHistogram(IEnumerable<FusionGroup> groups) {
            var buckets = new[] { (2, "2"), (3, "3"), (4, "4"), (8, "5-8"), (16, "9-16"), (32, "17-32"), (int.MaxValue, "33+") };
            var histogram = new SortedDictionary<string, int>(Comparer<string>.Create((a, b) =>
                Array.FindIndex(buckets, x => x.Item2 == a).CompareTo(Array.FindIndex(buckets, x => x.Item2 == b))));
            foreach (var g in groups) {
                string bucket = buckets.First(b => g.Layers.Count <= b.Item1).Item2;
                histogram[bucket] = histogram.TryGetValue(bucket, out int n) ? n + 1 : 1;
            }
            return histogram;
        }

        private static string Percent(double fraction) => (fraction * 100).ToString("0.0", CultureInfo.InvariantCulture) + " %";

        /// <summary>Bytes in GB, MB or KB, one decimal.</summary>
        public static string Size(long bytes) {
            if (bytes >= 1L << 30) {
                return (bytes / (double)(1L << 30)).ToString("0.0", CultureInfo.InvariantCulture) + " GB";
            }
            if (bytes >= 1L << 20) {
                return (bytes / (double)(1L << 20)).ToString("0.0", CultureInfo.InvariantCulture) + " MB";
            }
            return (bytes / 1024.0).ToString("0.0", CultureInfo.InvariantCulture) + " KB";
        }
    }
}
