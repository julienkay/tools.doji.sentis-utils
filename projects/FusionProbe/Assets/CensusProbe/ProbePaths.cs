using System;
using System.IO;

namespace Doji.AI.Crisp.CensusProbe {

    /// <summary>
    /// Where the probe finds its files: the models in the Hugging Face cache, and the extra fused kernel keys.
    /// </summary>
    internal static class ProbePaths {

        /// <summary>
        /// A file of the Hugging Face hub cache, by its path below <c>hub</c>: <c>HF_HUB_CACHE</c>, else
        /// <c>HF_HOME/hub</c>, else <c>~/.cache/huggingface/hub</c>. The probe downloads nothing.
        /// </summary>
        public static string Hub(string relative) {
            string hub = Environment.GetEnvironmentVariable("HF_HUB_CACHE");
            if (string.IsNullOrEmpty(hub)) {
                string home = Environment.GetEnvironmentVariable("HF_HOME");
                if (string.IsNullOrEmpty(home)) {
                    home = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache", "huggingface");
                }
                hub = Path.Combine(home, "hub");
            }
            return Path.Combine(hub, relative).Replace('\\', '/');
        }

        /// <summary>
        /// <c>E2E_EXTRA_KEYS</c>: a text file of fused kernel keys, one per line, that <c>E2E_MODE=gen</c> generates too.
        /// For keys a run asks for that <c>FusionCodegen.Keys</c> does not find (a run logs them as "missing key").
        /// </summary>
        public static string ExtraKeys => Environment.GetEnvironmentVariable("E2E_EXTRA_KEYS");
    }
}
