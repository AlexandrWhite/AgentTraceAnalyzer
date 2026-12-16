"""Outcome-only-is-insufficient control (RQ3)."""
import csv
from collections import defaultdict
from pathlib import Path

from scipy.stats import wilcoxon, fisher_exact
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
METRICS = [("num_steps", "Steps"), ("tool_call_count", "Tool calls"),
           ("tool_success_rate", "Tool succ%"), ("eff_survived_pct", "Survived%"),
           ("eff_failed_pct", "Failed%"), ("eff_justified_pct", "Justified%"),
           ("eff_harmful_ratio", "Harmful")]
# equal-resolve pairs (Fisher p>0.05) screened across all bundle pairs:
PAIRS = [("claude_code", "codex"), ("opencode_glm", "opencode_opus")]


def main():
    rows = defaultdict(dict)  # iid -> agent -> row
    resolved = defaultdict(dict)
    with open(HERE / "features" / "trajectory_features.csv") as f:
        for r in csv.DictReader(f):
            rows[r["instance_id"]][r["agent"]] = r
            resolved[r["agent"]][r["instance_id"]] = (r["resolved"] == "True")

    for a, b in PAIRS:
        # resolve-rate equality (Fisher)
        na = sum(resolved[a].values()); nb = sum(resolved[b].values())
        ta = len(resolved[a]); tb = len(resolved[b])
        _, fp = fisher_exact([[na, ta - na], [nb, tb - nb]])
        print(f"\n{a} ({100*na/ta:.1f}%) vs {b} ({100*nb/tb:.1f}%)  resolve-equality Fisher p={fp:.3f}")
        pvals, diffs = [], []
        for col, label in METRICS:
            xa, xb = [], []
            for iid, d in rows.items():
                if a in d and b in d:
                    xa.append(float(d[a][col])); xb.append(float(d[b][col]))
            try:
                _, p = wilcoxon(xa, xb)
            except ValueError:
                p = 1.0
            pvals.append(p); diffs.append((label, p))
        rej, padj, _, _ = multipletests(pvals, alpha=0.05, method="holm")
        nsig = sum(rej)
        print(f"  {nsig}/7 fingerprint metrics differ (paired Wilcoxon, Holm α=.05) "
              "despite indistinguishable resolve rates:")
        for (label, _), pa, rj in zip(diffs, padj, rej):
            print(f"    {label:<11} p_adj={pa:.1e} {'**' if rj else '  '}")


if __name__ == "__main__":
    main()
