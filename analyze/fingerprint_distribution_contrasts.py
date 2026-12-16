#!/usr/bin/env python3
"""Full-distribution comparison of the 7 agent-fingerprint metrics on controlled"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

FEATURES = str(Path(__file__).resolve().parent / "features/trajectory_features.csv")
OUT_CSV = str(Path(__file__).resolve().parent / "fingerprint_distribution_contrasts.csv")

METRICS = [
    "num_steps",
    "tool_call_count",
    "tool_success_rate",
    "eff_survived_pct",
    "eff_failed_pct",
    "eff_justified_pct",
    "eff_harmful_ratio",
]

# (label, agent_A, agent_B, kind)
CONTRASTS = [
    ("CC_vs_OCopus",  "claude_code",  "opencode_opus", "same-model (Opus)"),
    ("Cx_vs_OCgpt",   "codex",        "opencode_gpt",  "same-model (GPT)"),
    ("OCglm_vs_OCgpt", "opencode_glm", "opencode_gpt",  "same-scaffold (OpenCode)"),
    ("OCglm_vs_OCopus", "opencode_glm", "opencode_opus", "same-scaffold (OpenCode)"),
    ("OCgpt_vs_OCopus", "opencode_gpt", "opencode_opus", "same-scaffold (OpenCode)"),
]


def cliffs_delta(a, b):
    """Cliff's delta for arrays a,b. delta = P(a>b) - P(a<b).
    O(n log n) via rank trick (no n^2 matrix). Sign: +ve means a tends > b."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    # combined rank approach: U statistic relationship
    # number of (i,j) with a_i > b_j minus a_i < b_j
    # Use mergesort-free approach via searchsorted on sorted b.
    bs = np.sort(b)
    # count of b < a_i  (strictly less)  and b <= a_i
    less = np.searchsorted(bs, a, side="left").sum()      # b < a_i
    lesseq = np.searchsorted(bs, a, side="right").sum()   # b <= a_i
    greater = na * nb - lesseq                            # b > a_i
    delta = (less - greater) / (na * nb)
    return delta


def cliffs_magnitude(d):
    ad = abs(d)
    if ad < 0.147:
        return "negligible"
    if ad < 0.33:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def tail_summary(x, lo=10, hi=90):
    x = np.asarray(x, dtype=float)
    return {
        "p10": np.percentile(x, lo),
        "p25": np.percentile(x, 25),
        "median": np.percentile(x, 50),
        "p75": np.percentile(x, 75),
        "p90": np.percentile(x, hi),
        "iqr": np.percentile(x, 75) - np.percentile(x, 25),
        "p90_p10_spread": np.percentile(x, hi) - np.percentile(x, lo),
        "std": np.std(x, ddof=1),
        "mean": np.mean(x),
    }


def main():
    df = pd.read_csv(FEATURES)
    # pivot per metric so rows align by instance_id across agents
    piv = {m: df.pivot(index="instance_id", columns="agent", values=m) for m in METRICS}

    rows = []
    for clabel, A, B, kind in CONTRASTS:
        for m in METRICS:
            p = piv[m][[A, B]].dropna()
            a = p[A].values
            b = p[B].values
            n = len(a)
            sa = tail_summary(a)
            sb = tail_summary(b)
            d = cliffs_delta(a, b)
            mag = cliffs_magnitude(d)
            # paired Wilcoxon signed-rank (drop zero-diffs handled internally)
            diff = a - b
            nonzero = np.count_nonzero(diff)
            if nonzero == 0:
                w_stat, w_p = np.nan, 1.0
            else:
                try:
                    w_stat, w_p = stats.wilcoxon(a, b, zero_method="wilcox")
                except ValueError:
                    w_stat, w_p = np.nan, np.nan
            # median equality flag: medians within 10% of pooled IQR (or within 1 abs unit / small)
            med_diff = abs(sa["median"] - sb["median"])
            pooled_scale = (sa["iqr"] + sb["iqr"]) / 2.0
            med_rel = med_diff / pooled_scale if pooled_scale > 0 else np.nan
            # spread ratio (B as reference)
            iqr_ratio = (sa["iqr"] / sb["iqr"]) if sb["iqr"] > 0 else np.nan
            spread_ratio = (sa["p90_p10_spread"] / sb["p90_p10_spread"]) if sb["p90_p10_spread"] > 0 else np.nan
            std_ratio = (sa["std"] / sb["std"]) if sb["std"] > 0 else np.nan
            rows.append({
                "contrast": clabel, "kind": kind, "metric": m, "n_pairs": n,
                "A": A, "B": B,
                "med_A": round(sa["median"], 3), "med_B": round(sb["median"], 3),
                "med_abs_diff": round(med_diff, 3),
                "med_diff_rel_iqr": round(med_rel, 3) if med_rel == med_rel else np.nan,
                "iqr_A": round(sa["iqr"], 3), "iqr_B": round(sb["iqr"], 3),
                "iqr_ratio_AoverB": round(iqr_ratio, 3) if iqr_ratio == iqr_ratio else np.nan,
                "std_A": round(sa["std"], 3), "std_B": round(sb["std"], 3),
                "std_ratio_AoverB": round(std_ratio, 3) if std_ratio == std_ratio else np.nan,
                "p90p10_A": round(sa["p90_p10_spread"], 3), "p90p10_B": round(sb["p90_p10_spread"], 3),
                "spread_ratio_AoverB": round(spread_ratio, 3) if spread_ratio == spread_ratio else np.nan,
                "p90_A": round(sa["p90"], 3), "p90_B": round(sb["p90"], 3),
                "cliffs_delta": round(d, 4), "cliffs_mag": mag,
                "wilcoxon_p": w_p,
            })

    out = pd.DataFrame(rows)
    # Holm-Bonferroni within each contrast (7 metrics) for the Wilcoxon p-values
    out["wilcoxon_p_holm"] = np.nan
    for clabel in out.contrast.unique():
        idx = out.index[out.contrast == clabel]
        pvals = out.loc[idx, "wilcoxon_p"].values.astype(float)
        order = np.argsort(pvals)
        m = len(pvals)
        adj = np.empty(m)
        running = 0.0
        for rank, oi in enumerate(order):
            val = (m - rank) * pvals[oi]
            running = max(running, val)
            adj[oi] = min(running, 1.0)
        out.loc[idx, "wilcoxon_p_holm"] = adj

    out.to_csv(OUT_CSV, index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)

    print("=" * 100)
    print("EFFECT SIZES (Cliff's delta, A vs B) + paired Wilcoxon (Holm-adj within contrast)")
    print("=" * 100)
    show = out[["contrast", "kind", "metric", "med_A", "med_B", "cliffs_delta",
                "cliffs_mag", "wilcoxon_p_holm"]].copy()
    show["wilcoxon_p_holm"] = show["wilcoxon_p_holm"].map(lambda x: f"{x:.2e}")
    for clabel in out.contrast.unique():
        print()
        sub = show[show.contrast == clabel]
        kind = sub.kind.iloc[0]
        print(f"--- {clabel}  [{kind}] ---")
        print(sub[["metric", "med_A", "med_B", "cliffs_delta", "cliffs_mag",
                   "wilcoxon_p_holm"]].to_string(index=False))

    print()
    print("=" * 100)
    print("LARGE / MEDIUM Cliff's delta per contrast (|delta| >= 0.33), Holm-sig (p<0.05)")
    print("=" * 100)
    big = out[(out.cliffs_delta.abs() >= 0.33) & (out.wilcoxon_p_holm < 0.05)]
    print(big[["contrast", "metric", "cliffs_delta", "cliffs_mag",
               "med_A", "med_B", "iqr_ratio_AoverB"]].to_string(index=False))

    print()
    print("=" * 100)
    print("MEDIAN-EQUAL but DISTRIBUTION-DIFFERENT  (the whole point)")
    print("criterion: |median diff| <= 0.20 * pooled-IQR  AND  ")
    print("           (spread ratio outside [0.77, 1.30]  OR  |Cliff's delta|>=0.147 OR Holm-sig)")
    print("=" * 100)
    me = out[
        (out.med_diff_rel_iqr <= 0.20)
        & (
            (out.std_ratio_AoverB.notna() & ((out.std_ratio_AoverB <= 0.77) | (out.std_ratio_AoverB >= 1.30)))
            | (out.cliffs_delta.abs() >= 0.147)
            | (out.wilcoxon_p_holm < 0.05)
        )
    ]
    cols = ["contrast", "metric", "med_A", "med_B", "med_diff_rel_iqr",
            "iqr_A", "iqr_B", "std_ratio_AoverB", "p90_A", "p90_B",
            "cliffs_delta", "wilcoxon_p_holm"]
    if len(me):
        m2 = me[cols].copy()
        m2["wilcoxon_p_holm"] = m2["wilcoxon_p_holm"].map(lambda x: f"{x:.2e}")
        print(m2.to_string(index=False))
    else:
        print("(none met the criterion)")

    print()
    print(f"[written] {OUT_CSV}")
    return out


if __name__ == "__main__":
    main()
