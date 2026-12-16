#!/usr/bin/env python3
"""METHOD 7 -- Milestones done right (length-normalized timing, transitions, reach order)."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal

HERE = Path(__file__).resolve().parent
FEATURES = HERE / "features" / "trajectory_features.csv"
FINGERPRINTS = HERE / "features" / "agent_fingerprints.csv"

# Bundle display order + short codes used in the paper.
BUNDLE_ORDER = ["claude_code", "codex", "opencode_glm", "opencode_gpt", "opencode_opus"]
CODE = {
    "claude_code": "CC",
    "codex": "Cx",
    "opencode_glm": "GL",
    "opencode_gpt": "GP",
    "opencode_opus": "Op",
}
# Controlled contrasts requested in the task.
SAME_MODEL_PAIRS = [
    ("claude_code", "opencode_opus", "Opus"),   # CC vs OC-Opus, same model
    ("codex", "opencode_gpt", "GPT"),           # Codex vs OC-GPT, same model
]
SAME_SCAFFOLD = ["opencode_glm", "opencode_gpt", "opencode_opus"]  # OpenCode, varying model

MILESTONES = [
    ("m1_first_anchor_read", "M1 anchor-read"),
    ("m2_first_anchor_write", "M2 anchor-write"),
    ("m3_all_anchors_written", "M3 all-written"),
    ("m4_first_passing_validation", "M4 validation"),
    ("m5_first_justified", "M5 justified"),
]


def _median(vals) -> float:
    a = np.asarray(vals, dtype=float)
    return float(np.median(a)) if a.size else float("nan")


def _rank_order(bundles, key):
    """Return bundles sorted ascending by key value (smaller = earlier/faster)."""
    return sorted(bundles, key=lambda b: (np.nan_to_num(key[b], nan=np.inf), b))


def diagnose_nan(df: pd.DataFrame) -> dict:
    """Reproduce + explain the earlier all-NaN failure mode."""
    s = df["m2_first_anchor_write_step"]
    r = df["m2_first_anchor_write_reached"]
    out = {
        "step_dtype": str(s.dtype),
        "step_isna_count": int(s.isna().sum()),         # 0 -> NaN-filter never matches
        "sentinel_value_when_unreached": sorted(s[r == 0].unique().tolist()),
        "n_unreached": int((r == 0).sum()),
        "n_reached": int((r == 1).sum()),
    }
    # The naive (buggy) computation: divide raw step (incl. -1) by num_steps, then
    # if you *also* mask on isna() you keep -1 rows; the typical all-NaN bug is
    # coercing the -1-sentinel column with errors='coerce' after a bad string cast
    # OR taking median of an empty slice after an isna() filter that drops nothing
    # then a second filter drops everything. We show the CORRECT parse below.
    reached = df[r == 1]
    frac = reached["m2_first_anchor_write_step"] / reached["num_steps"]
    out["correct_frac_nonnull"] = int(frac.notna().sum())
    out["correct_frac_range"] = [float(frac.min()), float(frac.max())]
    out["any_frac_gt_1"] = bool((frac > 1).any())  # would indicate step>num_steps
    return out


def analysis_a_normalized_m2(df: pd.DataFrame) -> dict:
    """(a) Length-normalized first-anchor-write timing per bundle."""
    raw_med, norm_med, ns = {}, {}, {}
    raw_vals_by_bundle, norm_vals_by_bundle = {}, {}
    for b in BUNDLE_ORDER:
        sub = df[(df["agent"] == b) & (df["m2_first_anchor_write_reached"] == 1)]
        raw = sub["m2_first_anchor_write_step"].to_numpy(dtype=float)
        norm = raw / sub["num_steps"].to_numpy(dtype=float)
        raw_med[b] = _median(raw)
        norm_med[b] = _median(norm)
        ns[b] = int(len(sub))
        raw_vals_by_bundle[b] = raw
        norm_vals_by_bundle[b] = norm

    raw_rank = [CODE[b] for b in _rank_order(BUNDLE_ORDER, raw_med)]
    norm_rank = [CODE[b] for b in _rank_order(BUNDLE_ORDER, norm_med)]

    # Kruskal-Wallis across the 5 bundles (does the metric separate at all?).
    kw_raw = kruskal(*[raw_vals_by_bundle[b] for b in BUNDLE_ORDER])
    kw_norm = kruskal(*[norm_vals_by_bundle[b] for b in BUNDLE_ORDER])

    return {
        "raw_median_step": {CODE[b]: round(raw_med[b], 2) for b in BUNDLE_ORDER},
        "norm_median_frac": {CODE[b]: round(norm_med[b], 4) for b in BUNDLE_ORDER},
        "n_reached": {CODE[b]: ns[b] for b in BUNDLE_ORDER},
        "raw_rank_fastest_first": raw_rank,
        "norm_rank_fastest_first": norm_rank,
        "order_changed": raw_rank != norm_rank,
        "kw_raw_p": float(kw_raw.pvalue),
        "kw_norm_p": float(kw_norm.pvalue),
        "_norm_vals": norm_vals_by_bundle,  # for contrast tests
        "_raw_vals": raw_vals_by_bundle,
    }


def analysis_b_transitions(df: pd.DataFrame) -> dict:
    """(b) Milestone-to-milestone transition step gaps per bundle."""
    transitions = [
        ("m1_first_anchor_read", "m2_first_anchor_write", "m1->m2"),
        ("m2_first_anchor_write", "m3_all_anchors_written", "m2->m3"),
    ]
    res = {}
    for src, dst, label in transitions:
        per_bundle = {}
        for b in BUNDLE_ORDER:
            sub = df[(df["agent"] == b)
                     & (df[f"{src}_reached"] == 1)
                     & (df[f"{dst}_reached"] == 1)]
            gap = (sub[f"{dst}_step"] - sub[f"{src}_step"]).to_numpy(dtype=float)
            # gap can be 0 (same step) but never negative by construction; verify.
            norm_gap = gap / sub["num_steps"].to_numpy(dtype=float)
            per_bundle[CODE[b]] = {
                "n_both": int(len(sub)),
                "median_gap": round(_median(gap), 2),
                "median_norm_gap": round(_median(norm_gap), 4),
                "n_negative_gap": int((gap < 0).sum()),
            }
        # KW across bundles on the raw gap.
        gaps_by_bundle = []
        for b in BUNDLE_ORDER:
            sub = df[(df["agent"] == b)
                     & (df[f"{src}_reached"] == 1)
                     & (df[f"{dst}_reached"] == 1)]
            gaps_by_bundle.append(
                (sub[f"{dst}_step"] - sub[f"{src}_step"]).to_numpy(dtype=float))
        kw = kruskal(*gaps_by_bundle)
        rank = _rank_order(
            BUNDLE_ORDER,
            {b: per_bundle[CODE[b]]["median_gap"] for b in BUNDLE_ORDER})
        res[label] = {
            "per_bundle": per_bundle,
            "kw_p": float(kw.pvalue),
            "rank_fastest_first": [CODE[b] for b in rank],
        }
    return res


def analysis_c_reach_order(df: pd.DataFrame) -> dict:
    """(c) Reach-order signature over m1/m2/m3 per bundle.

    For each trajectory that reached all three of m1, m2, m3, build the order
    signature by sorting the three milestones by their step (ties broken by
    canonical index m1<m2<m3). The 'expected' canonical order is m1<m2<m3
    (read -> write -> all-written). We report the fraction matching canonical
    and the most common deviating signatures per bundle.
    """
    keys = ["m1_first_anchor_read", "m2_first_anchor_write", "m3_all_anchors_written"]
    short = {"m1_first_anchor_read": "1", "m2_first_anchor_write": "2",
             "m3_all_anchors_written": "3"}
    canonical = "1<2<3"

    res = {}
    for b in BUNDLE_ORDER:
        sub = df[(df["agent"] == b)
                 & (df["m1_first_anchor_read_reached"] == 1)
                 & (df["m2_first_anchor_write_reached"] == 1)
                 & (df["m3_all_anchors_written_reached"] == 1)]
        sigs = Counter()
        n_canonical = 0
        n_tie_with_m1m2 = 0  # m1 and m2 at same step
        for _, row in sub.iterrows():
            steps = [(short[k], int(row[f"{k}_step"]), i) for i, k in enumerate(keys)]
            # sort by (step, canonical index) so ties resolve to canonical order
            steps_sorted = sorted(steps, key=lambda t: (t[1], t[2]))
            sig = "<".join(t[0] for t in steps_sorted)
            # strict-tie detection: is any non-canonical pair strictly out of order?
            raw = {t[0]: t[1] for t in steps}
            if raw["1"] <= raw["2"] <= raw["3"]:
                if sig == canonical:
                    n_canonical += 1
            sigs[sig] += 1
            if raw["1"] == raw["2"]:
                n_tie_with_m1m2 += 1
        n = int(len(sub))
        # Count trajectories whose RAW steps violate m1<=m2<=m3 (true reorderings).
        viol = 0
        for _, row in sub.iterrows():
            s1, s2, s3 = (int(row["m1_first_anchor_read_step"]),
                          int(row["m2_first_anchor_write_step"]),
                          int(row["m3_all_anchors_written_step"]))
            if not (s1 <= s2 <= s3):
                viol += 1
        res[CODE[b]] = {
            "n_all3_reached": n,
            "pct_canonical_order": round(100 * n_canonical / n, 1) if n else float("nan"),
            "pct_raw_violation_m1m2m3": round(100 * viol / n, 1) if n else float("nan"),
            "top_signatures": sigs.most_common(3),
            "pct_m1_eq_m2_tie": round(100 * n_tie_with_m1m2 / n, 1) if n else float("nan"),
        }
    return res


def controlled_contrasts(a_result: dict) -> dict:
    """Mann-Whitney on the normalized-m2 fraction for the requested contrasts."""
    from scipy.stats import mannwhitneyu
    norm = a_result["_norm_vals"]
    out = {"same_model": {}, "same_scaffold_kw": None}
    code_to_bundle = {v: k for k, v in CODE.items()}
    for b1, b2, model in SAME_MODEL_PAIRS:
        v1, v2 = norm[b1], norm[b2]
        u = mannwhitneyu(v1, v2, alternative="two-sided")
        out["same_model"][f"{CODE[b1]}_vs_{CODE[b2]}_{model}"] = {
            "median_frac": [round(_median(v1), 4), round(_median(v2), 4)],
            "mwu_p": float(u.pvalue),
            "n": [len(v1), len(v2)],
        }
    kw = kruskal(*[norm[b] for b in SAME_SCAFFOLD])
    out["same_scaffold_kw"] = {
        "bundles": [CODE[b] for b in SAME_SCAFFOLD],
        "median_frac": {CODE[b]: round(_median(norm[b]), 4) for b in SAME_SCAFFOLD},
        "kw_p": float(kw.pvalue),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    df = pd.read_csv(FEATURES)
    fp = pd.read_csv(FINGERPRINTS) if FINGERPRINTS.exists() else None

    print("=" * 78)
    print("METHOD 7 -- Milestones done right")
    print(f"  rows={len(df)}  bundles={sorted(df['agent'].unique())}")
    print("=" * 78)

    # ---- DIAGNOSIS of the all-NaN attempt ----
    diag = diagnose_nan(df)
    print("\n[DIAGNOSIS] earlier all-NaN root cause")
    print(f"  m2 step dtype           : {diag['step_dtype']}  (numeric, never strings)")
    print(f"  step.isna() count       : {diag['step_isna_count']}  "
          f"<- an isna()/dropna() mask matches NOTHING")
    print(f"  sentinel when unreached : {diag['sentinel_value_when_unreached']}  "
          f"(it is -1, not NaN/empty)  on {diag['n_unreached']} trajectories")
    print(f"  -> CORRECT parse (reached only): {diag['correct_frac_nonnull']} non-null "
          f"fracs in [{diag['correct_frac_range'][0]:.3f}, {diag['correct_frac_range'][1]:.3f}], "
          f"any>1? {diag['any_frac_gt_1']}")

    # ---- (a) normalized m2 timing ----
    a = analysis_a_normalized_m2(df)
    print("\n[a] LENGTH-NORMALIZED first-anchor-write timing (M2)")
    print("  raw median step  :", a["raw_median_step"])
    print("  norm median frac :", a["norm_median_frac"])
    print("  n reached        :", a["n_reached"])
    print(f"  raw  rank (early->late): {a['raw_rank_fastest_first']}")
    print(f"  norm rank (early->late): {a['norm_rank_fastest_first']}")
    print(f"  ORDER CHANGED by normalization? {a['order_changed']}")
    print(f"  Kruskal-Wallis across 5 bundles: raw p={a['kw_raw_p']:.2e}  "
          f"norm p={a['kw_norm_p']:.2e}")

    cc = controlled_contrasts(a)
    print("\n  controlled contrasts on normalized M2 frac:")
    for k, v in cc["same_model"].items():
        print(f"    same-model {k}: med {v['median_frac']}  MWU p={v['mwu_p']:.3e}  n={v['n']}")
    print(f"    same-scaffold OpenCode {cc['same_scaffold_kw']['bundles']}: "
          f"med {cc['same_scaffold_kw']['median_frac']}  KW p={cc['same_scaffold_kw']['kw_p']:.3e}")

    # ---- (b) transitions ----
    b = analysis_b_transitions(df)
    print("\n[b] MILESTONE-TO-MILESTONE TRANSITION step gaps")
    for label, r in b.items():
        print(f"  {label}:  KW p={r['kw_p']:.2e}  rank(short->long)={r['rank_fastest_first']}")
        for code in [CODE[x] for x in BUNDLE_ORDER]:
            pb = r["per_bundle"][code]
            print(f"      {code}: n_both={pb['n_both']:4d}  med_gap={pb['median_gap']:5.1f}  "
                  f"med_norm_gap={pb['median_norm_gap']:.4f}  neg={pb['n_negative_gap']}")

    # ---- (c) reach order ----
    c = analysis_c_reach_order(df)
    print("\n[c] REACH-ORDER signature over m1/m2/m3 (trajectories reaching all 3)")
    for code in [CODE[x] for x in BUNDLE_ORDER]:
        r = c[code]
        print(f"  {code}: n={r['n_all3_reached']:4d}  canonical(1<2<3)={r['pct_canonical_order']}%  "
              f"raw-violation={r['pct_raw_violation_m1m2m3']}%  m1==m2 tie={r['pct_m1_eq_m2_tie']}%")
        print(f"        top sigs: {r['top_signatures']}")

    if args.json:
        # strip non-serializable arrays
        a_clean = {k: v for k, v in a.items() if not k.startswith("_")}
        blob = {
            "diagnosis": diag,
            "a_normalized_m2": a_clean,
            "a_contrasts": {kk: vv for kk, vv in cc.items()},
            "b_transitions": b,
            "c_reach_order": c,
        }
        args.json.write_text(json.dumps(blob, indent=2, default=str))
        print(f"\nJSON -> {args.json}")


if __name__ == "__main__":
    main()
