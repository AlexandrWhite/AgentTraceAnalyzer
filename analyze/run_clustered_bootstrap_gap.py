#!/usr/bin/env python3
"""Task-clustered bootstrap CIs on the FR-minus-RR non-strong gap per divergence layer."""
from __future__ import annotations

import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

TraceProbe = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TraceProbe))
sys.path.insert(0, str(TraceProbe / "experiments" / "analyze"))
sys.path.insert(0, str(TraceProbe / "experiments" / "analyze"))

import run_success_vs_fail as svf          # noqa: E402
import run_function_rr_control as frr      # noqa: E402  (build_rr_pairs)
from run_converge import compare_pair      # noqa: E402
import probe_symbol_fileselection as probe  # noqa: E402

# repoint the symbol probe at the canonical TraceProbe-root data dirs
probe.REQ_DIR = TraceProbe / "data" / "requirements"
probe.PATCH_DIR = TraceProbe / "data" / "patch"

B = 10000
SEED = 20260622
CONVERGE_LAYERS = ("file_selection", "edit_stability", "completion_quality")

OUT_DIR = TraceProbe / "experiments" / "analyze" / "clustered_bootstrap_results"
TEX_DIR = TraceProbe / "experiments" / "analyze" / "analysis_results"


# ---------------------------------------------------------------------------
# Pair construction
# ---------------------------------------------------------------------------

def all_combo_pairs(resolved):
    """Return (rr_pairs, fr_pairs) using ALL combinations per task.

    rr: all C(wins, 2) resolved-resolved pairs.
    fr: all (resolved x failed) pairs, oriented ref=resolved / cmp=failed.
    """
    rr, fr = [], []
    for iid in sorted(resolved):
        d = resolved[iid]
        wins = [a for a in svf.AGENTS if d.get(a) is True]
        losses = [a for a in svf.AGENTS if d.get(a) is False]
        for a, b in combinations(wins, 2):
            rr.append((iid, a, b))
        for w in wins:
            for l in losses:
                fr.append((iid, w, l))
    return rr, fr


# ---------------------------------------------------------------------------
# Per-pair non-strong indicators, keyed by task (for clustering)
# A pair contributes (is_opportunity, is_nonstrong). Rates are over opportunities.
# ---------------------------------------------------------------------------

def converge_indicators(pairs, layer):
    """task_id -> list of (opp=1, nonstrong) for the given compare_pair layer.

    Every compare_pair verdict is an opportunity (verdict in
    {strong, moderate, weak, n/a}); non-strong = verdict != 'strong'.
    """
    by_task = defaultdict(list)
    for iid, ref, cmp in pairs:
        rep = compare_pair(iid, ref, cmp)
        if "error" in rep:
            continue
        verdict = rep.get("eval_layers", {}).get(layer, {}).get("verdict", "n/a")
        by_task[iid].append((1, 1 if verdict != "strong" else 0))
    return by_task


def symbol_indicators(pairs):
    """task_id -> list of (opportunity, nonstrong) for the symbol/function layer.

    Opportunity excludes 'no_opportunity' verdicts; non-strong = 'non_strong'.
    """
    by_task = defaultdict(list)
    for iid, ref, cmp in pairs:
        v = probe.process_pair(iid, ref, cmp)
        if v["verdict"] == "no_opportunity":
            continue
        by_task[iid].append((1, 1 if v["verdict"] == "non_strong" else 0))
    return by_task


# ---------------------------------------------------------------------------
# Clustered bootstrap
# ---------------------------------------------------------------------------

def _pooled_rate(by_task, task_ids):
    """Pooled non-strong rate over the opportunities in the given task ids
    (task ids may repeat -> their pairs are counted with multiplicity).

    This weights each PAIR (opportunity) equally; it is the difference of pooled
    ratios whose headline counts are e.g. 139/411 (FR) and 255/1762 (RR)."""
    opp = ns = 0
    for t in task_ids:
        for o, n in by_task.get(t, ()):  # noqa: E741
            opp += o
            ns += n
    return (ns / opp) if opp else np.nan, opp


def _taskmean_rate(by_task, task_ids):
    """Unweighted mean over tasks of each task's own non-strong fraction.

    This weights each TASK equally (collapsing its all-combinations pairs to one
    per-task rate first), so a task with many pairs does not dominate. It is the
    cluster-robust estimand the function-selection headline gap (+15.9pp) uses."""
    rates = []
    for t in task_ids:
        cell = by_task.get(t, ())
        opp = sum(o for o, _ in cell)
        ns = sum(n for _, n in cell)
        if opp:
            rates.append(ns / opp)
    return (float(np.mean(rates)) if rates else np.nan), len(rates)


def point_estimate(fr_by_task, rr_by_task, estimand="pooled"):
    rate_fn = _pooled_rate if estimand == "pooled" else _taskmean_rate
    fr_rate, _ = rate_fn(fr_by_task, list(fr_by_task))
    rr_rate, _ = rate_fn(rr_by_task, list(rr_by_task))
    # report pooled counts regardless of estimand (these are the headline n's)
    fr_ns = sum(n for v in fr_by_task.values() for _, n in v)
    rr_ns = sum(n for v in rr_by_task.values() for _, n in v)
    fr_opp = sum(o for v in fr_by_task.values() for o, _ in v)
    rr_opp = sum(o for v in rr_by_task.values() for o, _ in v)
    return {
        "estimand": estimand,
        "fr_rate": fr_rate, "fr_ns": fr_ns, "fr_opp": fr_opp,
        "rr_rate": rr_rate, "rr_ns": rr_ns, "rr_opp": rr_opp,
        "n_fr_tasks": len(fr_by_task), "n_rr_tasks": len(rr_by_task),
        "gap_pp": (fr_rate - rr_rate) * 100.0,
    }


def clustered_bootstrap(fr_by_task, rr_by_task, B=B, seed=SEED, estimand="pooled"):
    """Resample the union of tasks with replacement; recompute FR/RR rates from
    each resampled task's pairs. Returns gap-distribution stats (pp).

    estimand='pooled'   -> each pair weighted equally (difference of pooled ratios)
    estimand='taskmean' -> each task weighted equally (cluster-robust; collapses a
                           task's all-combinations pairs to one per-task rate first)

    Tasks that contribute only to FR or only to RR still get resampled from the
    shared task universe, so the FR and RR rates are computed on the SAME
    resampled task multiset (preserving task-level coupling)."""
    rate_fn = _pooled_rate if estimand == "pooled" else _taskmean_rate
    rng = np.random.default_rng(seed)
    tasks = sorted(set(fr_by_task) | set(rr_by_task))
    tasks_arr = np.array(tasks, dtype=object)
    n_tasks = len(tasks_arr)

    gaps = np.empty(B, dtype=float)
    valid = 0
    for b in range(B):
        idx = rng.integers(0, n_tasks, size=n_tasks)
        sampled = tasks_arr[idx]
        fr_rate, fr_n = rate_fn(fr_by_task, sampled)
        rr_rate, rr_n = rate_fn(rr_by_task, sampled)
        if fr_n == 0 or rr_n == 0 or fr_rate != fr_rate or rr_rate != rr_rate:
            gaps[b] = np.nan
            continue
        gaps[b] = (fr_rate - rr_rate) * 100.0
        valid += 1
    gaps_ok = gaps[~np.isnan(gaps)]
    lo, hi = np.percentile(gaps_ok, [2.5, 97.5])
    return {
        "ci_lo": lo, "ci_hi": hi,
        "boot_mean": float(np.mean(gaps_ok)),
        "boot_median": float(np.median(gaps_ok)),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "n_valid": int(valid), "B": B,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    resolved = svf.load_resolved()

    # --- FR / RR pair sets -------------------------------------------------
    fr_single = svf.build_pooled(resolved)        # one failed-vs-resolved / task
    rr_single = frr.build_rr_pairs(resolved)      # first-two-resolved / task
    rr_all, fr_all = all_combo_pairs(resolved)    # all-combinations (function layer)

    print(f"Converge layers: FR(single)={len(fr_single)} RR(single)={len(rr_single)}")
    print(f"Function layer : FR(all)={len(fr_all)} RR(all)={len(rr_all)}\n")

    rows = []  # (label, point, boot)

    # --- three Converge eval layers (one pair / task) ----------------------
    for layer in CONVERGE_LAYERS:
        fr_by = converge_indicators(fr_single, layer)
        rr_by = converge_indicators(rr_single, layer)
        pt = point_estimate(fr_by, rr_by)
        bs = clustered_bootstrap(fr_by, rr_by)
        rows.append((layer, pt, bs))
        print(f"[{layer}]")
        print(f"  FR non-strong {pt['fr_ns']}/{pt['fr_opp']} = {pt['fr_rate']*100:.1f}%   "
              f"RR {pt['rr_ns']}/{pt['rr_opp']} = {pt['rr_rate']*100:.1f}%")
        print(f"  gap (pooled) = {pt['gap_pp']:+.1f}pp   "
              f"clustered-bootstrap mean = {bs['boot_mean']:+.1f}pp   "
              f"95% CI [{bs['ci_lo']:+.1f}, {bs['ci_hi']:+.1f}]   "
              f"excludes 0: {bs['excludes_zero']}\n")

    # --- function (symbol) selection, ALL-combinations ---------------------
    # Headline estimand is the cluster-robust TASK-MEAN gap (each task weighted
    # equally) since all-combinations pairs sharing a task are non-independent.
    # We also report the POOLED-ratio difference (each pair weighted equally),
    # whose counts are the 139/411 (FR) and 255/1762 (RR) headline rates.
    fr_by = symbol_indicators(fr_all)
    rr_by = symbol_indicators(rr_all)

    pt_pool = point_estimate(fr_by, rr_by, estimand="pooled")
    bs_pool = clustered_bootstrap(fr_by, rr_by, estimand="pooled")
    pt = point_estimate(fr_by, rr_by, estimand="taskmean")
    bs = clustered_bootstrap(fr_by, rr_by, estimand="taskmean")
    pt["pooled"] = pt_pool
    pt["pooled_bs"] = bs_pool
    rows.append(("function_selection", pt, bs))
    print("[function_selection]  (ALL-combinations; task-clustered)")
    print(f"  POOLED counts: FR non-strong {pt['fr_ns']}/{pt['fr_opp']} = "
          f"{pt_pool['fr_rate']*100:.1f}%   RR {pt['rr_ns']}/{pt['rr_opp']} = "
          f"{pt_pool['rr_rate']*100:.1f}%")
    print(f"  pooled-ratio gap   = {pt_pool['gap_pp']:+.1f}pp  "
          f"clustered-bootstrap 95% CI [{bs_pool['ci_lo']:+.1f}, {bs_pool['ci_hi']:+.1f}]  "
          f"excludes 0: {bs_pool['excludes_zero']}")
    print(f"  task-mean: FR {pt['fr_rate']*100:.1f}% ({pt['n_fr_tasks']} tasks)  "
          f"RR {pt['rr_rate']*100:.1f}% ({pt['n_rr_tasks']} tasks)")
    print(f"  task-mean gap (HEADLINE) = {pt['gap_pp']:+.1f}pp  "
          f"clustered-bootstrap mean = {bs['boot_mean']:+.1f}pp  "
          f"95% CI [{bs['ci_lo']:+.1f}, {bs['ci_hi']:+.1f}]  "
          f"excludes 0: {bs['excludes_zero']}\n")

    # --- write artifacts ---------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    L = []
    L.append("=" * 78)
    L.append("TASK-CLUSTERED BOOTSTRAP CI on (FR non-strong rate - RR non-strong rate)")
    L.append(f"B={B} reps, resampling tasks with replacement, seed={SEED}")
    L.append("FR = failed-vs-resolved same-task pairs; RR = resolved-vs-resolved control")
    L.append("=" * 78)
    L.append("")
    for label, pt, bs in rows:
        L.append(f"[{label}]")
        L.append(f"  FR non-strong = {pt['fr_ns']}/{pt['fr_opp']} = "
                 f"{pt['pooled']['fr_rate']*100 if 'pooled' in pt else pt['fr_rate']*100:.1f}%")
        L.append(f"  RR non-strong = {pt['rr_ns']}/{pt['rr_opp']} = "
                 f"{pt['pooled']['rr_rate']*100 if 'pooled' in pt else pt['rr_rate']*100:.1f}%")
        if "pooled" in pt:
            # function layer: report both estimands
            L.append(f"  -- pooled-ratio (each pair weighted equally) --")
            L.append(f"     gap = {pt['pooled']['gap_pp']:+.1f}pp   "
                     f"95% CI [{pt['pooled_bs']['ci_lo']:+.1f}, {pt['pooled_bs']['ci_hi']:+.1f}]   "
                     f"excludes 0 = {pt['pooled_bs']['excludes_zero']}")
            L.append(f"  -- task-mean (each task weighted equally; HEADLINE, "
                     f"cluster-robust) --")
            L.append(f"     FR task-mean = {pt['fr_rate']*100:.1f}% ({pt['n_fr_tasks']} tasks)   "
                     f"RR task-mean = {pt['rr_rate']*100:.1f}% ({pt['n_rr_tasks']} tasks)")
        L.append(f"  gap (point)               = {pt['gap_pp']:+.1f}pp")
        L.append(f"  clustered-bootstrap mean  = {bs['boot_mean']:+.1f}pp")
        L.append(f"  clustered-bootstrap median= {bs['boot_median']:+.1f}pp")
        L.append(f"  95% CI                    = [{bs['ci_lo']:+.1f}, {bs['ci_hi']:+.1f}]")
        L.append(f"  excludes 0                = {bs['excludes_zero']}  "
                 f"(valid reps {bs['n_valid']}/{bs['B']})")
        L.append("")
    summary = "\n".join(L)
    (OUT_DIR / "summary.txt").write_text(summary + "\n")

    tex = []
    tex.append("% Auto-generated by run_clustered_bootstrap_gap.py - do not hand-edit.")
    tex.append("% layer & FR%% & RR%% & gap(pp) & 95%% CI & excl.0")
    for label, pt, bs in rows:
        safe = label.replace("_", r"\_")
        excl = "yes" if bs["excludes_zero"] else "no"
        # FR%/RR% columns use pooled rates (the headline counts); gap+CI use the
        # row's reported estimand (task-mean for function, pooled for the rest).
        fr_pct = pt["pooled"]["fr_rate"] * 100 if "pooled" in pt else pt["fr_rate"] * 100
        rr_pct = pt["pooled"]["rr_rate"] * 100 if "pooled" in pt else pt["rr_rate"] * 100
        tex.append(
            f"{safe} & {fr_pct:.1f}\\% & {rr_pct:.1f}\\% & "
            f"{pt['gap_pp']:+.1f} & [{bs['ci_lo']:+.1f},\\,{bs['ci_hi']:+.1f}] & {excl} \\\\"
        )
    (TEX_DIR / "clustered_bootstrap_gap.tex").write_text("\n".join(tex) + "\n")

    print("Artifacts written:")
    print(f"  {OUT_DIR/'summary.txt'}")
    print(f"  {TEX_DIR/'clustered_bootstrap_gap.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
