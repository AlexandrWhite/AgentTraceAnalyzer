#!/usr/bin/env python3
"""Pro external-validity replication of the Verified FUNCTION-granular same-task"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ANALYZE = Path(__file__).resolve().parent
TraceProbe = ANALYZE.parents[1]

# Reuse the frozen Verified toolchain verbatim (no re-implementation).
sys.path.insert(0, str(TraceProbe / "experiments" / "analyze"))
from symbol_resolve import resolve_patch_symbols  # noqa: E402
from probe_symbol_fileselection import (  # noqa: E402
    symbol_selection_verdict,
    _files_in_patch,
    _GOLD_FILE_RE,
)

# Fixed bundle order — identical to run_success_vs_fail.AGENTS so build_pooled /
# build_rr "first-resolved" / "first-failed" tie-breaks match Verified exactly.
AGENTS = ("claude_code", "codex", "opencode_opus", "opencode_gpt", "opencode_glm")

# ---- Pro data locations -
PRO_TASKS = TraceProbe / "experiments" / "collect" / "tasks" / "swebench_pro_python.json"
_COLLECT_CANDIDATES = (
    TraceProbe / "experiments" / "collect",
)

# Verified reference numbers (from the paper / run_function_rr_control.py).
VERIFIED_FR_PCT = 32.1
VERIFIED_RR_PCT = 9.3


def _first_existing(*paths: Path) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def _resolve_dirs() -> tuple[Path | None, Path | None]:
    """Return (patches_dir, results_dir) using the first collect tree that has them."""
    patches = results = None
    for base in _COLLECT_CANDIDATES:
        pp, rr = base / "patches", base / "results"
        if patches is None and pp.exists():
            patches = pp
        if results is None and rr.exists():
            results = rr
    return patches, results


# ---- statistics ------------------------------------------------------------

def wilson(k: int, n: int):
    """Wilson 95% CI for a binomial proportion. Returns (p, lo, hi)."""
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d
    return (p, center - half, center + half)


# ---- data loading ----------------------------------------------------------

def load_gold_patches() -> dict[str, str]:
    """instance_id -> gold patch (the `patch` field of swebench_pro_python.json)."""
    if not PRO_TASKS.exists():
        raise SystemExit(f"missing Pro tasks file: {PRO_TASKS}")
    tasks = json.loads(PRO_TASKS.read_text())
    return {t["instance_id"]: (t.get("patch") or "") for t in tasks}


def load_resolved(results_dir: Path | None) -> dict[str, dict[str, bool]]:
    """instance_id -> {agent: resolved_bool}, from results/eval_<bundle>_pro.json.

    SWE-bench convention: an instance with no entry for a bundle means that bundle
    produced no (gradeable) patch -> NOT resolved. We DO NOT fold those in as False
    here, because build_pooled / build_rr need a *failed* bundle to actually have a
    patch to compare against; a bundle with no patch has no cmp_files and would only
    ever yield `no_opportunity`. So we keep the resolved map to the bundles that have
    an explicit graded verdict, exactly mirroring Verified (whose features CSV only
    has rows for bundles with a trajectory).
    """
    resolved: dict[str, dict[str, bool]] = defaultdict(dict)
    if results_dir is None:
        return resolved
    for agent in AGENTS:
        f = results_dir / f"eval_{agent}_pro.json"
        if not f.exists():
            continue
        try:
            d = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        for iid, r in d.items():
            resolved[iid][agent] = bool(r)
    return resolved


def newest_valid_patch(patches_dir: Path | None, iid: str, agent: str) -> str:
    """Agent's FINAL patch for (iid, agent): the latest timestamped run's diff that
    actually carries diff content. Mirrors eval_pro_taskmajor.newest_valid_patch so we
    grade/compare the SAME patch the eval used.
    """
    if patches_dir is None or not patches_dir.exists():
        return ""
    found = []
    for run in sorted(patches_dir.glob("*")):
        p = run / f"{iid}__{agent}.diff"
        if p.is_file():
            try:
                t = p.read_text(errors="ignore")
            except OSError:
                continue
            if "diff --git" in t or "+++ " in t:
                found.append(t)
    return found[-1] if found else ""


# ---- pair building (identical rules to Verified) ---------------------------

def build_pooled(resolved: dict[str, dict[str, bool]]) -> list[tuple[str, str, str]]:
    """Failed-vs-resolved (FR) pooled set: per task with >=1 resolved AND >=1 failed
    bundle, take the FIRST resolved (ref) and FIRST failed (cmp) in AGENTS order.
    Verbatim port of run_success_vs_fail.build_pooled.
    """
    out: list[tuple[str, str, str]] = []
    for iid in sorted(resolved):
        d = resolved[iid]
        wins = [a for a in AGENTS if d.get(a) is True]
        losses = [a for a in AGENTS if d.get(a) is False]
        if not wins or not losses:
            continue
        out.append((iid, wins[0], losses[0]))
    return out


def build_rr_pairs(resolved: dict[str, dict[str, bool]]) -> list[tuple[str, str, str]]:
    """Resolved-vs-resolved (RR) control: per task with >=2 resolved bundles, the
    first two resolved in AGENTS order. Verbatim port of
    run_function_rr_control.build_rr_pairs.
    """
    out: list[tuple[str, str, str]] = []
    for iid in sorted(resolved):
        wins = [a for a in AGENTS if resolved[iid].get(a) is True]
        if len(wins) >= 2:
            out.append((iid, wins[0], wins[1]))
    return out


# ---- per-pair processing (Pro-data analogue of probe.process_pair) ---------

def process_pair(iid, ref_agent, cmp_agent, gold_patches, patches_dir):
    """Resolve functions and compute the symbol_selection_verdict for one pair, using
    Pro data sources. Returns the verdict dict + hunk-coverage, mirroring
    probe_symbol_fileselection.process_pair but pointed at Pro patches.
    """
    gold = gold_patches.get(iid, "")
    ref = newest_valid_patch(patches_dir, iid, ref_agent)
    cmp = newest_valid_patch(patches_dir, iid, cmp_agent)

    anchor_files = set(_GOLD_FILE_RE.findall(gold))
    gold_res = resolve_patch_symbols(gold)
    ref_res = resolve_patch_symbols(ref)
    cmp_res = resolve_patch_symbols(cmp)

    gold_syms = {(f, s) for (f, s) in gold_res.pairs if f in anchor_files}

    v = symbol_selection_verdict(
        anchor_files=anchor_files,
        ref_files=_files_in_patch(ref),
        cmp_files=_files_in_patch(cmp),
        gold_syms=gold_syms,
        ref_syms=ref_res.pairs,
        cmp_syms=cmp_res.pairs,
    )
    hunks = ref_res.n_hunks + cmp_res.n_hunks
    res = ref_res.n_resolved + cmp_res.n_resolved
    v["hunk_coverage"] = (res / hunks) if hunks else float("nan")
    v["ref_has_patch"] = bool(ref)
    v["cmp_has_patch"] = bool(cmp)
    v["gold_has_anchor"] = bool(anchor_files)
    return v


# ---- rate computation ------------------------------------------------------

def rate(pairs, gold_patches, patches_dir):
    """Return (non_strong, opportunities, rows, hunk_covs)."""
    ns = opp = 0
    rows = []
    covs = []
    for iid, ref, cmp in pairs:
        v = process_pair(iid, ref, cmp, gold_patches, patches_dir)
        row = {
            "instance_id": iid, "ref_agent": ref, "cmp_agent": cmp,
            "verdict": v["verdict"], "n_shared_files": v["n_shared_files"],
            "n_gold_in_shared": v["n_gold_in_shared"],
            "n_ref_hit": v["n_ref_hit"], "n_cmp_hit": v["n_cmp_hit"],
            "ref_has_patch": v["ref_has_patch"], "cmp_has_patch": v["cmp_has_patch"],
            "hunk_coverage": (f"{v['hunk_coverage']:.3f}"
                              if v["hunk_coverage"] == v["hunk_coverage"] else ""),
        }
        rows.append(row)
        if v["hunk_coverage"] == v["hunk_coverage"]:
            covs.append(v["hunk_coverage"])
        if v["verdict"] == "no_opportunity":
            continue
        opp += 1
        if v["verdict"] == "non_strong":
            ns += 1
    return ns, opp, rows, covs


# ---- main ------------------------------------------------------------------

def main() -> int:
    gold_patches = load_gold_patches()
    n_tasks = len(gold_patches)
    patches_dir, results_dir = _resolve_dirs()
    resolved = load_resolved(results_dir)

    # --- data-availability accounting (be honest about the mapping gaps) ---
    eval_files = []
    if results_dir is not None:
        eval_files = [a for a in AGENTS if (results_dir / f"eval_{a}_pro.json").exists()]
    n_diffs = 0
    if patches_dir is not None:
        n_diffs = sum(1 for run in patches_dir.glob("*") if run.is_dir()
                      for _ in run.glob("*__*.diff"))
    n_with_verdict = len(resolved)

    print("Pro FUNCTION-granular same-task divergence — external-validity replication")
    print("=" * 78)
    print(f"Pro tasks (gold patches available): {n_tasks}")
    print(f"patches dir: {patches_dir if patches_dir else 'NOT FOUND'}")
    print(f"results dir: {results_dir if results_dir else 'NOT FOUND'}")
    print(f"eval_<bundle>_pro.json present for bundles: {eval_files or 'NONE'}")
    print(f"surviving agent .diff files under patches/: {n_diffs}")
    print(f"tasks with >=1 graded resolved verdict: {n_with_verdict}")
    print()

    fr = build_pooled(resolved)
    rr = build_rr_pairs(resolved)

    # If we cannot form pairs OR have no agent patches, the replication cannot run.
    # Report the gap precisely instead of emitting fabricated numbers.
    if not eval_files or n_diffs == 0 or not fr:
        print("DATA-INCOMPLETE — cannot compute the function-granular verdict.")
        print("-" * 78)
        missing = []
        if not eval_files:
            missing.append("resolved-status maps results/eval_<bundle>_pro.json "
                           "(needed to build FAILED-vs-RESOLVED and RR pairs)")
        if n_diffs == 0:
            missing.append("agent FINAL patches patches/<ts>/<iid>__<agent>.diff "
                           "(needed for ref/cmp edited files + touched functions)")
        if not fr and eval_files:
            missing.append("no discordant (>=1 resolved & >=1 failed) tasks could be "
                           "formed from the present verdicts")
        for m in missing:
            print(f"  MISSING: {m}")
        print()
        print("These are derived collection outputs deleted by the per-batch disk-")
        print("cleanup policy; the gold patches (266/266) and the analysis toolchain")
        print("are intact. Regenerate/restore the patches + eval JSONs (Pro collection")
        print("+ eval_pro_taskmajor.py) and re-run this script to obtain the numbers.")
        # still write what we can (the availability summary) for provenance
        _write_json({
            "status": "data_incomplete",
            "n_pro_tasks": n_tasks,
            "patches_dir": str(patches_dir) if patches_dir else None,
            "results_dir": str(results_dir) if results_dir else None,
            "eval_bundles_present": eval_files,
            "n_agent_diffs": n_diffs,
            "n_tasks_with_verdict": n_with_verdict,
            "n_FR_pairs": len(fr), "n_RR_pairs": len(rr),
            "verified_FR_pct": VERIFIED_FR_PCT, "verified_RR_pct": VERIFIED_RR_PCT,
            "missing": missing,
        })
        return 2

    # --- full replication path (inputs present) ---
    fr_ns, fr_opp, fr_rows, fr_covs = rate(fr, gold_patches, patches_dir)
    rr_ns, rr_opp, rr_rows, rr_covs = rate(rr, gold_patches, patches_dir)

    fr_p, fr_lo, fr_hi = wilson(fr_ns, fr_opp)
    rr_p, rr_lo, rr_hi = wilson(rr_ns, rr_opp)
    all_covs = fr_covs + rr_covs
    mean_cov = (sum(all_covs) / len(all_covs)) if all_covs else float("nan")

    # frac of 266 tasks actually usable = tasks appearing in >=1 opportunity pair
    used_iids = {r["instance_id"] for r in fr_rows + rr_rows
                 if r["verdict"] != "no_opportunity"}
    frac_used = len(used_iids) / n_tasks if n_tasks else 0.0

    print(f"FR pairs: {len(fr)}   RR pairs: {len(rr)}")
    print(f"mean hunk-resolution coverage (ref+cmp patches): "
          f"{mean_cov*100:.1f}%" if mean_cov == mean_cov else "coverage: n/a")
    print()
    print(f"FR (failed-vs-resolved) function-non-strong: {fr_ns}/{fr_opp} = "
          f"{fr_p*100:.1f}%  [Wilson95 {fr_lo*100:.1f}, {fr_hi*100:.1f}]   "
          f"(Verified = {VERIFIED_FR_PCT}%)")
    print(f"RR (resolved-vs-resolved)  function-non-strong: {rr_ns}/{rr_opp} = "
          f"{rr_p*100:.1f}%  [Wilson95 {rr_lo*100:.1f}, {rr_hi*100:.1f}]   "
          f"(Verified = {VERIFIED_RR_PCT}%)")
    print()

    # Replication verdict: failure-specificity REPLICATES iff FR >> RR with FR's
    # Wilson lower bound above RR's Wilson upper bound (non-overlapping CIs, FR higher).
    replicates = (fr_opp > 0 and rr_opp > 0 and fr_p > rr_p and fr_lo > rr_hi)
    direction = (fr_opp > 0 and rr_opp > 0 and fr_p > rr_p)
    print(f"tasks usable (in >=1 opportunity): {len(used_iids)}/{n_tasks} "
          f"({frac_used*100:.1f}%)")
    print(f"FAILURE-SPECIFICITY (FR >> RR) REPLICATES on Pro: "
          f"{'YES' if replicates else ('DIRECTION-ONLY (CIs overlap)' if direction else 'NO')}")

    # write artifacts
    out_csv = ANALYZE / "pro_function_granular_pairs.csv"
    all_rows = [{**r, "contrast": "FR"} for r in fr_rows] + \
               [{**r, "contrast": "RR"} for r in rr_rows]
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    _write_json({
        "status": "ok",
        "n_pro_tasks": n_tasks,
        "n_FR_pairs": len(fr), "n_RR_pairs": len(rr),
        "FR_non_strong": fr_ns, "FR_opportunities": fr_opp,
        "FR_pct": round(fr_p * 100, 1),
        "FR_wilson95": [round(fr_lo * 100, 1), round(fr_hi * 100, 1)],
        "RR_non_strong": rr_ns, "RR_opportunities": rr_opp,
        "RR_pct": round(rr_p * 100, 1),
        "RR_wilson95": [round(rr_lo * 100, 1), round(rr_hi * 100, 1)],
        "mean_hunk_coverage_pct": (round(mean_cov * 100, 1) if mean_cov == mean_cov else None),
        "tasks_usable": len(used_iids), "frac_tasks_usable": round(frac_used, 3),
        "verified_FR_pct": VERIFIED_FR_PCT, "verified_RR_pct": VERIFIED_RR_PCT,
        "replicates_failure_specificity": replicates,
        "direction_only": (direction and not replicates),
    })
    print(f"\nwrote {out_csv}")
    return 0


def _write_json(obj) -> None:
    (ANALYZE / "pro_function_granular.json").write_text(json.dumps(obj, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
