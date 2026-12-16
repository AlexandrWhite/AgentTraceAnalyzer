#!/usr/bin/env python3
"""EMPIRICAL ROBUSTNESS PROBE: does a Needleman-Wunsch aligner change the"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import traceprobe.converge.alignment as alignment_mod
from traceprobe.converge.alignment import align_trajectories as lcs_align
from traceprobe.insight.loaders import load_trajectory
from traceprobe.insight.parser import parse_steps
from traceprobe.converge.canonical import canonicalize_steps, assign_effect_labels

import run_success_vs_fail as svf
from run_success_vs_fail import (
    load_resolved, build_pooled, run_pairs, aggregate, LAYERS,
)
from nw_aligner import NWCosts, nw_align_trajectories
import run_converge

# Headline LCS baselines (from the shipped success_vs_fail / same_outcome runs).
LCS_DISCORDANT = {"file_selection": 63.7, "edit_stability": 34.5, "completion_quality": 49.1}
LCS_RR = {"file_selection": 92.6, "edit_stability": 36.0, "completion_quality": 38.7}


# ---------------------------------------------------------------------------
# Stage A/B helpers: load canonical action pairs directly
# ---------------------------------------------------------------------------

def _canon(agent: str, iid: str):
    """Load + canonicalize + effect-label one trajectory. None if missing."""
    path = run_converge.find_trajectory(agent, iid)
    if path is None:
        return None
    raw = load_trajectory(str(path))
    steps = parse_steps(raw)
    if not steps:
        return None
    actions = canonicalize_steps(steps)
    assign_effect_labels(actions, steps)
    return actions


def _matched_set(aln: dict) -> set[tuple[int, int]]:
    return set(tuple(p) for p in aln["matched_pairs"])


def stage_a_calibration(pairs, sample: int) -> tuple[bool, list[str]]:
    """NW(lcs_unit) must reproduce LCS matched_pairs cell-for-cell."""
    lines = []
    lcs_costs = NWCosts.lcs_unit()
    ok = True
    n_checked = 0
    n_pair_actions = 0
    for iid, ref_agent, cmp_agent in pairs[:sample]:
        ref = _canon(ref_agent, iid)
        cmp = _canon(cmp_agent, iid)
        if ref is None or cmp is None:
            continue
        lcs = lcs_align(ref, cmp)
        nw = nw_align_trajectories(ref, cmp, lcs_costs)
        s_lcs, s_nw = _matched_set(lcs), _matched_set(nw)
        n_checked += 1
        n_pair_actions += len(s_lcs)
        if s_lcs != s_nw:
            ok = False
            only_lcs = sorted(s_lcs - s_nw)[:5]
            only_nw = sorted(s_nw - s_lcs)[:5]
            lines.append(
                f"  [MISMATCH] {iid} {ref_agent}->{cmp_agent}: "
                f"|LCS|={len(s_lcs)} |NW|={len(s_nw)} "
                f"only_in_LCS={only_lcs} only_in_NW={only_nw}"
            )
    head = (f"STAGE A -- calibration self-check (NW lcs_unit == shipped LCS)\n"
            f"  pairs checked: {n_checked}   total matched pairs compared: {n_pair_actions}\n"
            f"  RESULT: {'PASS -- NW(lcs_unit) reproduces LCS exactly' if ok else 'FAIL -- see mismatches'}")
    return ok, [head] + lines


def stage_b_spans(pairs, sample: int) -> list[str]:
    """Alignment-level divergence spans: LCS vs typed-NW on a sample."""
    typed = NWCosts.typed()
    tot_lcs_matched = tot_lcs_extra = 0
    tot_nw_matched = tot_nw_sub = tot_nw_extra = 0
    n = 0
    rows = []
    for iid, ref_agent, cmp_agent in pairs[:sample]:
        ref = _canon(ref_agent, iid)
        cmp = _canon(cmp_agent, iid)
        if ref is None or cmp is None:
            continue
        n += 1
        lcs = lcs_align(ref, cmp)
        nw = nw_align_trajectories(ref, cmp, typed)
        lm, le = len(lcs["matched_pairs"]), len(lcs["extra"])
        nm, ne = len(nw["matched_pairs"]), len(nw["extra"])
        ns = nw["_spans"]["substituted"]
        tot_lcs_matched += lm
        tot_lcs_extra += le
        tot_nw_matched += nm
        tot_nw_sub += ns
        tot_nw_extra += ne
        if len(rows) < 12:
            rows.append(
                f"  {iid[:42]:<42} LCS(m={lm:>3} extra={le:>3})  "
                f"NW(m={nm:>3} sub={ns:>3} extra={ne:>3})  dExtra={ne - le:+d}"
            )
    out = [
        "STAGE B -- alignment-level divergence spans (LCS vs typed-NW)",
        f"  sample pairs: {n}",
        f"  LCS  : matched={tot_lcs_matched}  unmatched(extra)={tot_lcs_extra}",
        f"  NW   : matched={tot_nw_matched}  substituted={tot_nw_sub}  unmatched(extra)={tot_nw_extra}",
        f"  delta: matched {tot_nw_matched - tot_lcs_matched:+d}  "
        f"extra {tot_nw_extra - tot_lcs_extra:+d}  "
        f"(NW reclassifies {tot_nw_sub} LCS-gap actions as same-type substitutions)",
        "  per-pair sample:",
    ]
    return out + rows


# ---------------------------------------------------------------------------
# Stage C: full eval-layer re-run under NW
# ---------------------------------------------------------------------------

def _make_nw_align(costs: NWCosts):
    """Build an align_trajectories-compatible callable backed by NW."""
    def _aligner(reference, compared, fuzzy_commands=False):
        out = nw_align_trajectories(reference, compared, costs, fuzzy_commands)
        # build_comparison_report only reads matched_pairs/unrecovered/extra;
        # _spans is extra and harmless. Strip it to be safe / minimal.
        return {k: out[k] for k in ("matched_pairs", "unrecovered", "extra")}
    return _aligner


def _run_arm(pairs) -> dict:
    usable, errored = run_pairs(pairs)
    agg = aggregate(usable)
    return {"agg": agg, "n_usable": len(usable), "n_err": len(errored)}


def stage_c_eval_layers(resolved, sample_for_b) -> list[str]:
    pooled = build_pooled(resolved)
    # RR (resolved-vs-resolved) pairs, mirroring run_same_outcome_control.
    rr = []
    for iid in sorted(resolved):
        wins = [a for a in svf.AGENTS if resolved[iid].get(a) is True]
        if len(wins) >= 2:
            rr.append((iid, wins[0], wins[1]))

    typed = NWCosts.typed()
    nw_aligner = _make_nw_align(typed)

    # --- LCS arm (shipped) ---
    lcs_disc = _run_arm(pooled)
    lcs_rr = _run_arm(rr)

    # --- NW arm: monkeypatch the aligner the report path calls ---
    orig = alignment_mod.align_trajectories
    alignment_mod.align_trajectories = nw_aligner
    try:
        nw_disc = _run_arm(pooled)
        nw_rr = _run_arm(rr)
    finally:
        alignment_mod.align_trajectories = orig

    lines = []
    lines.append("STAGE C -- FULL EVAL-LAYER RE-RUN: LCS vs typed-NW")
    lines.append(f"  pooled discordant pairs: {lcs_disc['n_usable']} usable "
                 f"({lcs_disc['n_err']} err)   RR pairs: {lcs_rr['n_usable']} usable")
    lines.append("")
    lines.append("  DISCORDANT (failed-vs-resolved) POOLED -- %% non-strong")
    lines.append(f"  {'layer':<20}{'LCS':>9}{'NW':>9}{'delta':>10}")
    headline_holds = True
    for layer in LAYERS:
        l = lcs_disc["agg"]["layer_pct_nonstrong"][layer]
        nw = nw_disc["agg"]["layer_pct_nonstrong"][layer]
        lines.append(f"  {layer:<20}{l:>8.1f}%{nw:>8.1f}%{nw - l:>+9.1f}pp")

    # Headline ordering: file_selection must be the dominant non-strong layer.
    def _dominant(agg):
        return max(LAYERS, key=lambda L: agg["layer_pct_nonstrong"][L])
    lcs_dom = _dominant(lcs_disc["agg"])
    nw_dom = _dominant(nw_disc["agg"])
    lines.append("")
    lines.append(f"  Dominant non-strong layer:  LCS={lcs_dom}   NW={nw_dom}   "
                 f"{'(ORDERING HOLDS)' if lcs_dom == nw_dom else '(ORDERING CHANGED)'}")
    lines.append("")
    lines.append("  RR CONTROL (resolved-vs-resolved) -- %% non-strong")
    lines.append(f"  {'layer':<20}{'LCS':>9}{'NW':>9}{'delta':>10}")
    for layer in LAYERS:
        l = lcs_rr["agg"]["layer_pct_nonstrong"][layer]
        nw = nw_rr["agg"]["layer_pct_nonstrong"][layer]
        lines.append(f"  {layer:<20}{l:>8.1f}%{nw:>8.1f}%{nw - l:>+9.1f}pp")
    lines.append("")
    lines.append("  RR-CONTROL CONCLUSIONS (must hold under NW for robustness):")
    for arm_name, disc_arm, rr_arm in [("LCS", lcs_disc, lcs_rr), ("NW", nw_disc, nw_rr)]:
        fs_disc = disc_arm["agg"]["layer_pct_nonstrong"]["file_selection"]
        fs_rr = rr_arm["agg"]["layer_pct_nonstrong"]["file_selection"]
        cq_disc = disc_arm["agg"]["layer_pct_nonstrong"]["completion_quality"]
        cq_rr = rr_arm["agg"]["layer_pct_nonstrong"]["completion_quality"]
        fs_not_failure_specific = fs_rr >= fs_disc  # RR diverges at least as much
        cq_failure_leaning = cq_disc > cq_rr        # failures diverge MORE
        lines.append(
            f"    [{arm_name}] file_selection NOT failure-specific "
            f"(RR {fs_rr:.1f}% >= disc {fs_disc:.1f}%): "
            f"{'YES' if fs_not_failure_specific else 'NO'}    | "
            f"completion_quality failure-leaning "
            f"(disc {cq_disc:.1f}% > RR {cq_rr:.1f}%): "
            f"{'YES' if cq_failure_leaning else 'NO'}"
        )
    return lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=40,
                    help="Pairs to use for the Stage-A/B alignment-level checks.")
    args = ap.parse_args()

    resolved = load_resolved()
    pooled = build_pooled(resolved)
    print(f"Loaded {len(resolved)} tasks; {len(pooled)} pooled discordant pairs.\n")

    out: list[str] = []
    out.append("=" * 78)
    out.append("NW-ALIGNER ROBUSTNESS PROBE FOR THE SAME-TASK DIVERGENCE HEADLINE")
    out.append("=" * 78)
    out.append("")

    ok, a_lines = stage_a_calibration(pooled, args.sample)
    out.extend(a_lines)
    out.append("")
    out.extend(stage_b_spans(pooled, args.sample))
    out.append("")
    out.extend(stage_c_eval_layers(resolved, args.sample))
    out.append("")

    report = "\n".join(out)
    print(report)

    out_path = Path(__file__).resolve().parent / "nw_aligner_robustness.txt"
    out_path.write_text(report + "\n")
    print(f"\nArtifact written: {out_path}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
