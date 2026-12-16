#!/usr/bin/env python3
"""Earliest-divergence localization (pre-registered, descriptive extension of E3)."""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Reuse the exact pairing helpers + the canonicalization/alignment used by
# compare_pair. No re-implementation of any of these.
from experiments.analyze.run_success_vs_fail import (  # noqa: E402
    CONTRASTS, EXPECTED_DISCORDANT, EXPECTED_POOLED_TASKS,
    load_resolved, discordant_tasks, build_pooled,
)
from experiments.analyze.run_converge import (  # noqa: E402
    find_trajectory, load_and_canonicalize, _anchor_files_for,
    _run_catalog_divergence,
)
from traceprobe.converge.alignment import align_trajectories  # noqa: E402
from traceprobe.insight.detectors import _helpers as h  # noqa: E402

ANALYZE_DIR = PROJECT_ROOT / "experiments" / "analyze"
OUT_DIR = ANALYZE_DIR / "earliest_divergence_results"
SUMMARY_TXT = OUT_DIR / "summary.txt"
PER_PAIR_JSON = OUT_DIR / "per_pair.json"

LAYERS = ("file_selection", "edit_stability", "completion_quality")
# Report-order rank for deterministic tie-breaks (lower = earlier).
_LAYER_RANK = {name: i for i, name in enumerate(LAYERS)}

# Catalog divergence detector_id -> Converge eval layer. Grounded in
# eval_layers.py LAYER_DEFINITIONS + catalog.py legacy_aliases (see module
# docstring). ordering-inefficiency is an alignment-order pattern with no
# eval-layer metric, so it maps to a non-layer bucket.
_DETECTOR_LAYER = {
    "rapid-rewrite": "edit_stability",
    "iterative-refinement": "edit_stability",
    "off-anchor-exploration": "file_selection",
    "scope-drift": "file_selection",
    "dead-end-exploration": "completion_quality",
    "ordering-inefficiency": "ordering",
}
# Catalog tier rank for tie-breaking spans that cover k_div (higher = stronger).
_TIER_RANK = {"high": 3, "med": 2, "low": 1, None: 0}


# ---------------------------------------------------------------------------
# Per-pair localization
# ---------------------------------------------------------------------------

def _layer_for_action_type(action, anchor_norm: set[str]) -> str:
    """Fallback layer when no catalog divergence span covers k_div.

    Maps the canonical action_type of the first-divergence action to a layer,
    using the same intuition the eval layers encode:
      FILE_WRITE -> file_selection if off-anchor (scope-drift semantics) else
                    edit_stability
      FILE_READ / SEARCH / FETCH -> file_selection (file/anchor discovery)
      else (COMMAND/PLAN/NAVIGATE/AGENT_SPAWN/REASON) -> "other"
    """
    at = h.action_type(action)
    if at == "FILE_WRITE":
        tgt = h.normalize_pathish(h.target(action))
        if anchor_norm and tgt and not h.any_path_overlaps({tgt}, anchor_norm):
            return "file_selection"
        if anchor_norm and not tgt:
            return "edit_stability"
        # No anchor info: a write that the reference success did not make is an
        # edit-stability divergence by default (it is an extra/unmatched write).
        return "edit_stability"
    if at in ("FILE_READ", "SEARCH", "FETCH"):
        return "file_selection"
    return "other"


def localize_pair(instance_id: str, ref_agent: str, cmp_agent: str) -> dict:
    """Compute k_div, layer_div, k_fail, propagation for one (success, fail) pair.

    Returns a record dict; on a load/parse error returns {..., "error": str}.
    """
    rec: dict = {
        "instance_id": instance_id,
        "reference_agent": ref_agent,
        "compared_agent": cmp_agent,
    }
    ref_path = find_trajectory(ref_agent, instance_id)
    cmp_path = find_trajectory(cmp_agent, instance_id)
    if not ref_path or not cmp_path:
        rec["error"] = f"missing trajectory ref={ref_path is not None} cmp={cmp_path is not None}"
        return rec

    try:
        _, ref_actions, _ = load_and_canonicalize(ref_path)
        _, cmp_actions, _ = load_and_canonicalize(cmp_path)
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec

    anchor_files = _anchor_files_for(instance_id)
    anchor_norm = {h.normalize_pathish(p) for p in anchor_files} if anchor_files else set()

    # Lengths. L = non-REASON compared actions (alignment-relevant denominator).
    cmp_full_len = len(cmp_actions)
    cmp_nonreason_len = sum(1 for a in cmp_actions if a.action_type != "REASON")
    ref_full_len = len(ref_actions)
    rec["cmp_full_len"] = cmp_full_len
    rec["cmp_nonreason_len"] = cmp_nonreason_len
    rec["ref_full_len"] = ref_full_len

    # --- LCS alignment (same aligner compare_pair uses) ---
    alignment = align_trajectories(ref_actions, cmp_actions)
    extra = alignment["extra"]  # cmp positional indices unmatched by LCS
    rec["n_extra"] = len(extra)
    rec["n_matched"] = len(alignment["matched_pairs"])

    if not extra:
        # Failed run is an ordered subsequence of the success: no LCS divergence.
        rec["k_div"] = None
        rec["layer_div"] = None
        rec["k_fail"] = None
        rec["propagation"] = None
        rec["propagation_norm"] = None
        rec["propagation_norm_nonreason"] = None
        rec["no_divergence"] = True
        return rec

    k_div = min(extra)  # earliest unmatched compared action
    rec["k_div"] = k_div
    rec["no_divergence"] = False

    # --- layer_div via catalog divergence spans covering k_div ---
    catalog_counts, catalog_details = _run_catalog_divergence(
        ref_actions=ref_actions,
        cmp_actions=cmp_actions,
        anchor_files=anchor_files,
        instance_id=instance_id,
    )
    # Spans are (start,end) positional indices into cmp_actions (detection.py).
    # A span "localizes" k_div only if it is not the whole trajectory: the
    # ordering-inefficiency detector emits span=(0, len-1) for EVERY firing
    # (ordering_inefficiency.py:52) because it is a trajectory-global property,
    # not a localized event. Such a global span trivially covers any k_div and
    # carries no information about WHICH action the first divergence is, so we
    # exclude it from the covering-span selection and fall through to the
    # action-type mapping of the actual k_div action. (We still surface that
    # ordering-inefficiency fired, via the "ordering_global" note, so no
    # detection is silently dropped.)
    full_span = (0, cmp_full_len - 1)
    covering = [
        d for d in catalog_details
        if d["span"][0] <= k_div <= d["span"][1]
        and tuple(d["span"]) != full_span
    ]
    ordering_global = any(
        d["detector_id"] == "ordering-inefficiency" for d in catalog_details
    )
    rec["ordering_inefficiency_fired"] = ordering_global
    layer_src = None
    if covering:
        # Earliest start, then strongest tier, then layer report order.
        def _key(d):
            layer = _DETECTOR_LAYER.get(d["detector_id"], "other")
            return (
                d["span"][0],
                -_TIER_RANK.get(d.get("tier"), 0),
                _LAYER_RANK.get(layer, 99),
            )
        chosen = min(covering, key=_key)
        layer_div = _DETECTOR_LAYER.get(chosen["detector_id"], "other")
        layer_src = f"catalog:{chosen['detector_id']}@{tuple(chosen['span'])}"
    else:
        layer_div = _layer_for_action_type(cmp_actions[k_div], anchor_norm)
        layer_src = f"action_type:{h.action_type(cmp_actions[k_div])}"
    rec["layer_div"] = layer_div
    rec["layer_div_source"] = layer_src
    rec["k_div_action_type"] = h.action_type(cmp_actions[k_div])
    rec["k_div_effect_label"] = h.effect_label(cmp_actions[k_div])

    # --- k_fail: first effect_label == "failed" at or after k_div ---
    k_fail = None
    for j in range(k_div, cmp_full_len):
        if cmp_actions[j].effect_label == "failed":
            k_fail = j
            break
    censored = False
    if k_fail is None:
        k_fail = max(0, cmp_full_len - 1)  # trajectory end
        censored = True
    rec["k_fail"] = k_fail
    rec["k_fail_censored"] = censored  # True => no observed "failed" action

    # --- propagation ---
    # k_div/k_fail are full-list positions, so normalize by the full length to
    # keep the ratio in [0,1]; a non-REASON-denominator variant is secondary.
    propagation = k_fail - k_div
    rec["propagation"] = propagation
    rec["propagation_norm"] = (propagation / cmp_full_len) if cmp_full_len else 0.0
    rec["propagation_norm_nonreason"] = (propagation / cmp_nonreason_len) if cmp_nonreason_len else 0.0

    # k_div as a fraction of trajectory length (how early?). Full-list positions.
    rec["k_div_frac"] = (k_div / cmp_full_len) if cmp_full_len else 0.0
    rec["k_div_frac_nonreason"] = (k_div / cmp_nonreason_len) if cmp_nonreason_len else 0.0

    return rec


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _med_iqr(xs: list[float]) -> tuple[float, float, float]:
    """(median, q1, q3) for a list; (nan,nan,nan) when empty."""
    if not xs:
        return (float("nan"), float("nan"), float("nan"))
    s = sorted(xs)
    med = statistics.median(s)
    if len(s) >= 2:
        q = statistics.quantiles(s, n=4, method="inclusive")
        q1, q3 = q[0], q[2]
    else:
        q1 = q3 = s[0]
    return (med, q1, q3)


def aggregate(records: list[dict]) -> dict:
    """Aggregate localized records (errored records already filtered out)."""
    div = [r for r in records if not r.get("no_divergence") and r.get("k_div") is not None]
    n_total = len(records)
    n_div = len(div)
    n_nodiv = sum(1 for r in records if r.get("no_divergence"))

    kdiv_frac = [r["k_div_frac"] for r in div]
    prop = [r["propagation"] for r in div]
    prop_norm = [r["propagation_norm"] for r in div]
    layer_counts = Counter(r["layer_div"] for r in div)
    censored = sum(1 for r in div if r.get("k_fail_censored"))

    prop_ge3 = sum(1 for p in prop if p >= 3)
    propnorm_ge25 = sum(1 for p in prop_norm if p >= 0.25)

    med_prop, q1_prop, q3_prop = _med_iqr([float(p) for p in prop])
    med_pn, q1_pn, q3_pn = _med_iqr(prop_norm)
    med_kf, q1_kf, q3_kf = _med_iqr(kdiv_frac)

    # Most common layer among the three real eval layers (ordering/other broken
    # out separately but not eligible to be "the layer" for criterion 2).
    eval_layer_counts = {L: layer_counts.get(L, 0) for L in LAYERS}
    most_common_layer = None
    if any(eval_layer_counts.values()):
        most_common_layer = max(
            LAYERS, key=lambda L: (eval_layer_counts[L], -_LAYER_RANK[L])
        )

    return {
        "n_total": n_total,
        "n_divergent": n_div,
        "n_no_divergence": n_nodiv,
        "k_div_frac": {"median": med_kf, "q1": q1_kf, "q3": q3_kf},
        "propagation_steps": {"median": med_prop, "q1": q1_prop, "q3": q3_prop},
        "propagation_norm": {"median": med_pn, "q1": q1_pn, "q3": q3_pn},
        "layer_counts": dict(layer_counts),
        "eval_layer_counts": eval_layer_counts,
        "most_common_layer": most_common_layer,
        "pct_prop_ge3": (100.0 * prop_ge3 / n_div) if n_div else 0.0,
        "pct_propnorm_ge25": (100.0 * propnorm_ge25 / n_div) if n_div else 0.0,
        "n_kfail_censored": censored,
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_block(name: str, factor: str, agg: dict) -> str:
    L = []
    L.append(f"### {name}  ({factor})")
    L.append(f"N pairs: {agg['n_total']}   divergent: {agg['n_divergent']}   "
             f"no-divergence: {agg['n_no_divergence']}   "
             f"k_fail censored (no failed action): {agg['n_kfail_censored']}")
    kf = agg["k_div_frac"]
    L.append(f"k_div as fraction of traj length:  median={kf['median']:.3f}  "
             f"IQR=[{kf['q1']:.3f}, {kf['q3']:.3f}]")
    ps = agg["propagation_steps"]
    L.append(f"propagation (steps):               median={ps['median']:.1f}  "
             f"IQR=[{ps['q1']:.1f}, {ps['q3']:.1f}]")
    pn = agg["propagation_norm"]
    L.append(f"propagation (normalized):          median={pn['median']:.3f}  "
             f"IQR=[{pn['q1']:.3f}, {pn['q3']:.3f}]")
    L.append(f"% pairs propagation >= 3 steps:    {agg['pct_prop_ge3']:.1f}%")
    L.append(f"% pairs normalized prop >= 0.25:   {agg['pct_propnorm_ge25']:.1f}%")
    lc = agg["layer_counts"]
    lc_str = "  ".join(f"{k}={v}" for k, v in sorted(lc.items(), key=lambda kv: (-kv[1], kv[0])))
    L.append(f"layer_div counts:  {lc_str if lc_str else '(none)'}")
    L.append(f"most common eval layer: {agg['most_common_layer']}  "
             f"(file_selection={agg['eval_layer_counts']['file_selection']} "
             f"edit_stability={agg['eval_layer_counts']['edit_stability']} "
             f"completion_quality={agg['eval_layer_counts']['completion_quality']})")
    L.append("")
    return "\n".join(L)


def spot_check_str(rec: dict) -> str:
    L = [
        f"instance_id : {rec['instance_id']}",
        f"reference   : {rec['reference_agent']} (resolved)",
        f"compared    : {rec['compared_agent']} (failed)",
        f"cmp length  : {rec['cmp_full_len']} actions ({rec['cmp_nonreason_len']} non-REASON)",
        f"k_div       : {rec['k_div']}  (action_type={rec.get('k_div_action_type')}, "
        f"effect={rec.get('k_div_effect_label')}, frac={rec.get('k_div_frac'):.3f})",
        f"layer_div   : {rec['layer_div']}   [via {rec.get('layer_div_source')}]",
        f"k_fail      : {rec['k_fail']}  (censored={rec.get('k_fail_censored')})",
        f"propagation : {rec['propagation']} steps  "
        f"(normalized={rec.get('propagation_norm'):.3f})",
    ]
    just = (
        f"Justification: LCS matched {rec['n_matched']} compared actions to the "
        f"success; the earliest UNMATCHED compared action is position {rec['k_div']} "
        f"(of {rec['cmp_full_len']}), the first place the failed run stops tracking "
        f"the success. The first 'failed' effect at/after that point is position "
        f"{rec['k_fail']}, so the failure surfaces {rec['propagation']} step(s) "
        f"downstream of the earliest divergence — consistent with 'an early wrong "
        f"turn that manifests later'."
    )
    L.append(just)
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_all_pairs(resolved) -> tuple[dict[str, list], list]:
    """Return (contrast_name -> pairs) and the POOLED pairs, reusing E3 helpers."""
    contrast_pairs = {name: discordant_tasks(resolved, a, b)
                      for name, _f, a, b in CONTRASTS}
    pooled = build_pooled(resolved)
    return contrast_pairs, pooled


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    resolved = load_resolved()
    contrast_pairs, pooled_pairs = build_all_pairs(resolved)

    # --- count sanity (same expected counts as E3) ---
    sanity: list[str] = []
    count_ok = True
    for name in EXPECTED_DISCORDANT:
        got, exp = len(contrast_pairs[name]), EXPECTED_DISCORDANT[name]
        ok = got == exp
        count_ok = count_ok and ok
        sanity.append(f"  {name:<22} got={got:<4} expected={exp:<4} [{'OK' if ok else 'MISMATCH'}]")
    pooled_ok = len(pooled_pairs) == EXPECTED_POOLED_TASKS
    count_ok = count_ok and pooled_ok
    sanity.append(f"  {'POOLED tasks':<22} got={len(pooled_pairs):<4} "
                  f"expected={EXPECTED_POOLED_TASKS:<4} [{'OK' if pooled_ok else 'MISMATCH'}]")
    for s in sanity:
        print(s)
    if not count_ok:
        print("[STOP] pair counts mismatch E3 expectations; aborting.")
        SUMMARY_TXT.write_text("\n".join(sanity) + "\nRESULT: MISMATCH — aborted.\n")
        return 1

    # --- localize every pair (per contrast + pooled) ---
    def _localize_set(pairs: list) -> tuple[list[dict], list[dict]]:
        usable, errored = [], []
        for iid, ref, cmp in pairs:
            r = localize_pair(iid, ref, cmp)
            (errored if "error" in r else usable).append(r)
        return usable, errored

    results: dict[str, dict] = {}
    all_errored: list[dict] = []
    factor_by_name = {name: factor for name, factor, _a, _b in CONTRASTS}
    spot_rec = None

    for name, factor, _a, _b in CONTRASTS:
        usable, errored = _localize_set(contrast_pairs[name])
        all_errored.extend({**e, "contrast": name} for e in errored)
        results[name] = {"factor": factor, "records": usable, "n_errored": len(errored)}
        # Spot-check: first divergent pair encountered, deterministic by contrast
        # order then pair order.
        if spot_rec is None:
            for r in usable:
                if not r.get("no_divergence"):
                    spot_rec = r
                    break
        print(f"== {name}: usable={len(usable)} errored={len(errored)}")

    pooled_usable, pooled_errored = _localize_set(pooled_pairs)
    all_errored.extend({**e, "contrast": "POOLED"} for e in pooled_errored)
    results["POOLED"] = {"factor": "union(>=1 pass & >=1 fail)",
                         "records": pooled_usable, "n_errored": len(pooled_errored)}
    print(f"== POOLED: usable={len(pooled_usable)} errored={len(pooled_errored)}")

    # --- aggregate ---
    blocks = []
    aggs: dict[str, dict] = {}
    for key in [c[0] for c in CONTRASTS] + ["POOLED"]:
        agg = aggregate(results[key]["records"])
        aggs[key] = agg
        blocks.append(render_block(key, results[key]["factor"], agg))

    pooled_agg = aggs["POOLED"]

    # --- pre-registered value criterion (report only; human decides inclusion) ---
    med_prop = pooled_agg["propagation_steps"]["median"]
    med_pn = pooled_agg["propagation_norm"]["median"]
    crit1 = (med_prop >= 3) or (med_pn >= 0.25)
    crit2 = (pooled_agg["most_common_layer"] == "file_selection")
    crit_lines = [
        "PRE-REGISTERED VALUE CRITERION (POOLED; numbers reported, inclusion is the human's call):",
        f"  C1 propagation non-trivial (median steps >= 3 OR median normalized >= 0.25): "
        f"{'PASS' if crit1 else 'FAIL'}   "
        f"[median_steps={med_prop:.1f}, median_norm={med_pn:.3f}]",
        f"  C2 earliest-divergence layer is file_selection: "
        f"{'PASS' if crit2 else 'FAIL'}   "
        f"[most_common={pooled_agg['most_common_layer']}, "
        f"counts fs={pooled_agg['eval_layer_counts']['file_selection']} "
        f"es={pooled_agg['eval_layer_counts']['edit_stability']} "
        f"cq={pooled_agg['eval_layer_counts']['completion_quality']}]",
        f"  BOTH hold (headline-eligible): {'YES' if (crit1 and crit2) else 'NO'} "
        f"(only one -> descriptive; neither -> threats note)",
    ]
    for cl in crit_lines:
        print(cl)

    # --- determinism: rebuild twice, compare per-pair k_div/k_fail/layer ---
    det_usable2, _ = _localize_set(pooled_pairs)
    det_index = {r["instance_id"]: r for r in pooled_usable}
    mismatches = 0
    for r2 in det_usable2:
        r1 = det_index.get(r2["instance_id"])
        if r1 is None:
            mismatches += 1
            continue
        if (r1.get("k_div") != r2.get("k_div")
                or r1.get("k_fail") != r2.get("k_fail")
                or r1.get("layer_div") != r2.get("layer_div")
                or r1.get("propagation") != r2.get("propagation")):
            mismatches += 1
    det_ok = (mismatches == 0) and (len(det_usable2) == len(pooled_usable))

    # --- assemble sanity block ---
    n_pooled_records = len(pooled_usable)
    n_pooled_err = len(pooled_errored)
    sanity_block = list(sanity)
    sanity_block.append("")
    sanity_block.append(f"POOLED usable pairs: {n_pooled_records}   "
                        f"errored: {n_pooled_err}   "
                        f"(expected 171 usable, 0 errored)")
    sanity_block.append(f"Total errored across all contrasts+POOLED: {len(all_errored)}")
    sanity_block.append(f"Determinism (rebuild POOLED twice, compare k_div/k_fail/"
                        f"layer_div/propagation per pair): "
                        f"{'IDENTICAL' if det_ok else f'{mismatches} MISMATCHES'}")

    # --- spot-check ---
    spot = spot_check_str(spot_rec) if spot_rec else "(no divergent pair to spot-check)"

    # --- write summary.txt ---
    parts = []
    parts.append("=" * 78)
    parts.append("EARLIEST-DIVERGENCE LOCALIZATION (signature, not cause)")
    parts.append("reference = resolved bundle; compared = failed bundle")
    parts.append("k_div = earliest LCS-unmatched compared action; k_fail = first "
                 "'failed' effect at/after k_div; propagation = k_fail - k_div")
    parts.append("=" * 78)
    parts.append("")
    parts.extend(blocks)
    parts.append("=" * 78)
    parts.append("PRE-REGISTERED VALUE CRITERION")
    parts.append("=" * 78)
    parts.extend(crit_lines)
    parts.append("")
    parts.append("=" * 78)
    parts.append("SANITY / DETERMINISM")
    parts.append("=" * 78)
    parts.extend(sanity_block)
    if all_errored:
        parts.append("")
        parts.append("ERRORED PAIRS:")
        for e in all_errored:
            parts.append(f"  [{e.get('contrast')}] {e['instance_id']} "
                         f"ref={e['reference_agent']} cmp={e['compared_agent']}: {e['error']}")
    parts.append("")
    parts.append("=" * 78)
    parts.append("SPOT-CHECK (one divergent pair)")
    parts.append("=" * 78)
    parts.append(spot)
    parts.append("")
    SUMMARY_TXT.write_text("\n".join(parts))

    # --- write per_pair.json (pooled + per-contrast, keyed) ---
    payload = {
        "description": "Earliest-divergence localization per pair. "
                       "k_div/k_fail are positional indices into the compared "
                       "(failed) canonical-action list; propagation = k_fail - k_div.",
        "contrasts": {
            key: {
                "factor": results[key]["factor"],
                "n_errored": results[key]["n_errored"],
                "aggregate": aggs[key],
                "pairs": results[key]["records"],
            }
            for key in [c[0] for c in CONTRASTS] + ["POOLED"]
        },
    }
    PER_PAIR_JSON.write_text(json.dumps(payload, indent=2, default=str))

    print("\nArtifacts written:")
    print(f"  {SUMMARY_TXT}")
    print(f"  {PER_PAIR_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
