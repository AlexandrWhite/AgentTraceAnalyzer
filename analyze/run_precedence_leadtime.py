#!/usr/bin/env python3
"""Precedence / lead-time of the earliest reference-vs-compared divergence."""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Reuse the existing earliest-divergence localizer and pair builder verbatim.
from experiments.analyze.run_earliest_divergence import (  # noqa: E402
    localize_pair, build_all_pairs,
)
from experiments.analyze.run_success_vs_fail import (  # noqa: E402
    CONTRASTS, EXPECTED_DISCORDANT, EXPECTED_POOLED_TASKS, load_resolved,
)

OUT_DIR = PROJECT_ROOT / "experiments" / "analyze" / "precedence_leadtime_results"
SUMMARY_TXT = OUT_DIR / "summary.txt"
LEADTIME_JSON = OUT_DIR / "leadtime.json"


def _med_iqr(xs: list[float]) -> tuple[float, float, float]:
    if not xs:
        return (float("nan"), float("nan"), float("nan"))
    s = sorted(float(x) for x in xs)
    med = statistics.median(s)
    if len(s) >= 2:
        q = statistics.quantiles(s, n=4, method="inclusive")
        return (med, q[0], q[2])
    return (med, s[0], s[0])


def localize_set(pairs: list) -> tuple[list[dict], list[dict]]:
    usable, errored = [], []
    for iid, ref, cmp in pairs:
        r = localize_pair(iid, ref, cmp)
        (errored if "error" in r else usable).append(r)
    return usable, errored


def aggregate_leadtime(records: list[dict]) -> dict:
    """Lead-time / precedence aggregates for one set of localized records."""
    div = [r for r in records if not r.get("no_divergence") and r.get("k_div") is not None]
    n_div = len(div)
    censored = [r for r in div if r.get("k_fail_censored")]
    uncensored = [r for r in div if not r.get("k_fail_censored")]
    n_cen = len(censored)
    n_unc = len(uncensored)

    lead_steps = [r["propagation"] for r in uncensored]
    lead_norm = [r["propagation_norm"] for r in uncensored]
    # First-divergence position over ALL divergent pairs (censoring is about the
    # downstream failure, not about where the divergence starts).
    kdiv_frac = [r["k_div_frac"] for r in div]
    layer_counts = Counter(r["layer_div"] for r in div)

    med_s, q1_s, q3_s = _med_iqr(lead_steps)
    med_n, q1_n, q3_n = _med_iqr(lead_norm)
    med_k, q1_k, q3_k = _med_iqr(kdiv_frac)

    return {
        "n_divergent": n_div,
        "n_uncensored": n_unc,
        "n_censored": n_cen,
        "censored_frac": (n_cen / n_div) if n_div else 0.0,
        "uncensored_frac": (n_unc / n_div) if n_div else 0.0,
        "lead_steps": {"median": med_s, "q1": q1_s, "q3": q3_s,
                       "mean": (statistics.mean(lead_steps) if lead_steps else float("nan")),
                       "min": (min(lead_steps) if lead_steps else None),
                       "max": (max(lead_steps) if lead_steps else None)},
        "lead_norm": {"median": med_n, "q1": q1_n, "q3": q3_n},
        "first_div_pos_frac": {"median": med_k, "q1": q1_k, "q3": q3_k},
        "layer_div_counts": dict(layer_counts),
        "uncensored_leads": sorted(lead_steps),
    }


def render_block(name: str, factor: str, agg: dict) -> str:
    L = [f"### {name}  ({factor})"]
    L.append(f"divergent pairs: {agg['n_divergent']}   "
             f"uncensored (measurable lead): {agg['n_uncensored']} "
             f"({100*agg['uncensored_frac']:.1f}%)   "
             f"censored (no observed failure step): {agg['n_censored']} "
             f"({100*agg['censored_frac']:.1f}%)")
    ls = agg["lead_steps"]
    L.append(f"LEAD TIME (uncensored, steps):   median={ls['median']:.1f}  "
             f"IQR=[{ls['q1']:.1f}, {ls['q3']:.1f}]  "
             f"(mean={ls['mean']:.1f}, range=[{ls['min']}, {ls['max']}])")
    ln = agg["lead_norm"]
    L.append(f"LEAD TIME (uncensored, normalized): median={ln['median']:.3f}  "
             f"IQR=[{ln['q1']:.3f}, {ln['q3']:.3f}]")
    kf = agg["first_div_pos_frac"]
    L.append(f"first-divergence position (frac of traj): median={kf['median']:.3f}  "
             f"IQR=[{kf['q1']:.3f}, {kf['q3']:.3f}]")
    lc = "  ".join(f"{k}={v}" for k, v in sorted(agg["layer_div_counts"].items(),
                                                 key=lambda kv: (-kv[1], kv[0])))
    L.append(f"layer_div counts: {lc if lc else '(none)'}")
    L.append("")
    return "\n".join(L)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    resolved = load_resolved()
    contrast_pairs, pooled_pairs = build_all_pairs(resolved)

    # Count sanity (same expectations as E3 / earliest-divergence).
    sanity = []
    ok = True
    for name in EXPECTED_DISCORDANT:
        got, exp = len(contrast_pairs[name]), EXPECTED_DISCORDANT[name]
        good = got == exp
        ok = ok and good
        sanity.append(f"  {name:<22} got={got:<4} expected={exp:<4} [{'OK' if good else 'MISMATCH'}]")
    pooled_ok = len(pooled_pairs) == EXPECTED_POOLED_TASKS
    ok = ok and pooled_ok
    sanity.append(f"  {'POOLED tasks':<22} got={len(pooled_pairs):<4} "
                  f"expected={EXPECTED_POOLED_TASKS:<4} [{'OK' if pooled_ok else 'MISMATCH'}]")
    for s in sanity:
        print(s)
    if not ok:
        SUMMARY_TXT.write_text("\n".join(sanity) + "\nRESULT: MISMATCH -- aborted.\n")
        print("[STOP] pair counts mismatch; aborting.")
        return 1

    aggs: dict[str, dict] = {}
    errored_total = 0
    for name, factor, _a, _b in CONTRASTS:
        usable, errored = localize_set(contrast_pairs[name])
        errored_total += len(errored)
        aggs[name] = {"factor": factor, **aggregate_leadtime(usable)}
        print(f"== {name}: usable={len(usable)} errored={len(errored)}")

    pooled_usable, pooled_errored = localize_set(pooled_pairs)
    errored_total += len(pooled_errored)
    aggs["POOLED"] = {"factor": "union(>=1 pass & >=1 fail)",
                      **aggregate_leadtime(pooled_usable)}
    print(f"== POOLED: usable={len(pooled_usable)} errored={len(pooled_errored)}")

    pooled = aggs["POOLED"]

    # --- render ---
    blocks = [render_block(k, aggs[k]["factor"], aggs[k])
              for k in [c[0] for c in CONTRASTS] + ["POOLED"]]

    headline = [
        "POOLED PRECEDENCE HEADLINE (171 same-task fail-vs-resolved pairs):",
        f"  uncensored subset (failure step observed downstream of divergence): "
        f"n={pooled['n_uncensored']} / {pooled['n_divergent']} "
        f"({100*pooled['uncensored_frac']:.1f}%)",
        f"  censored fraction (no measurable lead): "
        f"{pooled['n_censored']} / {pooled['n_divergent']} "
        f"({100*pooled['censored_frac']:.1f}%)",
        f"  median LEAD TIME (uncensored): {pooled['lead_steps']['median']:.1f} steps "
        f"(IQR [{pooled['lead_steps']['q1']:.1f}, {pooled['lead_steps']['q3']:.1f}])",
        f"  median normalized first-divergence position: "
        f"{pooled['first_div_pos_frac']['median']:.3f} "
        f"({100*pooled['first_div_pos_frac']['median']:.1f}% into the trajectory)",
        "  FRAMING: the earliest reference-vs-compared divergence ANTICIPATES/PRECEDES",
        "  the surfacing of the failure -- it is a SIGNATURE of where the failed run",
        "  left the success manifold, NOT a proven cause.",
    ]
    for h in headline:
        print(h)

    parts = ["=" * 78,
             "PRECEDENCE / LEAD-TIME OF THE EARLIEST DIVERGENCE",
             "reference = resolved bundle; compared = failed bundle",
             "lead time = k_fail - k_div over the UNCENSORED subset "
             "(k_fail an OBSERVED 'failed' effect, not the trajectory-end fallback)",
             "=" * 78, ""]
    parts.extend(blocks)
    parts += ["=" * 78, "HEADLINE", "=" * 78, *headline, "",
              "=" * 78, "SANITY", "=" * 78, *sanity,
              f"  POOLED usable={len(pooled_usable)} errored={len(pooled_errored)} "
              f"(expected 171 usable, 0 errored)",
              f"  total errored across contrasts+POOLED: {errored_total}", ""]
    SUMMARY_TXT.write_text("\n".join(parts))

    LEADTIME_JSON.write_text(json.dumps({
        "description": "Precedence/lead-time of the earliest reference-vs-compared "
                       "divergence. lead time = k_fail - k_div over the uncensored "
                       "subset; first-divergence position = k_div/cmp_full_len.",
        "contrasts": aggs,
    }, indent=2, default=str))

    print("\nArtifacts written:")
    print(f"  {SUMMARY_TXT}")
    print(f"  {LEADTIME_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
