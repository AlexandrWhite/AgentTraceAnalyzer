#!/usr/bin/env python3
"""RQ1 [S]-detector leave-one-out (LOO) robustness of the failure-association set."""
from __future__ import annotations

import csv
import json
import sys
from math import isfinite
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scipy.stats import fisher_exact  # noqa: E402

from traceprobe.core.catalog import by_band  # noqa: E402

# Reuse the canonical detector-value resolver verbatim (legacy-alias aware).
from experiments.analyze.analyze_rqs import detector_value  # noqa: E402

ANALYZE_DIR = PROJECT_ROOT / "experiments" / "analyze"
FEATURES_CSV = ANALYZE_DIR / "features" / "trajectory_features.csv"
OUT_DIR = ANALYZE_DIR / "analysis_results"
OUT_JSON = OUT_DIR / "rq1_detector_loo.json"
OUT_TXT = OUT_DIR / "rq1_detector_loo.txt"

ALPHA = 0.05


def load_labeled() -> tuple[list[dict], list[dict]]:
    """Pooled resolved / failed trajectory rows (same filter as RQ1)."""
    rows = list(csv.DictReader(open(FEATURES_CSV, newline="")))
    labeled = [r for r in rows if r.get("resolved") in ("True", "False")]
    resolved = [r for r in labeled if r["resolved"] == "True"]
    failed = [r for r in labeled if r["resolved"] == "False"]
    return resolved, failed


def fisher_for(rec, resolved: list[dict], failed: list[dict]) -> dict:
    """Raw (uncorrected) Fisher's exact for one detector. p_adj filled later."""
    rw = sum(1 for r in resolved if detector_value(r, rec) > 0)
    fw = sum(1 for r in failed if detector_value(r, rec) > 0)
    res_pct = 100.0 * rw / len(resolved) if resolved else 0.0
    fail_pct = 100.0 * fw / len(failed) if failed else 0.0
    fired = (rw + fw) > 0
    if not fired:
        return {"id": rec.id, "res_pct": res_pct, "fail_pct": fail_pct,
                "or": float("nan"), "p": float("nan"), "fired": False}
    table = [[rw, len(resolved) - rw], [fw, len(failed) - fw]]
    or_val, p_val = fisher_exact(table)
    return {"id": rec.id, "res_pct": res_pct, "fail_pct": fail_pct,
            "or": or_val, "p": p_val, "fired": True}


def significant_set(family: list, raw: dict[str, dict]) -> dict[str, dict]:
    """Apply split-band Bonferroni over the GIVEN family and return the
    detectors with p_adj < ALPHA (the correction factor = len(family))."""
    n_family = len(family)
    sig: dict[str, dict] = {}
    for rec in family:
        st = raw[rec.id]
        if not st["fired"]:
            continue
        p_adj = min(st["p"] * n_family, 1.0)
        if p_adj < ALPHA:
            sig[rec.id] = {**st, "p_adj": p_adj, "family_size": n_family}
    return sig


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    resolved, failed = load_labeled()
    s_recs = list(by_band("[S]"))
    assert len(s_recs) == 18, f"expected 18 [S] detectors, got {len(s_recs)}"

    # Raw (uncorrected) Fisher per detector — computed ONCE; LOO only changes the
    # Bonferroni family size + which detector is in/out, never the per-test p.
    raw = {rec.id: fisher_for(rec, resolved, failed) for rec in s_recs}

    # --- Full family (factor = 18): the headline subset -------------------
    full_sig = significant_set(s_recs, raw)
    full_sig_ids = sorted(full_sig)

    # --- 18 leave-one-out legs (each surviving family factor = 17) --------
    legs: list[dict] = []
    breaks = []  # legs whose significant set differs from the full set minus dropped
    for dropped in s_recs:
        family = [r for r in s_recs if r.id != dropped.id]
        sig = significant_set(family, raw)
        sig_ids = sorted(sig)
        # Expected set when dropping detector d: the full significant set with d
        # removed (if d was significant) — every other significant detector must
        # remain significant, and no previously-non-significant detector may turn
        # significant. (Dropping one cuts the factor 18->17, only LOOSENING the
        # threshold, so this is the conservative expectation.)
        expected = [i for i in full_sig_ids if i != dropped.id]
        stable = (sig_ids == expected)
        if not stable:
            breaks.append(dropped.id)
        legs.append({
            "dropped": dropped.id,
            "dropped_was_significant": dropped.id in full_sig_ids,
            "family_size": len(family),
            "significant_ids": sig_ids,
            "expected_ids": expected,
            "stable": stable,
        })

    # --- Verdicts ---------------------------------------------------------
    # The significant set restricted to dropping a NON-significant detector is
    # always identical to the full set (coverage detectors don't inflate it).
    drop_nonsig_invariant = all(
        leg["significant_ids"] == full_sig_ids
        for leg in legs if not leg["dropped_was_significant"]
    )
    # Dropping a SIGNIFICANT detector removes exactly that one; the others survive.
    drop_sig_identifiable = all(
        leg["significant_ids"] == [i for i in full_sig_ids if i != leg["dropped"]]
        for leg in legs if leg["dropped_was_significant"]
    )

    result = {
        "n_resolved": len(resolved),
        "n_failed": len(failed),
        "alpha": ALPHA,
        "s_family_size": len(s_recs),
        "full_family": {
            "bonferroni_factor": len(s_recs),
            "significant_ids": full_sig_ids,
            "significant_detail": {
                i: {"or": full_sig[i]["or"], "p": full_sig[i]["p"],
                    "p_adj": full_sig[i]["p_adj"],
                    "res_pct": full_sig[i]["res_pct"],
                    "fail_pct": full_sig[i]["fail_pct"]}
                for i in full_sig_ids
            },
        },
        "loo_legs": legs,
        "verdicts": {
            "drop_nonsignificant_leaves_set_invariant": drop_nonsig_invariant,
            "drop_significant_removes_only_that_detector": drop_sig_identifiable,
            "any_instability": bool(breaks),
            "unstable_legs": breaks,
        },
        "provenance": {
            "doc": "docs/detector_novelty_provenance.md",
            "claim": "8 adapted / 23 extended / 0 novel of 31 detectors+patterns",
        },
    }
    # JSON cannot encode inf/nan.
    def _coerce(o):
        if isinstance(o, float):
            if o != o:
                return None
            if not isfinite(o):
                return "inf" if o > 0 else "-inf"
        return o
    OUT_JSON.write_text(json.dumps(result, indent=2, default=_coerce) + "\n")

    # --- Human-readable -----------------------------------------------------
    L = []
    L.append("=" * 78)
    L.append("RQ1 [S]-DETECTOR LEAVE-ONE-OUT (population failure-association robustness)")
    L.append("=" * 78)
    L.append(f"Pooled corpus: {len(resolved)} resolved / {len(failed)} failed "
             f"(N={len(resolved)+len(failed)}); Fisher's exact, split-band Bonferroni.")
    L.append("")
    L.append(f"FULL [S] family (Bonferroni factor = {len(s_recs)}): "
             f"{len(full_sig_ids)} detectors survive correction (p_adj < {ALPHA}):")
    for i in full_sig_ids:
        d = full_sig[i]
        L.append(f"   {i:<28} OR={d['or']:.2f}  p={d['p']:.2e}  p_adj={d['p_adj']:.2e}  "
                 f"(res {d['res_pct']:.1f}% vs fail {d['fail_pct']:.1f}%)")
    L.append("")
    L.append("Leave-one-out (drop 1 detector; surviving family factor = 17):")
    L.append(f"  {'dropped':<28} {'was_sig':>7}  {'significant set after drop'}")
    L.append("  " + "-" * 74)
    for leg in legs:
        tag = "yes" if leg["dropped_was_significant"] else ""
        flag = "" if leg["stable"] else "  <-- UNSTABLE"
        L.append(f"  {leg['dropped']:<28} {tag:>7}  "
                 f"{', '.join(leg['significant_ids'])}{flag}")
    L.append("")
    L.append("VERDICTS")
    L.append(f"  Dropping any NON-significant detector leaves the significant set "
             f"unchanged: {drop_nonsig_invariant}")
    L.append(f"  Dropping a significant detector removes ONLY that detector "
             f"(others survive): {drop_sig_identifiable}")
    L.append(f"  Any leg with an unexpected significant set: "
             f"{bool(breaks)}{(' -> ' + ', '.join(breaks)) if breaks else ''}")
    L.append("")
    L.append("PROVENANCE (docs/detector_novelty_provenance.md): "
             "8 adapted / 23 extended / 0 novel of 31 detectors+patterns.")
    OUT_TXT.write_text("\n".join(L) + "\n")

    print("\n".join(L))
    print(f"\nArtifacts written:\n  {OUT_JSON}\n  {OUT_TXT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
