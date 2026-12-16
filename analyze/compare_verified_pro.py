#!/usr/bin/env python3
"""Compare frozen [S]-detector prevalences: Verified vs SWE-bench Pro."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ANALYZE = Path(__file__).resolve().parent
VERIF = ANALYZE / "features" / "trajectory_features.csv"
PRO = ANALYZE / "insight_results_pro" / "all_insight_results.json"
_FALSEY = ("", "0", "0.0", "False", "false", "nan", "None")


def verified_prev():
    rows = list(csv.DictReader(open(VERIF)))
    dets = [c for c in rows[0] if c.startswith("det_") and c not in ("det_s_total", "det_h_total")]
    prev = {}
    for d in dets:
        fired = sum(1 for r in rows if str(r[d]).strip() not in _FALSEY)
        prev[d] = (fired, len(rows))
    return prev


def pro_prev():
    res = [r for r in json.loads(PRO.read_text()) if "error" not in r]
    n = len(res)
    fired = defaultdict(int)
    for r in res:
        for did, cnt in (r.get("detections_s") or {}).items():
            if cnt:
                fired[f"det_{did.replace('-', '_')}"] += 1
    return {k: (v, n) for k, v in fired.items()}, n


def main() -> int:
    try:
        from scipy.stats import fisher_exact
    except Exception:
        fisher_exact = None
    v = verified_prev()
    p, npro = pro_prev()
    keys = sorted(set(v) & set(p))  # [S] detectors present in both (Pro has no [H])
    vn = next(iter(v.values()))[1]
    print(f"Frozen [S]-detector prevalence — Verified (n={vn}) vs Pro (n={npro}, PRELIMINARY)\n")
    print(f"{'detector':32s} {'Verif%':>7s} {'Pro%':>7s} {'delta':>7s} {'fisher_p':>9s}")
    print("-" * 68)
    for k in sorted(keys, key=lambda k: -v[k][0]):
        vf, vnn = v[k]
        pf, pn = p[k]
        vp, pp = 100 * vf / vnn, 100 * pf / pn
        pval = "n/a"
        if fisher_exact and (vf + pf) > 0:
            try:
                pval = f"{fisher_exact([[pf, pn - pf], [vf, vnn - vf]])[1]:.2g}"
            except Exception:
                pval = "err"
        print(f"{k:32s} {vp:6.1f}% {pp:6.1f}% {pp - vp:+6.1f} {pval:>9s}")
    fired_both = sum(1 for k in keys if p[k][0] > 0)
    print(f"\n[S] detectors present in both: {len(keys)}; firing >0 on Pro: {fired_both}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
