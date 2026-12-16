#!/usr/bin/env python3
"""Outcome-association of frozen [S] detectors on SWE-bench Pro."""
from __future__ import annotations

import json
from pathlib import Path

ANALYZE = Path(__file__).resolve().parent
REPO = ANALYZE.parents[1]
PRO = ANALYZE / "insight_results_pro" / "all_insight_results.json"
RESULTS = REPO / "experiments" / "collect" / "results"
BUNDLES = ["claude_code", "codex", "opencode_gpt", "opencode_glm", "opencode_opus"]


def main() -> int:
    try:
        from scipy.stats import fisher_exact
    except Exception:
        fisher_exact = None

    # resolve verdicts per (iid, agent)
    verdict = {}
    for b in BUNDLES:
        p = RESULTS / f"eval_{b}_pro.json"
        if p.exists():
            for iid, r in json.loads(p.read_text()).items():
                verdict[(iid, b)] = bool(r)

    # detector firings joined to a verdict
    res = [r for r in json.loads(PRO.read_text()) if "error" not in r]
    rows = []          # (resolved: bool, fired: set[str])
    dets: set[str] = set()
    no_patch = 0
    # After the full re-grade every valid-patch cell is graded, so a trajectory with no
    # verdict means the agent produced NO patch -> NOT resolved (SWE-bench convention: an
    # empty patch cannot pass). Fold these in so the worst (give-up) outcomes aren't dropped.
    for r in res:
        key = (r.get("instance_id"), r.get("agent"))
        ds = r.get("detections_s") or {}
        dets |= set(ds.keys())
        if key in verdict:
            resolved = verdict[key]
        else:
            resolved = False
            no_patch += 1
        rows.append((resolved, {d for d, c in ds.items() if c}))

    n = len(rows)
    res_n = sum(1 for rv, _ in rows if rv)
    base = res_n / n if n else 0.0
    print(f"Pro outcome-association — n={n} (iid,agent) cells "
          f"({no_patch} no-patch counted as not-resolved); "
          f"base resolve rate {100 * base:.1f}% ({res_n}/{n})\n")
    print(f"{'detector':30s} {'fired_n':>7s} {'res|fire':>9s} {'res|¬fire':>10s} {'OR':>7s} {'fisher_p':>9s}")
    print("-" * 78)
    out = []
    # sort by association strength (most failure-predictive first)
    def stat(d):
        a = sum(1 for rv, f in rows if d in f and rv)
        b_ = sum(1 for rv, f in rows if d in f and not rv)
        c = sum(1 for rv, f in rows if d not in f and rv)
        e = sum(1 for rv, f in rows if d not in f and not rv)
        return a, b_, c, e
    rankable = []
    for d in dets:
        a, b_, c, e = stat(d)
        if a + b_ == 0:
            continue
        orr = (a * e) / (b_ * c) if (b_ * c) else float("inf")
        rankable.append((d, a, b_, c, e, orr))
    for d, a, b_, c, e, orr in sorted(rankable, key=lambda x: x[5]):
        fired_n = a + b_
        rf = 100 * a / fired_n
        rn = 100 * c / (c + e) if (c + e) else 0.0
        pval = "n/a"
        if fisher_exact:
            try:
                pval = f"{fisher_exact([[a, b_], [c, e]])[1]:.2g}"
            except Exception:
                pval = "err"
        print(f"{d:30s} {fired_n:7d} {rf:8.1f}% {rn:9.1f}% {orr:7.2f} {pval:>9s}")
        out.append({"detector": d, "fired_n": fired_n,
                    "resolve_when_fired_pct": round(rf, 1), "resolve_when_not_pct": round(rn, 1),
                    "odds_ratio": (None if orr == float("inf") else round(orr, 3)), "fisher_p": pval})
    (ANALYZE / "pro_outcome_association.json").write_text(
        json.dumps({"n": n, "base_resolve_pct": round(100 * base, 1), "detectors": out}, indent=2))
    print(f"\n[S] detectors evaluated: {len(out)}; OR<1 = firing predicts FAILURE (external-validity signal)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
