#!/usr/bin/env python3
"""Scaffold control: claude_code vs opencode_opus — SAME model (Claude Opus 4.6), different harness."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ANALYZE = Path(__file__).resolve().parent
PRO = ANALYZE / "insight_results_pro" / "all_insight_results.json"


def main() -> int:
    try:
        from scipy.stats import fisher_exact
    except Exception:
        fisher_exact = None

    res = [r for r in json.loads(PRO.read_text()) if "error" not in r]
    by_agent = defaultdict(list)
    by_task = defaultdict(dict)
    for r in res:
        by_agent[r.get("agent")].append(r)
        by_task[r.get("instance_id")][r.get("agent")] = r

    shared = [iid for iid, m in by_task.items() if "claude_code" in m and "opencode_opus" in m]
    dets = set()
    for iid in shared:
        for a in ("claude_code", "opencode_opus"):
            dets |= set((by_task[iid][a].get("detections_s") or {}).keys())

    def fired(agent, det, tasks):
        n = sum(1 for iid in tasks if agent in by_task[iid])
        f = sum(1 for iid in tasks if agent in by_task[iid]
                and (by_task[iid][agent].get("detections_s") or {}).get(det, 0))
        return f, n

    def prev_all(agent, det):
        rs = by_agent.get(agent, [])
        n = len(rs)
        f = sum(1 for r in rs if (r.get("detections_s") or {}).get(det, 0))
        return round(100 * f / n, 1) if n else 0.0

    print(f"Scaffold control — claude_code vs opencode_opus (SAME Opus 4.6), {len(shared)} shared tasks\n")
    print(f"{'detector':28s} {'cc%':>6s} {'opus%':>7s} | {'gpt%':>6s} {'glm%':>6s} {'p(cc≠opus)':>11s}  verdict")
    print("-" * 92)
    out = []
    for d in sorted(dets, key=lambda d: -fired("opencode_opus", d, shared)[0]):
        cf, cn = fired("claude_code", d, shared)
        of, on = fired("opencode_opus", d, shared)
        cp = round(100 * cf / cn, 1) if cn else 0.0
        op = round(100 * of / on, 1) if on else 0.0
        gp, glp = prev_all("opencode_gpt", d), prev_all("opencode_glm", d)
        pval = "n/a"
        if fisher_exact and (cf + of) > 0:
            try:
                pval = f"{fisher_exact([[of, on - of], [cf, cn - cf]])[1]:.2g}"
            except Exception:
                pval = "err"
        # verdict: opus close to the opencode reference (gpt/glm) but far from cc -> scaffold-driven
        oc_ref = (gp + glp) / 2
        verdict = ""
        if abs(op - cp) >= 10:
            verdict = "SCAFFOLD" if abs(op - oc_ref) < abs(op - cp) else "model/other"
        print(f"{d:28s} {cp:5.1f}% {op:6.1f}% | {gp:5.1f}% {glp:5.1f}% {pval:>11s}  {verdict}")
        out.append({"detector": d, "cc_pct": cp, "opus_pct": op, "gpt_pct": gp, "glm_pct": glp,
                    "p_cc_vs_opus": pval, "verdict": verdict})

    # Resolve-rate comparison: does the SAME model resolve at different rates across harnesses?
    RES = ANALYZE.parents[1] / "experiments" / "collect" / "results"
    cc_e = json.loads((RES / "eval_claude_code_pro.json").read_text()) if (RES / "eval_claude_code_pro.json").exists() else {}
    op_e = json.loads((RES / "eval_opencode_opus_pro.json").read_text()) if (RES / "eval_opencode_opus_pro.json").exists() else {}
    res_shared = sorted(set(cc_e) & set(op_e))
    resolve = None
    if res_shared:
        ccr = sum(1 for i in res_shared if cc_e[i])
        opr = sum(1 for i in res_shared if op_e[i])
        both = sum(1 for i in res_shared if cc_e[i] and op_e[i])
        cc_only = sum(1 for i in res_shared if cc_e[i] and not op_e[i])
        op_only = sum(1 for i in res_shared if op_e[i] and not cc_e[i])
        complete = " (PARTIAL — eval running)" if len(op_e) < 260 else ""
        resolve = {"n_shared_graded": len(res_shared), "cc_resolved": ccr, "opus_resolved": opr,
                   "both": both, "cc_only": cc_only, "opus_only": op_only}
        print(f"\nScaffold resolve-rate — same Opus 4.6, {len(res_shared)} shared graded tasks{complete}:")
        print(f"  claude_code   {ccr}/{len(res_shared)} ({100*ccr/len(res_shared):.1f}%)")
        print(f"  opencode_opus {opr}/{len(res_shared)} ({100*opr/len(res_shared):.1f}%)")
        print(f"  both {both} | cc-only {cc_only} | opus-only {op_only}")
        print(f"  → scaffold {'DOES' if abs(ccr - opr) / max(len(res_shared), 1) > 0.05 else 'does NOT'} "
              f"materially shift RESOLUTION (vs the large behavioral [S] gaps above)")
    else:
        print("\nScaffold resolve-rate: opus eval not yet graded — re-run after the 5-setting eval completes.")

    (ANALYZE / "pro_scaffold_control.json").write_text(
        json.dumps({"n_shared": len(shared), "detectors": out, "resolve": resolve}, indent=2))
    print(f"\n→ SCAFFOLD drives [S]-prevalence (same Opus 4.6); the resolve-rate line shows whether it "
          f"also drives the OUTCOME.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
