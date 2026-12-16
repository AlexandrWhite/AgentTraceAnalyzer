"""Symbol-granular file-selection probe (design: docs/superpowers/specs/2026-06-15-...)."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

from symbol_resolve import resolve_patch_symbols

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REQ_DIR = ROOT / "data" / "requirements"
PATCH_DIR = ROOT / "data" / "patch"
SVF_CSV = HERE / "svf_pairs.csv"

_GOLD_FILE_RE = re.compile(r"^diff --git a/(\S+) b/\S+$", re.M)  # matches _anchor_files_for


# ---- pure verdict logic ----------------------------------------------------

def symbol_selection_verdict(anchor_files, ref_files, cmp_files,
                             gold_syms, ref_syms, cmp_syms):
    """Symbol-selection verdict for one same-task pair (see module docstring).

    Opportunity requires a shared gold-anchor file AND the success (ref) actually
    hitting >=1 gold symbol there. strong => cmp hit every gold symbol ref hit.
    """
    S = set(anchor_files) & set(ref_files) & set(cmp_files)
    gold_in_S = {(f, s) for (f, s) in gold_syms if f in S}
    ref_hit = {p for p in ref_syms if p in gold_in_S}
    cmp_hit = {p for p in cmp_syms if p in gold_in_S}
    if not S or not ref_hit:
        verdict = "no_opportunity"
    elif ref_hit <= cmp_hit:
        verdict = "strong"
    else:
        verdict = "non_strong"
    return {
        "verdict": verdict,
        "n_shared_files": len(S),
        "n_gold_in_shared": len(gold_in_S),
        "n_ref_hit": len(ref_hit),
        "n_cmp_hit": len(cmp_hit),
    }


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

def _gold_patch(iid: str) -> str:
    f = REQ_DIR / f"{iid}.json"
    if not f.exists():
        return ""
    try:
        return json.loads(f.read_text()).get("gold_patch", "") or ""
    except (json.JSONDecodeError, OSError):
        return ""


def _agent_patch(agent: str, iid: str) -> str:
    for cand in (PATCH_DIR / agent / f"{iid}.diff", PATCH_DIR / agent / iid):
        if cand.exists():
            try:
                return cand.read_text()
            except OSError:
                return ""
    return ""


def _files_in_patch(diff_text: str) -> set:
    return set(_GOLD_FILE_RE.findall(diff_text or ""))


# ---- per-pair processing ---------------------------------------------------

def process_pair(iid: str, ref_agent: str, cmp_agent: str):
    """Resolve symbols and compute the verdict for one pair. Returns a row dict,
    plus hunk coverage stats for the ref/cmp patches."""
    gold = _gold_patch(iid)
    ref = _agent_patch(ref_agent, iid)
    cmp = _agent_patch(cmp_agent, iid)

    anchor_files = set(_GOLD_FILE_RE.findall(gold))
    gold_res = resolve_patch_symbols(gold)
    ref_res = resolve_patch_symbols(ref)
    cmp_res = resolve_patch_symbols(cmp)

    # restrict gold symbols to anchor files (the gold-patch's own files)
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
    resolved = ref_res.n_resolved + cmp_res.n_resolved
    v["hunk_coverage"] = (resolved / hunks) if hunks else float("nan")
    return v


# ---- aggregation / main ----------------------------------------------------

def _rate_block(label: str, rows: list) -> str:
    opp = [r for r in rows if r["sym_verdict"] != "no_opportunity"]
    ns = [r for r in opp if r["sym_verdict"] == "non_strong"]
    p, lo, hi = wilson(len(ns), len(opp))
    return (f"{label:<26} non-strong {len(ns):>3}/{len(opp):<3} "
            f"= {p*100:5.1f}%  [Wilson95 {lo*100:5.1f}, {hi*100:5.1f}]")


def main():
    if not SVF_CSV.exists():
        raise SystemExit(f"missing {SVF_CSV}; run run_success_vs_fail.py first")
    pairs = list(csv.DictReader(SVF_CSV.open()))

    out_rows = []
    for row in pairs:
        iid, ref_a, cmp_a = row["instance_id"], row["ref_agent"], row["cmp_agent"]
        v = process_pair(iid, ref_a, cmp_a)
        out_rows.append({
            "contrast": row["contrast"], "instance_id": iid,
            "ref_agent": ref_a, "cmp_agent": cmp_a,
            "n_shared_files": v["n_shared_files"],
            "n_gold_in_shared": v["n_gold_in_shared"],
            "n_ref_hit": v["n_ref_hit"], "n_cmp_hit": v["n_cmp_hit"],
            "fs_verdict": row.get("fs_verdict", ""),
            "sym_verdict": v["verdict"],
            "hunk_coverage": f"{v['hunk_coverage']:.3f}" if v["hunk_coverage"] == v["hunk_coverage"] else "",
        })

    out_csv = HERE / "symbol_fileselection_pairs.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    # --- summary --- (pooled = the 171; comparable to the paper's 63.7% file-selection)
    pooled = [r for r in out_rows if r["contrast"] == "POOLED"]
    contrasts = sorted({r["contrast"] for r in out_rows} - {"POOLED"})
    L = []
    L.append("Symbol-granular file-selection probe — summary")
    L.append("=" * 64)
    n_opp = sum(1 for r in pooled if r["sym_verdict"] != "no_opportunity")
    covs = [float(r["hunk_coverage"]) for r in pooled if r["hunk_coverage"]]
    fs_ns = sum(1 for r in pooled if r["fs_verdict"] != "strong")
    L.append(f"POOLED pairs: {len(pooled)}   symbol-selection opportunities: {n_opp}")
    L.append(f"mean hunk-resolution coverage (ref+cmp patches): "
             f"{(sum(covs)/len(covs)*100 if covs else float('nan')):.1f}%")
    L.append(f"reference: file-selection non-strong (pooled) = {fs_ns}/{len(pooled)} "
             f"= {100*fs_ns/len(pooled):.1f}%  (paper: 63.7%)")
    L.append("")
    L.append("(a) Overall symbol-selection divergence among opportunities:")
    L.append("    " + _rate_block("POOLED", pooled))
    for c in contrasts:
        L.append("    " + _rate_block(c, [r for r in out_rows if r["contrast"] == c]))
    L.append("")
    L.append("(b) INCREMENTAL — among file-level STRONG pairs (right files), "
             "symbol-level non-strong [decision driver]:")
    fs_strong = [r for r in pooled if r["fs_verdict"] == "strong"]
    L.append("    " + _rate_block("POOLED (fs=strong)", fs_strong))
    L.append("")
    # decision read
    opp_strong = [r for r in fs_strong if r["sym_verdict"] != "no_opportunity"]
    ns_strong = [r for r in opp_strong if r["sym_verdict"] == "non_strong"]
    _, lo_b, _ = wilson(len(ns_strong), len(opp_strong))
    sharpens = (len(opp_strong) > 0 and lo_b >= 0.15)
    L.append(f"DECISION: incremental rate (b) Wilson lower bound = "
             f"{lo_b*100:.1f}%  ->  {'SHARPENS (>=15%)' if sharpens else 'does NOT clear the 15% bar'}")

    summary = "\n".join(L)
    (HERE / "symbol_fileselection_summary.txt").write_text(summary + "\n")
    print(summary)
    return out_rows


if __name__ == "__main__":
    main()
