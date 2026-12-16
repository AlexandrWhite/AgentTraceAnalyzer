#!/usr/bin/env python3
"""Same-task success-vs-fail divergence analysis (REUSES the Converge pipeline)."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Reuse the existing Converge pair comparison verbatim.
from experiments.analyze.run_converge import compare_pair  # noqa: E402

ANALYZE_DIR = PROJECT_ROOT / "experiments" / "analyze"
FEATURES_CSV = ANALYZE_DIR / "features" / "trajectory_features.csv"

# Output artifacts.
SUMMARY_DIR = ANALYZE_DIR / "success_vs_fail_results"
SUMMARY_TXT = SUMMARY_DIR / "summary.txt"
TEX_DIR = ANALYZE_DIR / "analysis_results"
TEX_ROWS = TEX_DIR / "success_vs_fail_rows.tex"

AGENTS = ("claude_code", "codex", "opencode_opus", "opencode_gpt", "opencode_glm")

# The three Converge eval layers, in report order.
LAYERS = ("file_selection", "edit_stability", "completion_quality")
VERDICTS = ("strong", "moderate", "weak", "n/a")

# The six catalog divergence patterns (keys of report["divergence_counts"]).
DIVERGENCE_PATTERNS = (
    "rapid-rewrite",
    "scope-drift",
    "off-anchor-exploration",
    "dead-end-exploration",
    "ordering-inefficiency",
    "iterative-refinement",
)

# The 5 controlled contrasts. Each holds one factor fixed; ``a`` and ``b`` are
# the two competing bundles (order only matters for the pooled tie-break and
# for the expected discordant-count sanity check, both symmetric here).
# label -> (factor_description, agent_a, agent_b)
CONTRASTS = [
    ("CC-vs-OC-Opus", "model=Opus", "claude_code", "opencode_opus"),
    ("Codex-vs-OC-GPT", "model=GPT5.4", "codex", "opencode_gpt"),
    ("OC-Opus-vs-OC-GPT", "scaffold=OC", "opencode_opus", "opencode_gpt"),
    ("OC-Opus-vs-OC-GLM", "scaffold=OC", "opencode_opus", "opencode_glm"),
    ("OC-GPT-vs-OC-GLM", "scaffold=OC", "opencode_gpt", "opencode_glm"),
]

# Expected discordant-pair counts (STEP 3 sanity check). If any contrast
# mismatches we stop and report the discrepancy.
EXPECTED_DISCORDANT = {
    "CC-vs-OC-Opus": 52,
    "Codex-vs-OC-GPT": 101,
    "OC-Opus-vs-OC-GPT": 92,
    "OC-Opus-vs-OC-GLM": 73,
    "OC-GPT-vs-OC-GLM": 101,
}
EXPECTED_POOLED_TASKS = 171


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_resolved() -> dict[str, dict[str, bool]]:
    """Load resolved status keyed by instance_id -> {agent: bool}.

    ``resolved`` is the string "True"/"False" in the CSV.
    """
    resolved: dict[str, dict[str, bool]] = defaultdict(dict)
    with open(FEATURES_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            iid = row["instance_id"]
            agent = row["agent"]
            if agent not in AGENTS:
                continue
            resolved[iid][agent] = (row["resolved"] == "True")
    return resolved


def discordant_tasks(
    resolved: dict[str, dict[str, bool]], agent_a: str, agent_b: str
) -> list[tuple[str, str, str]]:
    """Tasks where exactly one of {agent_a, agent_b} resolved and the other failed.

    Both agents must have a resolved label for the task. Returns a sorted list
    of (instance_id, ref_agent=resolved, cmp_agent=failed).
    """
    out: list[tuple[str, str, str]] = []
    for iid in sorted(resolved):
        d = resolved[iid]
        if agent_a not in d or agent_b not in d:
            continue
        ra, rb = d[agent_a], d[agent_b]
        if ra == rb:
            continue  # concordant (both pass or both fail) — skip
        if ra and not rb:
            out.append((iid, agent_a, agent_b))  # a resolved, b failed
        else:
            out.append((iid, agent_b, agent_a))  # b resolved, a failed
    return out


def build_pooled(
    resolved: dict[str, dict[str, bool]],
) -> list[tuple[str, str, str]]:
    """Pooled set: union of all tasks (across the 5 bundles) with >=1 resolved
    AND >=1 failed bundle. For each such task pick ONE success and ONE failed
    bundle.

    Selection rule (deterministic, documented): among the bundles that have a
    resolved label for the task, pick the FIRST resolved bundle and the FIRST
    failed bundle in the fixed AGENTS order
    (claude_code, codex, opencode_opus, opencode_gpt, opencode_glm).

    Returns sorted list of (instance_id, ref_agent=resolved, cmp_agent=failed).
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


# ---------------------------------------------------------------------------
# Pair evaluation
# ---------------------------------------------------------------------------

def run_pairs(
    pairs: list[tuple[str, str, str]],
) -> tuple[list[dict], list[dict]]:
    """Call compare_pair on each (iid, ref, cmp). Returns (usable, errored).

    A pair is "errored" if compare_pair returns a dict with an "error" key
    (missing trajectory) or raises.
    """
    usable: list[dict] = []
    errored: list[dict] = []
    for iid, ref, cmp in pairs:
        try:
            rep = compare_pair(iid, ref, cmp)
        except Exception as e:  # noqa: BLE001 — record, don't abort the batch
            errored.append(
                {"instance_id": iid, "reference_agent": ref,
                 "compared_agent": cmp, "error": f"{type(e).__name__}: {e}"}
            )
            continue
        if "error" in rep:
            errored.append(
                {"instance_id": iid, "reference_agent": ref,
                 "compared_agent": cmp, "error": rep["error"]}
            )
        else:
            usable.append(rep)
    return usable, errored


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate(reports: list[dict]) -> dict:
    """Aggregate a set of usable comparison reports.

    Returns a dict with:
      n_usable
      layer_verdicts:  {layer: Counter(verdict)}
      layer_pct_nonstrong: {layer: float (% of usable pairs with verdict != strong)}
      divergence_means: {pattern: mean per-trajectory count}
      failing_agent_breakdown: Counter(compared_agent)
    """
    n = len(reports)
    layer_verdicts = {layer: Counter() for layer in LAYERS}
    div_totals = {p: 0 for p in DIVERGENCE_PATTERNS}
    failing_agent = Counter()

    for rep in reports:
        el = rep.get("eval_layers", {})
        for layer in LAYERS:
            verdict = el.get(layer, {}).get("verdict", "n/a")
            layer_verdicts[layer][verdict] += 1
        dc = rep.get("divergence_counts", {})
        for p in DIVERGENCE_PATTERNS:
            div_totals[p] += dc.get(p, 0)
        failing_agent[rep.get("compared_agent", "?")] += 1

    layer_pct_nonstrong = {}
    for layer in LAYERS:
        c = layer_verdicts[layer]
        nonstrong = sum(v for k, v in c.items() if k != "strong")
        layer_pct_nonstrong[layer] = (100.0 * nonstrong / n) if n else 0.0

    div_means = {p: (div_totals[p] / n if n else 0.0) for p in DIVERGENCE_PATTERNS}

    return {
        "n_usable": n,
        "layer_verdicts": {k: dict(v) for k, v in layer_verdicts.items()},
        "layer_pct_nonstrong": layer_pct_nonstrong,
        "divergence_means": div_means,
        "failing_agent_breakdown": dict(failing_agent),
    }


def dominant_nonstrong_layer(agg: dict) -> tuple[str, float]:
    """Layer with the highest %non-strong (ties -> report order)."""
    best_layer, best_pct = None, -1.0
    for layer in LAYERS:
        pct = agg["layer_pct_nonstrong"][layer]
        if pct > best_pct:
            best_layer, best_pct = layer, pct
    return best_layer, best_pct


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _verdict_dist_str(counter: dict) -> str:
    return "  ".join(f"{v}={counter.get(v, 0)}" for v in ("strong", "moderate", "weak", "n/a"))


def render_markdown(name: str, factor: str, agg: dict) -> str:
    lines = []
    lines.append(f"### {name}  ({factor})")
    lines.append(f"N usable pairs: {agg['n_usable']}")
    lines.append("")
    lines.append("| Layer | strong | moderate | weak | n/a | %non-strong |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for layer in LAYERS:
        c = agg["layer_verdicts"][layer]
        lines.append(
            f"| {layer} | {c.get('strong',0)} | {c.get('moderate',0)} | "
            f"{c.get('weak',0)} | {c.get('n/a',0)} | "
            f"{agg['layer_pct_nonstrong'][layer]:.1f}% |"
        )
    lines.append("")
    lines.append("| Divergence pattern | mean/traj |")
    lines.append("|---|---:|")
    for p in DIVERGENCE_PATTERNS:
        lines.append(f"| {p} | {agg['divergence_means'][p]:.3f} |")
    dl, dp = dominant_nonstrong_layer(agg)
    lines.append("")
    lines.append(f"Dominant non-strong layer: **{dl}** ({dp:.1f}% non-strong)")
    if agg.get("failing_agent_breakdown"):
        fb = "  ".join(f"{k}={v}" for k, v in sorted(agg["failing_agent_breakdown"].items()))
        lines.append(f"Failing-agent (compared) breakdown: {fb}")
    lines.append("")
    return "\n".join(lines)


def render_summary_txt(blocks: list[str], sanity_lines: list[str], spot: str) -> str:
    parts = []
    parts.append("=" * 78)
    parts.append("SAME-TASK SUCCESS-VS-FAIL DIVERGENCE ANALYSIS")
    parts.append("(reference = resolved bundle; compared = failed bundle)")
    parts.append("Divergence/verdicts describe what the FAILED run did vs a same-task success.")
    parts.append("=" * 78)
    parts.append("")
    parts.extend(blocks)
    parts.append("=" * 78)
    parts.append("SANITY CHECKS")
    parts.append("=" * 78)
    parts.extend(sanity_lines)
    parts.append("")
    parts.append("SPOT-CHECK (one pair)")
    parts.append("-" * 40)
    parts.append(spot)
    parts.append("")
    return "\n".join(parts)


def render_tex_rows(rows: list[tuple[str, str, dict]]) -> str:
    r"""One LaTeX row per contrast: N + per-layer %non-strong.

    Row format:
      \textsc{Name} & factor & N & fs\% & es\% & cq\% \\
    """
    out = []
    out.append("% Auto-generated by run_success_vs_fail.py — do not hand-edit.")
    out.append("% Cols: contrast & factor & N & file_selection %non-strong & "
               "edit_stability %non-strong & completion_quality %non-strong")
    for name, factor, agg in rows:
        fs = agg["layer_pct_nonstrong"]["file_selection"]
        es = agg["layer_pct_nonstrong"]["edit_stability"]
        cq = agg["layer_pct_nonstrong"]["completion_quality"]
        safe = name.replace("_", r"\_")
        out.append(
            f"{safe} & {factor} & {agg['n_usable']} & "
            f"{fs:.1f}\\% & {es:.1f}\\% & {cq:.1f}\\% \\\\"
        )
    return "\n".join(out) + "\n"


def spot_check_str(rep: dict) -> str:
    el = rep.get("eval_layers", {})
    dc = rep.get("divergence_counts", {})
    lines = [
        f"instance_id : {rep.get('instance_id')}",
        f"reference   : {rep.get('reference_agent')} (resolved)",
        f"compared    : {rep.get('compared_agent')} (failed)",
        f"anchor_mode : {rep.get('anchor_mode')}",
        "verdicts:",
    ]
    for layer in LAYERS:
        lines.append(f"   {layer:<20} {el.get(layer, {}).get('verdict', 'n/a')}")
    lines.append("divergence_counts:")
    for p in DIVERGENCE_PATTERNS:
        lines.append(f"   {p:<24} {dc.get(p, 0)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    resolved = load_resolved()
    print(f"Loaded resolved labels for {len(resolved)} tasks "
          f"across agents {AGENTS}\n")

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    # Build all pair lists first so we can run the count sanity check BEFORE the
    # (slower) compare_pair calls.
    contrast_pairs: dict[str, list[tuple[str, str, str]]] = {}
    for name, _factor, a, b in CONTRASTS:
        contrast_pairs[name] = discordant_tasks(resolved, a, b)
    pooled_pairs = build_pooled(resolved)

    # ---- STEP 3a: discordant-count sanity check -------------------------
    sanity_lines: list[str] = []
    count_ok = True
    print("Discordant-pair counts:")
    for name in EXPECTED_DISCORDANT:
        got = len(contrast_pairs[name])
        exp = EXPECTED_DISCORDANT[name]
        ok = got == exp
        count_ok = count_ok and ok
        flag = "OK" if ok else "MISMATCH"
        line = f"  {name:<22} got={got:<4} expected={exp:<4} [{flag}]"
        print(line)
        sanity_lines.append(line)
    pooled_n = len(pooled_pairs)
    pooled_ok = pooled_n == EXPECTED_POOLED_TASKS
    count_ok = count_ok and pooled_ok
    pline = (f"  {'POOLED tasks':<22} got={pooled_n:<4} "
             f"expected={EXPECTED_POOLED_TASKS:<4} "
             f"[{'OK' if pooled_ok else 'MISMATCH'}]")
    print(pline)
    sanity_lines.append(pline)

    if not count_ok:
        print("\n[STOP] Discordant-pair counts do not match expected values. "
              "Aborting before compare_pair (see mismatches above).")
        sanity_lines.append("RESULT: MISMATCH — analysis aborted.")
        SUMMARY_TXT.write_text("\n".join(sanity_lines) + "\n")
        return 1
    print("\nAll discordant-pair counts match expected. Proceeding.\n")
    sanity_lines.append("RESULT: all discordant-pair counts match expected.")

    # ---- Run compare_pair for every contrast + pooled ------------------
    results: dict[str, dict] = {}
    all_errored: list[dict] = []
    md_blocks: list[str] = []
    tex_rows: list[tuple[str, str, dict]] = []
    factor_by_name = {name: factor for name, factor, _a, _b in CONTRASTS}

    spot_report: dict | None = None

    for name, factor, _a, _b in CONTRASTS:
        print(f"== {name} ({factor}): {len(contrast_pairs[name])} discordant pairs ==")
        usable, errored = run_pairs(contrast_pairs[name])
        all_errored.extend({**e, "contrast": name} for e in errored)
        agg = aggregate(usable)
        results[name] = {"agg": agg, "n_errored": len(errored)}
        md_blocks.append(render_markdown(name, factor, agg))
        tex_rows.append((name, factor, agg))
        if spot_report is None and usable:
            spot_report = usable[0]
        print(f"   usable={agg['n_usable']}  errored={len(errored)}")

    # Pooled
    print(f"== POOLED: {len(pooled_pairs)} tasks ==")
    pooled_usable, pooled_errored = run_pairs(pooled_pairs)
    all_errored.extend({**e, "contrast": "POOLED"} for e in pooled_errored)
    pooled_agg = aggregate(pooled_usable)
    results["POOLED"] = {"agg": pooled_agg, "n_errored": len(pooled_errored)}
    md_blocks.append(render_markdown("POOLED", "union(>=1 pass & >=1 fail)", pooled_agg))
    tex_rows.append(("POOLED", "union", pooled_agg))
    print(f"   usable={pooled_agg['n_usable']}  errored={len(pooled_errored)}")

    # ---- STEP 3b: spot-check -------------------------------------------
    spot = spot_check_str(spot_report) if spot_report else "(no usable pair to spot-check)"

    # ---- Dominant non-strong layer summary -----------------------------
    print("\n" + "=" * 60)
    print("DOMINANT NON-STRONG LAYER PER CONTRAST")
    print("=" * 60)
    dom_lines = []
    for key in [c[0] for c in CONTRASTS] + ["POOLED"]:
        agg = results[key]["agg"]
        dl, dp = dominant_nonstrong_layer(agg)
        l = (f"  {key:<22} -> {dl:<20} ({dp:.1f}% non-strong)  "
             f"[fs={agg['layer_pct_nonstrong']['file_selection']:.1f}% "
             f"es={agg['layer_pct_nonstrong']['edit_stability']:.1f}% "
             f"cq={agg['layer_pct_nonstrong']['completion_quality']:.1f}%]")
        print(l)
        dom_lines.append(l)

    # ---- Write artifacts -----------------------------------------------
    summary = render_summary_txt(
        md_blocks,
        sanity_lines + [""] + ["DOMINANT NON-STRONG LAYER:"] + dom_lines,
        spot,
    )
    SUMMARY_TXT.write_text(summary)
    TEX_ROWS.write_text(render_tex_rows(tex_rows))

    # ---- Print markdown to stdout --------------------------------------
    print("\n" + "=" * 60)
    print("MARKDOWN TABLES")
    print("=" * 60 + "\n")
    print("\n".join(md_blocks))

    # ---- Errored pairs --------------------------------------------------
    print("\n" + "=" * 60)
    print(f"ERRORED PAIRS: {len(all_errored)}")
    print("=" * 60)
    for e in all_errored:
        print(f"  [{e.get('contrast')}] {e['instance_id']} "
              f"ref={e['reference_agent']} cmp={e['compared_agent']}: {e['error']}")

    print("\nArtifacts written:")
    print(f"  {SUMMARY_TXT}")
    print(f"  {TEX_ROWS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
