#!/usr/bin/env python3
"""Build feature matrices for RQ1-RQ3 analysis."""
import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ANALYZE_DIR = PROJECT_ROOT / "experiments" / "analyze"
INSIGHT_DIR = ANALYZE_DIR / "insight_results"
CONVERGE_DIR = ANALYZE_DIR / "converge_results"
FEATURES_DIR = ANALYZE_DIR / "features"
COLLECT_DIR = PROJECT_ROOT / "experiments" / "collect"
LABELS_DIR = PROJECT_ROOT / "data" / "labels"

# Phases from toolkits/TAXONOMY_REFERENCE.md, in canonical order.
SEMANTIC_PHASES = ("understand", "plan", "implement", "debug", "validate", "report")


def load_eval_results(eval_dir: Path | None = None) -> dict[str, dict[str, bool]]:
    """Load SWE-bench evaluation results.

    Returns {agent: {instance_id: resolved_bool}}.
    If no eval results found, returns empty dict (analysis proceeds without labels).
    """
    results: dict[str, dict[str, bool]] = {}

    if eval_dir and eval_dir.exists():
        for result_file in eval_dir.glob("*.json"):
            data = json.loads(result_file.read_text())
            # SWE-bench eval format varies; try common structures
            if isinstance(data, dict):
                for iid, outcome in data.items():
                    if isinstance(outcome, bool):
                        results.setdefault("unknown", {})[iid] = outcome
        return results

    # Prefer canonical data/eval_<agent>.json (full n=500 eval) over the
    # pilot files in experiments/collect/results/ (n=25 from early runs).
    data_dir = PROJECT_ROOT / "data"
    for agent in ["claude_code", "codex", "opencode_gpt", "opencode_glm", "opencode_opus"]:
        for eval_path in (
            data_dir / f"eval_{agent}.json",
            COLLECT_DIR / "results" / f"eval_{agent}.json",
        ):
            if eval_path.exists():
                data = json.loads(eval_path.read_text())
                if isinstance(data, dict):
                    results[agent] = {
                        iid: bool(v) if isinstance(v, (bool, int)) else v == "resolved"
                        for iid, v in data.items()
                    }
                break  # take first file found per agent (data/ wins)

    return results


def build_trajectory_features(eval_results: dict) -> list[dict]:
    """Build per-trajectory feature rows from Insight results + eval labels.

    Schema:
      - traditional metrics: num_steps, tokens_*, wall_clock, tool_*
      - catalog [S] detector counts: det_<id> for each of 20 [S] detectors
      - catalog [H] detector counts: det_<id> for each of 7 [H] detectors
      - effect-label features: eff_* (non-reasoning denominator for _pct)
    """
    combined_path = INSIGHT_DIR / "all_insight_results.json"
    if not combined_path.exists():
        print("ERROR: Run run_insight.py first")
        sys.exit(1)

    # Import catalog IDs so feature columns have a canonical order.
    sys.path.insert(0, str(PROJECT_ROOT))
    from traceprobe.core.catalog import by_band
    from traceprobe.converge.milestones import RQ3_MILESTONE_KEYS
    s_ids = [p.id for p in by_band("[S]")]
    h_ids = [p.id for p in by_band("[H]")]

    insights = json.loads(combined_path.read_text())
    rows = []

    for insight in insights:
        if "error" in insight:
            continue

        iid = insight["instance_id"]
        agent = insight["agent"]
        metrics = insight.get("metrics", {})
        det_s = insight.get("detections_s", {})
        det_h = insight.get("detections_h", {})
        ec = insight.get("effect_counts", {})

        # Metrics key shape is nested: tokens.total, timing.total_duration, etc.
        tokens = metrics.get("tokens") or {}
        row = {
            "instance_id": iid,
            "agent": agent,
            "resolved": eval_results.get(agent, {}).get(iid),  # None if no eval
            # Traditional metrics
            "num_steps": insight.get("num_steps", 0),
            "total_tokens": tokens.get("total", 0),
            "input_tokens": tokens.get("input", 0),
            "output_tokens": tokens.get("output", 0),
            "wall_clock_s": metrics.get("wall_clock", 0),
            "total_duration_s": metrics.get("total_duration", 0),
            "tool_success_rate": metrics.get("tool_success_rate", 0),
            "tool_call_count": metrics.get("tool_call_count", 0),
            "avg_step_duration": metrics.get("avg_duration", 0),
        }

        # [S] detector counts — det_<id>
        s_total = 0
        for pid in s_ids:
            c = int(det_s.get(pid, 0))
            row[f"det_{pid.replace('-','_')}"] = c
            s_total += c
        row["det_s_total"] = s_total
        row["has_any_s"] = int(s_total > 0)

        # [H] detector counts
        h_total = 0
        for pid in h_ids:
            c = int(det_h.get(pid, 0))
            row[f"det_{pid.replace('-','_')}"] = c
            h_total += c
        row["det_h_total"] = h_total
        row["has_any_h"] = int(h_total > 0)

        # Oracle-grounded milestones (RQ3.2). Two columns per milestone:
        # <key>_reached (0/1) and <key>_step (int, -1 when not reached → downstream
        # stats must filter out -1 rather than treat as a real step index).
        ms = insight.get("milestones", {}) or {}
        row["n_anchor_files"] = insight.get("n_anchor_files", 0)
        for mk in RQ3_MILESTONE_KEYS:
            step = ms.get(mk)
            row[f"{mk}_reached"] = int(step is not None)
            row[f"{mk}_step"] = int(step) if step is not None else -1

        # Effect-label features (non-reasoning denominator for _pct)
        row.update({
            "eff_survived": ec.get("survived", 0),
            "eff_failed": ec.get("failed", 0),
            "eff_reverted": ec.get("reverted", 0),
            "eff_justified": ec.get("justified", 0),
            "eff_recorded": ec.get("recorded", 0),
            "eff_reasoning": ec.get("reasoning", 0),
            "eff_off_anchor": ec.get("off_anchor", 0),
            "eff_total_canonical": ec.get("total_canonical", 0),
            "eff_total_actions": ec.get("total_actions", 0),
            "eff_survived_pct": ec.get("survived_pct", 0),
            "eff_failed_pct": ec.get("failed_pct", 0),
            "eff_reverted_pct": ec.get("reverted_pct", 0),
            "eff_justified_pct": ec.get("justified_pct", 0),
            "eff_recorded_pct": ec.get("recorded_pct", 0),
            "eff_off_anchor_pct": ec.get("off_anchor_pct", 0),
            "eff_reasoning_pct": ec.get("reasoning_pct", 0),
            "eff_harmful_ratio": ec.get("harmful_ratio", 0),
        })
        # Action-type-distribution features (denominator = total canonical).
        # Surfaced as first-class columns so RQ3 fingerprints can compare
        # PLAN% / NAVIGATE% / FETCH% across agents alongside reasoning_pct.
        atype_pcts = insight.get("action_type_pcts", {}) or {}
        for k in ("atype_plan_pct", "atype_navigate_pct", "atype_fetch_pct",
                  "atype_file_read_pct", "atype_file_write_pct",
                  "atype_search_pct", "atype_command_pct",
                  "atype_agent_spawn_pct", "atype_reason_pct"):
            row[k] = atype_pcts.get(k, 0)

        # Semantic phase distribution (LLM-labeler-derived; for the optional
        # RQ2 enrichment in analyze_rqs.py). Denominator = labeled steps with
        # a non-"unknown" phase. Zero-filled when no sidecar exists so the
        # column schema stays uniform across the corpus.
        sem_phase_counts = {p: 0 for p in SEMANTIC_PHASES}
        sem_total = 0
        sidecar = LABELS_DIR / agent / f"{iid}_labeled.json"
        if sidecar.is_file():
            try:
                lab = json.loads(sidecar.read_text())
                for s in lab.get("steps", []):
                    ph = s.get("phase", "")
                    if ph in sem_phase_counts:
                        sem_phase_counts[ph] += 1
                        sem_total += 1
            except (json.JSONDecodeError, OSError):
                pass  # leave zeros — caller sees zero-filled row
        for p in SEMANTIC_PHASES:
            row[f"sem_phase_{p}_pct"] = round(sem_phase_counts[p] / sem_total * 100, 1) if sem_total > 0 else 0.0
        row["sem_phase_total_labeled"] = sem_total

        rows.append(row)

    return rows


def _pair_rows_from_converge(combined_path: Path, bundle_id: str) -> list[dict]:
    """Read one converge bundle JSON and return per-pair feature rows.

    ``bundle_id`` is recorded on each row so a unified pair_features.csv can
    distinguish C1 (main) from the C2/C3 suffixed bundles.
    """
    if not combined_path.exists():
        return []
    comparisons = json.loads(combined_path.read_text())
    rows: list[dict] = []
    for cmp in comparisons:
        if "error" in cmp:
            continue
        iid = cmp.get("instance_id", cmp.get("task_id", ""))
        alignment = cmp.get("alignment", {})
        outcome = cmp.get("outcome", {})
        eval_layers = cmp.get("eval_layers", {})
        divergence_counts = cmp.get("divergence_counts", {})
        # Eval-layer metric values (now anchor-aware after the run_converge.py
        # fix that threads anchor_files into build_comparison_report).
        fs_metrics = eval_layers.get("file_selection", {}).get("metrics", {}) or {}
        es_metrics = eval_layers.get("edit_stability", {}).get("metrics", {}) or {}
        cq_metrics = eval_layers.get("completion_quality", {}).get("metrics", {}) or {}
        row = {
            "bundle_id": bundle_id,
            "instance_id": iid,
            "ref_agent": cmp.get("reference_agent", ""),
            "cmp_agent": cmp.get("compared_agent", ""),
            "ref_steps": outcome.get("reference_steps", 0),
            "cmp_steps": outcome.get("compared_steps", 0),
            "n_anchor_files": len(cmp.get("anchor_files", []) or []),
            "anchor_mode": cmp.get("anchor_mode", ""),
            # Alignment metrics
            "reference_recall": alignment.get("reference_recall", 0),
            "behavioral_precision": alignment.get("behavioral_precision", 0),
            "alignment_f1": alignment.get("alignment_f1", 0),
            "overhead_ratio": alignment.get("overhead_ratio", 0),
            "harmful_ratio": alignment.get("harmful_ratio", 0),
            # Catalog divergence pattern counts (6 patterns)
            "div_rapid_rewrite": int(divergence_counts.get("rapid-rewrite", 0)),
            "div_scope_drift": int(divergence_counts.get("scope-drift", 0)),
            "div_off_anchor_exploration": int(divergence_counts.get("off-anchor-exploration", 0)),
            "div_dead_end_exploration": int(divergence_counts.get("dead-end-exploration", 0)),
            "div_ordering_inefficiency": int(divergence_counts.get("ordering-inefficiency", 0)),
            "div_iterative_refinement": int(divergence_counts.get("iterative-refinement", 0)),
            "div_total": sum(int(v) for v in divergence_counts.values()),
            "has_any_divergence": int(sum(int(v) for v in divergence_counts.values()) > 0),
            # Eval-layer verdicts (now anchor-grounded)
            "file_selection_verdict": eval_layers.get("file_selection", {}).get("verdict", ""),
            "edit_stability_verdict": eval_layers.get("edit_stability", {}).get("verdict", ""),
            "completion_quality_verdict": eval_layers.get("completion_quality", {}).get("verdict", ""),
            # Anchor-grounded eval-layer metric values (None when anchor_mode != external)
            "fs_anchor_write_precision": fs_metrics.get("anchor_write_precision"),
            "fs_off_patch_write_ratio": fs_metrics.get("off_patch_write_ratio"),
            "cq_anchor_write_recall": cq_metrics.get("anchor_write_recall"),
            "es_error_spiral_count": es_metrics.get("error_spiral_count"),
        }
        rows.append(row)
    return rows


# Bundle suffix → (bundle_id, output suffix). Main pair has empty suffix and
# bundle_id "main"; the four cross-bundle ones use their existing file suffix.
PAIR_BUNDLES = [
    ("main",                ""),
    ("cc_vs_oc_opus",       "__cc_vs_oc_opus"),
    ("oc_gpt_vs_oc_glm",    "__oc_gpt_vs_oc_glm"),
    ("oc_gpt_vs_oc_opus",   "__oc_gpt_vs_oc_opus"),
    ("oc_glm_vs_oc_opus",   "__oc_glm_vs_oc_opus"),
]


def build_pair_features() -> list[dict]:
    """Build per-pair feature rows for the MAIN pair (Codex vs OC+GPT).

    Backwards-compatible: emits a single bundle's rows to keep
    pair_features.csv consumers (analyze_rqs.py rq2/rq3) unchanged.
    Use ``build_pair_features_all_bundles()`` for the unified output that
    covers all 5 cross-pair bundles (C1 + C2 + C3).
    """
    main_path = CONVERGE_DIR / "all_converge_results.json"
    if not main_path.exists():
        print("ERROR: Run run_converge.py first")
        sys.exit(1)
    return _pair_rows_from_converge(main_path, "main")


def build_pair_features_all_bundles() -> dict[str, list[dict]]:
    """Build per-pair feature rows for every cross-pair bundle.

    Returns {bundle_id: [rows, ...]}; main() writes each bundle to its own
    CSV (pair_features.csv for main; pair_features__<suffix>.csv for others).
    Keeps reproducibility for C2/C3 from a unified feature artifact while
    not changing the existing main pair_features.csv schema.
    """
    out: dict[str, list[dict]] = {}
    for bundle_id, suffix in PAIR_BUNDLES:
        path = CONVERGE_DIR / f"all_converge_results{suffix}.json"
        if not path.exists():
            continue
        out[bundle_id] = _pair_rows_from_converge(path, bundle_id)
    return out


def build_agent_fingerprints(traj_features: list[dict]) -> list[dict]:
    """Aggregate per-trajectory features into per-agent behavioral fingerprints."""
    from collections import defaultdict
    from traceprobe.converge.milestones import RQ3_MILESTONE_KEYS

    agent_data: dict[str, list[dict]] = defaultdict(list)
    for row in traj_features:
        agent_data[row["agent"]].append(row)

    fingerprints = []
    for agent, rows in sorted(agent_data.items()):
        n = len(rows)
        resolved = [r for r in rows if r.get("resolved") is True]
        failed = [r for r in rows if r.get("resolved") is False]

        def median(vals):
            s = sorted(vals)
            mid = len(s) // 2
            return s[mid] if s else 0

        def mean(vals):
            return sum(vals) / len(vals) if vals else 0

        n_labeled = sum(1 for r in rows if r.get("resolved") in (True, False))
        fingerprints.append({
            "agent": agent,
            "n_tasks": n,
            "n_resolved": len(resolved),
            "n_failed": len(failed),
            "n_labeled": n_labeled,
            "resolve_rate_pct": round(len(resolved) / n_labeled * 100, 1) if n_labeled > 0 else None,
            "median_steps": median([r["num_steps"] for r in rows]),
            # Codex CLI (v0.118.0) does not emit per-turn token usage in any
            # parseable form, so its `total_tokens` column is all zeros. We
            # surface this as None rather than a misleading 0 so downstream
            # tables can distinguish "unreported" from "zero tokens".
            "median_tokens": (median([r["total_tokens"] for r in rows])
                              if any(r["total_tokens"] > 0 for r in rows) else None),
            "median_wall_clock_s": median([r["wall_clock_s"] for r in rows]),
            "mean_steps": round(mean([r["num_steps"] for r in rows]), 1),
            "mean_tokens": (round(mean([r["total_tokens"] for r in rows]), 0)
                            if any(r["total_tokens"] > 0 for r in rows) else None),
            "mean_tool_success": round(mean([r["tool_success_rate"] for r in rows]), 3),
            "mean_tool_calls": round(mean([r["tool_call_count"] for r in rows]), 1),
            # [S] catalog detectors
            "total_s_detections": sum(r["det_s_total"] for r in rows),
            "mean_s_per_traj": round(mean([r["det_s_total"] for r in rows]), 2),
            "pct_with_any_s": round(sum(r["has_any_s"] for r in rows) / n * 100, 1) if n > 0 else 0,
            # [H] catalog detectors
            "total_h_detections": sum(r["det_h_total"] for r in rows),
            "mean_h_per_traj": round(mean([r["det_h_total"] for r in rows]), 2),
            # Effect-label fingerprint
            "median_survived_pct": median([r["eff_survived_pct"] for r in rows]),
            "median_failed_pct": median([r["eff_failed_pct"] for r in rows]),
            "median_justified_pct": median([r["eff_justified_pct"] for r in rows]),
            "median_recorded_pct": median([r["eff_recorded_pct"] for r in rows]),
            "median_reasoning_pct": median([r["eff_reasoning_pct"] for r in rows]),
            "median_off_anchor_pct": median([r["eff_off_anchor_pct"] for r in rows]),
            "median_harmful_ratio": round(median([r["eff_harmful_ratio"] for r in rows]), 3),
        })

        # Milestone reach rates + conditional median step (RQ3.2)
        for mk in RQ3_MILESTONE_KEYS:
            reached = [r for r in rows if int(r.get(f"{mk}_reached", 0)) == 1]
            fingerprints[-1][f"{mk}_reach_pct"] = round(len(reached) / n * 100, 1) if n > 0 else 0.0
            fingerprints[-1][f"{mk}_median_step"] = median(
                [int(r[f"{mk}_step"]) for r in reached]
            ) if reached else None

    return fingerprints


def write_csv(rows: list[dict], path: Path):
    """Write rows to CSV."""
    if not rows:
        print(f"  [SKIP] No rows to write for {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Wrote {len(rows)} rows to {path}")


def main():
    parser = argparse.ArgumentParser(description="Build feature matrices for RQ analysis")
    parser.add_argument("--eval-dir", type=Path, help="Directory with SWE-bench eval results")
    args = parser.parse_args()

    print("Loading evaluation results...")
    eval_results = load_eval_results(args.eval_dir)
    if eval_results:
        for agent, results in eval_results.items():
            resolved = sum(1 for v in results.values() if v)
            print(f"  {agent}: {resolved}/{len(results)} resolved")
    else:
        print("  No eval results found — proceeding without outcome labels")
        print("  (Run SWE-bench eval first for RQ1/RQ2 analysis)")

    print("\nBuilding trajectory features (Insight)...")
    traj_features = build_trajectory_features(eval_results)
    write_csv(traj_features, FEATURES_DIR / "trajectory_features.csv")

    # Converge pair features only produced if run_converge.py has been run.
    converge_combined = CONVERGE_DIR / "all_converge_results.json"
    if converge_combined.exists():
        print("\nBuilding pair features (Converge, all bundles)...")
        bundle_rows = build_pair_features_all_bundles()
        for bundle_id, suffix in PAIR_BUNDLES:
            rows = bundle_rows.get(bundle_id)
            if not rows:
                continue
            csv_name = "pair_features.csv" if suffix == "" else f"pair_features{suffix}.csv"
            write_csv(rows, FEATURES_DIR / csv_name)
    else:
        print("\n[skip] Converge pair features — run_converge.py has not been run")

    print("\nBuilding agent fingerprints...")
    fingerprints = build_agent_fingerprints(traj_features)
    write_csv(fingerprints, FEATURES_DIR / "agent_fingerprints.csv")

    # Print fingerprint summary
    print("\n=== Agent Fingerprints ===")
    for fp in fingerprints:
        rr = fp['resolve_rate_pct']
        rr_str = f"{rr}%" if rr is not None else "n/a (no eval)"
        print(f"\n  {fp['agent']}:")
        print(f"    Tasks: {fp['n_tasks']}, Labeled: {fp['n_labeled']}, Resolve rate: {rr_str}")
        print(f"    Median steps: {fp['median_steps']}, Median tokens: {fp['median_tokens']}")
        print(f"    [S] detections: {fp['total_s_detections']} total, {fp['pct_with_any_s']}% of tasks")
        print(f"    Effect-label medians: survived={fp['median_survived_pct']}% failed={fp['median_failed_pct']}% harmful={fp['median_harmful_ratio']}")
        print(f"    Tool success: {fp['mean_tool_success']}")


if __name__ == "__main__":
    main()
