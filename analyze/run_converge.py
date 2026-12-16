#!/usr/bin/env python3
"""Run TraceProbe Converge on trajectory pairs (Claude Code vs OpenCode per task)."""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import re

from traceprobe.insight.loaders import load_trajectory
from traceprobe.insight.parser import parse_steps
from traceprobe.converge.canonical import canonicalize_steps, assign_effect_labels
from traceprobe.converge.alignment import align_trajectories, compute_alignment_metrics, build_comparison_report
from traceprobe.converge.divergence import classify_divergences
from traceprobe.converge.eval_layers import compute_eval_layers
from traceprobe.core.catalog import by_band
from traceprobe.core.detection import DetectorContext, PatternDetection
from traceprobe.converge.detectors import (
    dead_end_exploration,
    iterative_refinement,
    off_anchor_exploration,
    ordering_inefficiency,
    rapid_rewrite,
    scope_drift,
)

DATA_DIR = PROJECT_ROOT / "data" / "trajectory"
REQS_DIR = PROJECT_ROOT / "data" / "requirements"
EVAL_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "analyze" / "converge_results"

# All agents whose successful runs are eligible to serve as a per-task
# reference under --reference-selection {most-efficient,median-length}.
ALL_AGENTS = ("claude_code", "codex", "opencode_gpt", "opencode_glm", "opencode_opus")

# Catalog-conformant divergence detectors (6 total).
_CATALOG_DIVERGENCE_DETECTORS = [
    rapid_rewrite.detect,
    scope_drift.detect,
    off_anchor_exploration.detect,
    dead_end_exploration.detect,
    ordering_inefficiency.detect,
    iterative_refinement.detect,
]
_DIVERGENCE_CATALOG_IDS = tuple(p.id for p in by_band("divergence"))

_GOLD_FILE_RE = re.compile(r'^diff --git a/(\S+) b/\S+$', re.M)


def _anchor_files_for(instance_id: str) -> frozenset[str]:
    """Extract gold_patch file paths for a task. Empty set if no requirements file."""
    p = REQS_DIR / f"{instance_id}.json"
    if not p.is_file():
        return frozenset()
    try:
        req = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return frozenset()
    gold = req.get("gold_patch", "") or ""
    return frozenset(_GOLD_FILE_RE.findall(gold))


def _run_catalog_divergence(ref_actions, cmp_actions, anchor_files, instance_id):
    """Run the 6 catalog divergence detectors. Returns (counts_by_id, details)."""
    ctx = DetectorContext(
        workspace_files=frozenset(),
        tool_exposure=frozenset(a.tool for a in cmp_actions if a.tool),
        labels={},
        task_id=instance_id,
        reference_trajectory=ref_actions,
        anchor_set=anchor_files,
    )
    counts = {pid: 0 for pid in _DIVERGENCE_CATALOG_IDS}
    details = []
    for fn in _CATALOG_DIVERGENCE_DETECTORS:
        try:
            hits: list[PatternDetection] = fn(cmp_actions, ref_actions, ctx) or []
        except Exception as e:
            print(f"  [divergence-catalog err] {fn.__module__}: {type(e).__name__}: {e}")
            continue
        for h in hits:
            counts[h.detector_id] = counts.get(h.detector_id, 0) + 1
            details.append({
                "detector_id": h.detector_id,
                "span": list(h.span),
                "tier": h.tier,
                "evidence": dict(h.evidence),
            })
    return counts, details


# Module-level data root, mutated by main() if --data-dir is supplied so the
# pair-finding helpers below pick up the override without threading it through.
_active_data_dir: Path = DATA_DIR


def find_trajectory(agent: str, instance_id: str) -> Path | None:
    """Find the trajectory file for a given agent and task under the active
    data directory (default: data/trajectory/)."""
    agent_dir = _active_data_dir / agent
    if not agent_dir.exists():
        return None
    ext = ".jsonl" if agent == "codex" else ".json"
    traj = agent_dir / f"{instance_id}{ext}"
    return traj if traj.is_file() else None


def _list_tasks_for_agent(agent: str) -> set[str]:
    """List all instance_ids with trajectories for an agent."""
    agent_dir = _active_data_dir / agent
    if not agent_dir.exists():
        return set()
    ext = "*.jsonl" if agent == "codex" else "*.json"
    return {f.stem for f in agent_dir.glob(ext) if "_labeled" not in f.name}


def find_paired_tasks(ref_agent: str, cmp_agent: str) -> list[str]:
    """Find tasks that have trajectories from both agents."""
    ref_tasks = _list_tasks_for_agent(ref_agent)
    cmp_tasks = _list_tasks_for_agent(cmp_agent)
    return sorted(ref_tasks & cmp_tasks)


def _load_eval(agent: str) -> dict:
    """Load SWE-bench evaluation outcomes for an agent ({iid: bool}). Empty
    dict if missing."""
    p = EVAL_DIR / f"eval_{agent}.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _trajectory_step_count(agent: str, instance_id: str) -> int | None:
    """Step count for an agent's trajectory on a task (None if not loadable)."""
    path = find_trajectory(agent, instance_id)
    if path is None:
        return None
    try:
        raw = load_trajectory(str(path))
        return len(parse_steps(raw))
    except Exception:
        return None


def select_reference_per_task(
    instance_id: str,
    cmp_agent: str,
    selection: str,
    eval_by_agent: dict[str, dict],
    step_cache: dict[tuple[str, str], int | None],
) -> str | None:
    """Pick a reference agent for one task under the given selection mode.

    Pool: all agents in ALL_AGENTS minus cmp_agent that (a) have a trajectory
    for this task and (b) succeeded on this task per eval_<agent>.json.

    selection:
      - "most-efficient": agent in pool with fewest trajectory steps
      - "median-length":  agent in pool with the median step count
        (lower-middle on even-sized pools, deterministic by agent name tiebreak)

    Returns None when the pool is empty (caller should skip).
    """
    pool = []
    for a in ALL_AGENTS:
        if a == cmp_agent:
            continue
        if not eval_by_agent.get(a, {}).get(instance_id, False):
            continue
        key = (a, instance_id)
        if key not in step_cache:
            step_cache[key] = _trajectory_step_count(a, instance_id)
        n = step_cache[key]
        if n is None or n <= 0:
            continue
        pool.append((n, a))
    if not pool:
        return None
    # Sort by (steps, agent_name) so ties are deterministic.
    pool.sort()
    if selection == "most-efficient":
        return pool[0][1]
    if selection == "median-length":
        # Lower-middle on even sizes: index = (len-1)//2.
        return pool[(len(pool) - 1) // 2][1]
    raise ValueError(f"Unknown selection mode: {selection}")


def load_and_canonicalize(traj_path: Path) -> tuple[list, list, dict]:
    """Load trajectory, parse steps, canonicalize with effect labels.

    Returns (steps, canonical_actions, metadata).
    """
    raw = load_trajectory(str(traj_path))
    steps = parse_steps(raw)
    meta = {k: v for k, v in raw.items() if k in ("metadata", "info", "timing")}

    if not steps:
        return [], [], {}

    canonical = canonicalize_steps(steps)
    assign_effect_labels(canonical, steps)  # modifies in-place

    return steps, canonical, meta


def compare_pair(instance_id: str, ref_agent: str, cmp_agent: str) -> dict:
    """Compare two agents' trajectories on the same task."""
    ref_path = find_trajectory(ref_agent, instance_id)
    cmp_path = find_trajectory(cmp_agent, instance_id)

    if not ref_path or not cmp_path:
        return {
            "instance_id": instance_id,
            "reference_agent": ref_agent,
            "compared_agent": cmp_agent,
            "error": f"Missing trajectory: ref={ref_path is not None}, cmp={cmp_path is not None}",
        }

    # Anchor files come from data/requirements/<instance_id>.json (gold_patch).
    # Loaded once and threaded through both the alignment report (which now
    # uses them to populate anchor_write_precision/recall in the eval-layer
    # verdicts) and the catalog-divergence detectors (off-anchor, scope-drift).
    anchor_files = _anchor_files_for(instance_id)

    # Compute the [S] error-spiral count on the cmp trajectory. The
    # edit-stability eval layer consumes this alongside the divergence-pattern
    # counts (matches results.tex tab:rq4-validation layer mapping).
    _, ref_actions, _ = load_and_canonicalize(ref_path)
    _, cmp_actions, _ = load_and_canonicalize(cmp_path)
    from traceprobe.core.detection import DetectorContext
    from traceprobe.insight.detectors.debug import detect_error_spiral
    cmp_ctx = DetectorContext(
        workspace_files=frozenset(),
        tool_exposure=frozenset(a.tool for a in cmp_actions if a.tool),
        labels={},
        task_id=instance_id,
    )
    error_spiral_count = len(detect_error_spiral(cmp_actions, cmp_ctx) or [])
    anti_pattern_counts = {"error-spiral": error_spiral_count}

    # Use the high-level API — it handles loading, canonicalizing, aligning,
    # everything. anchor_files makes anchor_mode "external" so the eval-layer
    # verdicts populate anchor_write_precision/off_patch_write_ratio (file_selection)
    # and anchor_write_recall (completion_quality).
    report = build_comparison_report(
        ref_file=str(ref_path),
        cmp_file=str(cmp_path),
        task_id=instance_id,
        anchor_files=set(anchor_files) if anchor_files else None,
        anti_pattern_counts=anti_pattern_counts,
    )

    catalog_counts, catalog_details = _run_catalog_divergence(
        ref_actions=ref_actions,
        cmp_actions=cmp_actions,
        anchor_files=anchor_files,
        instance_id=instance_id,
    )

    # Add agent metadata
    report["instance_id"] = instance_id
    report["reference_agent"] = ref_agent
    report["compared_agent"] = cmp_agent
    report["divergence_counts"] = catalog_counts
    report["divergence_details"] = catalog_details
    report["anchor_files"] = sorted(anchor_files)

    return report


def _count_effects(actions: list) -> dict:
    """Count effect labels in a list of canonical actions."""
    counts = {"survived": 0, "failed": 0, "reverted": 0, "justified": 0, "off_anchor": 0}
    for a in actions:
        label = a.effect_label if hasattr(a, 'effect_label') else a.get("effect_label", "off_anchor")
        if label in counts:
            counts[label] += 1
        else:
            counts["off_anchor"] += 1
    total = sum(counts.values())
    proportions = {f"{k}_pct": round(v / total * 100, 1) if total > 0 else 0 for k, v in counts.items()}
    return {**counts, **proportions, "total": total}


def main():
    parser = argparse.ArgumentParser(description="Run Converge analysis on trajectory pairs")
    parser.add_argument("--task", help="Analyze only this instance_id")
    parser.add_argument("--reference", default="codex",
                        help="Agent to use as reference under --reference-selection=fixed (default: claude_code)")
    parser.add_argument("--compared", default="opencode_gpt",
                        help="Agent to compare against reference (default: opencode)")
    parser.add_argument("--output-suffix", default="",
                        help="Suffix to append to per-task and combined output filenames (e.g. 'codex_vs_oc_gpt'). Empty = use default unsuffixed names; needed to persist multiple pairs side-by-side.")
    parser.add_argument(
        "--reference-selection",
        default="fixed",
        choices=("fixed", "most-efficient", "median-length"),
        help=(
            "How to choose the reference agent. 'fixed' (default) uses --reference for "
            "every task. 'most-efficient' picks, per-task, the SWE-bench-resolved agent "
            "(from {claude_code, codex, opencode_gpt, opencode_glm, opencode_opus} minus "
            "--compared) whose trajectory has the fewest steps. 'median-length' picks "
            "the lower-median by step count. Tasks with no eligible successful agent are "
            "skipped under non-fixed modes."
        ),
    )
    parser.add_argument("--data-dir", type=Path, default=None,
                        help=f"Trajectory root (default: {DATA_DIR}). Use this to "
                             "point at a repeat-pilot directory, e.g. "
                             "data/trajectory_repeat/run1/")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help=f"Output directory (default: {OUTPUT_DIR}). Set this to "
                             "a per-repeat dir to avoid overwriting Phase 1 results.")
    args = parser.parse_args()
    suffix = f"__{args.output_suffix}" if args.output_suffix else ""

    # Honor --data-dir by mutating the module-level pointer used by the
    # find_trajectory / _list_tasks_for_agent helpers.
    global _active_data_dir
    if args.data_dir is not None:
        _active_data_dir = args.data_dir
    output_dir = args.output_dir if args.output_dir is not None else OUTPUT_DIR

    if args.reference_selection == "fixed":
        tasks = find_paired_tasks(args.reference, args.compared)
        if args.task:
            tasks = [t for t in tasks if t == args.task]
        print(f"Found {len(tasks)} paired tasks ({args.reference} vs {args.compared})\n")
        per_task_ref: dict[str, str] = {iid: args.reference for iid in tasks}
    else:
        # Per-task reference selection from successful agents (eval_*.json).
        cmp_tasks = _list_tasks_for_agent(args.compared)
        if args.task:
            cmp_tasks = {t for t in cmp_tasks if t == args.task}
        eval_by_agent = {a: _load_eval(a) for a in ALL_AGENTS}
        step_cache: dict[tuple[str, str], int | None] = {}
        per_task_ref = {}
        skipped_no_pool: list[str] = []
        for iid in sorted(cmp_tasks):
            ref = select_reference_per_task(
                iid, args.compared, args.reference_selection, eval_by_agent, step_cache,
            )
            if ref is None:
                skipped_no_pool.append(iid)
            else:
                per_task_ref[iid] = ref
        tasks = sorted(per_task_ref.keys())
        print(
            f"--reference-selection={args.reference_selection}: "
            f"{len(tasks)} tasks selected, {len(skipped_no_pool)} skipped "
            f"(no resolved non-{args.compared} agent).\n"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for i, iid in enumerate(tasks, 1):
        ref_agent = per_task_ref[iid]
        print(f"[{i}/{len(tasks)}] {iid}  ref={ref_agent} cmp={args.compared}...")
        try:
            result = compare_pair(iid, ref_agent, args.compared)
            results.append(result)

            if "error" in result:
                print(f"  [ERROR] {result['error']}")
            else:
                am = result.get("alignment", {})
                dp = result.get("patterns", result.get("divergence_patterns", []))
                outcome = result.get("outcome", {})
                print(f"  ref={outcome.get('reference_steps', '?')}, "
                      f"cmp={outcome.get('compared_steps', '?')}, "
                      f"F1={am.get('alignment_f1', am.get('f1', 0)):.3f}, "
                      f"patterns={len(dp)}")

            # Save individual result
            out_file = output_dir / f"{iid}{suffix}.json"
            with open(out_file, "w") as f:
                json.dump(result, f, indent=2, default=str)

        except Exception as e:
            print(f"  [ERROR] {e}")
            import traceback
            traceback.print_exc()
            results.append({"instance_id": iid, "error": str(e)})

    # Save combined
    combined = output_dir / f"all_converge_results{suffix}.json"
    with open(combined, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nDone. {len(results)} comparisons saved to {output_dir}/")

    # Summary
    valid = [r for r in results if "error" not in r]
    if valid:
        f1_vals = [r.get("alignment", {}).get("alignment_f1", 0) for r in valid]
        avg_f1 = sum(f1_vals) / len(f1_vals) if f1_vals else 0
        pattern_counts = [len(r.get("patterns", [])) for r in valid]
        avg_div = sum(pattern_counts) / len(pattern_counts) if pattern_counts else 0
        print(f"  Mean alignment F1: {avg_f1:.3f}")
        print(f"  Mean divergence patterns per task: {avg_div:.1f}")


if __name__ == "__main__":
    main()
