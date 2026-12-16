#!/usr/bin/env python3
"""Run TraceProbe Insight on all collected trajectories."""
import argparse
import json
import re
import sys
from pathlib import Path

# Add project root to path (the web_trace_analyzer folder)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from traceprobe.insight.loaders import load_trajectory
from traceprobe.insight.parser import parse_steps
from traceprobe.insight.metrics import compute_metrics, build_message_metrics
from traceprobe.insight.patterns import classify_structural_phase

from traceprobe.converge.canonical import canonicalize_steps, assign_effect_labels
from traceprobe.converge.milestones import extract_rq3_milestones, RQ3_MILESTONE_KEYS
from traceprobe.core.catalog import by_band
from traceprobe.core.detection import DetectorContext, PatternDetection

from traceprobe.insight.detectors import (
    intake as _intake,
    understand as _understand,
    plan as _plan,
    implement as _implement,
    validate as _validate,
    debug as _debug,
    report as _report,
    cross_cutting as _cross_cutting,
)
from traceprobe.insight.detectors.semantic import (
    phase_oscillation,
    premature_implementation,
    semantic_fruitless_exploration,
    semantic_plan_stall,
    debug_wo_hypothesis,
    prompt_skim,
    memory_contamination,
)

DATA_DIR = PROJECT_ROOT / "data" / "trajectory"
REQS_DIR = PROJECT_ROOT / "data" / "requirements"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "analyze" / "insight_results"
# LLM-emitted phase/action labels live in their own subdir under data/, parallel
# to data/trajectory/ and data/eval_*.json. This keeps raw inputs separate from
# derived (LLM) outputs while keeping data/ as the single source of truth.
LABELS_DIR = PROJECT_ROOT / "data" / "labels"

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

# ---- Detector registries -------------------------------------------------
# Structural [S] detectors: each module exports one or more `detect_<name>`
# functions; collect them all. Each returns list[PatternDetection] with a
# `detector_id` matching the catalog.
_STRUCTURAL_MODULES = (_intake, _understand, _plan, _implement, _validate, _debug, _report, _cross_cutting)
_STRUCTURAL_DETECTORS = [
    getattr(mod, name)
    for mod in _STRUCTURAL_MODULES
    for name in dir(mod)
    if name.startswith("detect_") and callable(getattr(mod, name))
]

# Semantic [H] detectors: each module exports `detect`. They self-gate on
# `context.labels` being non-empty, so without the LLM labeler they return [].
_SEMANTIC_DETECTORS = [
    phase_oscillation.detect,
    premature_implementation.detect,
    semantic_fruitless_exploration.detect,
    semantic_plan_stall.detect,
    debug_wo_hypothesis.detect,
    prompt_skim.detect,
    memory_contamination.detect,
]

_S_CATALOG_IDS = tuple(p.id for p in by_band("[S]"))
_H_CATALOG_IDS = tuple(p.id for p in by_band("[H]"))

# Build a detector_id → PatternRecord lookup once so the runner can enforce
# the catalog's gating tags (tool-gated, capability-gated, config-gated)
# before invoking each detector.
_CATALOG_BY_ID = {p.id: p for p in by_band("[S]")} | {p.id: p for p in by_band("[H]")}

# Per-agent CAPABILITY surface — the set of tools each scaffold exposes,
# regardless of whether a given trajectory used them. This is what the catalog
# gating tags refer to ("scaffold exposes a planning tool"); the previous
# usage-based tool_exposure built from `frozenset(a.tool for a in canonical)`
# would silently skip the very trajectories a tool-gated detector wants to flag
# (e.g., plan-less-execution should fire when the agent had a planning tool
# but DIDN'T USE it — usage-based exposure makes that impossible).
#
# Sets enumerated from the union of distinct `a.tool` values across each
# agent's 500 trajectories; covers all gates currently checked
# (`_PLANNING_TOOLS`, `_SHELL_TOOLS`, `_STRUCTURED_READ_TOOLS`).
AGENT_TOOL_CAPS: dict[str, frozenset[str]] = {
    "claude_code": frozenset({
        "TodoWrite", "Read", "Edit", "Write", "Bash", "Grep", "Glob",
        "Agent", "Task", "Monitor", "Skill", "ToolSearch", "WebSearch",
    }),
    "codex": frozenset({
        # Codex's planning tool is `update_plan`; its shell is post-loader-
        # classified as Bash/Grep/Glob/Read/Write so the gating helpers see
        # bash + structured-read.
        "update_plan", "Bash", "Read", "Write", "Grep", "Glob", "apply_patch",
    }),
    # OpenCode bundles share scaffold v1.3.5 → identical tool surface.
    "opencode_gpt": frozenset({
        "todowrite", "read", "write", "edit", "bash", "grep", "glob",
        "task", "webfetch", "apply_patch",
    }),
    "opencode_glm": frozenset({
        "todowrite", "read", "write", "edit", "bash", "grep", "glob",
        "task", "webfetch",
    }),
    "opencode_opus": frozenset({
        "todowrite", "read", "write", "edit", "bash", "grep", "glob", "task",
    }),
}


def _load_semantic_labels(agent: str, instance_id: str) -> dict[int, dict[str, str]]:
    """Locate and parse the {instance_id}_labeled.json sidecar.

    Reads from data/labels/<agent>/<instance_id>_labeled.json. data/ is the
    single source of truth; the labeler (run_labeler.py) is responsible for
    materializing sidecars at this path.

    Returns {raw_step_index: {phase, action}}, or {} if no sidecar found.
    """
    sidecar = LABELS_DIR / agent / f"{instance_id}_labeled.json"
    if not sidecar.is_file():
        return {}
    try:
        data = json.loads(sidecar.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    out: dict[int, dict[str, str]] = {}
    for s in data.get("steps", []):
        idx = s.get("index")
        if not isinstance(idx, int):
            continue
        out[idx] = {
            "phase": str(s.get("phase", "")),
            "action": str(s.get("action", "")),
        }
    return out


def _remap_labels_to_canonical(
    canonical: list, raw_labels: dict[int, dict[str, str]]
) -> dict[int, dict[str, str]]:
    """Remap labels keyed by raw step_index to canonical-position keys.

    Detectors iterate via `for i, step in enumerate(steps)` then look up
    `context.labels.get(i, {})`, so labels must align with canonical-action
    POSITIONS (0..N-1), not raw step indices. Composite commands expand into
    multiple canonical actions sharing one raw step_index — those positions
    all inherit the raw step's label, which is correct (one user-step intent
    spans all the canonical actions it produced).
    """
    if not raw_labels:
        return {}
    return {
        i: raw_labels.get(a.step_index, {})
        for i, a in enumerate(canonical)
        if a.step_index in raw_labels
    }


def _build_detector_context(
    canonical: list, instance_id: str, agent: str
) -> DetectorContext:
    """Build the per-trajectory DetectorContext.

    tool_exposure is the agent's CAPABILITY surface (per `AGENT_TOOL_CAPS`),
    not the per-trajectory usage. This makes catalog gating tags semantically
    correct (e.g., a tool-gated detector that wants to flag "had the tool but
    didn't use it" actually fires instead of being silently skipped).
    Falls back to usage-based exposure for unknown agents.

    workspace_files is left empty: config-gated detectors (memory-bypass) will
    correctly gate out for SWE-bench repos that lack a memory file at their root.

    labels is loaded from the collection-store sidecar when one exists; the
    7 [H] semantic detectors gate-skip when labels is empty.
    """
    tool_exposure = AGENT_TOOL_CAPS.get(
        agent,
        frozenset(a.tool for a in canonical if a.tool),  # fallback: usage-based
    )
    raw_labels = _load_semantic_labels(agent, instance_id)
    labels = _remap_labels_to_canonical(canonical, raw_labels)
    return DetectorContext(
        workspace_files=frozenset(),
        tool_exposure=tool_exposure,
        labels=labels,
        task_id=instance_id,
    )


def _detector_id_from_function(fn) -> str:
    """Map a `detect_<id_with_underscores>` function to its catalog detector id.

    Convention: `detect_search_loop` → `search-loop`. Verified against
    `_CATALOG_BY_ID`; raises if a [S] detector function has no matching record.
    """
    name = fn.__name__
    if name == "detect":  # [H] semantic detectors export module-level `detect`
        # Pull id from the module path: `traceprobe.insight.detectors.semantic.<id>`
        mod = fn.__module__.rsplit(".", 1)[-1]
        return mod.replace("_", "-")
    return name.removeprefix("detect_").replace("_", "-")


def _run_catalog_detectors(
    canonical: list, context: DetectorContext
) -> tuple[dict[str, int], list[dict]]:
    """Run all [S] + [H] catalog detectors; return (counts_by_id, details).

    Each detector is gated via `context.may_fire(record)` before invocation;
    detectors whose gating tags fail (e.g., tool-gated with no planning-tool
    exposure) get count=0 and a `gate_skipped` entry in details, so downstream
    aggregation distinguishes "evaluated and 0 hits" from "skipped by gate".
    """
    counts: dict[str, int] = {pid: 0 for pid in (_S_CATALOG_IDS + _H_CATALOG_IDS)}
    details: list[dict] = []
    for fn in (*_STRUCTURAL_DETECTORS, *_SEMANTIC_DETECTORS):
        det_id = _detector_id_from_function(fn)
        if det_id in _CATALOG_BY_ID:
            ok, reason = context.gating_satisfied(det_id)
            if not ok:
                # Gate-skipped: do not run, do not count, but record reason
                # so the trajectory's detection_details preserves the signal.
                details.append({"detector_id": det_id, "gate_skipped": True, "reason": reason})
                continue
        hits: list[PatternDetection] = fn(canonical, context) or []
        for h in hits:
            counts[h.detector_id] = counts.get(h.detector_id, 0) + 1
            details.append({
                "detector_id": h.detector_id,
                "span": list(h.span),
                "tier": h.tier,
                "evidence": {k: v for k, v in dict(h.evidence).items() if k != "_full"},
            })
    return counts, details


def find_trajectories(agent: str | None = None,
                      data_dir: Path | None = None) -> list[tuple[str, str, Path]]:
    """Find all collected trajectory files under {data_dir}/{agent}/.

    Returns list of (agent, instance_id, path). Codex is .jsonl; others are .json.
    Uses module-level DATA_DIR if data_dir is None.
    """
    results = []
    agents = [agent] if agent else ["claude_code", "codex", "opencode_gpt", "opencode_glm", "opencode_opus"]
    base = data_dir if data_dir is not None else DATA_DIR

    for ag in agents:
        agent_dir = base / ag
        if not agent_dir.exists():
            continue
        ext = "*.jsonl" if ag == "codex" else "*.json"
        for traj_file in sorted(agent_dir.glob(ext)):
            if "_labeled" in traj_file.name:
                continue
            results.append((ag, traj_file.stem, traj_file))

    return results


def analyze_trajectory(agent: str, instance_id: str, traj_path: Path) -> dict:
    """Run Insight analysis on a single trajectory."""
    # Load and parse trajectory
    raw = load_trajectory(str(traj_path))
    steps = parse_steps(raw)
    meta = {k: v for k, v in raw.items() if k in ("metadata", "info", "timing", "token_usage")}

    if not steps:
        return {"instance_id": instance_id, "agent": agent, "error": "no steps parsed"}

    # Per-step metrics
    step_metrics = build_message_metrics(steps)

    # Aggregate metrics (70+)
    metrics = compute_metrics(steps, raw)

    # Structural phase per step (kept for per-step phase fingerprints)
    structural_phases = [classify_structural_phase(step) for step in steps]

    # Canonicalize + assign effect labels. REASON actions get the "reasoning" label;
    # they are excluded from effect-label percentages (non-reasoning denominator).
    canonical = canonicalize_steps(steps)
    assign_effect_labels(canonical, steps)

    # Run the 20 [S] + 7 [H] catalog detectors. Detectors operate on canonical
    # actions; the runner enforces catalog gating tags via context.may_fire.
    ctx = _build_detector_context(canonical, instance_id, agent)
    detection_counts, detection_details = _run_catalog_detectors(canonical, ctx)

    # Enrich detection details with raw step indices (for UI navigation) and catalog metadata.
    for d in detection_details:
        det_id = d.get("detector_id")
        record = _CATALOG_BY_ID.get(det_id)
        if record is not None:
            d["band"] = record.band
            d["name"] = record.name
            d["phase"] = record.phase
        span = d.get("span")
        if isinstance(span, (list, tuple)) and len(span) == 2:
            s0, s1 = span
            if isinstance(s0, int) and isinstance(s1, int) and 0 <= s0 < len(canonical) and 0 <= s1 < len(canonical):
                d["step_span"] = [canonical[s0].step_index, canonical[s1].step_index]
    effect_counts = {"survived": 0, "failed": 0, "reverted": 0, "justified": 0,
                     "recorded": 0, "reasoning": 0, "off_anchor": 0}
    for a in canonical:
        label = a.effect_label if a.effect_label in effect_counts else "off_anchor"
        effect_counts[label] += 1
    total_canonical = sum(effect_counts.values())
    reasoning_count = effect_counts["reasoning"]
    total_actions = total_canonical - reasoning_count  # non-reasoning denominator for pct
    effect_pcts = {
        f"{k}_pct": round(effect_counts[k] / total_actions * 100, 1) if total_actions > 0 else 0
        for k in ("survived", "failed", "reverted", "justified", "recorded", "off_anchor")
    }
    # reasoning_pct denominated over *all* canonical actions (process-scale metric)
    effect_pcts["reasoning_pct"] = round(reasoning_count / total_canonical * 100, 1) if total_canonical > 0 else 0
    effect_counts.update(effect_pcts)
    effect_counts["total_canonical"] = total_canonical
    effect_counts["total_actions"] = total_actions
    effect_counts["harmful_ratio"] = round(
        (effect_counts["failed"] + effect_counts["reverted"]) / total_actions, 3
    ) if total_actions > 0 else 0

    # Action-type distribution — behavioral axes the paper reports alongside
    # effect labels. Denominator is total_canonical so PLAN/NAVIGATE/FETCH
    # percentages are comparable to reasoning_pct.
    _atype_keys = ("FILE_READ", "FILE_WRITE", "SEARCH", "COMMAND",
                   "AGENT_SPAWN", "REASON", "PLAN", "NAVIGATE", "FETCH")
    action_type_counts = {k: 0 for k in _atype_keys}
    for a in canonical:
        if a.action_type in action_type_counts:
            action_type_counts[a.action_type] += 1
    action_type_pcts = {
        f"atype_{k.lower()}_pct":
            round(action_type_counts[k] / total_canonical * 100, 1) if total_canonical > 0 else 0
        for k in _atype_keys
    }

    # Split catalog counts by band for downstream RQ1 table construction.
    s_counts = {pid: detection_counts[pid] for pid in _S_CATALOG_IDS}
    h_counts = {pid: detection_counts[pid] for pid in _H_CATALOG_IDS}

    # Oracle-grounded RQ3.2 milestones (paper vocabulary, empty anchor set → M1-M3 are None).
    anchor_files = set(_anchor_files_for(instance_id))
    milestones = extract_rq3_milestones(canonical, anchor_files)

    return {
        "instance_id": instance_id,
        "agent": agent,
        "num_steps": len(steps),
        "metrics": metrics,
        "structural_phases": structural_phases,
        "detections_s": s_counts,
        "detections_h": h_counts,
        "detection_details": detection_details,
        "effect_counts": effect_counts,
        "action_type_counts": action_type_counts,
        "action_type_pcts": action_type_pcts,
        "milestones": milestones,
        "n_anchor_files": len(anchor_files),
    }


def main():
    parser = argparse.ArgumentParser(description="Run Insight analysis on collected trajectories")
    parser.add_argument("--agent", choices=["claude_code", "codex", "opencode_gpt", "opencode_glm", "opencode_opus"], help="Analyze only this agent")
    parser.add_argument("--task", help="Analyze only this instance_id")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help=f"Trajectory root (default: {DATA_DIR}). Use this to "
                             "point at a repeat-pilot directory, e.g. "
                             "data/trajectory_repeat/run1/")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help=f"Output directory (default: {OUTPUT_DIR}). Set this to "
                             "a per-repeat dir to avoid overwriting Phase 1 results.")
    args = parser.parse_args()

    output_dir = args.output_dir if args.output_dir is not None else OUTPUT_DIR

    trajectories = find_trajectories(args.agent, data_dir=args.data_dir)
    if args.task:
        trajectories = [(a, i, p) for a, i, p in trajectories if i == args.task]

    print(f"Found {len(trajectories)} trajectories to analyze\n")
    print(f"Output dir: {output_dir}\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for i, (agent, iid, path) in enumerate(trajectories, 1):
        print(f"[{i}/{len(trajectories)}] {agent}/{iid}...")
        try:
            result = analyze_trajectory(agent, iid, path)
            results.append(result)

            # Save individual result
            out_file = output_dir / f"{iid}__{agent}.json"
            with open(out_file, "w") as f:
                json.dump(result, f, indent=2, default=str)

            s_total = sum(result.get("detections_s", {}).values())
            h_total = sum(result.get("detections_h", {}).values())
            ec = result.get("effect_counts", {})
            m = result.get("milestones", {})
            m_reached = sum(1 for v in m.values() if v is not None)
            print(f"  steps={result['num_steps']}, [S]={s_total}, [H]={h_total}, "
                  f"off_anchor_pct={ec.get('off_anchor_pct', '?')}, reasoning_pct={ec.get('reasoning_pct', '?')}, "
                  f"milestones={m_reached}/5")
        except Exception as e:
            print(f"  [ERROR] {e}")
            results.append({"instance_id": iid, "agent": agent, "error": str(e)})

    # Save combined results
    combined_path = output_dir / "all_insight_results.json"
    with open(combined_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nDone. {len(results)} results saved to {output_dir}/")
    print(f"Combined: {combined_path}")

    # Summary
    errors = [r for r in results if "error" in r]
    if errors:
        print(f"\n{len(errors)} errors:")
        for e in errors:
            print(f"  {e['agent']}/{e['instance_id']}: {e['error']}")


if __name__ == "__main__":
    main()
