#!/usr/bin/env python3
"""Print contiguous structural-phase segments for a trajectory.

Shows how structural_phases (from insight) map back to parsed steps:
step index ranges, timestamps, duration, and tools. This makes it easy to
see which part of the raw log corresponds to each phase.

Examples (run from artifact root):
  PYTHONPATH=$PWD python experiments/analyze/show_phase_table.py \
      --agent opencode_gpt --task django__django-13279

  PYTHONPATH=$PWD python experiments/analyze/show_phase_table.py \
      --trajectory data/trajectory/opencode_gpt/django__django-13279.json \
      --result experiments/analyze/insight_results/django__django-13279__opencode_gpt.json

  # compute phases on the fly (no result file needed)
  PYTHONPATH=$PWD python experiments/analyze/show_phase_table.py \
      --trajectory data/trajectory/opencode_gpt/django__django-13279.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from traceprobe.insight.loaders import load_trajectory  # noqa: E402
from traceprobe.insight.parser import parse_steps  # noqa: E402
from traceprobe.insight.patterns import classify_structural_phase  # noqa: E402


def fmt_ts(ms: int | float | None) -> str:
    if ms is None:
        return "?"
    try:
        return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%H:%M:%S")
    except Exception:
        return str(ms)


def fmt_dur(seconds: float | int | None) -> str:
    if seconds is None:
        return "?"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    total = int(round(seconds))
    m, s = divmod(total, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def load_phases(steps: list[dict], result_path: Path | None) -> tuple[list[str], str]:
    """Return (phases, source_description)."""
    if result_path and result_path.is_file():
        data = json.loads(result_path.read_text())
        phases = data.get("structural_phases")
        if isinstance(phases, list) and len(phases) == len(steps):
            return [str(p) for p in phases], f"from result: {result_path}"
        if isinstance(phases, list):
            print(
                f"[warn] structural_phases length mismatch ({len(phases)} != {len(steps)}); recomputing",
                file=sys.stderr,
            )
        else:
            print(f"[warn] no structural_phases in {result_path}; recomputing", file=sys.stderr)
    return [classify_structural_phase(s) for s in steps], "computed (classify_structural_phase)"


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path | None]:
    traj = Path(args.trajectory) if args.trajectory else None
    result = Path(args.result) if args.result else None

    if args.agent and args.task:
        base = PROJECT_ROOT / "data" / "trajectory" / args.agent
        if traj is None:
            # codex uses .jsonl, others .json
            cand_jsonl = base / f"{args.task}.jsonl"
            cand_json = base / f"{args.task}.json"
            if cand_jsonl.exists():
                traj = cand_jsonl
            else:
                traj = cand_json
        if result is None:
            result = (
                PROJECT_ROOT
                / "experiments"
                / "analyze"
                / "insight_results"
                / f"{args.task}__{args.agent}.json"
            )

    if traj is None:
        raise SystemExit("Provide --trajectory PATH or (--agent NAME --task INSTANCE_ID)")
    return traj, result


def build_rows(steps: list[dict], phases: list[str]) -> list[dict]:
    rows = []
    for i, (step, phase) in enumerate(zip(steps, phases)):
        tools = [tc.get("tool_name", "?") for tc in step.get("tool_calls", [])]
        rows.append(
            {
                "i": i,
                "phase": phase,
                "role": step.get("role", "?"),
                "start_ms": step.get("time_created_ms"),
                "end_ms": step.get("time_completed_ms"),
                "dur_s": step.get("duration"),
                "tools": tools,
            }
        )
    return rows


def build_segments(rows: list[dict]) -> list[dict]:
    segments: list[dict] = []
    for r in rows:
        if not segments or segments[-1]["phase"] != r["phase"]:
            segments.append(
                {
                    "phase": r["phase"],
                    "start_i": r["i"],
                    "end_i": r["i"],
                    "start_ms": r["start_ms"],
                    "end_ms": r["end_ms"],
                    "tools": list(r["tools"]),
                    "roles": [r["role"]],
                    "n_steps": 1,
                }
            )
        else:
            seg = segments[-1]
            seg["end_i"] = r["i"]
            if seg["start_ms"] is None and r["start_ms"] is not None:
                seg["start_ms"] = r["start_ms"]
            if r["end_ms"] is not None:
                seg["end_ms"] = r["end_ms"]
            elif r["start_ms"] is not None:
                seg["end_ms"] = r["start_ms"]
            seg["tools"].extend(r["tools"])
            seg["roles"].append(r["role"])
            seg["n_steps"] += 1
    return segments


def segment_duration_s(seg: dict) -> float | None:
    start = seg.get("start_ms")
    end = seg.get("end_ms")
    if start is None or end is None:
        return None
    try:
        return (float(end) - float(start)) / 1000.0
    except Exception:
        return None


def compact_tools(tools: list[str], limit: int = 8) -> str:
    if not tools:
        return "-"
    if len(tools) <= limit:
        return ", ".join(tools)
    return ", ".join(tools[:limit]) + f", ... (+{len(tools) - limit})"


def print_steps_table(rows: list[dict]) -> None:
    print("Per-step mapping (parsed step index -> phase):")
    print(f"{'i':>4}  {'phase':<12} {'role':<10} {'start_utc':>9} {'end_utc':>9} {'dur':>8}  tools")
    print("-" * 110)
    for r in rows:
        print(
            f"{r['i']:>4}  {r['phase']:<12} {r['role']:<10} "
            f"{fmt_ts(r['start_ms']):>9} {fmt_ts(r['end_ms']):>9} {fmt_dur(r['dur_s']):>8}  "
            f"{compact_tools(r['tools'], limit=12)}"
        )
    print()


def print_segments_table(segments: list[dict], markdown: bool = False) -> None:
    headers = ["phase", "steps (idx)", "messages", "time_utc (start-end)", "duration", "tools"]
    table_rows: list[list[str]] = []
    for seg in segments:
        step_range = (
            f"{seg['start_i']}..{seg['end_i']}"
            if seg["start_i"] != seg["end_i"]
            else str(seg["start_i"])
        )
        time_range = f"{fmt_ts(seg['start_ms'])} - {fmt_ts(seg['end_ms'])}"
        dur = fmt_dur(segment_duration_s(seg))
        tools = compact_tools(seg["tools"])
        table_rows.append([seg["phase"], step_range, str(seg["n_steps"]), time_range, dur, tools])

    if markdown:
        print("| " + " | ".join(headers) + " |")
        print("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in table_rows:
            print("| " + " | ".join(row) + " |")
        return

    widths = [len(h) for h in headers]
    for row in table_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(row: list[str]) -> str:
        # right-align numeric-ish columns a bit
        parts = []
        for i, cell in enumerate(row):
            if i in (1, 2, 4):
                parts.append(cell.rjust(widths[i]))
            else:
                parts.append(cell.ljust(widths[i]))
        return "  ".join(parts)

    print("Contiguous phase segments (boundaries):")
    print(fmt_row(headers))
    print("  ".join("-" * w for w in widths))
    for row in table_rows:
        print(fmt_row(row))


def main() -> None:
    ap = argparse.ArgumentParser(description="Show structural phase boundaries for a trajectory")
    ap.add_argument("--trajectory", help="Path to raw trajectory (.json/.jsonl)")
    ap.add_argument("--result", help="Path to insight result JSON (uses its structural_phases if present)")
    ap.add_argument("--agent", help="Agent name (used with --task to resolve default paths)")
    ap.add_argument("--task", help="Instance/task id (used with --agent)")
    ap.add_argument("--show-steps", action="store_true", help="Also print per-step rows")
    ap.add_argument("--markdown", action="store_true", help="Print segments as a Markdown table")
    args = ap.parse_args()

    traj_path, result_path = resolve_paths(args)
    if not traj_path.exists():
        raise SystemExit(f"Trajectory not found: {traj_path}")

    raw = load_trajectory(str(traj_path))
    steps = parse_steps(raw)
    phases, source = load_phases(steps, result_path)

    print(f"trajectory: {traj_path}")
    print(f"phases:     {source}")
    print(f"parsed steps: {len(steps)} (structural_phases: {len(phases)})")
    if len(steps) != len(phases):
        print("[warn] steps/phases length mismatch; truncating to min length", file=sys.stderr)
    print()

    n = min(len(steps), len(phases))
    rows = build_rows(steps[:n], phases[:n])

    if args.show_steps:
        print_steps_table(rows)

    segments = build_segments(rows)
    print_segments_table(segments, markdown=args.markdown)

    print()
    print("Notes:")
    print("- Indices are 0-based parsed-step indices (parse_steps order).")
    print("- For OpenCode trajectories this matches raw messages[] 1:1.")
    print("- 'unknown' means the structural classifier did not assign a phase (e.g. user step or unrecognized tool pattern).")
    print("- detection_details[].span in insight results refers to canonical-action indices (different from step indices).")


if __name__ == "__main__":
    main()
