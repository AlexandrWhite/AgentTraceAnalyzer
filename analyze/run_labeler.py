#!/usr/bin/env python3
"""Run the step labeler on the curated trajectory snapshot under data/."""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TRAJECTORIES_DIR = DATA_DIR / "trajectory"
LABELS_DIR = DATA_DIR / "labels"
LABELER = PROJECT_ROOT / "toolkits" / "step_labeler.py"

# Live 5-bundle corpus. data/trajectory/ is FLAT per agent (one file per
# instance, no run-dir nesting); codex uses .jsonl, the others use .json.
AGENTS = ("claude_code", "codex", "opencode_gpt", "opencode_glm", "opencode_opus")


def find_trajectories(agent: str | None = None) -> list[tuple[str, str, Path]]:
    """Find all trajectory files under data/trajectory/. Returns (agent, instance_id, path)."""
    results = []
    agents = [agent] if agent else list(AGENTS)

    for ag in agents:
        agent_dir = TRAJECTORIES_DIR / ag
        if not agent_dir.exists():
            continue
        ext = "*.jsonl" if ag == "codex" else "*.json"
        for traj_file in sorted(agent_dir.glob(ext)):
            results.append((ag, traj_file.stem, traj_file))

    return results


def labeled_path(agent: str, instance_id: str) -> Path:
    """Compute the expected labeled output path under data/labels/<agent>/."""
    return LABELS_DIR / agent / f"{instance_id}_labeled.json"


def _label_one(agent: str, iid: str, path: Path, timeout: int) -> tuple[bool, list[str]]:
    """Label one trajectory. Returns (ok, log_lines).

    Buffers all stdout so worker output stays atomic when called from a thread
    pool; the caller is responsible for printing the buffered block.
    """
    out = labeled_path(agent, iid)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = [
        f"{agent}/{iid}",
        f"  input:  {path}",
        f"  output: {out}",
    ]
    try:
        result = subprocess.run(
            [sys.executable, str(LABELER), str(path), "--output", str(out)],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(PROJECT_ROOT),
        )
        if result.returncode == 0 and out.exists():
            log.append(f"  [OK] {out.stat().st_size} bytes")
            return True, log
        log.append(f"  [FAIL] exit={result.returncode}")
        if result.stderr:
            log.append(f"  stderr: {result.stderr[:300]}")
        return False, log
    except subprocess.TimeoutExpired:
        log.append("  [TIMEOUT]")
        return False, log


def main():
    parser = argparse.ArgumentParser(description="Batch-label trajectories with phase/action tags")
    parser.add_argument("--agent", choices=list(AGENTS))
    parser.add_argument("--task", help="Label only this instance_id")
    parser.add_argument("--skip-labeled", action="store_true", help="Skip already-labeled trajectories")
    parser.add_argument(
        "--workers", type=int, default=1,
        help=("Number of trajectories to label in parallel (default 1). Each "
              "worker spawns its own step_labeler subprocess; threads work "
              "fine because subprocesses block on HTTP to the LLM endpoint. "
              "Watch the LLM endpoint's RPM/TPM caps — 3 workers × ~25 steps "
              "= ~75 in-flight requests at peak."),
    )
    parser.add_argument(
        "--timeout", type=int, default=300,
        help="Per-trajectory subprocess timeout in seconds (default 300).",
    )
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be >= 1")

    trajectories = find_trajectories(args.agent)
    if args.task:
        trajectories = [(a, i, p) for a, i, p in trajectories if i == args.task]

    if args.skip_labeled:
        before = len(trajectories)
        trajectories = [(a, i, p) for a, i, p in trajectories if not labeled_path(a, i).exists()]
        skipped = before - len(trajectories)
        if skipped:
            print(f"Skipping {skipped} already-labeled trajectories\n")

    n = len(trajectories)
    print(f"Labeling {n} trajectories with workers={args.workers}\n")

    success = 0
    failed = 0

    if args.workers == 1:
        # Serial path — same prefix format as before for log compatibility.
        for i, (agent, iid, path) in enumerate(trajectories, 1):
            ok, log = _label_one(agent, iid, path, args.timeout)
            print(f"[{i}/{n}] " + log[0])
            for line in log[1:]:
                print(line)
            if ok:
                success += 1
            else:
                failed += 1
    else:
        # Parallel path — futures complete out of order, so prefix is
        # completion order (k/n), and each task's log block is printed
        # atomically once its future resolves.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(_label_one, agent, iid, path, args.timeout):
                    (agent, iid)
                for agent, iid, path in trajectories
            }
            for k, fut in enumerate(as_completed(futures), 1):
                ok, log = fut.result()
                print(f"[{k}/{n}] " + log[0])
                for line in log[1:]:
                    print(line)
                if ok:
                    success += 1
                else:
                    failed += 1

    print(f"\nDone: {success} labeled, {failed} failed")


if __name__ == "__main__":
    main()
