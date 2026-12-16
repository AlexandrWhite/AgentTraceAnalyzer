#!/usr/bin/env python3
"""Emit rq4_reference_change.json -- the RQ4 "Ref. chg." column of tab:rq4-verdicts."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CR = os.path.join(HERE, "converge_results")
OUT = os.path.join(HERE, "analysis_results", "rq4_reference_change.json")
LAYERS = ["file_selection", "edit_stability", "completion_quality"]


def verdict(x):
    return x.get("verdict") if isinstance(x, dict) else x


def load(name):
    with open(os.path.join(CR, name)) as fh:
        return json.load(fh)


def main():
    fixed = {r.get("task_id") or r.get("instance_id"): r
             for r in load("all_converge_results.json")}
    most_eff = load("all_converge_results__most_eff_ref.json")

    n = 0
    changed = {L: 0 for L in LAYERS}
    for r in most_eff:
        tid = r.get("task_id") or r.get("instance_id")
        if tid not in fixed:
            continue
        n += 1
        a = fixed[tid]["eval_layers"]
        b = r["eval_layers"]
        for L in LAYERS:
            if verdict(a.get(L)) != verdict(b.get(L)):
                changed[L] += 1

    out = {
        "definition": (
            "Percent of matched GPT-pair tasks (Codex vs OpenCode-GPT) whose "
            "per-layer divergence verdict changes (full-category: strong/moderate/weak) "
            "when the reference switches from fixed Codex "
            "(all_converge_results.json) to the per-task most-efficient resolved "
            "reference (all_converge_results__most_eff_ref.json)."
        ),
        "n_tasks": n,
        "sources": [
            "converge_results/all_converge_results.json",
            "converge_results/all_converge_results__most_eff_ref.json",
        ],
        "layers": {
            L: {"changed": changed[L], "n": n,
                "changed_pct": round(100.0 * changed[L] / n, 2)}
            for L in LAYERS
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
