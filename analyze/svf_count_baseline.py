"""Coarse process-count baseline for the same-task divergence verdicts."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COUNTS = ["num_steps", "total_tokens", "eff_failed", "tool_call_count"]
LAYERS = ["fs_verdict", "es_verdict", "cq_verdict"]


def _auc(scores, labels):
    """AUC via the Mann-Whitney U rank statistic (1 = label-true ranks higher)."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1  # average rank (1-based)
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_pos = sum(ranks[i] for i in range(len(scores)) if labels[i])
    u = rank_pos - len(pos) * (len(pos) + 1) / 2
    return u / (len(pos) * len(neg))


def main():
    feats = {}
    with open(HERE / "features" / "trajectory_features.csv") as f:
        for r in csv.DictReader(f):
            feats[(r["agent"], r["instance_id"])] = r

    allpairs = list(csv.DictReader(open(HERE / "svf_pairs.csv")))
    sets = {"POOLED (171)": [p for p in allpairs if p["contrast"] == "POOLED"],
            "non-POOLED contrasts (419)": [p for p in allpairs if p["contrast"] != "POOLED"]}
    for setname, pairs in sets.items():
        print("\n" + "=" * 64 + f"\n{setname}\n" + "=" * 64)
        rows = []
        for p in pairs:
            fr, fc = feats.get((p["ref_agent"], p["instance_id"])), feats.get((p["cmp_agent"], p["instance_id"]))
            if not fr or not fc:
                continue
            d = {lyr: p[lyr] for lyr in LAYERS}
            for c in COUNTS:
                d["abs_d_" + c] = abs(float(fr[c]) - float(fc[c]))
            rows.append(d)

        n = len(rows)
        differ = sum(1 for d in rows if any(d["abs_d_" + c] > 0 for c in COUNTS))
        print(f"pairs joined: {n}   raw count-delta nonzero ('differ' by telemetry): "
              f"{differ}/{n} = {100*differ/n:.1f}%")
        print("AUC of |Δ count| predicting layer != strong (≈0.5 ⇒ counts cannot localize):")
        for layer in LAYERS:
            labels = [d[layer] != "strong" for d in rows]
            aucs = {c: _auc([d["abs_d_" + c] for d in rows], labels) for c in COUNTS}
            print(f"    {layer:<12} " + "  ".join(f"{c.split('_')[-1]}={aucs[c]:.3f}" for c in COUNTS)
                  + f"   (best {max(aucs.values()):.3f})")


if __name__ == "__main__":
    main()
