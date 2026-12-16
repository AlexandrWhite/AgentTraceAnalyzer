"""Same-outcome (resolved-vs-resolved, RR) negative control for the RQ1 same-task"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_success_vs_fail as svf


def build_rr_pairs(resolved):
    """Resolved-vs-resolved pairs: first two resolved bundles (AGENTS order) per task."""
    out = []
    for iid in sorted(resolved):
        wins = [a for a in svf.AGENTS if resolved[iid].get(a) is True]
        if len(wins) >= 2:
            out.append((iid, wins[0], wins[1]))
    return out


def main():
    resolved = svf.load_resolved()

    rr = build_rr_pairs(resolved)
    disc = svf.build_pooled(resolved)
    print(f"RR (resolved-vs-resolved) pairs: {len(rr)}")
    print(f"Discordant (failed-vs-resolved) pooled pairs: {len(disc)}")

    rr_use, rr_err = svf.run_pairs(rr)
    disc_use, disc_err = svf.run_pairs(disc)
    rr_agg = svf.aggregate(rr_use)
    disc_agg = svf.aggregate(disc_use)

    print(f"\nusable: RR={len(rr_use)} (err {len(rr_err)})  "
          f"discordant={len(disc_use)} (err {len(disc_err)})")
    print(f"\n{'layer':<18}{'discordant %ns':>16}{'RR %ns':>12}{'gap (disc-RR)':>16}")
    for layer in svf.LAYERS:
        d = disc_agg["layer_pct_nonstrong"][layer]
        r = rr_agg["layer_pct_nonstrong"][layer]
        print(f"{layer:<18}{d:>15.1f}%{r:>11.1f}%{d - r:>15.1f}pp")
    print("\nverdict counts (discordant):", {k: dict(v) for k, v in disc_agg["layer_verdicts"].items()})
    print("verdict counts (RR):        ", {k: dict(v) for k, v in rr_agg["layer_verdicts"].items()})


if __name__ == "__main__":
    main()
