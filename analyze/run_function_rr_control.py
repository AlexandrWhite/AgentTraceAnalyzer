"""Same-outcome (RR) control for the function-granular Func. sel. result."""
import sys
from pathlib import Path

TraceProbe = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(TraceProbe / "experiments" / "analyze"))
import probe_symbol_fileselection as probe  # noqa: E402
import run_success_vs_fail as svf  # noqa: E402

# repoint the probe at canonical data (it was written for the TraceProbe/ tree)
probe.REQ_DIR = TraceProbe / "data" / "requirements"
probe.PATCH_DIR = TraceProbe / "data" / "patch"


def build_rr_pairs(resolved):
    out = []
    for iid in sorted(resolved):
        wins = [a for a in svf.AGENTS if resolved[iid].get(a) is True]
        if len(wins) >= 2:
            out.append((iid, wins[0], wins[1]))
    return out


def rate(pairs):
    opp = ns = 0
    for iid, ref, cmp in pairs:
        v = probe.process_pair(iid, ref, cmp)
        if v["verdict"] == "no_opportunity":
            continue
        opp += 1
        if v["verdict"] == "non_strong":
            ns += 1
    return ns, opp


def main():
    resolved = svf.load_resolved()
    rr = build_rr_pairs(resolved)
    fr = svf.build_pooled(resolved)  # failed-vs-resolved (the Func. sel. set)
    print(f"RR pairs {len(rr)}, FR pairs {len(fr)}")
    rr_ns, rr_opp = rate(rr)
    fr_ns, fr_opp = rate(fr)
    print(f"FR (failed-vs-resolved) symbol-non-strong: {fr_ns}/{fr_opp} = "
          f"{100*fr_ns/fr_opp:.1f}%   (paper Func. sel. unconditional = 32.1%)")
    print(f"RR (resolved-vs-resolved) symbol-non-strong: {rr_ns}/{rr_opp} = "
          f"{100*rr_ns/rr_opp:.1f}%")


if __name__ == "__main__":
    main()
