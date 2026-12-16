#!/usr/bin/env python3
"""Blast-radius / scope-creep prevalence pass (deterministic, no LLM)."""
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BUNDLES = ["claude_code", "codex", "opencode_gpt", "opencode_glm", "opencode_opus"]


def files_in_diff(text: str) -> set[str]:
    fs = set(re.findall(r"^diff --git a/(.+?) b/", text, re.M))
    if not fs:
        fs = set(re.findall(r"^\+\+\+ b/(\S+)", text, re.M))
    return {f for f in fs if f and f != "/dev/null"}


def is_test(f: str) -> bool:
    return bool(re.search(r"(^|/)tests?/|/testing/|test_|_test\.|conftest", f))


def load_gold() -> dict[str, set[str]]:
    gold = {}
    for p in (DATA / "requirements").glob("*.json"):
        d = json.loads(p.read_text())
        gp = d.get("gold_patch") or d.get("patch", "")
        gold[d.get("instance_id", p.stem)] = files_in_diff(gp)
    return gold


def load_resolved() -> dict[str, dict[str, bool]]:
    out = {}
    for b in BUNDLES:
        ep = DATA / f"eval_{b}.json"
        if ep.exists():
            m = json.loads(ep.read_text())
            out[b] = {k: (bool(v) if isinstance(v, (bool, int)) else v == "resolved")
                      for k, v in m.items()}
    return out


def main() -> int:
    gold = load_gold()
    resolved = load_resolved()
    rows = []
    for b in BUNDLES:
        for dp in (DATA / "patch" / b).glob("*.diff"):
            iid = dp.stem
            if iid not in gold or not gold[iid]:
                continue
            af = files_in_diff(dp.read_text())
            if not af:
                continue
            oos = af - gold[iid]
            oos_nt = {f for f in oos if not is_test(f)}
            rows.append(dict(bundle=b, res=resolved.get(b, {}).get(iid),
                             n_oos=len(oos), n_oos_nt=len(oos_nt),
                             creep=len(oos) > 0, creep_nt=len(oos_nt) > 0))

    def summarize(rs, key):
        n = len(rs)
        return (sum(r[key] for r in rs), n) if n else (0, 0)

    print(f"N trajectories (agent patch + non-empty gold): {len(rows)}")
    print(f"  with resolved label: {sum(1 for r in rows if r['res'] is not None)}\n")
    print("=== scope creep prevalence ===")
    for label, filt in [("ALL", lambda r: True),
                        ("resolved", lambda r: r["res"] is True),
                        ("failed", lambda r: r["res"] is False)]:
        rs = [r for r in rows if filt(r)]
        if not rs:
            continue
        c, n = summarize(rs, "creep")
        cn, _ = summarize(rs, "creep_nt")
        moos = sum(r["n_oos_nt"] for r in rs) / n
        print(f"  {label:9s} n={n:4d}: any-file creep {100*c/n:5.1f}% | "
              f"NON-TEST creep {100*cn/n:5.1f}% | mean non-test oos files {moos:.2f}")
    print("\n=== non-test scope-creep rate by bundle (resolved vs failed) ===")
    for b in BUNDLES:
        parts = []
        for res, tag in [(True, "res"), (False, "fail")]:
            rs = [r for r in rows if r["bundle"] == b and r["res"] == res]
            if rs:
                cn, n = summarize(rs, "creep_nt")
                parts.append(f"{tag} {100*cn/n:.1f}% ({cn}/{n})")
        print(f"  {b:14s}: " + " | ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
