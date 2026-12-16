#!/usr/bin/env python3
"""Localization cascade over the failed runs, using the RIGOROUS function resolver"""
import json
import re
from collections import defaultdict
from pathlib import Path

import symbol_resolve as sr

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BUNDLES = ["claude_code", "codex", "opencode_gpt", "opencode_glm", "opencode_opus"]
_DIFF_GIT = re.compile(r"^diff --git a/(\S+) b/\S+", re.M)


def files_of(text):
    return set(_DIFF_GIT.findall(text))


gold = {}
for p in (DATA / "requirements").glob("*.json"):
    d = json.loads(p.read_text())
    gp = d.get("gold_patch") or d.get("patch", "")
    gold[d.get("instance_id", p.stem)] = (files_of(gp), sr.resolve_patch_symbols(gp).pairs)
resolved = {}
for b in BUNDLES:
    ep = DATA / f"eval_{b}.json"
    if ep.exists():
        m = json.loads(ep.read_text())
        resolved[b] = {k: (bool(v) if isinstance(v, (bool, int)) else v == "resolved") for k, v in m.items()}

rows = []
for b in BUNDLES:
    for dp in (DATA / "patch" / b).glob("*.diff"):
        iid = dp.stem
        if iid not in gold or not gold[iid][0]:
            continue
        if resolved.get(b, {}).get(iid) is not False:   # FAILURES only
            continue
        gf, gpairs = gold[iid]
        text = dp.read_text()
        af = files_of(text)
        apairs = sr.resolve_patch_symbols(text).pairs
        if not af:
            rung = "no_patch"
        elif not (af & gf):
            rung = "R1_miss_file"
        elif not gpairs:                       # right file, gold symbol unresolvable
            rung = "RX_fn_unresolvable"
        elif not (apairs & gpairs):
            rung = "R2_wrong_function"
        else:
            rung = "R3_wrong_edit"
        rows.append((b, rung))

n = len(rows)
tot = defaultdict(int)
for _, r in rows:
    tot[r] += 1
order = ["R1_miss_file", "R2_wrong_function", "R3_wrong_edit", "RX_fn_unresolvable", "no_patch"]
print(f"=== localization cascade over {n} failures (RIGOROUS resolver) ===")
for r in order:
    print(f"  {r:22s} {tot[r]:4d}  {100*tot[r]/n:5.1f}% of all failures")

# R2/R3 split among the function-resolvable, right-file subset (the clean denominator)
denom = tot["R2_wrong_function"] + tot["R3_wrong_edit"]
print(f"\n=== R2 vs R3 among right-file, gold-fn-resolvable failures (n={denom}) ===")
if denom:
    print(f"  R2 right-file/wrong-function : {100*tot['R2_wrong_function']/denom:.1f}%")
    print(f"  R3 right-function/wrong-edit : {100*tot['R3_wrong_edit']/denom:.1f}%")

print("\n=== by bundle (% of all failures: R1 / R2 / R3) ===")
for b in BUNDLES:
    br = [r for bb, r in rows if bb == b]
    nb = len(br)
    if not nb:
        continue
    c = defaultdict(int)
    for r in br:
        c[r] += 1
    print(f"  {b:14s} n={nb:3d}: R1 {100*c['R1_miss_file']/nb:4.1f}% | "
          f"R2 {100*c['R2_wrong_function']/nb:4.1f}% | R3 {100*c['R3_wrong_edit']/nb:4.1f}%")
