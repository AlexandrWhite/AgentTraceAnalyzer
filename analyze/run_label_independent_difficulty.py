#!/usr/bin/env python3
"""Run the LABEL-INDEPENDENT difficulty-controlled RQ1 re-analysis (reviewer gap #3)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

import difficulty_covariate as dc  # noqa: E402
from traceprobe.core.catalog import by_band  # noqa: E402

RESULTS_DIR = HERE / "analysis_results"
FEATURES_CSV = HERE / "features" / "trajectory_features.csv"
OUT_JSON = RESULTS_DIR / "rq1_difficulty_controlled.json"
LABELFREE_JSON = RESULTS_DIR / "rq1_difficulty_controlled_labelfree.json"
CLOGIT_JSON = RESULTS_DIR / "rq1_within_task_clogit.json"

HEADLINE = ["search-loop", "re-read-churn", "tool-oscillation"]


def load_rows() -> list[dict]:
    with open(FEATURES_CSV) as f:
        return list(csv.DictReader(f))


def fmt_p(p) -> str:
    if p is None or p != p:
        return "nan"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4g}"


def main() -> int:
    rows = load_rows()
    s_ids = [p.id for p in by_band("[S]")]

    specs = {
        "A_gold_loc_bundleFE": dict(proxy="label_independent_gold_loc", repo_fe=False),
        "B_multi_bundleFE": dict(proxy="label_independent_multi", repo_fe=False),
        "C_gold_loc_repoFE": dict(proxy="label_independent_gold_loc", repo_fe=True),
        "D_n_f2p_bundleFE": dict(proxy="label_independent_n_f2p", repo_fe=False),
        "E_gold_files_bundleFE": dict(proxy="label_independent_gold_files", repo_fe=False),
        "F_gold_hunks_bundleFE": dict(proxy="label_independent_gold_hunks", repo_fe=False),
        "B_multi_repoFE": dict(proxy="label_independent_multi", repo_fe=True),
        "leaky_loo": dict(proxy="leaky_loo", repo_fe=False),
    }

    all_specs: dict[str, dict] = {}
    for name, kw in specs.items():
        all_specs[name] = dc.run_difficulty_controlled(rows, s_ids, **kw)

    primary = all_specs["A_gold_loc_bundleFE"]
    leaky = all_specs["leaky_loo"]

    # ---- Re-confirm the within-task clogit is byte-identical (no-op proof) --
    import importlib
    analyze_rqs = importlib.import_module("analyze_rqs")
    committed = json.loads(CLOGIT_JSON.read_text()) if CLOGIT_JSON.exists() else {}
    clogit_now = analyze_rqs.rq1_within_task_clogit(rows, emit_results_dir=None)
    clogit_check: dict[str, dict] = {}
    clogit_identical = True
    for pid in HEADLINE:
        old_p = committed.get(pid, {}).get("p_value")
        new = clogit_now.get(pid, {})
        new_p = new.get("p_value")
        new_or = new.get("odds_ratio")
        same = (
            old_p is not None and new_p is not None
            and abs(float(old_p) - float(new_p)) < 1e-9
        )
        clogit_identical = clogit_identical and same
        clogit_check[pid] = {
            "committed_p": old_p,
            "recomputed_p": new_p,
            "recomputed_or": new_or,
            "identical": bool(same),
        }

    # ---- Build the combined payload -------------------------------------
    payload = dict(primary)  # primary spec drives the top-level detector block
    payload["spec"] = "A_gold_loc_bundleFE (primary)"
    payload["specs"] = all_specs
    payload["leaky_vs_clean"] = {
        pid: {
            "leaky_loo_lr_p": leaky["detectors"][pid]["lr_p"],
            "clean_gold_loc_lr_p": primary["detectors"][pid]["lr_p"],
            "clean_gold_loc_coef": primary["detectors"][pid]["det_coef"],
            "uncontrolled_or": primary["detectors"][pid]["uncontrolled_or"],
            "uncontrolled_p": primary["detectors"][pid]["uncontrolled_p"],
        }
        for pid in s_ids
    }
    payload["within_task_clogit_noop_check"] = {
        "byte_identical_headline_p": bool(clogit_identical),
        "detail": clogit_check,
        "note": (
            "within-task clogit never reads any difficulty proxy; conditioning "
            "on instance_id absorbs all between-task difficulty structurally"
        ),
    }
    payload["join"] = {
        "source": "data/requirements/<instance_id>.json",
        "key": "standard SWE-bench instance_id (e.g. astropy__astropy-14598)",
        "matched": payload["n_tasks"],
        "of": len({r["instance_id"] for r in rows}),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    LABELFREE_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    # ---- Stdout summary --------------------------------------------------
    print("=" * 78)
    print("LABEL-INDEPENDENT DIFFICULTY CONTROL — RQ1 (reviewer gap #3)")
    print("=" * 78)
    print(f"join: {payload['join']['matched']}/{payload['join']['of']} tasks matched "
          f"on instance_id via data/requirements/<iid>.json")
    print(f"n_trajectories = {payload['n_trajectories']}  "
          f"covariate = log1p(gold_patch_loc)")
    print(f"covariate self-strength (resolved ~ log1p(gold_loc) + C(bundle)):")
    print(f"   coef={payload.get('covariate_self_coef'):.4f}  "
          f"z={payload.get('covariate_self_z'):.2f}  "
          f"p={payload.get('covariate_self_p'):.3g}  "
          f"LR_chi2(given bundle FE)={payload.get('covariate_self_lr_chi2_given_bundle_fe'):.1f}  "
          f"LR_p={payload.get('covariate_self_lr_p_given_bundle_fe'):.3g}")
    print()
    print(f"{'detector':<20}{'OLD leaky p':>14}{'NEW clean p':>14}{'coef':>9}")
    print("-" * 78)
    for pid in HEADLINE:
        lp = leaky["detectors"][pid]["lr_p"]
        np_ = primary["detectors"][pid]["lr_p"]
        co = primary["detectors"][pid]["det_coef"]
        print(f"{pid:<20}{fmt_p(lp):>14}{fmt_p(np_):>14}{co:>9.3f}")
    print()
    print("robustness grid (LR p per spec):")
    grid_specs = ["A_gold_loc_bundleFE", "B_multi_bundleFE", "C_gold_loc_repoFE",
                  "D_n_f2p_bundleFE", "E_gold_files_bundleFE", "F_gold_hunks_bundleFE",
                  "B_multi_repoFE"]
    hdr = f"{'detector':<20}" + "".join(f"{s.split('_')[0]:>9}" for s in grid_specs)
    print(hdr)
    print("-" * len(hdr))
    for pid in HEADLINE:
        line = f"{pid:<20}"
        for s in grid_specs:
            line += f"{fmt_p(all_specs[s]['detectors'][pid]['lr_p']):>9}"
        print(line)
    print()
    print("within-task conditional logit (AUTHORITATIVE, unchanged by construction):")
    for pid in HEADLINE:
        c = clogit_check[pid]
        print(f"   {pid:<18} committed p={c['committed_p']}  "
              f"recomputed p={c['recomputed_p']}  OR={c['recomputed_or']:.3f}  "
              f"identical={c['identical']}")
    print(f"   byte-identical headline p-values: "
          f"{payload['within_task_clogit_noop_check']['byte_identical_headline_p']}")
    print()
    print(f"wrote {OUT_JSON}")
    print(f"wrote {LABELFREE_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
