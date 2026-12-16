#!/usr/bin/env python3
"""Statistical analysis for RQ1-RQ3."""
import argparse
import csv
import json
import sys
from pathlib import Path
from collections import Counter

ANALYZE_DIR = Path(__file__).resolve().parent
FEATURES_DIR = ANALYZE_DIR / "features"
RESULTS_DIR = ANALYZE_DIR / "analysis_results"

# Make the project root importable so catalog/stats packages resolve regardless
# of cwd. Used both here (DETECTOR_DISPLAY) and inside the RQ1 functions.
sys.path.insert(0, str(ANALYZE_DIR.parent.parent))
from traceprobe.core.catalog import by_band, by_id  # noqa: E402

# Paper-aligned agent order. results.tex tab:rq1-prevalence-byagent header is
# CC, Cx, GL, GP, Op (5 columns); RQ3 tables still use the 4-agent ordering
# without OC+Opus. Two tuples kept distinct so RQ3 numbering is unaffected.
AGENT_KEYS_RQ1 = ("claude_code", "codex", "opencode_glm", "opencode_gpt", "opencode_opus")
AGENT_LABELS_RQ1 = ("CC", "Cx", "GL", "GP", "Op")
# RQ3 paper tables now use the same 5-agent ordering as RQ1 (the prior 4-agent
# convention pre-dated OC+Opus joining the corpus). Aliased to RQ1 tuples so
# both fingerprint and milestone tables stay consistent.
AGENT_KEYS_PAPER = AGENT_KEYS_RQ1
AGENT_LABELS_PAPER = AGENT_LABELS_RQ1


def _display_for(pattern_id: str) -> str:
    """Catalog-derived display label, with two paper-style gating annotations
    preserved from the original DETECTOR_DISPLAY (memory-bypass + shell-over-tool
    are tagged with \\emph{(cfg)} / \\emph{(cap)} respectively in the paper).
    """
    record = by_id(pattern_id)
    label = record.name
    if pattern_id == "memory-bypass":
        return f"{label} " + r"\emph{(cfg)}"
    if pattern_id == "shell-over-tool":
        return f"{label} " + r"\emph{(cap)}"
    return label


# Display labels for table rows. Keys are the 18 [S] + 7 [H] catalog primary
# IDs (in catalog order). Values come from PatternRecord.name so renaming a
# detector is a single-catalog-edit operation. Orphans previously stranded
# here (plan-stall, plan-thrash, validation-avoidance) and legacy aliases
# (plan-less-execution, edit-without-inspection, late-validation,
# verification-skip) are no longer keys -- those columns may still exist in
# legacy feature CSVs and are looked up via detector_value(...) below.
DETECTOR_DISPLAY = {
    **{p.id: _display_for(p.id) for p in by_band("[S]")},
    **{p.id: _display_for(p.id) for p in by_band("[H]")},
}


def detector_value(row: dict, pattern_record) -> int:
    """Return the detector firing value for a trajectory row.

    Resolves column drift: trajectory_features.csv may carry the catalog
    primary ID (det_<id>) OR an older legacy-alias column (det_<alias>).
    Looks at the primary column first, then each declared legacy alias in
    order; returns 0 if neither is present (the legacy CSV may simply have
    been written before this detector existed).
    """
    primary_col = f"det_{pattern_record.id.replace('-', '_')}"
    if primary_col in row:
        try:
            return int(row.get(primary_col, 0) or 0)
        except (TypeError, ValueError):
            return 0
    for alias in pattern_record.legacy_aliases:
        alias_col = f"det_{alias.replace('-', '_')}"
        if alias_col in row:
            try:
                return int(row.get(alias_col, 0) or 0)
            except (TypeError, ValueError):
                return 0
    return 0

MILESTONE_ROWS = (
    ("m1_first_anchor_read",       "M1: first anchor read"),
    ("m2_first_anchor_write",      "M2: first anchor write"),
    ("m3_all_anchors_written",     "M3: all anchors written"),
    ("m4_first_passing_validation","M4: first passing validation"),
    ("m5_first_justified",         "M5: first \\texttt{justified}"),
)


def load_csv(path: Path) -> list[dict]:
    """Load CSV into list of dicts."""
    with open(path) as f:
        return list(csv.DictReader(f))


def rq1_antipattern_prevalence(traj_features: list[dict], emit_latex_dir: Path | None = None):
    """RQ1: Catalog-detector prevalence + outcome-stratified Fisher's exact.

    Computes:
      * Per-agent prevalence (% with >=1 firing) across all 5 configurations
        -- populates ``tab:rq1-prevalence-byagent``.
      * Pooled outcome-stratified Fisher's exact (resolved vs failed) on the
        full eval-complete corpus -- populates ``tab:rq1-prevalence`` OR/p/p_adj.
        Bonferroni correction is applied SEPARATELY over the [S] family (18
        detectors) and the [H] family (7 detectors) so structural deterministic
        rows and intent-dependent rows are not mixed within a single multiple-
        testing family (addresses reviewer concern #4).

    When ``emit_latex_dir`` is provided, also writes:
      * ``rq1_prevalence_rows_S.tex``       -- body for tab:rq1-prevalence-s
        (18 [S] rows; Bonferroni family = 18)
      * ``rq1_prevalence_rows_H.tex``       -- body for tab:rq1-prevalence-h
        (7 [H] rows; Bonferroni family = 7)
      * ``rq1_prevalence_rows.tex``         -- legacy combined body (kept for
        backward-compat with the existing paper include path; header now
        notes the per-band split is the canonical view)
      * ``rq1_prevalence_byagent_rows.tex`` -- body for tab:rq1-prevalence-byagent
    """
    print("=" * 80)
    print("RQ1: Catalog-Detector Prevalence (18 [S] + 7 [H]; Bonferroni applied within band)")
    print("=" * 80)

    # Resolve catalog records (stable order). Records, not just IDs, so the
    # detector_value helper can consult legacy_aliases when the CSV uses a
    # legacy column name (e.g. det_late_validation for delay-to-first-validation).
    s_records = list(by_band("[S]"))
    h_records = list(by_band("[H]"))

    agent_rows = {a: [r for r in traj_features if r["agent"] == a] for a in AGENT_KEYS_RQ1}

    # --- Per-agent prevalence table -----------------------------------------
    print(f"\n{'Detector':<32} " + " ".join(f"{a:>13}" for a in AGENT_KEYS_RQ1) + f"{'spread':>8}")
    print("-" * (40 + 14 * len(AGENT_KEYS_RQ1)))
    byagent_stats: list[dict] = []
    for band_label, recs in [("[S]", s_records), ("[H]", h_records)]:
        print(f"\n  --- {band_label} ---")
        for rec in recs:
            counts = []
            pcts = []
            for a in AGENT_KEYS_RQ1:
                rows = agent_rows[a]
                n = len(rows)
                fired = sum(1 for r in rows if detector_value(r, rec) > 0)
                counts.append((fired, n))
                pcts.append(fired / n * 100 if n else 0.0)
            spread = max(pcts) - min(pcts) if pcts else 0.0
            print(
                f"{rec.id:<32} "
                + " ".join(f"{c:>4}/{t:<3} ({p:>4.1f}%)" for (c, t), p in zip(counts, pcts))
                + f" {spread:>7.1f}"
            )
            byagent_stats.append({
                "id": rec.id, "band": band_label, "pcts": pcts,
                "counts": counts, "spread": spread,
            })

    # --- Outcome-stratified Fisher's exact (pooled across agents) -----------
    labeled = [r for r in traj_features if r.get("resolved") in ("True", "False")]
    if not labeled:
        print("\n[No eval labels -- Fisher's exact requires resolve-rate eval on full corpus]")
        return
    if len(labeled) < len(traj_features):
        print(f"\n[Partial eval: only {len(labeled)}/{len(traj_features)} trajectories labeled]")

    try:
        from scipy.stats import fisher_exact
    except ImportError:
        print("\n[Install scipy for Fisher's exact]")
        return

    resolved = [r for r in labeled if r["resolved"] == "True"]
    failed = [r for r in labeled if r["resolved"] == "False"]
    if not resolved or not failed:
        print("\n[Need both resolved and failed trajectories for Fisher's exact]")
        return

    print(f"\n--- Outcome-stratified (pooled, {len(resolved)} resolved / {len(failed)} failed) ---")
    print(f"{'Detector':<32} {'Res%':>7} {'Fail%':>7} {'OR':>8} {'p':>10} {'p_adj':>10}")
    print("-" * 80)
    from math import isfinite
    # Split-family Bonferroni: separate correction for [S] (n=18) and [H] (n=7).
    family_size = {"[S]": len(s_records), "[H]": len(h_records)}
    fisher_stats: list[dict] = []
    for band_label, recs in [("[S]", s_records), ("[H]", h_records)]:
        n_family = family_size[band_label]
        print(f"  --- {band_label} (Bonferroni family = {n_family}) ---")
        for rec in recs:
            res_with = sum(1 for r in resolved if detector_value(r, rec) > 0)
            fail_with = sum(1 for r in failed if detector_value(r, rec) > 0)
            res_pct = res_with / len(resolved) * 100
            fail_pct = fail_with / len(failed) * 100
            stat = {
                "id": rec.id, "band": band_label,
                "res_pct": res_pct, "fail_pct": fail_pct,
                "or_val": float("nan"), "p_val": float("nan"), "p_adj": float("nan"),
                "family_size": n_family,
                "fired": (res_with + fail_with) > 0,
            }
            if res_with + fail_with == 0:
                print(f"{rec.id:<32} {res_pct:>6.1f}% {fail_pct:>6.1f}% {'---':>8} {'---':>10} {'---':>10}")
                fisher_stats.append(stat)
                continue
            table = [
                [res_with, len(resolved) - res_with],
                [fail_with, len(failed) - fail_with],
            ]
            or_val, p_val = fisher_exact(table)
            p_adj = min(p_val * n_family, 1.0)
            or_str = f"{or_val:.2f}" if isfinite(or_val) else "inf"
            print(f"{rec.id:<32} {res_pct:>6.1f}% {fail_pct:>6.1f}% {or_str:>8} {p_val:>10.4f} {p_adj:>10.4f}")
            stat.update({"or_val": or_val, "p_val": p_val, "p_adj": p_adj})
            fisher_stats.append(stat)

    if emit_latex_dir is not None:
        emit_latex_dir.mkdir(parents=True, exist_ok=True)
        # Per-agent "any [S]" prevalence (uses precomputed has_any_s column).
        any_s_pcts: list[float] = []
        for a in AGENT_KEYS_RQ1:
            rs = agent_rows[a]
            n = len(rs)
            c = sum(1 for r in rs if int(r.get("has_any_s", 0) or 0) > 0)
            any_s_pcts.append(c / n * 100 if n else 0.0)
        # Per-band LaTeX rows (the canonical paper view).
        _emit_rq1_prevalence_per_band_latex(
            [s for s in fisher_stats if s["band"] == "[S]"],
            "[S]", len(resolved), len(failed), family_size["[S]"],
            emit_latex_dir / "rq1_prevalence_rows_S.tex",
        )
        _emit_rq1_prevalence_per_band_latex(
            [s for s in fisher_stats if s["band"] == "[H]"],
            "[H]", len(resolved), len(failed), family_size["[H]"],
            emit_latex_dir / "rq1_prevalence_rows_H.tex",
        )
        # Legacy combined file (back-compat for the existing paper include).
        _emit_rq1_prevalence_latex(fisher_stats, len(resolved), len(failed), family_size,
                                    emit_latex_dir / "rq1_prevalence_rows.tex")
        _emit_rq1_byagent_latex(byagent_stats, any_s_pcts,
                                emit_latex_dir / "rq1_prevalence_byagent_rows.tex")

    return fisher_stats


def rq1_within_task_mcnemar(
    traj_features: list[dict],
    emit_results_dir: Path | None = None,
) -> dict:
    """RQ1 paired re-analysis: within-(task, bundle) McNemar on [S] detectors.

    Addresses reviewer concern #2 (stats ignore task pairing). For each [S]
    detector we form an aggregated 2x2 contingency table over (task, bundle)
    pairs where (a) the task has both a resolved AND a failed trajectory in
    the 5-bundle corpus, and (b) the trajectory's own outcome and detector
    firing are observed. The 2x2 cells are:

        rows = detector_fires {0, 1}
        cols = focal_trajectory_resolved {0, 1}

    Aggregated counts feed ``traceprobe.stats.paired.mcnemar`` (chi-squared form
    with continuity correction); the discordant-pairs odds returned by the
    wrapper is reported as the effect size.

    Returns a dict keyed by detector ID; also written to
    ``analysis_results/rq1_within_task_mcnemar.json`` when emit_results_dir
    is provided.
    """
    print("\n" + "=" * 80)
    print("RQ1 paired: within-task McNemar across [S] detectors")
    print("=" * 80)

    try:
        import numpy as np
        from traceprobe.stats import paired
    except ImportError as exc:
        print(f"[Install numpy + scipy for paired McNemar: {exc}]")
        return {}

    # Group trajectories by task; identify the within-task task set that has
    # BOTH resolved and failed outcomes across the 5 bundles.
    by_task: dict[str, list[dict]] = {}
    for r in traj_features:
        if r.get("resolved") not in ("True", "False"):
            continue
        by_task.setdefault(r["instance_id"], []).append(r)
    mixed_tasks = {
        tid: rows for tid, rows in by_task.items()
        if any(r["resolved"] == "True" for r in rows)
        and any(r["resolved"] == "False" for r in rows)
    }
    print(f"  Mixed-outcome tasks (both resolved + failed across bundles): {len(mixed_tasks)}")

    results: dict[str, dict] = {}
    s_records = list(by_band("[S]"))
    print(f"\n{'Detector':<32} {'a':>5} {'b':>5} {'c':>5} {'d':>5} "
          f"{'stat':>8} {'p':>10} {'discord-odds':>14}")
    print("-" * 96)
    for rec in s_records:
        # Aggregate 2x2 contingency over (task, bundle) trajectory rows.
        # Cells:
        #   [0,0] = no-fire & failed   (a)
        #   [0,1] = no-fire & resolved (b)
        #   [1,0] = fire & failed      (c)
        #   [1,1] = fire & resolved    (d)
        a = b = c = d = 0
        for rows in mixed_tasks.values():
            for r in rows:
                fired = detector_value(r, rec) > 0
                resolved = r["resolved"] == "True"
                if not fired and not resolved:
                    a += 1
                elif not fired and resolved:
                    b += 1
                elif fired and not resolved:
                    c += 1
                else:
                    d += 1
        table = np.array([[a, b], [c, d]], dtype=float)
        if table.sum() == 0 or (b + c) == 0:
            stat = float("nan")
            p_val = float("nan")
            eff = float("nan")
        else:
            stat, p_val, eff = paired.mcnemar(table)
        # Convert the wrapper's b/(b+c) effect to discordant odds (b/c) for
        # paper reporting. b = no-fire-resolved, c = fire-failed.
        if b > 0 and c > 0:
            discord_odds = b / c
        elif b > 0:
            discord_odds = float("inf")
        elif c > 0:
            discord_odds = 0.0
        else:
            discord_odds = float("nan")
        results[rec.id] = {
            "id": rec.id,
            "band": "[S]",
            "table": {"a": a, "b": b, "c": c, "d": d},
            "statistic": stat,
            "p_value": p_val,
            "effect_b_over_b_plus_c": eff,
            "discordant_odds": discord_odds,
            "n_mixed_tasks": len(mixed_tasks),
        }
        stat_str = f"{stat:8.3f}" if stat == stat else "     nan"
        p_str = f"{p_val:10.4f}" if p_val == p_val else "       nan"
        do_str = (f"{discord_odds:14.3f}"
                  if discord_odds == discord_odds and discord_odds != float("inf")
                  else "           inf" if discord_odds == float("inf") else "           nan")
        print(f"{rec.id:<32} {a:>5} {b:>5} {c:>5} {d:>5} "
              f"{stat_str} {p_str} {do_str}")

    if emit_results_dir is not None:
        emit_results_dir.mkdir(parents=True, exist_ok=True)
        out_path = emit_results_dir / "rq1_within_task_mcnemar.json"
        # JSON cannot encode inf/nan; replace with sentinels.
        def _coerce(v):
            if isinstance(v, float):
                if v != v:
                    return None
                if v == float("inf"):
                    return "inf"
                if v == float("-inf"):
                    return "-inf"
            return v

        serialisable = {
            pid: {k: _coerce(val) for k, val in d.items() if k != "table"} | {
                "table": d["table"]
            }
            for pid, d in results.items()
        }
        out_path.write_text(json.dumps(serialisable, indent=2, sort_keys=True) + "\n")
        print(f"\nWithin-task McNemar results written to {out_path}")

    return results


def rq1_within_task_clogit(
    traj_features: list[dict],
    emit_results_dir: Path | None = None,
) -> dict:
    """RQ1 paired re-analysis: conditional logistic regression with task FE.

    The companion ``rq1_within_task_mcnemar`` aggregates individual-trajectory
    rows into a 2x2 contingency table for the mixed-outcome subset; under that
    layout the statsmodels McNemar test reduces to an unpaired contingency
    test, not a within-task paired test. Conditional logistic regression with
    the task ID as the conditioning group is the proper within-task analog:
    it eliminates all between-task variance (including any unobserved
    task-difficulty confounders) and tests whether detector_fires has a
    within-task association with resolved.

    Model per [S] detector:
        resolved_{task,bundle} ~ detector_fires_{task,bundle}  | task

    Returns a dict keyed by detector ID; also written as
    ``analysis_results/rq1_within_task_clogit.json`` when emit_results_dir is
    provided.
    """
    print("\n" + "=" * 80)
    print("RQ1 paired: within-task conditional logit (task FE) across [S] detectors")
    print("=" * 80)

    try:
        import numpy as np
        from statsmodels.discrete.conditional_models import ConditionalLogit
    except ImportError as exc:
        print(f"[Install statsmodels for conditional logit: {exc}]")
        return {}

    # Mixed-outcome subset (same construction as McNemar so the two are
    # directly comparable). ConditionalLogit drops groups with no variation
    # in the outcome, which collapses to the mixed-outcome set anyway.
    labeled = [r for r in traj_features if r.get("resolved") in ("True", "False")]

    results: dict[str, dict] = {}
    s_records = list(by_band("[S]"))
    print(f"\n{'Detector':<32} {'n':>5} {'coef':>8} {'se':>7} {'z':>7} "
          f"{'p':>10} {'OR':>8} {'CI95':>20}")
    print("-" * 96)
    for rec in s_records:
        y = []
        x = []
        groups = []
        for r in labeled:
            fired = 1 if detector_value(r, rec) > 0 else 0
            y.append(1 if r["resolved"] == "True" else 0)
            x.append(fired)
            groups.append(r["instance_id"])
        y_arr = np.asarray(y, dtype=float)
        x_arr = np.asarray(x, dtype=float).reshape(-1, 1)
        groups_arr = np.asarray(groups)

        if x_arr.sum() == 0 or x_arr.sum() == len(x_arr):
            # Detector never fires (or fires on every trajectory) — clogit
            # has no within-task variation to identify.
            results[rec.id] = {
                "band": "[S]",
                "id": rec.id,
                "n": int(len(x_arr)),
                "coef": float("nan"),
                "se": float("nan"),
                "z": float("nan"),
                "p_value": float("nan"),
                "odds_ratio": float("nan"),
                "ci95": [float("nan"), float("nan")],
                "note": "detector never fires (or always fires); within-task design unidentifiable",
            }
            print(f"{rec.id:<32} {len(x_arr):>5}     ---     ---     ---       nan      ---       (unidentifiable)")
            continue
        try:
            res = ConditionalLogit(y_arr, x_arr, groups=groups_arr).fit(
                disp=False, maxiter=200, method="bfgs",
            )
            coef = float(res.params[0])
            se = float(res.bse[0])
            z = coef / se if se > 0 else float("nan")
            p = float(res.pvalues[0])
            ci_lo = coef - 1.959963984540054 * se
            ci_hi = coef + 1.959963984540054 * se
            results[rec.id] = {
                "band": "[S]",
                "id": rec.id,
                "n": int(len(x_arr)),
                "n_groups_used": int(len(set(groups_arr))),
                "coef": coef,
                "se": se,
                "z": z,
                "p_value": p,
                "odds_ratio": float(np.exp(coef)),
                "ci95": [float(np.exp(ci_lo)), float(np.exp(ci_hi))],
            }
            print(f"{rec.id:<32} {len(x_arr):>5} {coef:>8.3f} {se:>7.3f} {z:>7.2f} "
                  f"{p:>10.4f} {np.exp(coef):>8.3f} [{np.exp(ci_lo):>5.2f}, {np.exp(ci_hi):>5.2f}]")
        except Exception as exc:
            results[rec.id] = {
                "band": "[S]",
                "id": rec.id,
                "n": int(len(x_arr)),
                "coef": float("nan"),
                "p_value": float("nan"),
                "error": str(exc),
            }
            print(f"{rec.id:<32} {len(x_arr):>5}     ---     ---     ---       err   {str(exc)[:30]}")

    if emit_results_dir is not None:
        emit_results_dir.mkdir(parents=True, exist_ok=True)
        out_path = emit_results_dir / "rq1_within_task_clogit.json"
        def _coerce(v):
            if isinstance(v, float):
                if v != v:
                    return None
                if v == float("inf"):
                    return "inf"
                if v == float("-inf"):
                    return "-inf"
            return v
        serialisable = {
            pid: {k: _coerce(val) if not isinstance(val, list) else [_coerce(x) for x in val]
                  for k, val in d.items()}
            for pid, d in results.items()
        }
        out_path.write_text(json.dumps(serialisable, indent=2, sort_keys=True) + "\n")
        print(f"\nWithin-task conditional logit results written to {out_path}")

    return results


# RQ2 feature sets — definitions match the paper's tab:rq2-prediction caption
# (results.tex). Effect set excludes `recorded` and `off_anchor` by design;
# `reasoning` is a process-scale marker, not an effect, and is also excluded.
RQ2_TRADITIONAL_COLS = ["num_steps", "tool_call_count", "tool_success_rate"]
RQ2_EFFECT_COLS = [
    "eff_survived_pct", "eff_failed_pct", "eff_reverted_pct",
    "eff_justified_pct", "eff_harmful_ratio",
]
# Optional exploratory feature family (Track D — semantic labeler).
# Per-trajectory phase distribution from the LLM labeler. Six phases sum to
# ~100% on labeled trajectories; one phase column is therefore redundant
# under perfect normalization, but we keep all six because the regression
# regularizer + per-trajectory denominator variation (some sidecars have
# `unknown` steps that are excluded) make the columns near-, not exactly-,
# collinear.
RQ2_SEMANTIC_COLS = [
    "sem_phase_understand_pct", "sem_phase_plan_pct", "sem_phase_implement_pct",
    "sem_phase_debug_pct", "sem_phase_validate_pct", "sem_phase_report_pct",
]


def rq2_effect_label_signal(
    pair_features: list[dict],
    traj_features: list[dict] | None = None,
    emit_latex_dir: Path | None = None,
):
    """RQ2: Effect-label diagnostic signal analysis.

    Produces:
      * Pooled AUC for the 3 feature sets (traditional / effect / combined)
        via 5-fold group-wise CV on the full labeled corpus.
      * Per-configuration AUC via leave-one-out CV at n = 500 per agent
        (groups still keep same-task trajectories in the same fold trivially
        because per-agent slice has no task collisions).

    When ``emit_latex_dir`` is provided, writes:
      * ``rq2_prediction_rows.tex``     — body for tab:rq2-prediction
      * ``rq2_within_rows.tex``         — body for tab:rq2-within
    """
    print("\n" + "=" * 60)
    print("RQ2: Effect-Label Diagnostic Signal")
    print("=" * 60)

    # Summarize alignment metrics and harmful ratio across pairs (kept for
    # backwards-compat console output; not used in the regression itself).
    f1_vals = [float(r["alignment_f1"]) for r in pair_features]
    harmful_vals = [float(r["harmful_ratio"]) for r in pair_features]
    overhead_vals = [float(r["overhead_ratio"]) for r in pair_features]
    print(f"\nAlignment F1: mean={sum(f1_vals)/len(f1_vals):.3f}, "
          f"min={min(f1_vals):.3f}, max={max(f1_vals):.3f}")
    print(f"Harmful ratio: mean={sum(harmful_vals)/len(harmful_vals):.3f}, "
          f"min={min(harmful_vals):.3f}, max={max(harmful_vals):.3f}")
    print(f"Overhead ratio: mean={sum(overhead_vals)/len(overhead_vals):.3f}")

    if traj_features is None:
        traj_path = FEATURES_DIR / "trajectory_features.csv"
        if not traj_path.exists():
            return
        traj_features = load_csv(traj_path)
    labeled = [r for r in traj_features if r.get("resolved") in ("True", "False")]
    if len(labeled) < 10:
        print(f"\n[Only {len(labeled)} labeled trajectories — need more for logistic regression]")
        return

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score, GroupKFold, LeaveOneOut
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        from sklearn.metrics import roc_auc_score
        import numpy as np
    except ImportError as e:
        print(f"\n[Install scikit-learn for logistic regression: {e}]")
        return

    # Per-fold CV pipeline: scaler is refit on each training fold, so test-fold
    # statistics never leak into the model. Fixes the prior implementation
    # where `StandardScaler().fit_transform(X)` ran once on the full dataset
    # before `cross_val_score`, contaminating the AUC estimates.
    def _make_pipeline() -> Pipeline:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ])

    def _build_xy(rows: list[dict], cols: list[str]):
        X = np.array([[float(r.get(c, 0)) for c in cols] for r in rows])
        X = np.nan_to_num(X, nan=0)
        y = np.array([1 if r["resolved"] == "True" else 0 for r in rows])
        return X, y

    # ── Pooled AUC (5-fold group-wise CV on full labeled corpus) ─────────
    pooled_groups = np.array([r["instance_id"] for r in labeled])
    n_pooled = len(labeled)

    def run_pooled_cv(cols: list[str], label: str) -> tuple[float, float, list]:
        X, y = _build_xy(labeled, cols)
        gkf = GroupKFold(n_splits=5)
        scores = cross_val_score(
            _make_pipeline(), X, y, cv=gkf, groups=pooled_groups, scoring="roc_auc",
        )
        # Feature importance reported on a full-fit pipeline (scaler+clf both
        # fit on all data). This is descriptive only — the AUC above is the
        # leakage-free out-of-fold estimate.
        full_pipe = _make_pipeline().fit(X, y)
        coefs = list(zip(cols, full_pipe.named_steps["clf"].coef_[0]))
        print(f"  {label}: AUC={scores.mean():.3f} (±{scores.std():.3f})")
        for c, w in coefs:
            print(f"    {c}: {w:+.3f}")
        return float(scores.mean()), float(scores.std()), coefs

    print(f"\n--- Pooled (5-fold group-wise CV, n={n_pooled}) ---")
    pooled_trad = run_pooled_cv(RQ2_TRADITIONAL_COLS, "Traditional")
    pooled_eff  = run_pooled_cv(RQ2_EFFECT_COLS, "Effect labels")
    pooled_comb = run_pooled_cv(RQ2_TRADITIONAL_COLS + RQ2_EFFECT_COLS, "Combined")

    # Optional exploratory: semantic features (LLM-labeler-derived).
    # Reported here, not in the main paper RQ2 tables — exploratory tier
    # for the same reason as the [H] anti-pattern detectors.
    print(f"\n--- Pooled exploratory (Track D semantic features, n={n_pooled}) ---")
    pooled_sem = run_pooled_cv(RQ2_SEMANTIC_COLS, "Semantic phases")
    pooled_full = run_pooled_cv(
        RQ2_TRADITIONAL_COLS + RQ2_EFFECT_COLS + RQ2_SEMANTIC_COLS,
        "Combined + Semantic",
    )
    sem_lift = pooled_full[0] - pooled_comb[0]
    print(f"  semantic incremental lift over Combined: {sem_lift:+.3f} AUC")

    # ── Per-agent LOO AUC ────────────────────────────────────────────────
    # Leave-one-out at n=500 means 500 fold predictions per (agent, feature
    # set); we collect each fold's fitted model's prediction on the held-out
    # row and compute a single ROC-AUC over those 500 leave-one-out scores.
    # That is the standard LOO-AUC for binary outcomes; reporting per-fold
    # std is degenerate (each fold is a single trial).
    def run_loo_auc(rows: list[dict], cols: list[str]) -> float | None:
        X, y = _build_xy(rows, cols)
        if len(np.unique(y)) < 2:
            return None  # all-resolved or all-failed; AUC undefined
        loo = LeaveOneOut()
        preds = np.zeros(len(y))
        for train_idx, test_idx in loo.split(X):
            # Refit scaler+clf on this training fold only — no test-fold
            # statistics leak into normalization. Per fold cost: one
            # StandardScaler.fit + one LogisticRegression.fit on n=499.
            pipe = _make_pipeline().fit(X[train_idx], y[train_idx])
            preds[test_idx] = pipe.predict_proba(X[test_idx])[:, 1]
        return float(roc_auc_score(y, preds))

    print(f"\n--- Within-agent (leave-one-out CV, n=500 each) ---")
    print(f"{'Agent':<15} {'Trad.':>7} {'Effect':>7} {'Comb.':>7} {'Sem.':>7} {'C+Sem':>7}")
    print("-" * 56)
    within_results: dict[str, dict[str, float | None]] = {}
    for ak in AGENT_KEYS_RQ1:
        rows = [r for r in labeled if r["agent"] == ak]
        if len(rows) < 10:
            within_results[ak] = {"Trad.": None, "Effect": None, "Comb.": None,
                                  "Sem.": None, "C+Sem": None}
            print(f"{ak:<15} {'n/a':>7} {'n/a':>7} {'n/a':>7} {'n/a':>7} {'n/a':>7}  (n={len(rows)})")
            continue
        trad_auc = run_loo_auc(rows, RQ2_TRADITIONAL_COLS)
        eff_auc  = run_loo_auc(rows, RQ2_EFFECT_COLS)
        comb_auc = run_loo_auc(rows, RQ2_TRADITIONAL_COLS + RQ2_EFFECT_COLS)
        sem_auc  = run_loo_auc(rows, RQ2_SEMANTIC_COLS)
        full_auc = run_loo_auc(
            rows, RQ2_TRADITIONAL_COLS + RQ2_EFFECT_COLS + RQ2_SEMANTIC_COLS
        )
        within_results[ak] = {"Trad.": trad_auc, "Effect": eff_auc, "Comb.": comb_auc,
                              "Sem.": sem_auc, "C+Sem": full_auc}
        print(f"{ak:<15} {trad_auc:>7.3f} {eff_auc:>7.3f} {comb_auc:>7.3f} "
              f"{sem_auc:>7.3f} {full_auc:>7.3f}  (n={len(rows)})")

    if emit_latex_dir is not None:
        emit_latex_dir.mkdir(parents=True, exist_ok=True)
        _emit_rq2_prediction_latex(
            pooled_trad, pooled_eff, pooled_comb, n_pooled,
            emit_latex_dir / "rq2_prediction_rows.tex",
        )
        _emit_rq2_within_latex(
            within_results, pooled_trad, pooled_eff, pooled_comb,
            emit_latex_dir / "rq2_within_rows.tex",
        )


# RQ3 fingerprint metrics — the 7 core metrics referenced in the findingbox
# ("X of 7 metrics distinguish bundles"). Excludes Resolve rate (an outcome,
# not a behavioral feature) and the action-type rows (which are tested
# separately in their sub-block).
RQ3_FINGERPRINT_METRICS = [
    ("num_steps",          "Steps/task"),
    ("tool_call_count",    "Tool calls"),
    ("tool_success_rate",  "Tool success %"),
    ("eff_survived_pct",   "Survived %"),
    ("eff_failed_pct",     "Failed %"),
    ("eff_justified_pct",  "Justified %"),
    ("eff_harmful_ratio",  "Harmful ratio"),
]

# Full tab:rq3-agents row spec: (display_label, csv_column, statistic).
# Default is `median`; `mean` is used for sparse/zero-inflated rows where the
# median collapses to 0 (Recorded%, NAVIGATE%, PLAN%); `resolve` computes
# resolved/total from the boolean `resolved` column. Rows are emitted in this
# exact order to keep the LaTeX table layout stable.
RQ3_FINGERPRINT_TABLE_SPEC = [
    # (label, csv_col, stat, block_id) — block_id = "main" | "action"
    ("Resolve rate~\\%",   "resolved",            "resolve", "main"),
    ("Steps/task",         "num_steps",           "median",  "main"),
    ("Tool calls",         "tool_call_count",     "median",  "main"),
    ("Tool success~\\%",   "tool_success_rate",   "median",  "main"),
    ("Survived~\\%",       "eff_survived_pct",    "median",  "main"),
    ("Failed~\\%",         "eff_failed_pct",      "median",  "main"),
    ("Justified~\\%",      "eff_justified_pct",   "median",  "main"),
    ("Recorded~\\%~(mean)", "eff_recorded_pct",   "mean",    "main"),
    ("Off\\_anchor~\\%",   "eff_off_anchor_pct",  "median",  "main"),
    ("Harmful ratio",      "eff_harmful_ratio",   "median",  "main"),
    ("\\texttt{REASON}~\\%",        "eff_reasoning_pct",  "median", "action"),
    ("\\texttt{NAVIGATE}~\\%~(mean)","atype_navigate_pct", "mean",   "action"),
    ("\\texttt{PLAN}~\\%~(mean)",   "atype_plan_pct",     "mean",   "action"),
    ("\\texttt{FILE\\_READ}~\\%",   "atype_file_read_pct","median", "action"),
    ("\\texttt{FILE\\_WRITE}~\\%",  "atype_file_write_pct","median","action"),
    ("\\texttt{SEARCH}~\\%",        "atype_search_pct",   "median", "action"),
    ("\\texttt{COMMAND}~\\%",       "atype_command_pct",  "median", "action"),
]


def rq3_behavioral_fingerprints(
    traj_features: list[dict],
    pair_features: list[dict],
    emit_latex_dir: Path | None = None,
):
    """RQ3.1: Behavioral fingerprint comparison.

    For each of the 7 core fingerprint metrics:
      * Reports the median per agent across 500 tasks (paper convention).
      * Runs Kruskal-Wallis H across the 5 agents.
      * Runs 10 pairwise Mann-Whitney U tests with per-metric Bonferroni
        correction (family = 10 pairs), per the B3 spec.

    Captures the K-W significance count (X of 7 under Bonferroni-over-7)
    and the pairwise significance matrix for downstream prose generation.
    """
    print("\n" + "=" * 60)
    print("RQ3.1: Behavioral Fingerprints")
    print("=" * 60)

    agents = {a: [r for r in traj_features if r["agent"] == a] for a in AGENT_KEYS_RQ1}

    try:
        from scipy.stats import kruskal, mannwhitneyu
        has_scipy = True
    except ImportError:
        has_scipy = False
        print("\n[Install scipy for K-W + Mann-Whitney U]")
        return

    # ── Per-metric K-W across 5 agents ───────────────────────────────────
    n_metrics = len(RQ3_FINGERPRINT_METRICS)
    header = f"{'Metric':<18}" + "".join(f"{l:>9}" for l in AGENT_LABELS_RQ1) + f"{'KW p':>10} {'p_adj':>10}"
    print(f"\n{header}")
    print("-" * len(header))
    kw_results: list[dict] = []
    for col, label in RQ3_FINGERPRINT_METRICS:
        groups = [[float(r.get(col, 0)) for r in agents[a]] for a in AGENT_KEYS_RQ1]
        medians = [sorted(g)[len(g)//2] if g else 0 for g in groups]
        stat, p = kruskal(*groups)
        p_adj_metric = min(p * n_metrics, 1.0)  # Bonferroni over 7-metric family
        med_str = "".join(f"{m:>9.1f}" for m in medians)
        p_str = "<0.001" if p < 0.001 else f"{p:.4f}"
        adj_str = "<0.001" if p_adj_metric < 0.001 else f"{p_adj_metric:.4f}"
        print(f"{label:<18}{med_str}{p_str:>10} {adj_str:>10}")
        kw_results.append({
            "col": col, "label": label, "medians": medians,
            "kw_p": p, "kw_p_adj_over7": p_adj_metric,
        })

    n_kw_sig = sum(1 for r in kw_results if r["kw_p_adj_over7"] < 0.05)
    print(f"\nK-W significance (Bonferroni over 7 metrics): {n_kw_sig}/{n_metrics} at p_adj<0.05")

    # ── Per-metric pairwise Mann-Whitney U with per-metric Bonferroni ────
    # 10 pairs × per-metric Bonferroni (family = 10) — checklist spec.
    from itertools import combinations
    pairs = list(combinations(range(len(AGENT_KEYS_RQ1)), 2))
    n_pairs = len(pairs)  # = 10

    print(f"\n--- Pairwise Mann-Whitney U (per-metric Bonferroni over {n_pairs} pairs) ---")
    pair_sig: dict[str, list[bool]] = {}  # metric -> [bool per pair]
    for kw_row in kw_results:
        col, label = kw_row["col"], kw_row["label"]
        sig_pairs: list[bool] = []
        for i, j in pairs:
            ai, aj = AGENT_KEYS_RQ1[i], AGENT_KEYS_RQ1[j]
            vi = [float(r.get(col, 0)) for r in agents[ai]]
            vj = [float(r.get(col, 0)) for r in agents[aj]]
            try:
                _, p = mannwhitneyu(vi, vj, alternative="two-sided")
            except ValueError:
                p = 1.0
            p_adj = min(p * n_pairs, 1.0)
            sig_pairs.append(p_adj < 0.05)
        n_pair_sig = sum(sig_pairs)
        pair_sig[col] = sig_pairs
        print(f"  {label:<18} {n_pair_sig}/{n_pairs} pairs differ (p_adj<0.05)")

    # Aggregate matrix: which pairs differ across the most metrics?
    pair_metric_count = [0] * n_pairs
    for col, sigs in pair_sig.items():
        for k, ok in enumerate(sigs):
            if ok:
                pair_metric_count[k] += 1
    print(f"\nPair-by-pair: number of metrics on which the pair differs (out of {n_metrics})")
    for (i, j), c in zip(pairs, pair_metric_count):
        ai, aj = AGENT_LABELS_RQ1[i], AGENT_LABELS_RQ1[j]
        print(f"  {ai:>3} vs {aj:<3}  {c}/{n_metrics}")

    # Stash for downstream consumers (e.g., findingbox text generation).
    rq3_behavioral_fingerprints.last_kw_n_sig = n_kw_sig
    rq3_behavioral_fingerprints.last_kw_n_total = n_metrics
    rq3_behavioral_fingerprints.last_pair_metric_count = list(zip(pairs, pair_metric_count))

    if emit_latex_dir is not None:
        emit_latex_dir.mkdir(parents=True, exist_ok=True)
        _emit_rq3_fingerprint_latex(
            traj_features, agents, kruskal,
            emit_latex_dir / "rq3_fingerprint_rows.tex",
        )

    # Resolve rates
    print(f"\n--- Resolve rates ---")
    for ak, al in zip(AGENT_KEYS_RQ1, AGENT_LABELS_RQ1):
        rows = agents.get(ak, [])
        resolved = sum(1 for r in rows if r.get("resolved") == "True")
        total = sum(1 for r in rows if r.get("resolved") in ("True", "False"))
        pct = resolved / total * 100 if total else 0
        print(f"  {al}: {resolved}/{total} ({pct:.0f}%)")

    # Divergence pattern profile from pair analysis (6 catalog patterns).
    if pair_features:
        ref_agent = pair_features[0].get("ref_agent", "?")
        cmp_agent = pair_features[0].get("cmp_agent", "?")
        print(f"\n--- Divergence patterns ({ref_agent} (ref) vs {cmp_agent} (cmp), {len(pair_features)} pairs) ---")
    else:
        print("\n--- Divergence patterns (no pair features) ---")
    print(f"{'Pattern type':<30} {'Tier':>6} {'count':>8} {'% tasks':>10}")
    print("-" * 60)
    catalog_divergence = [
        ("div_rapid_rewrite", "rapid-rewrite", "HIGH"),
        ("div_scope_drift", "scope-drift", "HIGH"),
        ("div_off_anchor_exploration", "off-anchor-exploration", "MED"),
        ("div_dead_end_exploration", "dead-end-exploration", "MED"),
        ("div_ordering_inefficiency", "ordering-inefficiency", "MED"),
        ("div_iterative_refinement", "iterative-refinement", "LOW"),
    ]
    for col, name, tier in catalog_divergence:
        total = sum(int(r.get(col, 0)) for r in pair_features)
        tasks_with = sum(1 for r in pair_features if int(r.get(col, 0)) > 0)
        pct = tasks_with / len(pair_features) * 100 if pair_features else 0
        print(f"{name:<30} {tier:>6} {total:>8} {pct:>9.1f}%")

    # Eval layer verdicts
    print(f"\n{'Layer':<25} {'strong':>8} {'moderate':>8} {'weak':>8}")
    print("-" * 55)
    for layer in ["file_selection_verdict", "edit_stability_verdict", "completion_quality_verdict"]:
        verdicts = Counter(r.get(layer, "") for r in pair_features)
        label = layer.replace("_verdict", "").replace("_", " ").title()
        print(f"{label:<25} {verdicts.get('strong', 0):>8} "
              f"{verdicts.get('moderate', 0):>8} {verdicts.get('weak', 0):>8}")


def _median_iqr(vals: list[int]) -> tuple[float, float, float]:
    """Return (median, q1, q3)."""
    if not vals:
        return (float("nan"), float("nan"), float("nan"))
    s = sorted(vals)
    n = len(s)
    def q(p):
        k = (n - 1) * p
        lo, hi = int(k), min(int(k) + 1, n - 1)
        return s[lo] + (s[hi] - s[lo]) * (k - int(k))
    return (q(0.5), q(0.25), q(0.75))


def _bonferroni(p: float, family: int) -> float:
    return min(p * family, 1.0) if p == p else float("nan")  # NaN guard


def rq3_2_milestones(traj_features: list[dict], emit_latex: Path | None = None):
    """RQ3.2: Oracle-grounded milestone profile across configurations.

    Produces a two-block table (reach rate, then median-step-to-first-reach) with
    χ² across bundles for reach rates and Kruskal-Wallis on reached cases for step
    medians. Bonferroni applied over the 10-cell family (5 milestones × 2 summaries).
    """
    print("\n" + "=" * 80)
    print("RQ3.2: Oracle-Grounded Milestones")
    print("=" * 80)

    agents = {a: [r for r in traj_features if r["agent"] == a] for a in AGENT_KEYS_PAPER}
    for a, rows in agents.items():
        print(f"  {a}: {len(rows)} trajectories")

    try:
        from scipy.stats import chi2_contingency, kruskal
    except ImportError:
        print("\n[Install scipy for RQ3.2 significance tests]")
        return

    family = len(MILESTONE_ROWS) * 2  # 10-cell Bonferroni family

    # --- Block 1: reach rates -------------------------------------------------
    print(f"\n{'Milestone':<38} " + " ".join(f"{l:>10}" for l in AGENT_LABELS_PAPER) + f"{'p':>10} {'p_adj':>10}")
    print("-" * 100)
    reach_stats: list[dict] = []
    for mk, label in MILESTONE_ROWS:
        reached_col = f"{mk}_reached"
        counts = []
        pcts = []
        for a in AGENT_KEYS_PAPER:
            rows = agents[a]
            n = len(rows)
            c = sum(1 for r in rows if int(r.get(reached_col, 0)) == 1)
            counts.append((c, n - c))
            pcts.append(round(c / n * 100, 1) if n > 0 else 0.0)
        table = [[c[0] for c in counts], [c[1] for c in counts]]
        try:
            _, p_val, _, _ = chi2_contingency(table)
        except Exception:
            p_val = float("nan")
        p_adj = _bonferroni(p_val, family)
        label_short = label.replace("\\texttt{", "").replace("}", "")
        print(f"{label_short:<38} " + " ".join(f"{v:>9.1f}%" for v in pcts) + f"{p_val:>10.4f} {p_adj:>10.4f}")
        reach_stats.append({
            "key": mk, "label": label, "pcts": pcts, "counts": counts,
            "p": p_val, "p_adj": p_adj,
        })

    # --- Block 2: conditional step-to-first-reach (median, IQR) ---------------
    print(f"\n{'Milestone':<38} " + " ".join(f"{l:>14}" for l in AGENT_LABELS_PAPER) + f"{'p':>10} {'p_adj':>10}")
    print("-" * 120)
    step_stats: list[dict] = []
    for mk, label in MILESTONE_ROWS:
        step_col = f"{mk}_step"
        groups = []
        cells = []
        for a in AGENT_KEYS_PAPER:
            rows = agents[a]
            vals = [int(r[step_col]) for r in rows if int(r.get(step_col, -1)) >= 0]
            groups.append(vals)
            if vals:
                med, q1, q3 = _median_iqr(vals)
                cells.append((med, q1, q3, len(vals)))
            else:
                cells.append(None)
        if all(len(g) > 0 for g in groups):
            try:
                _, p_val = kruskal(*groups)
            except Exception:
                p_val = float("nan")
        else:
            p_val = float("nan")
        p_adj = _bonferroni(p_val, family)
        label_short = (label + " step").replace("\\texttt{", "").replace("}", "")
        cell_strs = []
        for c in cells:
            if c is None:
                cell_strs.append("n/a")
            else:
                med, q1, q3, n = c
                cell_strs.append(f"{med:.0f} ({q1:.0f}-{q3:.0f})")
        p_str = f"{p_val:>10.4f}" if p_val == p_val else f"{'n/a':>10}"
        adj_str = f"{p_adj:>10.4f}" if p_adj == p_adj else f"{'n/a':>10}"
        print(f"{label_short:<38} " + " ".join(f"{cs:>14}" for cs in cell_strs) + f" {p_str}{adj_str}")
        step_stats.append({
            "key": mk, "label": label, "cells": cells,
            "p": p_val, "p_adj": p_adj,
        })

    # --- Headline ------------------------------------------------------------
    n_sig_reach = sum(1 for r in reach_stats if r["p_adj"] == r["p_adj"] and r["p_adj"] < 0.05)
    gap_max = max(
        (max(r["pcts"]) - min(r["pcts"]), r["key"]) for r in reach_stats
    )
    print(f"\nHeadline: {n_sig_reach}/{len(reach_stats)} milestones significant at p_adj<0.05 on reach rate.")
    print(f"Largest reach-rate gap: {gap_max[1]} ({gap_max[0]:.1f} pp).")

    if emit_latex:
        _emit_rq3_milestones_latex(reach_stats, step_stats, emit_latex)


# ---------------------------------------------------------------------------
# Tasks 2.3 + 2.4: paired RQ3 re-analyses (Friedman + Wilcoxon + Cochran's Q)
# ---------------------------------------------------------------------------

# Same-model and same-scaffold pairwise contrasts used in the paper prose.
# Same-scaffold = OpenCode bundles only (model varies). Same-model = bundles
# with matching backbone but different scaffold. Index pairs into AGENT_KEYS_RQ1.
RQ3_PAIRED_CONTRASTS = [
    # (i, j, label) — labels match abbreviations defined in tab:rq3-agents caption.
    (0, 4, "CC vs Op"),    # same model (Opus 4.6),  scaffold differs (CC vs OpenCode)
    (1, 3, "Cx vs GP"),    # same model (GPT-5.4),   scaffold differs (Codex vs OpenCode)
    (2, 3, "GL vs GP"),    # same scaffold (OpenCode), model differs (GLM-5 vs GPT-5.4)
    (3, 4, "GP vs Op"),    # same scaffold (OpenCode), model differs (GPT-5.4 vs Opus 4.6)
    (2, 4, "GL vs Op"),    # same scaffold (OpenCode), model differs (GLM-5 vs Opus 4.6)
]


def rq3_fingerprint_paired(
    traj_features: list[dict],
    emit_latex_dir: Path | None = None,
) -> dict:
    """RQ3.1 paired re-analysis: Friedman across 5 bundles + paired Wilcoxon contrasts.

    Addresses reviewer concern #2: the unpaired Kruskal-Wallis test in
    ``rq3_behavioral_fingerprints`` ignored the within-task structure (same 500
    SWE-bench instance IDs in each bundle). This re-analysis builds an
    (n_tasks, n_bundles) matrix per metric, aligning rows by ``instance_id``
    and dropping tasks missing in any bundle, then applies:

      * ``paired.friedman`` for the omnibus 5-way test (chi^2, p, Kendall's W).
      * ``paired.wilcoxon`` for each contrast in ``RQ3_PAIRED_CONTRASTS``
        (W, p, rank-biserial).
      * ``paired.cliffs_delta`` per contrast for non-parametric effect size.

    Bonferroni is applied per-block exactly as in the unpaired sibling
    (``main`` = 10 rows, ``action`` = 7 rows).

    Returns the per-metric results dict; also writes
    ``rq3_fingerprint_rows_paired.tex`` next to the legacy unpaired file when
    ``emit_latex_dir`` is supplied.
    """
    print("\n" + "=" * 80)
    print("RQ3.1 PAIRED: Friedman across 5 bundles + Wilcoxon signed-rank contrasts")
    print("=" * 80)

    try:
        import numpy as np
        from traceprobe.stats import paired
    except ImportError as exc:
        print(f"[Install numpy + scipy + statsmodels for paired RQ3.1: {exc}]")
        return {}

    # Group by (instance_id, agent) -> first matching row (the corpus has one
    # row per (task, bundle) trajectory). Some milestone re-runs may have
    # duplicates; we keep the first occurrence to stay deterministic.
    by_task_agent: dict[str, dict[str, dict]] = {}
    for r in traj_features:
        iid = r.get("instance_id")
        ak = r.get("agent")
        if iid is None or ak not in AGENT_KEYS_RQ1:
            continue
        by_task_agent.setdefault(iid, {}).setdefault(ak, r)

    def _build_matrix(col: str, stat_kind: str) -> tuple[np.ndarray, list[str]]:
        """Return (matrix, kept_task_ids) for tasks present in all 5 bundles."""
        kept_ids: list[str] = []
        rows: list[list[float]] = []
        for iid, agents_rows in by_task_agent.items():
            if not all(a in agents_rows for a in AGENT_KEYS_RQ1):
                continue
            try:
                if stat_kind == "resolve":
                    vals = [
                        1.0 if agents_rows[a].get("resolved") == "True" else 0.0
                        for a in AGENT_KEYS_RQ1
                    ]
                else:
                    vals = [float(agents_rows[a].get(col, 0) or 0)
                            for a in AGENT_KEYS_RQ1]
            except (TypeError, ValueError):
                continue
            if any(v != v for v in vals):  # NaN guard
                continue
            rows.append(vals)
            kept_ids.append(iid)
        if not rows:
            return np.zeros((0, len(AGENT_KEYS_RQ1))), kept_ids
        return np.asarray(rows, dtype=float), kept_ids

    # Block sizes for per-block Bonferroni (mirrors unpaired sibling).
    block_sizes = {
        "main":   sum(1 for *_ , b in RQ3_FINGERPRINT_TABLE_SPEC if b == "main"),
        "action": sum(1 for *_ , b in RQ3_FINGERPRINT_TABLE_SPEC if b == "action"),
    }

    print(f"\n{'Metric':<30} {'n_tasks':>8} {'chi2':>10} {'p':>10} {'p_adj':>10} "
          f"{'W (Kendall)':>12}")
    print("-" * 90)

    results: dict[str, dict] = {}
    for label, col, stat_kind, block in RQ3_FINGERPRINT_TABLE_SPEC:
        matrix, kept_ids = _build_matrix(col, stat_kind)
        n_tasks = matrix.shape[0]
        if n_tasks < 2 or matrix.shape[1] < 3:
            chi2 = float("nan"); p_val = float("nan"); w = float("nan")
        else:
            try:
                chi2, p_val, w = paired.friedman(matrix)
            except ValueError:
                # Friedman degenerates when a metric is constant across all
                # bundles (ranks tie); mark NaN so downstream prints "n/a".
                chi2 = float("nan"); p_val = float("nan"); w = float("nan")
        family = block_sizes[block]
        p_adj = min(p_val * family, 1.0) if p_val == p_val else float("nan")

        # Pairwise paired Wilcoxon contrasts.
        contrasts: list[dict] = []
        for i, j, clabel in RQ3_PAIRED_CONTRASTS:
            if n_tasks < 2:
                contrasts.append({
                    "pair": clabel, "i": i, "j": j, "n": 0,
                    "stat": float("nan"), "p": float("nan"),
                    "rb": float("nan"), "cliff_delta": float("nan"),
                })
                continue
            a_vec = matrix[:, i]; b_vec = matrix[:, j]
            try:
                wstat, wp, rb = paired.wilcoxon(a_vec, b_vec)
            except ValueError:
                # All zero differences -> wilcoxon raises; report NaN.
                wstat = float("nan"); wp = float("nan"); rb = float("nan")
            try:
                cd = paired.cliffs_delta(a_vec, b_vec)
            except Exception:
                cd = float("nan")
            # Per-contrast Bonferroni: each pairwise contrast is corrected over
            # the family of metrics tested within its block (main=10, action=7),
            # matching the omnibus per-block Bonferroni applied to ``p_adj``
            # above and the per-metric convention of the unpaired sibling
            # (``rq3_behavioral_fingerprints``). This makes the paired pairwise
            # column consistent with results.tex ("pairwise contrasts use the
            # Wilcoxon signed-rank test ... under Bonferroni correction").
            wp_adj = min(wp * family, 1.0) if wp == wp else float("nan")
            contrasts.append({
                "pair": clabel, "i": i, "j": j, "n": int(n_tasks),
                "stat": float(wstat), "p": float(wp), "p_adj": float(wp_adj),
                "bonferroni_family": int(family),
                "rb": float(rb), "cliff_delta": float(cd),
            })

        results[col] = {
            "col": col, "label": label, "block": block,
            "n_tasks": int(n_tasks),
            "friedman_chi2": float(chi2),
            "friedman_p": float(p_val),
            "friedman_p_adj": float(p_adj),
            "kendalls_w": float(w),
            "family_size": int(family),
            "contrasts": contrasts,
        }

        chi_str = f"{chi2:10.3f}" if chi2 == chi2 else "       nan"
        p_str = (f"{p_val:>10.4f}" if p_val == p_val else f"{'n/a':>10}")
        adj_str = (f"{p_adj:>10.4f}" if p_adj == p_adj else f"{'n/a':>10}")
        w_str = f"{w:>12.4f}" if w == w else f"{'n/a':>12}"
        label_short = label.replace("\\texttt{", "").replace("}", "").replace("\\%", "%")
        print(f"{label_short[:28]:<30} {n_tasks:>8d} {chi_str} {p_str} {adj_str} {w_str}")

    n_sig = sum(
        1 for r in results.values()
        if r["friedman_p_adj"] == r["friedman_p_adj"] and r["friedman_p_adj"] < 0.05
    )
    print(f"\nFriedman significance (per-block Bonferroni): {n_sig}/{len(results)} at p_adj<0.05")

    if emit_latex_dir is not None:
        emit_latex_dir.mkdir(parents=True, exist_ok=True)
        _emit_rq3_fingerprint_paired_latex(
            results, emit_latex_dir / "rq3_fingerprint_rows_paired.tex",
        )

    return results


def rq3_milestones_paired(
    traj_features: list[dict],
    emit_latex: Path | None = None,
) -> dict:
    """RQ3.2 paired re-analysis: Cochran's Q (reach) + Friedman (step-timing).

    Addresses reviewer concern #2 on the milestone block:

      * **Reach rate** is now a within-task 5-way paired binary outcome — every
        task contributes a (n_tasks, 5) {0,1} matrix per milestone — so the
        appropriate omnibus is Cochran's Q (NOT chi-square contingency).
        Reported as (Q, p) via ``paired.cochran_q``.

      * **Step-to-first-reach** is restricted to tasks where the milestone was
        reached in ALL 5 bundles (concern #5 reach-only framing tightens the
        pairing). The remaining (n_reached_all, 5) real-valued matrix feeds
        ``paired.friedman`` for (chi^2, p, Kendall's W).

    Bonferroni family stays at 10 (5 milestones x 2 summaries) to match the
    legacy unpaired sibling so the families are comparable across rows.
    """
    print("\n" + "=" * 80)
    print("RQ3.2 PAIRED: Cochran's Q (reach) + Friedman (step-timing, all-reached only)")
    print("=" * 80)

    try:
        import numpy as np
        from traceprobe.stats import paired
    except ImportError as exc:
        print(f"[Install numpy + scipy + statsmodels for paired RQ3.2: {exc}]")
        return {}

    by_task_agent: dict[str, dict[str, dict]] = {}
    for r in traj_features:
        iid = r.get("instance_id")
        ak = r.get("agent")
        if iid is None or ak not in AGENT_KEYS_PAPER:
            continue
        by_task_agent.setdefault(iid, {}).setdefault(ak, r)

    family = len(MILESTONE_ROWS) * 2  # match legacy 10-cell Bonferroni family.

    # ---------------- Block 1: reach (Cochran's Q on binary matrix) ----------
    print(f"\n{'Milestone':<38} " + " ".join(f"{l:>10}" for l in AGENT_LABELS_PAPER)
          + f"{'n_tasks':>9} {'Q':>10} {'p':>10} {'p_adj':>10}")
    print("-" * 130)
    reach_stats: list[dict] = []
    for mk, label in MILESTONE_ROWS:
        reached_col = f"{mk}_reached"
        kept_iids: list[str] = []
        rows: list[list[int]] = []
        for iid, agents_rows in by_task_agent.items():
            if not all(a in agents_rows for a in AGENT_KEYS_PAPER):
                continue
            try:
                vals = [int(agents_rows[a].get(reached_col, 0) or 0)
                        for a in AGENT_KEYS_PAPER]
            except (TypeError, ValueError):
                continue
            rows.append(vals)
            kept_iids.append(iid)
        if not rows:
            matrix = np.zeros((0, len(AGENT_KEYS_PAPER)), dtype=int)
        else:
            matrix = np.asarray(rows, dtype=int)
        n_tasks = matrix.shape[0]
        pcts = []
        for j in range(len(AGENT_KEYS_PAPER)):
            col = matrix[:, j] if n_tasks else np.array([])
            pcts.append(float(col.mean() * 100) if n_tasks else 0.0)
        # Cochran's Q requires at least some variance (not all-0 / all-1).
        try:
            if n_tasks >= 2 and 0 < matrix.sum() < n_tasks * matrix.shape[1]:
                q_stat, q_p = paired.cochran_q(matrix)
            else:
                q_stat = float("nan"); q_p = float("nan")
        except Exception:
            q_stat = float("nan"); q_p = float("nan")
        p_adj = _bonferroni(q_p, family)
        reach_stats.append({
            "key": mk, "label": label, "n_tasks": int(n_tasks),
            "pcts": pcts,
            "q_stat": float(q_stat), "p": float(q_p), "p_adj": float(p_adj),
        })
        label_short = label.replace("\\texttt{", "").replace("}", "")
        q_str = f"{q_stat:10.3f}" if q_stat == q_stat else "       nan"
        p_str = f"{q_p:10.4f}" if q_p == q_p else "       nan"
        adj_str = f"{p_adj:10.4f}" if p_adj == p_adj else "       nan"
        print(f"{label_short:<38} " + " ".join(f"{v:>9.1f}%" for v in pcts)
              + f" {n_tasks:>8d} {q_str} {p_str} {adj_str}")

    # ---------------- Block 2: step-to-first-reach (Friedman, all-reached) ----
    print(f"\n{'Milestone':<38} " + " ".join(f"{l:>14}" for l in AGENT_LABELS_PAPER)
          + f"{'n_all':>7} {'chi2':>10} {'p':>10} {'p_adj':>10} {'W':>8}")
    print("-" * 150)
    step_stats: list[dict] = []
    for mk, label in MILESTONE_ROWS:
        step_col = f"{mk}_step"
        kept_iids: list[str] = []
        rows: list[list[float]] = []
        for iid, agents_rows in by_task_agent.items():
            if not all(a in agents_rows for a in AGENT_KEYS_PAPER):
                continue
            try:
                steps = [int(agents_rows[a].get(step_col, -1))
                         for a in AGENT_KEYS_PAPER]
            except (TypeError, ValueError):
                continue
            # Strict: keep only tasks where step is >= 0 (reached) in EVERY bundle.
            if any(s < 0 for s in steps):
                continue
            rows.append([float(s) for s in steps])
            kept_iids.append(iid)
        matrix = (np.asarray(rows, dtype=float) if rows
                  else np.zeros((0, len(AGENT_KEYS_PAPER)), dtype=float))
        n_all = matrix.shape[0]

        # Per-cell median + IQR on the all-reached subset (medians per bundle).
        cells: list[tuple[float, float, float, int] | None] = []
        for j in range(len(AGENT_KEYS_PAPER)):
            col = matrix[:, j].tolist() if n_all else []
            if col:
                med, q1, q3 = _median_iqr([int(round(v)) for v in col])
                cells.append((med, q1, q3, len(col)))
            else:
                cells.append(None)

        if n_all >= 2:
            try:
                chi2, p_val, w = paired.friedman(matrix)
            except ValueError:
                chi2 = float("nan"); p_val = float("nan"); w = float("nan")
        else:
            chi2 = float("nan"); p_val = float("nan"); w = float("nan")
        p_adj = _bonferroni(p_val, family)
        step_stats.append({
            "key": mk, "label": label, "n_all": int(n_all),
            "cells": cells, "chi2": float(chi2),
            "p": float(p_val), "p_adj": float(p_adj),
            "kendalls_w": float(w),
        })
        label_short = (label + " step").replace("\\texttt{", "").replace("}", "")
        cell_strs = []
        for c in cells:
            if c is None:
                cell_strs.append("n/a")
            else:
                med, q1, q3, _ = c
                cell_strs.append(f"{med:.0f} ({q1:.0f}-{q3:.0f})")
        chi_str = f"{chi2:10.3f}" if chi2 == chi2 else "       nan"
        p_str = f"{p_val:10.4f}" if p_val == p_val else "       nan"
        adj_str = f"{p_adj:10.4f}" if p_adj == p_adj else "       nan"
        w_str = f"{w:8.4f}" if w == w else "     nan"
        print(f"{label_short:<38} " + " ".join(f"{cs:>14}" for cs in cell_strs)
              + f" {n_all:>6d} {chi_str} {p_str} {adj_str} {w_str}")

    n_reach_sig = sum(1 for r in reach_stats
                      if r["p_adj"] == r["p_adj"] and r["p_adj"] < 0.05)
    n_step_sig = sum(1 for s in step_stats
                     if s["p_adj"] == s["p_adj"] and s["p_adj"] < 0.05)
    print(f"\nReach (Cochran's Q): {n_reach_sig}/{len(reach_stats)} at p_adj<0.05; "
          f"Step (Friedman):    {n_step_sig}/{len(step_stats)} at p_adj<0.05")

    if emit_latex:
        _emit_rq3_milestones_paired_latex(reach_stats, step_stats, emit_latex)

    return {"reach": reach_stats, "step": step_stats}


def _emit_rq3_fingerprint_paired_latex(results: dict, path: Path):
    """Emit LaTeX rows for the paired tab:rq3-agents view.

    Each row exposes: metric & n_tasks & chi^2 & p_adj & Kendall's W.
    Pairwise Wilcoxon signed-rank contrasts (with Cliff's delta) are
    summarised in a trailing comment block so the file remains spot-checkable.
    """
    lines = []
    lines.append("% Auto-generated by analyze_rqs.py (paired Friedman). Do not hand-edit.")
    lines.append("% Stats per row: Friedman chi^2 across 5 bundles paired by instance_id; "
                 "Kendall's W is the effect size. Bonferroni per-block (10 main, 7 action). "
                 "p_adj<0.01 marked $\\ddagger$; <0.05 marked $\\dagger$.")
    lines.append("% Pairwise Wilcoxon signed-rank contrasts (with Cliff's delta) are "
                 "summarised in the trailing comment block below the rows.")

    last_block = None
    for label, col, _stat_kind, block in RQ3_FINGERPRINT_TABLE_SPEC:
        if block != last_block:
            if block == "action":
                lines.append(r"\midrule")
                lines.append(
                    r"\multicolumn{5}{l}{\emph{Action-type distribution "
                    r"(\% of all canonical actions)}} \\"
                )
            last_block = block
        r = results.get(col)
        if r is None:
            continue
        p_adj = r["friedman_p_adj"]; w = r["kendalls_w"]
        if p_adj == p_adj and p_adj < 0.01:
            p_str = ("$<$0.001" if p_adj < 0.001 else f"{p_adj:.3f}") + r"\textsuperscript{$\ddagger$}"
        elif p_adj == p_adj and p_adj < 0.05:
            p_str = f"{p_adj:.3f}" + r"\textsuperscript{$\dagger$}"
        elif p_adj == p_adj:
            p_str = f"{p_adj:.3f}"
        else:
            p_str = "n/a"
        w_str = f"{w:.3f}" if w == w else "n/a"
        chi_str = (f"{r['friedman_chi2']:.2f}"
                   if r["friedman_chi2"] == r["friedman_chi2"] else "n/a")
        lines.append(
            f"{label:<32} & {r['n_tasks']} & {chi_str} & {p_str} & {w_str} \\\\"
        )

    # Trailing comment block: per-contrast pairwise summary.
    lines.append("% --- pairwise paired Wilcoxon signed-rank summary -----------------")
    lines.append(f"% Contrasts: " + ", ".join(c[2] for c in RQ3_PAIRED_CONTRASTS))
    lines.append("% Per-contrast Bonferroni: p_adj = min(p*family,1), family = "
                 "metric block size (main=10, action=7); * = p_adj<0.05.")
    lines.append("% Format per metric: pair (n=N) W p_uncorr p_adj rb cliff_delta")
    for label, col, _kind, _block in RQ3_FINGERPRINT_TABLE_SPEC:
        r = results.get(col)
        if r is None:
            continue
        clean_label = label.replace("\\texttt{", "").replace("}", "").replace("\\%", "%")
        for c in r["contrasts"]:
            stat = c["stat"]; p = c["p"]; rb = c["rb"]; d = c["cliff_delta"]
            padj = c.get("p_adj", float("nan"))
            stat_s = f"{stat:.1f}" if stat == stat else "nan"
            p_s    = f"{p:.4f}" if p == p else "nan"
            padj_s = f"{padj:.4f}" if padj == padj else "nan"
            sig    = "*" if (padj == padj and padj < 0.05) else " "
            rb_s   = f"{rb:+.3f}" if rb == rb else "nan"
            d_s    = f"{d:+.3f}" if d == d else "nan"
            lines.append(
                f"% {clean_label:<28} {c['pair']:<10} n={c['n']:>3} "
                f"W={stat_s:>10} p={p_s:>8} p_adj={padj_s:>8}{sig} rb={rb_s} cliff={d_s}"
            )

    path.write_text("\n".join(lines) + "\n")
    print(f"\nPaired LaTeX rows written to {path}")


def _emit_rq3_milestones_paired_latex(
    reach_stats: list[dict],
    step_stats: list[dict],
    path: Path,
):
    """Emit paired-test LaTeX rows for tab:rq3-milestones.

    Schema mirrors the legacy ``rq3_milestones_rows.tex`` but the top block
    reports Cochran's Q (with reach %s for context) and the bottom block
    reports Friedman chi^2 + p + Kendall's W on the all-reached subset.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    def _best_reach_idx(pcts):
        return max(range(len(pcts)), key=lambda i: pcts[i])

    def _best_step_idx(cells):
        cand = [(i, c[0]) for i, c in enumerate(cells) if c is not None]
        return min(cand, key=lambda x: x[1])[0] if cand else None

    lines = []
    lines.append("% Auto-generated by analyze_rqs.py (paired). Do not hand-edit.")
    lines.append("% Top block: Cochran's Q across 5 bundles paired by instance_id.")
    lines.append("% Bottom block: Friedman on tasks reached by ALL 5 bundles "
                 "(Kendall's W is the effect size).")
    lines.append("% Columns: CC & Cx & GL & GP & Op & n & stat & p & W")

    # Top block: reach rate + Cochran's Q
    lines.append(
        r"\multicolumn{10}{@{}l}{\emph{Reach rate (\% of tasks); "
        r"Cochran's Q across 5 bundles}} \\"
    )
    for r in reach_stats:
        best = _best_reach_idx(r["pcts"])
        cells = []
        for i, pct in enumerate(r["pcts"]):
            s = f"{pct:.1f}"
            cells.append(f"\\textbf{{{s}}}" if i == best else s)
        q = r["q_stat"]
        q_str = f"{q:.2f}" if q == q else "n/a"
        p_cell = _fmt_p_cell(r["p"], r["p_adj"])
        lines.append(
            f"{r['label']} & " + " & ".join(cells)
            + f" & {r['n_tasks']} & {q_str} & {p_cell} & --- \\\\"
        )
    lines.append(r"\midrule")

    # Bottom block: step-to-first-reach (Friedman + Kendall's W).
    lines.append(
        r"\multicolumn{10}{@{}l}{\emph{Step to first reach, median (IQR)---"
        r"tasks reached by ALL bundles; Friedman + Kendall's W}} \\"
    )
    for s in step_stats:
        best = _best_step_idx(s["cells"])
        cells = []
        for i, c in enumerate(s["cells"]):
            if c is None:
                cells.append("n/a")
            else:
                med, q1, q3, _ = c
                txt = f"{med:.0f}\\,({q1:.0f}--{q3:.0f})"
                if i == best:
                    txt = f"\\textbf{{{txt}}}"
                cells.append(txt)
        chi = s["chi2"]
        chi_str = f"{chi:.2f}" if chi == chi else "n/a"
        w = s["kendalls_w"]
        w_str = f"{w:.3f}" if w == w else "n/a"
        p_cell = _fmt_p_cell(s["p"], s["p_adj"])
        short = s["label"].split(":")[0]
        lines.append(
            f"{short} & " + " & ".join(cells)
            + f" & {s['n_all']} & {chi_str} & {p_cell} & {w_str} \\\\"
        )

    path.write_text("\n".join(lines) + "\n")
    print(f"\nPaired milestone LaTeX rows written to {path}")


def _fmt_p_cell(p: float, p_adj: float) -> str:
    """Format p-column text with significance daggers."""
    if p != p:
        return "n/a"
    if p_adj < 0.01:
        dag = "\\textsuperscript{$\\ddagger$}"
    elif p_adj < 0.05:
        dag = "\\textsuperscript{$\\dagger$}"
    else:
        dag = ""
    base = "$<$0.001" if p < 0.001 else f"{p:.3f}"
    return base + dag


def _format_prevalence_row(stat: dict, best_id: str | None) -> str:
    """Shared row formatter for tab:rq1-prevalence (and per-band siblings)."""
    from math import isfinite
    label = DETECTOR_DISPLAY.get(stat["id"], stat["id"])
    if not stat["fired"]:
        return f"{label:<32} &  0.0 &  0.0 & --- & --- & --- \\\\"
    or_str = f"{stat['or_val']:.2f}" if isfinite(stat["or_val"]) else "inf"
    p_val = stat["p_val"]
    p_str = "$<$0.0001" if p_val < 1e-4 else f"{p_val:.4f}"
    p_adj = stat["p_adj"]
    if p_adj < 1e-4:
        adj_str = "$<$0.0001"
    else:
        adj_str = f"{p_adj:.3f}"
    if p_adj < 0.01:
        adj_str += r"\textsuperscript{$\ddagger$}"
    elif p_adj < 0.05:
        adj_str += r"\textsuperscript{$\dagger$}"
    if stat["id"] == best_id and p_adj < 0.05:
        adj_str = f"\\textbf{{{adj_str}}}"
    return (f"{label:<32} & {stat['res_pct']:>4.1f} & {stat['fail_pct']:>4.1f} "
            f"& {or_str} & {p_str} & {adj_str} \\\\")


def _best_id(stats: list[dict]) -> str | None:
    cand = [s for s in stats if s["fired"] and s["p_adj"] == s["p_adj"]]
    return min(cand, key=lambda s: s["p_adj"])["id"] if cand else None


def _emit_rq1_prevalence_per_band_latex(
    stats: list[dict],
    band_label: str,
    n_res: int,
    n_fail: int,
    n_family: int,
    path: Path,
):
    """Emit per-band LaTeX rows (one file for [S], one for [H]).

    The split is the canonical view recommended by the reviewer: Bonferroni
    inside each band only. Rows fall back to the legacy primary-detector
    column via detector_value() upstream, so the formatter only deals with
    finished stats.
    """
    band_disp = band_label.strip("[]")
    title = "Structural deterministic" if band_label == "[S]" else "Intent-dependent"
    best = _best_id(stats)
    lines = []
    lines.append(f"% Auto-generated by analyze_rqs.py --emit-latex. Do not hand-edit.")
    lines.append(
        f"% Pooled n_resolved={n_res}, n_failed={n_fail}, "
        f"Bonferroni family = {n_family} (band {band_label} only)"
    )
    lines.append(
        rf"\multicolumn{{6}}{{l}}{{\emph{{{title} \textbf{{{band_label}}} "
        f"({n_family} detectors). Pooled $n = {n_res + n_fail:,}$"
        + r"}} \\"
    )
    lines.append(
        r"\multicolumn{6}{l}{\emph{("
        f"{n_res:,} resolved / {n_fail:,} failed; Bonferroni family = {n_family}"
        r").}} \\"
    )
    lines.append(r"\midrule")
    for s in stats:
        # [H] deferred-judge rows show '\emph{deferred}' in the p_adj cell.
        try:
            rec = by_id(s["id"])
            deferred = bool(rec.requires_judge_layer)
        except KeyError:
            deferred = False
        if band_label == "[H]" and deferred:
            label = DETECTOR_DISPLAY.get(s["id"], s["id"])
            lines.append(
                f"{label:<32} & --- & --- & --- & --- & "
                r"\emph{deferred}\textsuperscript{$\dagger\dagger$} \\"
            )
        else:
            lines.append(_format_prevalence_row(s, best))
    if band_label == "[H]":
        lines.append(
            r"\multicolumn{6}{@{}p{\columnwidth}@{}}{\footnotesize "
            r"\textsuperscript{$\dagger\dagger$}\,deferred = operational "
            r"definition requires an LLM judge pass beyond the step labeler "
            r"(taxonomy has no \texttt{reread\_prompt} or "
            r"\texttt{memory\_contamination} action); reported as deferred "
            r"rather than 0\%.} \\"
        )

    path.write_text("\n".join(lines) + "\n")
    print(f"\nLaTeX rows ({band_label}, Bonferroni family={n_family}) written to {path}")


def _emit_rq1_prevalence_latex(stats: list[dict], n_res: int, n_fail: int,
                                family_size: dict, path: Path):
    """Emit LEGACY combined LaTeX rows for tab:rq1-prevalence.

    Kept for backward compatibility with the existing paper include path.
    The canonical reviewer-facing view is the per-band split written to
    ``rq1_prevalence_rows_S.tex`` / ``rq1_prevalence_rows_H.tex``; this
    combined body uses the same per-band p_adj values that were already
    Bonferroni-corrected within each band by the caller.
    """
    s_stats = [s for s in stats if s["band"] == "[S]"]
    h_stats = [s for s in stats if s["band"] == "[H]"]
    n_s = family_size.get("[S]", len(s_stats))
    n_h = family_size.get("[H]", len(h_stats))

    best_s = _best_id(s_stats)
    best_h = _best_id(h_stats)

    lines = []
    lines.append("% Auto-generated by analyze_rqs.py --emit-latex. Do not hand-edit.")
    lines.append(
        "% NOTE: Bonferroni is applied SEPARATELY per band (split families); "
        f"[S] family = {n_s}, [H] family = {n_h}."
    )
    lines.append(
        "% Canonical reviewer-facing view is the per-band files "
        "rq1_prevalence_rows_S.tex and rq1_prevalence_rows_H.tex."
    )
    lines.append(f"% Pooled n_resolved={n_res}, n_failed={n_fail}.")
    lines.append(
        r"\multicolumn{6}{l}{\emph{Structural deterministic \textbf{[S]} "
        f"({n_s} detectors). Pooled $n = {n_res + n_fail:,}$" + r"}} \\"
    )
    lines.append(
        r"\multicolumn{6}{l}{\emph{("
        f"{n_res:,} resolved / {n_fail:,} failed across all 5 configs"
        r").}} \\"
    )
    lines.append(r"\midrule")
    for s in s_stats:
        lines.append(_format_prevalence_row(s, best_s))
    lines.append(r"\midrule")
    if any(s["fired"] for s in h_stats):
        firing = sum(1 for s in h_stats if s["fired"])
        deferred = n_h - firing
        lines.append(
            rf"\multicolumn{{6}}{{l}}{{\emph{{Intent-dependent \textbf{{[H]}} ({n_h} detectors; "
            rf"{firing} firing, {deferred} deferred pending judge layer)}}}} \\"
        )
        for s in h_stats:
            try:
                rec = by_id(s["id"])
                is_deferred = bool(rec.requires_judge_layer)
            except KeyError:
                is_deferred = False
            if is_deferred:
                label = DETECTOR_DISPLAY.get(s["id"], s["id"])
                lines.append(
                    f"{label:<32} & --- & --- & --- & --- & "
                    r"\emph{deferred}\textsuperscript{$\dagger\dagger$} \\"
                )
            else:
                lines.append(_format_prevalence_row(s, best_h))
        lines.append(
            r"\multicolumn{6}{@{}p{\columnwidth}@{}}{\footnotesize "
            r"\textsuperscript{$\dagger\dagger$}\,deferred = operational "
            r"definition requires an LLM judge pass beyond the step labeler "
            r"(taxonomy has no \texttt{reread\_prompt} or "
            r"\texttt{memory\_contamination} action); reported as deferred "
            r"rather than 0\%.} \\"
        )
    else:
        lines.append(
            rf"\multicolumn{{6}}{{l}}{{\emph{{Intent-dependent \textbf{{[H]}} ({n_h} detectors, "
            r"0\% pending labeler)}} \\"
        )

    path.write_text("\n".join(lines) + "\n")
    print(f"\nLaTeX rows (legacy combined; per-band split is canonical) written to {path}")


def _emit_rq1_byagent_latex(stats: list[dict], any_s_pcts: list[float], path: Path):
    """Emit LaTeX rows for tab:rq1-prevalence-byagent.

    Columns: Anti-Pattern | CC | Cx | GL | GP | Op | Spread.
    Bold the spread cell when spread >= 5pp (paper's discrimination threshold).
    Per-row: bold the max-prevalence agent cell.
    ``any_s_pcts`` is the per-agent prevalence of "any [S] detector fires".
    """
    s_stats = [s for s in stats if s["band"] == "[S]"]
    h_stats = [s for s in stats if s["band"] == "[H]"]

    def _row(label, pcts, spread):
        if max(pcts) == 0:
            cells = " & ".join(f"{p:>4.1f}" for p in pcts)
            return f"{label:<32} & {cells} & --- \\\\"
        max_idx = max(range(len(pcts)), key=lambda i: pcts[i])
        cell_strs = []
        for i, p in enumerate(pcts):
            txt = f"{p:>4.1f}"
            if i == max_idx and p > 0:
                txt = f"\\textbf{{{txt}}}"
            cell_strs.append(txt)
        spr_str = f"{spread:>4.1f}"
        if spread >= 5.0:
            spr_str = f"\\textbf{{{spr_str}}}"
        return f"{label:<32} & " + " & ".join(cell_strs) + f" & {spr_str} \\\\"

    n_s = len(s_stats)
    n_h = len(h_stats)
    lines = []
    lines.append("% Auto-generated by analyze_rqs.py --emit-latex. Do not hand-edit.")
    lines.append("% Columns: CC & Cx & GL & GP & Op & Spread")
    lines.append(
        rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{Structural deterministic \textbf{{[S]}} "
        rf"({n_s} detectors)}}}} \\"
    )
    for s in s_stats:
        lines.append(_row(DETECTOR_DISPLAY.get(s["id"], s["id"]), s["pcts"], s["spread"]))
    # "Any [S]" summary row (matches existing paper layout at results.tex:89).
    any_s_spread = max(any_s_pcts) - min(any_s_pcts) if any_s_pcts else 0.0
    lines.append(r"\midrule")
    lines.append(_row(r"Any \textbf{[S]}", any_s_pcts, any_s_spread))
    lines.append(r"\midrule")
    if any(max(s["pcts"]) > 0 for s in h_stats):
        h_firing = sum(1 for s in h_stats if max(s["pcts"]) > 0)
        h_deferred = n_h - h_firing
        lines.append(
            rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{Intent-dependent \textbf{{[H]}} "
            rf"({n_h} detectors; {h_firing} firing, {h_deferred} deferred pending judge layer)}}}} \\"
        )
        for s in h_stats:
            try:
                rec = by_id(s["id"])
                deferred = bool(rec.requires_judge_layer)
            except KeyError:
                deferred = False
            if deferred:
                label = DETECTOR_DISPLAY.get(s["id"], s["id"])
                cells = " & ".join(["---"] * len(AGENT_KEYS_RQ1))
                lines.append(
                    f"{label:<32} & {cells} & "
                    r"\emph{deferred}\textsuperscript{$\dagger\dagger$} \\"
                )
            else:
                lines.append(_row(DETECTOR_DISPLAY.get(s["id"], s["id"]), s["pcts"], s["spread"]))
        lines.append(
            r"\multicolumn{7}{@{}p{\columnwidth}@{}}{\footnotesize "
            r"\textsuperscript{$\dagger\dagger$}\,deferred = requires an LLM judge "
            r"pass beyond the step labeler (taxonomy has no "
            r"\texttt{reread\_prompt} or \texttt{memory\_contamination} action).} \\"
        )
    else:
        lines.append(r"\multicolumn{7}{@{}l}{\emph{Intent-dependent \textbf{[H]} (7 detectors; all fire at 0\% pending labeler pass)}} \\")

    path.write_text("\n".join(lines) + "\n")
    print(f"LaTeX rows written to {path}")


def _emit_rq2_prediction_latex(pooled_trad, pooled_eff, pooled_comb,
                                n_pooled: int, path: Path):
    """Emit LaTeX rows for tab:rq2-prediction (3 rows: trad / effect / combined).

    Each pooled_* tuple is (mean_auc, std_auc, [(col, coef), ...]).
    Bold the row with the highest mean AUC.
    """
    rows = [
        ("Traditional (steps, tool calls, success rate)", pooled_trad),
        (r"Effect labels (\texttt{survived}/\texttt{failed}/\texttt{reverted}/\texttt{justified}\%, harmful ratio)", pooled_eff),
        ("Combined", pooled_comb),
    ]
    best_idx = max(range(len(rows)), key=lambda i: rows[i][1][0])

    lines = []
    lines.append("% Auto-generated by analyze_rqs.py --emit-latex-dir. Do not hand-edit.")
    lines.append(f"% Pooled n={n_pooled}, 5-fold group-wise CV, sklearn LogisticRegression(max_iter=1000)")
    for i, (label, (mean, std, _)) in enumerate(rows):
        if i == best_idx:
            lines.append(f"{label} & \\textbf{{{mean:.3f}}} & \\textbf{{$\\pm${std:.3f}}} \\\\")
        else:
            lines.append(f"{label} & {mean:.3f} & $\\pm${std:.3f} \\\\")

    path.write_text("\n".join(lines) + "\n")
    print(f"\nLaTeX rows written to {path}")


def _emit_rq2_within_latex(within_results: dict, pooled_trad, pooled_eff, pooled_comb,
                            path: Path):
    """Emit LaTeX rows for tab:rq2-within.

    5 per-agent rows + 1 pooled row. Bold the highest AUC per row.
    """
    # Display name → agent key (matches results.tex row labels exactly).
    display_to_key = [
        ("Claude Code (Opus)",   "claude_code"),
        ("Codex (GPT-5.4)",      "codex"),
        ("OpenCode (GLM-5)",     "opencode_glm"),
        ("OpenCode (GPT-5.4)",   "opencode_gpt"),
        ("OpenCode (Opus)",      "opencode_opus"),
    ]

    def _row(label: str, trad: float | None, eff: float | None, comb: float | None) -> str:
        cells_raw = [trad, eff, comb]
        cells_str = []
        # Find max for bolding (ignore None).
        valid = [(i, v) for i, v in enumerate(cells_raw) if v is not None]
        best_i = max(valid, key=lambda x: x[1])[0] if valid else None
        for i, v in enumerate(cells_raw):
            if v is None:
                cells_str.append("n/a")
            elif i == best_i:
                cells_str.append(f"\\textbf{{{v:.3f}}}")
            else:
                cells_str.append(f"{v:.3f}")
        return f"{label:<20} & {cells_str[0]} & {cells_str[1]} & {cells_str[2]} \\\\"

    lines = []
    lines.append("% Auto-generated by analyze_rqs.py --emit-latex-dir. Do not hand-edit.")
    lines.append("% Per-agent rows: leave-one-out CV at n=500. Pooled row: 5-fold group-wise CV.")
    for label, key in display_to_key:
        r = within_results.get(key, {})
        lines.append(_row(label, r.get("Trad."), r.get("Effect"), r.get("Comb.")))
    lines.append(r"\midrule")
    lines.append(_row("Pooled (all 5)",
                      pooled_trad[0], pooled_eff[0], pooled_comb[0]))

    path.write_text("\n".join(lines) + "\n")
    print(f"LaTeX rows written to {path}")


def _emit_rq3_fingerprint_latex(traj_features, agents_dict, kruskal_fn, path: Path):
    """Emit LaTeX rows for tab:rq3-agents (17 rows: outcome + 9 main + 7 action).

    Each row's statistic comes from RQ3_FINGERPRINT_TABLE_SPEC (median by
    default; mean for the three explicitly zero-inflated rows: Recorded%,
    NAVIGATE%, PLAN%). K-W p-value computed per row across the 5 agents;
    Bonferroni applied per-block (main = 10 rows, action = 7 rows). Row gets
    \\textsuperscript{$\\ddagger$} if Bonferroni-adjusted p < 0.01.

    Bold cell = row max for the metric (or row min for "lower is better"
    metrics: Steps/task, Tool calls, Failed%, Off_anchor%, Harmful ratio).
    """
    import statistics

    LOWER_IS_BETTER = {
        "num_steps", "tool_call_count", "eff_failed_pct",
        "eff_off_anchor_pct", "eff_harmful_ratio",
    }

    def _stat(rows: list[dict], col: str, kind: str) -> float:
        if kind == "resolve":
            n = sum(1 for r in rows if r.get("resolved") in ("True", "False"))
            res = sum(1 for r in rows if r.get("resolved") == "True")
            return res / n * 100 if n else 0.0
        xs = [float(r.get(col, 0)) for r in rows]
        xs = [x for x in xs if x == x]  # drop NaN
        if not xs:
            return 0.0
        return statistics.median(xs) if kind == "median" else statistics.mean(xs)

    def _fmt(label: str, val: float) -> str:
        return f"{val:.2f}" if "ratio" in label.lower() else f"{val:.1f}"

    # Block sizes for per-block Bonferroni.
    block_sizes = {
        "main":   sum(1 for *_ , b in RQ3_FINGERPRINT_TABLE_SPEC if b == "main"),
        "action": sum(1 for *_ , b in RQ3_FINGERPRINT_TABLE_SPEC if b == "action"),
    }

    lines = []
    lines.append("% Auto-generated by analyze_rqs.py --emit-latex-dir. Do not hand-edit.")
    lines.append(f"% n=500 per agent. Bonferroni: per-block ({block_sizes['main']} main, "
                 f"{block_sizes['action']} action). p_adj<0.01 marked $\\ddagger$.")

    last_block = None
    for label, col, stat, block in RQ3_FINGERPRINT_TABLE_SPEC:
        # Block header transition into action block.
        if block != last_block:
            if block == "action":
                lines.append(r"\midrule")
                lines.append(r"\multicolumn{7}{l}{\emph{Action-type distribution (\% of all canonical actions)}} \\")
            last_block = block

        # Compute per-agent values + groups for K-W.
        cells: list[float] = []
        groups: list[list[float]] = []
        for ak in AGENT_KEYS_RQ1:
            rows = agents_dict[ak]
            cells.append(_stat(rows, col, stat))
            if stat == "resolve":
                # Use binary 0/1 outcomes for K-W on resolve rate.
                gvals = [1 if r.get("resolved") == "True" else 0
                         for r in rows if r.get("resolved") in ("True", "False")]
            else:
                gvals = [float(r.get(col, 0)) for r in rows]
                gvals = [x for x in gvals if x == x]
            groups.append(gvals)

        # K-W test.
        try:
            _, kw_p = kruskal_fn(*groups)
        except Exception:
            kw_p = float("nan")
        family = block_sizes[block]
        kw_p_adj = min(kw_p * family, 1.0) if kw_p == kw_p else float("nan")
        if kw_p_adj == kw_p_adj and kw_p_adj < 0.01:
            p_str = ("$<$0.001" if kw_p_adj < 0.001 else f"{kw_p_adj:.3f}") + r"\textsuperscript{$\ddagger$}"
        elif kw_p_adj == kw_p_adj:
            p_str = f"{kw_p_adj:.3f}"
        else:
            p_str = "n/a"

        # Bold the best per row (max, unless lower-is-better).
        if col in LOWER_IS_BETTER:
            best_idx = min(range(len(cells)), key=lambda i: cells[i])
        else:
            best_idx = max(range(len(cells)), key=lambda i: cells[i])
        cell_strs = []
        for i, v in enumerate(cells):
            txt = _fmt(label, v)
            if i == best_idx:
                txt = f"\\textbf{{{txt}}}"
            cell_strs.append(txt)
        lines.append(f"{label:<32} & " + " & ".join(cell_strs) + f" & {p_str} \\\\")

    path.write_text("\n".join(lines) + "\n")
    print(f"\nLaTeX rows written to {path}")


def _emit_rq3_milestones_latex(reach_stats: list[dict], step_stats: list[dict], path: Path):
    """Emit paper-ready LaTeX for Table~\\ref{tab:rq3-milestones}.

    Writes the tabular body (top block + mid-rule + bottom block) that can be
    pasted into results.tex in place of the [tbd] rows.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    # Identify ★-flagged milestones (reach-rate spread >15pp → survivorship bias).
    flagged = {r["key"]: (max(r["pcts"]) - min(r["pcts"]) > 15) for r in reach_stats}

    def _best_reach_idx(pcts):
        return max(range(len(pcts)), key=lambda i: pcts[i])

    def _best_step_idx(cells):
        cand = [(i, c[0]) for i, c in enumerate(cells) if c is not None]
        return min(cand, key=lambda x: x[1])[0] if cand else None

    lines = []
    lines.append("% Auto-generated by analyze_rqs.py --emit-latex. Do not hand-edit.")
    lines.append("% Columns: CC+Opus & Cdx+GPT & OC+GLM & OC+GPT & p")
    lines.append(r"\multicolumn{6}{@{}l}{\emph{Reach rate (\% of 500 tasks)}} \\")
    for r in reach_stats:
        best = _best_reach_idx(r["pcts"])
        cells = []
        for i, pct in enumerate(r["pcts"]):
            s = f"{pct:.1f}"
            cells.append(f"\\textbf{{{s}}}" if i == best else s)
        p_cell = _fmt_p_cell(r["p"], r["p_adj"])
        lines.append(f"{r['label']} & " + " & ".join(cells) + f" & {p_cell} \\\\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{6}{@{}l}{\emph{Step to first reach, median (IQR)---reached cases only}} \\")
    for s in step_stats:
        best = _best_step_idx(s["cells"])
        cells = []
        for i, c in enumerate(s["cells"]):
            if c is None:
                cells.append("n/a")
            else:
                med, q1, q3, _ = c
                txt = f"{med:.0f}\\,({q1:.0f}--{q3:.0f})"
                if i == best:
                    txt = f"\\textbf{{{txt}}}"
                cells.append(txt)
        flag = "\\textsuperscript{$\\star$}" if flagged.get(s["key"]) else ""
        # Second block uses the milestone key only (M1..M5) since block header already says "Step to first reach"
        short = s["label"].split(":")[0] + flag
        p_cell = _fmt_p_cell(s["p"], s["p_adj"])
        lines.append(f"{short} & " + " & ".join(cells) + f" & {p_cell} \\\\")

    path.write_text("\n".join(lines) + "\n")
    print(f"\nLaTeX rows written to {path}")


def main():
    parser = argparse.ArgumentParser(description="Statistical analysis for RQ1–RQ3")
    parser.add_argument(
        "--emit-latex",
        type=Path,
        default=None,
        help=("Write RQ3.2 milestone table LaTeX rows to this path "
              "(e.g. analysis_results/rq3_milestones_rows.tex)"),
    )
    parser.add_argument(
        "--emit-latex-dir",
        type=Path,
        default=None,
        help=("Directory to emit LaTeX rows for tab:rq1-prevalence and "
              "tab:rq1-prevalence-byagent (writes rq1_*.tex inside)."),
    )
    args = parser.parse_args()

    print("Loading feature matrices...\n")

    traj_path = FEATURES_DIR / "trajectory_features.csv"
    pair_path = FEATURES_DIR / "pair_features.csv"

    if not traj_path.exists() or not pair_path.exists():
        print("ERROR: Run build_features.py first")
        sys.exit(1)

    traj_features = load_csv(traj_path)
    pair_features = load_csv(pair_path)

    print(f"Loaded {len(traj_features)} trajectory features, {len(pair_features)} pair features\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rq1_antipattern_prevalence(traj_features, emit_latex_dir=args.emit_latex_dir)
    rq1_within_task_mcnemar(traj_features, emit_results_dir=RESULTS_DIR)
    rq1_within_task_clogit(traj_features, emit_results_dir=RESULTS_DIR)
    rq2_effect_label_signal(pair_features, traj_features=traj_features,
                            emit_latex_dir=args.emit_latex_dir)
    rq3_behavioral_fingerprints(traj_features, pair_features,
                                 emit_latex_dir=args.emit_latex_dir)
    # Tasks 2.3 + 2.4: paired re-analyses. New functions emit *_paired.tex
    # alongside the legacy unpaired files for diffability.
    rq3_fingerprint_paired(traj_features, emit_latex_dir=args.emit_latex_dir)
    rq3_2_milestones(traj_features, emit_latex=args.emit_latex)
    if args.emit_latex is not None:
        paired_milestones_path = args.emit_latex.with_name(
            args.emit_latex.stem + "_paired" + args.emit_latex.suffix
        )
    else:
        # No --emit-latex flag: still write paired milestones into
        # analysis_results/ so the paired view is always emitted.
        paired_milestones_path = RESULTS_DIR / "rq3_milestones_rows_paired.tex"
    rq3_milestones_paired(traj_features, emit_latex=paired_milestones_path)

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"  1. Start Docker and run SWE-bench eval:")
    print(f"     cd experiments/collect")
    print(f"     uv run python scripts/evaluate.py --agent claude_code --evaluate")
    print(f"     uv run python scripts/evaluate.py --agent opencode --evaluate")
    print(f"  2. Copy eval results to experiments/collect/results/eval_<agent>.json")
    print(f"  3. Re-run: python experiments/analyze/build_features.py")
    print(f"  4. Re-run: python experiments/analyze/analyze_rqs.py")


if __name__ == "__main__":
    main()
