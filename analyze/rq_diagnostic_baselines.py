#!/usr/bin/env python3
"""Group-wise diagnostic baselines for trajectory outcome prediction."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYZE_DIR = PROJECT_ROOT / "experiments" / "analyze"
FEATURES = ANALYZE_DIR / "features" / "trajectory_features.csv"
RESULTS_DIR = ANALYZE_DIR / "analysis_results"

N_FOLDS = 5
RANDOM_SEED = 42


def load_rows() -> list[dict[str, str]]:
    if not FEATURES.exists():
        raise SystemExit(f"Missing feature matrix: {FEATURES}")
    with FEATURES.open(newline="") as f:
        rows = list(csv.DictReader(f))
    labeled = [r for r in rows if r.get("resolved") in ("True", "False")]
    if len(labeled) < 100:
        raise SystemExit(f"Only {len(labeled)} labeled rows; expected the Verified corpus.")
    return labeled


def numeric_matrix(rows: list[dict[str, str]], cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[float(r.get(c, 0) or 0) for c in cols] for r in rows], dtype=float)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array([1 if r["resolved"] == "True" else 0 for r in rows], dtype=int)
    return x, y


def auc_mann_whitney(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=float)
    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int = 500,
    alpha: float = 0.05,
) -> tuple[float, float]:
    rng = np.random.default_rng(RANDOM_SEED)
    unique_groups, inv = np.unique(groups, return_inverse=True)
    group_rows = [np.where(inv == idx)[0] for idx in range(len(unique_groups))]
    aucs: list[float] = []
    for _ in range(n_bootstrap):
        sampled = rng.integers(0, len(unique_groups), size=len(unique_groups))
        idx = np.concatenate([group_rows[g] for g in sampled])
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(auc_mann_whitney(y_true[idx], y_score[idx]))
    if not aucs:
        return float("nan"), float("nan")
    return (
        float(np.percentile(aucs, 100 * alpha / 2)),
        float(np.percentile(aucs, 100 * (1 - alpha / 2))),
    )


def grouped_oof(rows: list[dict[str, str]], cols: list[str], groups: np.ndarray) -> dict:
    x, y = numeric_matrix(rows, cols)
    oof = np.zeros(len(y), dtype=float)
    fold_aucs: list[float] = []
    for train_idx, test_idx in grouped_kfold_indices(groups, N_FOLDS):
        oof[test_idx] = fit_logistic_predict(x[train_idx], y[train_idx], x[test_idx])
        fold_aucs.append(auc_mann_whitney(y[test_idx], oof[test_idx]))

    pooled = auc_mann_whitney(y, oof)
    ci_lo, ci_hi = bootstrap_auc_ci(y, oof, groups)
    return {
        "n_features": len(cols),
        "features": cols,
        "pooled_auc": round(pooled, 4),
        "mean_fold_auc": round(float(np.mean(fold_aucs)), 4),
        "std_fold_auc": round(float(np.std(fold_aucs)), 4),
        "ci95_task_bootstrap": [round(ci_lo, 4), round(ci_hi, 4)],
    }


def grouped_kfold_indices(groups: np.ndarray, n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic task-grouped folds without depending on scikit-learn."""
    unique = sorted(set(str(g) for g in groups))
    rng = np.random.default_rng(RANDOM_SEED)
    shuffled = np.array(unique, dtype=object)
    rng.shuffle(shuffled)
    folds = np.array_split(shuffled, n_folds)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in folds:
        test_groups = set(str(g) for g in fold)
        test_mask = np.array([str(g) in test_groups for g in groups], dtype=bool)
        train_idx = np.where(~test_mask)[0]
        test_idx = np.where(test_mask)[0]
        out.append((train_idx, test_idx))
    return out


def fit_logistic_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """Fit a small L2-logistic model and return probabilities for x_test.

    This deliberately avoids scikit-learn so the artifact does not depend on a
    platform OpenMP runtime.  The model is equivalent in spirit to the existing
    RQ2 logistic baseline: z-score features on the training fold, add an
    intercept, and fit a penalized logistic objective.
    """
    from scipy.optimize import minimize
    from scipy.special import expit

    mu = x_train.mean(axis=0)
    sigma = x_train.std(axis=0)
    sigma[sigma == 0] = 1.0
    xtr = (x_train - mu) / sigma
    xte = (x_test - mu) / sigma
    xtr = np.column_stack([np.ones(len(xtr)), xtr])
    xte = np.column_stack([np.ones(len(xte)), xte])
    alpha = 1.0

    def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = xtr @ w
        p = expit(z)
        # Stable logistic loss: log(1 + exp(z)) - y*z
        loss = float(np.logaddexp(0.0, z).sum() - (y_train * z).sum())
        reg = 0.5 * alpha * float(np.dot(w[1:], w[1:]))
        grad = xtr.T @ (p - y_train)
        grad[1:] += alpha * w[1:]
        return loss + reg, grad

    init = np.zeros(xtr.shape[1], dtype=float)
    opt = minimize(objective, init, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    if not opt.success:
        # Degenerate feature families can still be ranked by the class prior.
        prior = float(y_train.mean())
        return np.full(len(x_test), prior, dtype=float)
    return expit(xte @ opt.x)


def present_columns(rows: list[dict[str, str]], candidates: Iterable[str]) -> list[str]:
    available = set(rows[0])
    return [c for c in candidates if c in available]


def main() -> None:
    rows = load_rows()
    groups = np.array([r["instance_id"] for r in rows])
    n_tasks = len(set(groups))

    process_cols = present_columns(
        rows,
        [
            "num_steps",
            "total_tokens",
            "wall_clock_s",
            "total_duration_s",
            "tool_success_rate",
            "tool_call_count",
            "avg_step_duration",
        ],
    )
    effect_cols = present_columns(
        rows,
        [
            "eff_survived_pct",
            "eff_failed_pct",
            "eff_reverted_pct",
            "eff_justified_pct",
            "eff_recorded_pct",
            "eff_off_anchor_pct",
            "eff_harmful_ratio",
        ],
    )
    milestone_cols = present_columns(
        rows,
        [
            "n_anchor_files",
            "m1_first_anchor_read_reached",
            "m1_first_anchor_read_step",
            "m2_first_anchor_write_reached",
            "m2_first_anchor_write_step",
            "m3_all_anchors_written_reached",
            "m3_all_anchors_written_step",
            "m4_first_passing_validation_reached",
            "m4_first_passing_validation_step",
            "m5_first_justified_reached",
            "m5_first_justified_step",
        ],
    )
    detector_cols = [
        c
        for c in rows[0]
        if c.startswith("det_") and c not in {"det_s_total", "det_h_total"}
    ] + present_columns(rows, ["det_s_total", "det_h_total", "has_any_s", "has_any_h"])

    feature_sets = {
        "traditional_process": process_cols,
        "anchor_milestone_proxy": milestone_cols,
        "effect_labels": effect_cols,
        "traceprobe_detectors": detector_cols,
        "traceprobe_all_no_identity": process_cols + milestone_cols + effect_cols + detector_cols,
    }

    results = {
        "n": len(rows),
        "n_tasks": n_tasks,
        "n_folds": N_FOLDS,
        "random_seed": RANDOM_SEED,
        "feature_sets": {},
    }

    for name, cols in feature_sets.items():
        results["feature_sets"][name] = grouped_oof(rows, cols, groups)

    base_auc = results["feature_sets"]["traditional_process"]["pooled_auc"]
    for summary in results["feature_sets"].values():
        summary["delta_vs_traditional_process"] = round(summary["pooled_auc"] - base_auc, 4)

    lines = [
        "Diagnostic baseline comparison (task-grouped 5-fold CV)",
        "=" * 72,
        f"Rows: {len(rows)} trajectories across {n_tasks} tasks",
        "",
        f"{'feature family':<30} {'features':>8} {'AUC':>8} {'95% CI':>19} {'delta':>8}",
        "-" * 82,
    ]
    for name, summary in results["feature_sets"].items():
        ci = summary["ci95_task_bootstrap"]
        lines.append(
            f"{name:<30} {summary['n_features']:>8} {summary['pooled_auc']:>8.3f} "
            f"[{ci[0]:.3f}, {ci[1]:.3f}] {summary['delta_vs_traditional_process']:>8.3f}"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- Folds are grouped by task, so all agent trajectories for a task remain in",
            "  the same train or test fold.",
            "- No agent identity features are included; the comparison asks whether",
            "  trajectory evidence adds signal beyond generic process telemetry.",
            "- This is a diagnostic comparison for construct usefulness, not a claim that",
            "  TraceProbe is a deployable outcome predictor.",
        ]
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "diagnostic_baselines.json").write_text(json.dumps(results, indent=2))
    (RESULTS_DIR / "diagnostic_baselines.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
