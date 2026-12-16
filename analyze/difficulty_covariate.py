#!/usr/bin/env python3
"""Re-run RQ1 detector-failure association controlling for task difficulty."""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
FEATURES_DIR = HERE / "features"
RESULTS_DIR = HERE / "analysis_results"
FEATURES_CSV = FEATURES_DIR / "trajectory_features.csv"
OUT_JSON = RESULTS_DIR / "rq1_difficulty_controlled.json"

# Per-task GROUND-TRUTH metadata (gold patch + grading test lists +
# problem_statement + repo), one JSON file per standard SWE-bench instance_id.
# This is the LABEL-INDEPENDENT difficulty source: every field is a fixed
# property of the benchmark instance, authored before any agent ran and
# identical across all 5 bundles and across resolved/failed trajectories.
REQUIREMENTS_DIR = REPO_ROOT / "data" / "requirements"

BUNDLES: tuple[str, ...] = (
    "claude_code",
    "codex",
    "opencode_glm",
    "opencode_gpt",
    "opencode_opus",
)


# ---------------------------------------------------------------------------
# Pure helpers (no I/O; smoke-testable)
# ---------------------------------------------------------------------------

def detector_column(pid: str) -> str:
    """Map a kebab-case catalog id to its trajectory_features.csv column."""
    return f"det_{pid.replace('-', '_')}"


def compute_difficulty_proxy(rows: Sequence[dict]) -> dict[str, int]:
    """Per-task difficulty proxy = count of bundles (0-5) that resolved the task.

    Includes ALL bundles. Kept for backward compatibility with prior sanity-
    check runs; for the primary analysis use ``compute_difficulty_loo`` instead
    (avoids partial-collider bias from the focal trajectory's own outcome).
    """
    per_task: dict[str, set[str]] = {}
    for r in rows:
        iid = r["instance_id"]
        if r.get("resolved") == "True":
            per_task.setdefault(iid, set()).add(r["agent"])
        else:
            per_task.setdefault(iid, set())
    return {iid: len(agents) for iid, agents in per_task.items()}


def compute_difficulty_loo(rows: Sequence[dict]) -> dict[tuple[str, str], int]:
    """Per-(task, bundle) leave-one-bundle-out difficulty proxy in {0..n_bundles-1}.

    For trajectory (task=T, bundle=B), the proxy is the count of OTHER bundles
    that resolved T. This makes the proxy exogenous to the focal trajectory's
    own outcome (under within-task pairing) and avoids the partial-collider
    issue of the all-bundles proxy.
    """
    per_task: dict[str, set[str]] = {}
    for r in rows:
        iid = r["instance_id"]
        if r.get("resolved") == "True":
            per_task.setdefault(iid, set()).add(r["agent"])
        else:
            per_task.setdefault(iid, set())
    out: dict[tuple[str, str], int] = {}
    for iid, resolved_bundles in per_task.items():
        for bundle in BUNDLES:
            out[(iid, bundle)] = len(resolved_bundles - {bundle})
    return out


# ---------------------------------------------------------------------------
# LABEL-INDEPENDENT difficulty (replaces the leaky outcome-derived proxy)
# ---------------------------------------------------------------------------

def _count_list_field(v) -> int:
    """len() of a FAIL_TO_PASS/PASS_TO_PASS field stored as list OR JSON string."""
    if isinstance(v, str):
        v = json.loads(v)
    return len(v)


def parse_gold_patch(patch: str) -> dict[str, int]:
    """Parse a unified-diff gold patch into structural size signals.

    files = count of ``^diff --git`` lines.
    hunks = count of ``^@@`` lines.
    loc   = count of added/removed lines, EXCLUDING the ``+++``/``---`` file
            headers (otherwise every file adds a spurious +1/-1).
    All three are properties of the GOLD reference fix, never of any agent.
    """
    files = len(re.findall(r"^diff --git ", patch, re.M))
    hunks = len(re.findall(r"^@@ ", patch, re.M))
    loc = 0
    for line in patch.split("\n"):
        if line.startswith("+") and not line.startswith("+++"):
            loc += 1
        elif line.startswith("-") and not line.startswith("---"):
            loc += 1
    return {"gold_loc": loc, "gold_files": files, "gold_hunks": hunks}


def load_task_metadata(
    instance_ids: Iterable[str],
    requirements_dir: Path = REQUIREMENTS_DIR,
) -> dict[str, dict[str, float]]:
    """Read per-task GROUND-TRUTH metadata for the given instance_ids.

    Returns dict[instance_id] -> {gold_loc, gold_files, gold_hunks, n_f2p,
    n_p2p, ps_len, repo}. Joins on the STANDARD SWE-bench instance_id
    (``astropy__astropy-14598``), the same key as trajectory_features.csv.
    Raises loudly on any missing file — a partial join must fail, not
    silently inject difficulty=0 and re-bias the control.
    """
    meta: dict[str, dict[str, float]] = {}
    for iid in set(instance_ids):
        path = requirements_dir / f"{iid}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"no requirements file for instance_id {iid!r} at {path} — "
                "label-independent difficulty join is incomplete; refusing to "
                "silently zero-fill"
            )
        d = json.loads(path.read_text())
        gold = parse_gold_patch(d["gold_patch"])
        meta[iid] = {
            "gold_loc": float(gold["gold_loc"]),
            "gold_files": float(gold["gold_files"]),
            "gold_hunks": float(gold["gold_hunks"]),
            "n_f2p": float(_count_list_field(d["FAIL_TO_PASS"])),
            "n_p2p": float(_count_list_field(d["PASS_TO_PASS"])),
            "ps_len": float(len(d.get("problem_statement", ""))),
            "repo": d.get("repo", ""),
        }
    return meta


def load_label_independent_difficulty(
    rows: Sequence[dict],
    covariate: str = "gold_loc",
    requirements_dir: Path = REQUIREMENTS_DIR,
) -> dict[str, float]:
    """Primary control: dict[instance_id] -> log1p(<covariate>) (continuous).

    ``covariate`` selects the size signal: ``gold_loc`` (default, primary),
    ``gold_files``, ``gold_hunks``, ``n_f2p``. The value is pre-logged here
    (heavy-tailed counts; raw values ill-condition the GLM) so build_design's
    float() cast passes it straight through. Keyed by instance_id alone — NOT
    (instance_id, bundle) — which is itself a no-leakage tell: a pure task
    property cannot carry any per-trajectory outcome.

    This REPLACES compute_difficulty_loo as the primary proxy: the LOO proxy
    is built from r['resolved']=='True' (the dependent variable of sibling
    trajectories), so conditioning on it conditions partly on the answer.
    This covariate reads ZERO outcome/agent fields.
    """
    iids = {r["instance_id"] for r in rows}
    meta = load_task_metadata(iids, requirements_dir)
    return {iid: math.log1p(m[covariate]) for iid, m in meta.items()}


def load_multi_covariate_difficulty(
    rows: Sequence[dict],
    covariates: Sequence[str] = ("gold_loc", "gold_files", "gold_hunks", "n_f2p"),
    requirements_dir: Path = REQUIREMENTS_DIR,
) -> dict[str, list[float]]:
    """Robustness control: dict[instance_id] -> [log1p(c) for c in covariates]."""
    iids = {r["instance_id"] for r in rows}
    meta = load_task_metadata(iids, requirements_dir)
    return {
        iid: [math.log1p(m[c]) for c in covariates] for iid, m in meta.items()
    }


def build_design(
    rows: Sequence[dict],
    detector_col: str | None,
    difficulty: dict[str, int] | dict[tuple[str, str], int] | dict[str, list[float]],
    bundles: Sequence[str] = BUNDLES,
    repo_by_task: dict[str, str] | None = None,
):
    """Build (y, X) for a logistic fit.

    Columns of X (in order):
      0:                   intercept
      1..d:                difficulty covariate(s) — one column for a scalar
                           dict[task]->float, d columns for a multi-covariate
                           dict[task]->list[float]; legacy int proxies still
                           flow through as a single float column
      next k:              one-hot for each non-reference bundle (reference =
                           bundles[0]); k = len(bundles) - 1
      next r (optional):   one-hot repo fixed effects (reference = first repo
                           alphabetically) when ``repo_by_task`` is given
      last (full only):    detector indicator (0/1)

    The detector indicator is ALWAYS the final column, so ``fit_logit_pair``'s
    ``X_full[:, -1]`` continues to address it regardless of how many
    difficulty / repo columns precede it.

    Returns ``(y, X, n_used)``. Rows missing the resolved label or with an
    unknown bundle are dropped.

    When ``detector_col`` is None the design has no detector column (null
    model). When the detector column is missing from the row, the indicator
    is treated as 0 — matches ``analyze_rqs.py``'s ``r.get(col, 0)`` pattern
    and lets the script gracefully tolerate legacy CSVs whose detector
    columns have been renamed in the catalog.
    """
    import numpy as np

    bundle_index = {b: i for i, b in enumerate(bundles)}

    keyed_by_tuple = bool(difficulty) and isinstance(
        next(iter(difficulty.keys())), tuple
    )
    sample_val = next(iter(difficulty.values())) if difficulty else 0.0
    multi = isinstance(sample_val, (list, tuple))
    n_diff_cols = len(sample_val) if multi else 1

    # Stable repo one-hot ordering (reference = first repo alphabetically).
    repo_levels: list[str] = []
    if repo_by_task:
        repo_levels = sorted(set(repo_by_task.values()))
    repo_index = {rp: i for i, rp in enumerate(repo_levels)}

    ys: list[int] = []
    xs: list[list[float]] = []
    for r in rows:
        if r.get("resolved") not in ("True", "False"):
            continue
        bundle = r.get("agent")
        if bundle not in bundle_index:
            continue
        y = 1 if r["resolved"] == "True" else 0
        iid = r["instance_id"]
        # Support shapes: dict[(task,bundle)] (legacy LOO proxy),
        # dict[task]->scalar (primary label-independent covariate), and
        # dict[task]->list[float] (multi-covariate robustness spec).
        if keyed_by_tuple:
            diff_cols = [float(difficulty.get((iid, bundle), 0))]  # type: ignore[arg-type]
        elif multi:
            diff_cols = [float(v) for v in difficulty.get(iid, [0.0] * n_diff_cols)]  # type: ignore[arg-type]
        else:
            diff_cols = [float(difficulty.get(iid, 0))]  # type: ignore[arg-type]

        one_hot = [0.0] * (len(bundles) - 1)
        bi = bundle_index[bundle]
        if bi > 0:
            one_hot[bi - 1] = 1.0

        repo_hot: list[float] = []
        if repo_levels:
            repo_hot = [0.0] * (len(repo_levels) - 1)
            rp = repo_by_task.get(iid, "")
            ri = repo_index.get(rp)
            if ri is not None and ri > 0:
                repo_hot[ri - 1] = 1.0

        row_x: list[float] = [1.0] + diff_cols + one_hot + repo_hot
        if detector_col is not None:
            fires = 1 if int(r.get(detector_col, 0) or 0) > 0 else 0
            row_x.append(float(fires))
        ys.append(y)
        xs.append(row_x)
    return np.asarray(ys, dtype=float), np.asarray(xs, dtype=float), len(ys)


def fit_logit(y, X):
    """Fit a binary logit via statsmodels GLM(Binomial); return result object.

    GLM is used instead of Logit because it converges more reliably on
    bundle-fixed-effect designs where some bundles can be near-separated for
    rarely-firing detectors.
    """
    import statsmodels.api as sm

    model = sm.GLM(y, X, family=sm.families.Binomial())
    return model.fit(disp=False, maxiter=100)


def fit_logit_pair(
    rows: Sequence[dict],
    detector_col: str,
    difficulty_by_task: dict[str, int],
    bundles: Sequence[str] = BUNDLES,
    repo_by_task: dict[str, str] | None = None,
) -> dict:
    """Fit nested null/full logits and return detector effect + LR test.

    Returns a dict with: ``n``, ``det_coef``, ``det_ci95``, ``ll_null``,
    ``ll_full``, ``lr_chi2``, ``lr_p``. NaN-safe: returns NaN coef + p=1.0
    when the detector never fires (the full model degenerates to the null).

    The LR test on the detector df is unchanged from the leaky-proxy version:
    null = resolved ~ difficulty + C(bundle) [+ C(repo)]; full adds
    detector_fires; chi2(1) on -2*(ll_null - ll_full). Only what feeds the
    difficulty column(s) changes.
    """
    import numpy as np
    from scipy.stats import chi2

    y, X_full, n = build_design(
        rows, detector_col, difficulty_by_task, bundles, repo_by_task
    )
    _, X_null, _ = build_design(
        rows, None, difficulty_by_task, bundles, repo_by_task
    )

    if n == 0:
        return {
            "n": 0, "det_coef": float("nan"), "det_ci95": [float("nan")] * 2,
            "ll_null": float("nan"), "ll_full": float("nan"),
            "lr_chi2": float("nan"), "lr_p": float("nan"),
        }
    det_col_vec = X_full[:, -1]
    if det_col_vec.sum() == 0 or det_col_vec.sum() == n:
        # Detector never fires (or fires on every trajectory) — the full model
        # is unidentifiable on the detector column; we collapse to null.
        res_null = fit_logit(y, X_null)
        return {
            "n": int(n),
            "det_coef": float("nan"),
            "det_ci95": [float("nan"), float("nan")],
            "ll_null": float(res_null.llf),
            "ll_full": float(res_null.llf),
            "lr_chi2": 0.0,
            "lr_p": 1.0,
        }

    res_null = fit_logit(y, X_null)
    res_full = fit_logit(y, X_full)
    coef = float(res_full.params[-1])
    se = float(res_full.bse[-1])
    ci_lo = coef - 1.959963984540054 * se
    ci_hi = coef + 1.959963984540054 * se
    lr = -2.0 * (float(res_null.llf) - float(res_full.llf))
    if lr < 0:  # numerical noise on essentially-equal log-likelihoods
        lr = 0.0
    p_lr = float(chi2.sf(lr, df=1))
    return {
        "n": int(n),
        "det_coef": coef,
        "det_ci95": [ci_lo, ci_hi],
        "ll_null": float(res_null.llf),
        "ll_full": float(res_full.llf),
        "lr_chi2": float(lr),
        "lr_p": p_lr,
    }


def uncontrolled_fisher(rows: Sequence[dict], detector_col: str) -> dict:
    """Recompute the 2x2 Fisher OR + p for the resolved-vs-failed pool.

    Mirrors ``analyze_rqs.rq1_antipattern_prevalence``'s table construction
    so the JSON's ``uncontrolled_or`` / ``uncontrolled_p`` are directly
    comparable to the values emitted into ``rq1_prevalence_rows.tex``.
    """
    from scipy.stats import fisher_exact

    res_with = res_without = fail_with = fail_without = 0
    for r in rows:
        if r.get("resolved") not in ("True", "False"):
            continue
        fires = int(r.get(detector_col, 0) or 0) > 0
        if r["resolved"] == "True":
            if fires:
                res_with += 1
            else:
                res_without += 1
        else:
            if fires:
                fail_with += 1
            else:
                fail_without += 1
    table = [[res_with, res_without], [fail_with, fail_without]]
    if (res_with + fail_with) == 0:
        return {"or": float("nan"), "p": float("nan"), "fired": False}
    odds_ratio, p_val = fisher_exact(table)
    return {"or": float(odds_ratio), "p": float(p_val), "fired": True}


def covariate_self_strength(
    rows: Sequence[dict],
    difficulty_by_task: dict[str, float],
    bundles: Sequence[str] = BUNDLES,
) -> dict:
    """Audit the difficulty covariate's OWN coef/z/p in resolved ~ diff + C(bundle).

    Pre-empts 'is your control even a control?'. For the primary single-scalar
    covariate this reports the first difficulty column (index 1, right after
    the intercept) and the LR of dropping ALL difficulty columns given the
    bundle FE.
    """
    import numpy as np
    from scipy.stats import chi2, norm

    labeled = [r for r in rows if r.get("resolved") in ("True", "False")]
    y, X_full, n = build_design(labeled, None, difficulty_by_task, bundles)
    if n == 0:
        return {}
    # Determine how many difficulty columns precede the bundle one-hot.
    sample_val = next(iter(difficulty_by_task.values()))
    n_diff = len(sample_val) if isinstance(sample_val, (list, tuple)) else 1
    res_full = fit_logit(y, X_full)
    # Null = drop difficulty columns (keep intercept + bundle FE).
    X_bundle_only = np.delete(X_full, list(range(1, 1 + n_diff)), axis=1)
    res_bundle_only = fit_logit(y, X_bundle_only)
    lr = -2.0 * (float(res_bundle_only.llf) - float(res_full.llf))
    if lr < 0:
        lr = 0.0
    out = {
        "n": int(n),
        "n_diff_cols": int(n_diff),
        "lr_chi2_given_bundle_fe": float(lr),
        "lr_p_given_bundle_fe": float(chi2.sf(lr, df=n_diff)),
    }
    # First difficulty column's coef/z/p (the primary covariate).
    coef = float(res_full.params[1])
    se = float(res_full.bse[1])
    z = coef / se if se > 0 else float("nan")
    out["coef"] = coef
    out["z"] = z
    out["p"] = float(2.0 * norm.sf(abs(z)))
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_difficulty_controlled(
    rows: Sequence[dict],
    s_detector_ids: Sequence[str],
    bundles: Sequence[str] = BUNDLES,
    proxy: str = "label_independent_gold_loc",
    repo_fe: bool = False,
) -> dict:
    """Top-level: emit the JSON payload for the [S] detectors over ``rows``.

    ``proxy`` selects the difficulty column source:
      - "label_independent_gold_loc" (DEFAULT, primary): log1p(gold-patch LOC),
        a fixed property of the GOLD reference fix — ZERO outcome leakage.
      - "label_independent_multi": [log1p(gold_loc), gold_files, gold_hunks,
        n_f2p] robustness spec.
      - "label_independent_<gold_files|gold_hunks|n_f2p>": single-covariate
        sensitivity arms.
      - "leaky_loo": leave-one-bundle-out resolved-bundle-count — LEAKY,
        outcome-derived; retained ONLY as a sanity-check comparison.
      - "leaky_allbundles": all-bundles resolved-bundle-count — LEAKY.

    ``repo_fe=True`` adds C(repo) (robustness spec only).
    """
    labeled = [r for r in rows if r.get("resolved") in ("True", "False")]

    difficulty: dict
    self_strength: dict = {}
    if proxy.startswith("label_independent"):
        if proxy == "label_independent_multi":
            difficulty = load_multi_covariate_difficulty(labeled)
            proxy_label = (
                "log1p({gold_loc, gold_files, gold_hunks, n_f2p}) — "
                "label-independent gold/test metadata (multi-covariate)"
            )
        else:
            cov = proxy.replace("label_independent_", "") or "gold_loc"
            if cov == "gold_loc" or proxy == "label_independent_gold_loc":
                cov = "gold_loc"
            difficulty = load_label_independent_difficulty(labeled, covariate=cov)
            proxy_label = (
                f"log1p({cov}) — label-independent gold/test metadata "
                "(data/requirements/<instance_id>.json)"
            )
        self_strength = covariate_self_strength(labeled, difficulty, bundles)
        n_tasks = len(difficulty)
    elif proxy == "leaky_loo":
        difficulty = compute_difficulty_loo(labeled)
        proxy_label = (
            "leave-one-bundle-out resolved-bundle-count (0-4) — "
            "LEAKY/OUTCOME-DERIVED, sanity-check only"
        )
        n_tasks = len({k[0] for k in difficulty.keys()})
    elif proxy == "leaky_allbundles":
        difficulty = compute_difficulty_proxy(labeled)
        proxy_label = (
            "all-bundles resolved-bundle-count (0-5) — "
            "LEAKY/OUTCOME-DERIVED, sanity-check only"
        )
        n_tasks = len(difficulty)
    else:
        raise ValueError(f"unknown proxy {proxy!r}")

    repo_by_task: dict[str, str] | None = None
    if repo_fe:
        meta = load_task_metadata({r["instance_id"] for r in labeled})
        repo_by_task = {iid: m["repo"] for iid, m in meta.items()}

    payload: dict = {
        "n_tasks": n_tasks,
        "n_trajectories": len(labeled),
        "proxy": proxy,
        "difficulty_proxy": proxy_label,
        "difficulty_covariate": proxy_label,
        "repo_fe": bool(repo_fe),
        "label_independent": bool(proxy.startswith("label_independent")),
        "bundles": list(bundles),
        "detectors": {},
    }
    if self_strength:
        payload["covariate_self_coef"] = self_strength.get("coef")
        payload["covariate_self_z"] = self_strength.get("z")
        payload["covariate_self_p"] = self_strength.get("p")
        payload["covariate_self_lr_chi2_given_bundle_fe"] = self_strength.get(
            "lr_chi2_given_bundle_fe"
        )
        payload["covariate_self_lr_p_given_bundle_fe"] = self_strength.get(
            "lr_p_given_bundle_fe"
        )

    for pid in s_detector_ids:
        col = detector_column(pid)
        nested = fit_logit_pair(labeled, col, difficulty, bundles, repo_by_task)
        uncontrolled = uncontrolled_fisher(labeled, col)

        controlled_significant = (
            nested["lr_p"] is not None
            and nested["lr_p"] == nested["lr_p"]  # not NaN
            and nested["lr_p"] < 0.05
        )

        payload["detectors"][pid] = {
            "det_coef": nested["det_coef"],
            "det_ci95": nested["det_ci95"],
            "lr_chi2": nested["lr_chi2"],
            "lr_p": nested["lr_p"],
            "controlled_significant": bool(controlled_significant),
            "uncontrolled_or": uncontrolled["or"],
            "uncontrolled_p": uncontrolled["p"],
        }
    return payload


def _load_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def main() -> int:
    sys.path.insert(0, str(REPO_ROOT))
    from traceprobe.core.catalog import by_band

    s_ids = [p.id for p in by_band("[S]")]

    if not FEATURES_CSV.exists():
        print(f"[error] features CSV not found: {FEATURES_CSV}", file=sys.stderr)
        return 1

    rows = _load_csv(FEATURES_CSV)
    payload = run_difficulty_controlled(rows, s_ids)

    bundle_resolved = Counter(
        r["agent"] for r in rows if r.get("resolved") == "True"
    )
    bundle_total = Counter(r["agent"] for r in rows)
    payload["bundle_resolve_rates"] = {
        b: {
            "resolved": bundle_resolved.get(b, 0),
            "total": bundle_total.get(b, 0),
        }
        for b in BUNDLES
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    print(
        f"wrote {OUT_JSON} — {len(payload['detectors'])} [S] detectors over "
        f"{payload['n_tasks']} tasks / {payload['n_trajectories']} labeled trajectories"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
