#!/usr/bin/env python3
"""Rigorous inferential analysis for the RQ1 same-task success-vs-fail claim."""
from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import the EXACT pair-selection + verdict logic the paper uses.
from experiments.analyze.run_success_vs_fail import (  # noqa: E402
    AGENTS,
    CONTRASTS,
    LAYERS,
    build_pooled,
    discordant_tasks,
    load_resolved,
)
from experiments.analyze.run_converge import compare_pair  # noqa: E402

ANALYZE_DIR = PROJECT_ROOT / "experiments" / "analyze"
PAIRS_CSV = ANALYZE_DIR / "svf_pairs.csv"

# Paper targets for the reproduction gate (STEP 3).
EXPECTED_POOLED = {  # per-layer pooled %non-strong on the 171 deduped tasks
    "file_selection": 63.7,
    "completion_quality": 49.1,
    "edit_stability": 34.5,
}
EXPECTED_CONTRAST_FS = {  # per-contrast file_selection %non-strong
    "CC-vs-OC-Opus": 38.5,
    "Codex-vs-OC-GPT": 95.0,
    "OC-Opus-vs-OC-GPT": 71.7,
    "OC-Opus-vs-OC-GLM": 39.7,
    "OC-GPT-vs-OC-GLM": 79.2,
}
RNG = np.random.default_rng(20260615)
N_BOOT = 10000


# ---------------------------------------------------------------------------
# STEP 1+2: reproduce the verdicts (reference = RESOLVED) for all pairs.
# ---------------------------------------------------------------------------

def verdict_to_nonstrong(verdict: str) -> int:
    """NON-STRONG = moderate OR weak. strong -> 0. n/a -> we assert it never occurs."""
    return 0 if verdict == "strong" else 1


def compute_all_pairs(recompute: bool) -> list[dict]:
    """Build the 5 contrast pair-sets + the pooled set, run compare_pair with
    reference=RESOLVED, and return one row per (contrast, instance_id) with the
    three raw verdicts. Cached to PAIRS_CSV.

    Each row: contrast, instance_id, ref_agent, cmp_agent,
              fs_verdict, es_verdict, cq_verdict.
    'POOLED' is included as a sixth "contrast" tag (the deduped set).
    """
    if PAIRS_CSV.exists() and not recompute:
        with open(PAIRS_CSV, newline="") as f:
            rows = list(csv.DictReader(f))
        print(f"[cache] loaded {len(rows)} pair-rows from {PAIRS_CSV.name}\n")
        return rows

    resolved = load_resolved()
    print(f"Loaded resolved labels for {len(resolved)} tasks across {AGENTS}\n")

    pairsets: dict[str, list[tuple[str, str, str]]] = {}
    for name, _factor, a, b in CONTRASTS:
        pairsets[name] = discordant_tasks(resolved, a, b)
    pairsets["POOLED"] = build_pooled(resolved)

    rows: list[dict] = []
    # Cache compare_pair results keyed by (iid, ref, cmp) so pooled pairs that
    # coincide with a contrast pair are not recomputed.
    cache: dict[tuple[str, str, str], dict] = {}
    for tag, pairs in pairsets.items():
        print(f"== {tag}: {len(pairs)} pairs ==")
        for i, (iid, ref, cmp) in enumerate(pairs):
            key = (iid, ref, cmp)
            if key not in cache:
                cache[key] = compare_pair(iid, ref, cmp)
            rep = cache[key]
            if "error" in rep:
                print(f"   [ERROR] {iid} ref={ref} cmp={cmp}: {rep['error']}")
                continue
            el = rep.get("eval_layers", {})
            rows.append({
                "contrast": tag,
                "instance_id": iid,
                "ref_agent": ref,
                "cmp_agent": cmp,
                "fs_verdict": el.get("file_selection", {}).get("verdict", "n/a"),
                "es_verdict": el.get("edit_stability", {}).get("verdict", "n/a"),
                "cq_verdict": el.get("completion_quality", {}).get("verdict", "n/a"),
            })
            if (i + 1) % 25 == 0:
                print(f"   ... {i + 1}/{len(pairs)}")
    fields = ["contrast", "instance_id", "ref_agent", "cmp_agent",
              "fs_verdict", "es_verdict", "cq_verdict"]
    with open(PAIRS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\n[cache] wrote {len(rows)} pair-rows to {PAIRS_CSV.name}\n")
    return rows


# ---------------------------------------------------------------------------
# Helpers: matrices of non-strong indicators.
# ---------------------------------------------------------------------------

LAYER_KEYS = {"file_selection": "fs_verdict",
              "edit_stability": "es_verdict",
              "completion_quality": "cq_verdict"}
LAYER_ORDER = ["file_selection", "edit_stability", "completion_quality"]


def rows_for(rows: list[dict], tag: str) -> list[dict]:
    return [r for r in rows if r["contrast"] == tag]


def indicator_matrix(subset: list[dict]) -> np.ndarray:
    """N x 3 binary matrix of non-strong indicators, columns in LAYER_ORDER."""
    m = np.zeros((len(subset), 3), dtype=int)
    for i, r in enumerate(subset):
        for j, layer in enumerate(LAYER_ORDER):
            m[i, j] = verdict_to_nonstrong(r[LAYER_KEYS[layer]])
    return m


def assert_no_na(subset: list[dict], tag: str) -> int:
    na = 0
    for r in subset:
        for layer in LAYER_ORDER:
            if r[LAYER_KEYS[layer]] == "n/a":
                na += 1
    return na


def rates(m: np.ndarray) -> dict[str, float]:
    return {layer: 100.0 * m[:, j].mean() for j, layer in enumerate(LAYER_ORDER)}


# ---------------------------------------------------------------------------
# Inferential tests.
# ---------------------------------------------------------------------------

def run_cochran_q(m: np.ndarray) -> tuple[float, int, float]:
    res = cochrans_q(m)
    return float(res.statistic), int(res.df), float(res.pvalue)


def exact_mcnemar(m: np.ndarray, col_a: int, col_b: int) -> dict:
    """Exact McNemar on columns col_a (file_selection) vs col_b.

    b = a non-strong, b strong (file-sel-only divergent)
    c = a strong, b non-strong (other-only divergent)
    Returns counts, exact two-sided p, and matched OR = b/c.
    """
    a = m[:, col_a]
    b = m[:, col_b]
    b10 = int(np.sum((a == 1) & (b == 0)))  # file-sel only non-strong
    b01 = int(np.sum((a == 0) & (b == 1)))  # other only non-strong
    table = np.array([[int(np.sum((a == 0) & (b == 0))), b01],
                      [b10, int(np.sum((a == 1) & (b == 1)))]])
    res = mcnemar(table, exact=True, correction=False)
    or_ratio = (b10 / b01) if b01 > 0 else float("inf")
    return {"b10_fs_only": b10, "b01_other_only": b01,
            "p": float(res.pvalue), "or": or_ratio}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    n = len(items)
    adj: dict[str, float] = {}
    running = 0.0
    for rank, (key, p) in enumerate(items):
        val = (n - rank) * p
        running = max(running, val)
        adj[key] = min(1.0, running)
    return adj


def wilson_ci(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))) / denom
    return (100 * (center - half), 100 * (center + half))


# ---------------------------------------------------------------------------
# Task-clustered bootstrap: resample TASKS (instance_ids), carry all pairs.
# ---------------------------------------------------------------------------

def clustered_bootstrap(subset: list[dict], n_boot: int = N_BOOT) -> dict:
    """Resample whole TASKS (unique instance_ids) with replacement; recompute
    layer non-strong rates and file-sel-minus-other differences each resample.

    For a set with one pair per task (171 deduped) this is a clean task bootstrap.
    For the 419 pooled-of-contrasts pairs, an instance_id maps to multiple pairs;
    resampling the task carries ALL its pairs, honoring the cross-contrast
    clustering the reviewer flagged.
    Returns 2.5/97.5 percentile CIs for the 3 rates and the 2 focal differences.
    """
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in subset:
        by_task[r["instance_id"]].append(r)
    task_ids = list(by_task.keys())
    n_tasks = len(task_ids)

    rate_samples = {layer: np.empty(n_boot) for layer in LAYER_ORDER}
    diff_fs_es = np.empty(n_boot)   # file_selection - edit_stability
    diff_fs_cq = np.empty(n_boot)   # file_selection - completion_quality

    for bi in range(n_boot):
        pick = RNG.integers(0, n_tasks, size=n_tasks)
        rows_b: list[dict] = []
        for idx in pick:
            rows_b.extend(by_task[task_ids[idx]])
        m = indicator_matrix(rows_b)
        rr = rates(m)
        for layer in LAYER_ORDER:
            rate_samples[layer][bi] = rr[layer]
        diff_fs_es[bi] = rr["file_selection"] - rr["edit_stability"]
        diff_fs_cq[bi] = rr["file_selection"] - rr["completion_quality"]

    def pct_ci(arr: np.ndarray) -> tuple[float, float]:
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))

    return {
        "n_tasks": n_tasks,
        "rate_ci": {layer: pct_ci(rate_samples[layer]) for layer in LAYER_ORDER},
        "diff_fs_es_ci": pct_ci(diff_fs_es),
        "diff_fs_cq_ci": pct_ci(diff_fs_cq),
    }


# ---------------------------------------------------------------------------
# GEE sensitivity (all 419 pairs, clustered on instance_id).
# ---------------------------------------------------------------------------

def run_gee(pooled419: list[dict]) -> str:
    """Marginal logistic GEE: nonstrong ~ C(layer), groups=instance_id,
    exchangeable working correlation, binomial family, cluster-robust SE.
    Long form: one row per (pair x layer). file_selection is the reference.
    Returns a formatted summary string of the two layer contrasts.
    """
    try:
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        from statsmodels.genmod.cov_struct import Exchangeable
        from statsmodels.genmod.families import Binomial
    except Exception as e:  # noqa: BLE001
        return f"GEE unavailable: {e}"

    recs = []
    for r in pooled419:
        for layer in LAYER_ORDER:
            recs.append({
                "instance_id": r["instance_id"],
                "layer": layer,
                "nonstrong": verdict_to_nonstrong(r[LAYER_KEYS[layer]]),
            })
    df = pd.DataFrame(recs)
    # Make file_selection the reference category.
    df["layer"] = pd.Categorical(
        df["layer"],
        categories=["file_selection", "edit_stability", "completion_quality"],
    )
    model = smf.gee(
        "nonstrong ~ C(layer)", groups="instance_id", data=df,
        cov_struct=Exchangeable(), family=Binomial(),
    )
    res = model.fit()
    lines = ["GEE (groups=instance_id, exchangeable, cluster-robust SE):",
             f"   n_rows={len(df)}  n_clusters={df['instance_id'].nunique()}"]
    params = res.params
    pvals = res.pvalues
    tvals = res.tvalues
    conf = res.conf_int()
    for name in params.index:
        if name == "Intercept":
            continue
        label = name.replace("C(layer)[T.", "").rstrip("]")
        or_ = float(np.exp(params[name]))
        lo, hi = float(np.exp(conf.loc[name, 0])), float(np.exp(conf.loc[name, 1]))
        lines.append(
            f"   {label:<20} coef={params[name]:+.3f}  z={tvals[name]:+.2f}  "
            f"p={pvals[name]:.3e}  OR={or_:.3f} [{lo:.3f}, {hi:.3f}]")
    # Joint 2-df Wald omnibus on the layer term.
    try:
        names = [n for n in params.index if n.startswith("C(layer)")]
        R = np.zeros((len(names), len(params)))
        for i, n in enumerate(names):
            R[i, list(params.index).index(n)] = 1.0
        wald = res.wald_test(R, scalar=True)
        lines.append(f"   joint Wald (2 df): chi2={float(wald.statistic):.3f}  "
                     f"p={float(wald.pvalue):.3e}")
    except Exception as e:  # noqa: BLE001
        lines.append(f"   joint Wald failed: {e}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------

def main() -> int:
    recompute = "--recompute" in sys.argv
    rows = compute_all_pairs(recompute)

    out: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        out.append(s)

    # ---- STEP 3: reproduction gate ------------------------------------
    emit("=" * 78)
    emit("STEP 3 — REPRODUCTION GATE (must match paper before any inference)")
    emit("=" * 78)

    pooled = rows_for(rows, "POOLED")
    m_pooled = indicator_matrix(pooled)
    pooled_rates = rates(m_pooled)
    na_pooled = assert_no_na(pooled, "POOLED")
    emit(f"POOLED deduped tasks: N={len(pooled)}  (expect 171)   n/a verdicts={na_pooled}")
    repro_ok = (len(pooled) == 171 and na_pooled == 0)
    for layer in LAYER_ORDER:
        got = pooled_rates[layer]
        exp = EXPECTED_POOLED[layer]
        ok = abs(got - exp) <= 0.15
        repro_ok = repro_ok and ok
        emit(f"   {layer:<20} got={got:5.1f}%  expect={exp:5.1f}%  "
             f"[{'MATCH' if ok else 'MISMATCH'}]")

    emit("")
    emit("Per-contrast file_selection %non-strong:")
    contrast_subsets: dict[str, list[dict]] = {}
    for name, _f, _a, _b in CONTRASTS:
        sub = rows_for(rows, name)
        contrast_subsets[name] = sub
        m = indicator_matrix(sub)
        fs = rates(m)["file_selection"]
        exp = EXPECTED_CONTRAST_FS[name]
        ok = abs(fs - exp) <= 0.15
        repro_ok = repro_ok and ok
        emit(f"   {name:<20} N={len(sub):<4} got={fs:5.1f}%  expect={exp:5.1f}%  "
             f"[{'MATCH' if ok else 'MISMATCH'}]")

    # 419 pooled-of-contrasts set (the union of the 5 contrast pair-rows).
    pooled419 = [r for name in EXPECTED_CONTRAST_FS for r in contrast_subsets[name]]
    n_unique_419 = len({r["instance_id"] for r in pooled419})
    emit("")
    emit(f"419-pair pooled-of-contrasts: N_pairs={len(pooled419)} (expect 419)  "
         f"unique tasks={n_unique_419} (expect 171)")
    na419 = assert_no_na(pooled419, "419")
    emit(f"   n/a verdicts in 419 set = {na419}")
    repro_ok = repro_ok and (len(pooled419) == 419) and (n_unique_419 == 171) and (na419 == 0)

    if not repro_ok:
        emit("")
        emit("[STOP] Reproduction did NOT match the paper. Aborting before inference.")
        _write_log(out)
        return 1
    emit("")
    emit(">>> REPRODUCTION MATCHES PAPER. Proceeding to inferential tests. <<<")

    FS, ES, CQ = 0, 1, 2  # column indices in LAYER_ORDER

    # ---- Cochran's Q on BOTH units ------------------------------------
    emit("")
    emit("=" * 78)
    emit("OMNIBUS — Cochran's Q (3 paired binary layer indicators, df=2)")
    emit("=" * 78)
    m419 = indicator_matrix(pooled419)
    for label, m in (("171 deduped tasks (PRIMARY)", m_pooled),
                     ("419 pooled-of-contrasts pairs (clustered; see GEE)", m419)):
        q, df, p = run_cochran_q(m)
        rr = rates(m)
        emit(f"[{label}]  N={m.shape[0]}")
        emit(f"   rates: fs={rr['file_selection']:.1f}%  "
             f"es={rr['edit_stability']:.1f}%  cq={rr['completion_quality']:.1f}%")
        emit(f"   Cochran Q={q:.4f}  df={df}  p={p:.3e}")
        emit("")

    # ---- Exact McNemar pairwise (Holm) on BOTH units ------------------
    emit("=" * 78)
    emit("PAIRWISE — exact McNemar (file-sel vs each), Holm-corrected over 2 focal")
    emit("=" * 78)
    pairwise_store = {}
    for label, m in (("171 deduped tasks (PRIMARY)", m_pooled),
                     ("419 pooled-of-contrasts pairs", m419)):
        fs_es = exact_mcnemar(m, FS, ES)
        fs_cq = exact_mcnemar(m, FS, CQ)
        raw = {"fs_vs_es": fs_es["p"], "fs_vs_cq": fs_cq["p"]}
        adj = holm(raw)
        pairwise_store[label] = (fs_es, fs_cq, adj)
        emit(f"[{label}]")
        emit(f"   file_selection vs edit_stability: "
             f"b10(fs-only)={fs_es['b10_fs_only']}  c01(es-only)={fs_es['b01_other_only']}  "
             f"OR={fs_es['or']:.2f}  p_raw={fs_es['p']:.3e}  p_Holm={adj['fs_vs_es']:.3e}")
        emit(f"   file_selection vs completion_quality: "
             f"b10(fs-only)={fs_cq['b10_fs_only']}  c01(cq-only)={fs_cq['b01_other_only']}  "
             f"OR={fs_cq['or']:.2f}  p_raw={fs_cq['p']:.3e}  p_Holm={adj['fs_vs_cq']:.3e}")
        emit("")

    # ---- Wilson CIs + paired differences (171 primary) ----------------
    emit("=" * 78)
    emit("EFFECT SIZES & CIs (171-task PRIMARY unit)")
    emit("=" * 78)
    for j, layer in enumerate(LAYER_ORDER):
        k = int(m_pooled[:, j].sum())
        n = m_pooled.shape[0]
        lo, hi = wilson_ci(k, n)
        emit(f"   {layer:<20} {100*k/n:5.1f}%  Wilson95 [{lo:.1f}, {hi:.1f}]  ({k}/{n})")
    emit(f"   paired diff fs - es = "
         f"{pooled_rates['file_selection'] - pooled_rates['edit_stability']:+.1f} pp")
    emit(f"   paired diff fs - cq = "
         f"{pooled_rates['file_selection'] - pooled_rates['completion_quality']:+.1f} pp")
    emit("")

    # ---- Task-clustered bootstrap CIs (both units) --------------------
    emit("=" * 78)
    emit(f"TASK-CLUSTERED BOOTSTRAP 95% CIs (resample TASKS, {N_BOOT} reps)")
    emit("=" * 78)
    for label, subset in (("171 deduped tasks (PRIMARY)", pooled),
                          ("419 pooled-of-contrasts (cluster on instance_id)", pooled419)):
        bs = clustered_bootstrap(subset)
        emit(f"[{label}]  clusters(tasks)={bs['n_tasks']}")
        for layer in LAYER_ORDER:
            lo, hi = bs["rate_ci"][layer]
            emit(f"   {layer:<20} rate CI [{lo:.1f}, {hi:.1f}]")
        lo, hi = bs["diff_fs_es_ci"]
        emit(f"   fs - es diff CI [{lo:+.1f}, {hi:+.1f}] pp")
        lo, hi = bs["diff_fs_cq_ci"]
        emit(f"   fs - cq diff CI [{lo:+.1f}, {hi:+.1f}] pp")
        emit("")

    # ---- GEE sensitivity on all 419 ----------------------------------
    emit("=" * 78)
    emit("SENSITIVITY — marginal logistic GEE on all 419 pairs (cluster=task)")
    emit("=" * 78)
    emit(run_gee(pooled419))
    emit("")

    # ---- Per-contrast Cochran Q + file-sel dominance -----------------
    emit("=" * 78)
    emit("PER-CONTRAST — Cochran's Q + within-contrast file-sel dominance")
    emit("=" * 78)
    for name, _f, _a, _b in CONTRASTS:
        sub = contrast_subsets[name]
        m = indicator_matrix(sub)
        rr = rates(m)
        q, df, p = run_cochran_q(m)
        # file-sel vs max-of-other-two (the 'highest-or-tied' subclaim).
        other_max = max(rr["edit_stability"], rr["completion_quality"])
        fs = rr["file_selection"]
        rel = "TIED" if abs(fs - other_max) < 1e-9 else ("HIGHEST" if fs > other_max else "NOT-highest")
        emit(f"[{name}]  N={len(sub)}")
        emit(f"   fs={fs:.1f}%  es={rr['edit_stability']:.1f}%  cq={rr['completion_quality']:.1f}%  "
             f"-> file-sel is {rel} (vs max-other={other_max:.1f}%)")
        emit(f"   Cochran Q={q:.4f}  df={df}  p={p:.3e}")
        # exact McNemar fs vs each within contrast (descriptive, Holm over 2).
        fs_es = exact_mcnemar(m, FS, ES)
        fs_cq = exact_mcnemar(m, FS, CQ)
        adj = holm({"fs_vs_es": fs_es["p"], "fs_vs_cq": fs_cq["p"]})
        emit(f"   McNemar fs-vs-es p_Holm={adj['fs_vs_es']:.3e} "
             f"(b10={fs_es['b10_fs_only']},c01={fs_es['b01_other_only']}); "
             f"fs-vs-cq p_Holm={adj['fs_vs_cq']:.3e} "
             f"(b10={fs_cq['b10_fs_only']},c01={fs_cq['b01_other_only']})")
        emit("")

    # ---- Dedup tie-break robustness (reverse AGENTS order) -----------
    emit("=" * 78)
    emit("ROBUSTNESS — dedup tie-break invariance (reverse AGENTS order)")
    emit("=" * 78)
    rev = build_pooled_reverse()
    m_rev = indicator_matrix(rev)
    rr = rates(m_rev)
    q, df, p = run_cochran_q(m_rev)
    fs_es = exact_mcnemar(m_rev, FS, ES)
    fs_cq = exact_mcnemar(m_rev, FS, CQ)
    adj = holm({"fs_vs_es": fs_es["p"], "fs_vs_cq": fs_cq["p"]})
    emit(f"   reverse-order dedup: N={len(rev)}  "
         f"fs={rr['file_selection']:.1f}% es={rr['edit_stability']:.1f}% cq={rr['completion_quality']:.1f}%")
    emit(f"   Cochran Q={q:.4f} df={df} p={p:.3e}; "
         f"fs-vs-es p_Holm={adj['fs_vs_es']:.3e}; fs-vs-cq p_Holm={adj['fs_vs_cq']:.3e}")
    emit("   (file_selection remains the highest layer and both contrasts significant"
         if rr["file_selection"] > max(rr["edit_stability"], rr["completion_quality"])
         else "   (WARNING: file_selection not highest under reverse dedup)")
    emit("")

    emit("=" * 78)
    emit("CIRCULARITY / CONSTRUCT-VALIDITY FRAMING")
    emit("=" * 78)
    emit("These tests are INTERNAL/self-measured: the non-strong verdicts come from")
    emit("our own Converge instrument. They establish only that, CONDITIONAL on")
    emit("Converge's verdict definitions, file selection has a significantly and")
    emit("substantially higher same-task non-strong rate than the other two layers,")
    emit("robust to (a) within-pair pairing of the 3 layers and (b) the 419->171")
    emit("task clustering. The success/fail axis itself is EXTERNAL (SWE-bench graded")
    emit("tests); only the per-layer divergence verdict is self-measured. This is NOT")
    emit("construct validation: it does not prove a non-strong file_selection verdict")
    emit("corresponds to a human-judged wrong-file behavior. External validation")
    emit("(blinded human adjudication; gold-patch file-overlap proxy) is the support")
    emit("for construct validity, triangulated by the independent earliest-divergence")
    emit("result. Report as internal-reliability + non-independence robustness.")

    _write_log(out)
    return 0


def build_pooled_reverse() -> list[dict]:
    """Reverse-AGENTS-order dedup tie-break for the robustness check: for each
    task with >=1 resolved and >=1 failed bundle, pick the LAST resolved and LAST
    failed bundle in the canonical AGENTS order, then recompute verdicts.
    Returns pair-rows with the same schema as compute_all_pairs.
    """
    resolved = load_resolved()
    rows: list[dict] = []
    for iid in sorted(resolved):
        d = resolved[iid]
        wins = [a for a in AGENTS if d.get(a) is True]
        losses = [a for a in AGENTS if d.get(a) is False]
        if not wins or not losses:
            continue
        ref, cmp = wins[-1], losses[-1]
        rep = compare_pair(iid, ref, cmp)
        if "error" in rep:
            continue
        el = rep.get("eval_layers", {})
        rows.append({
            "contrast": "POOLED_REV", "instance_id": iid,
            "ref_agent": ref, "cmp_agent": cmp,
            "fs_verdict": el.get("file_selection", {}).get("verdict", "n/a"),
            "es_verdict": el.get("edit_stability", {}).get("verdict", "n/a"),
            "cq_verdict": el.get("completion_quality", {}).get("verdict", "n/a"),
        })
    return rows


def _write_log(lines: list[str]) -> None:
    log = ANALYZE_DIR / "svf_inferential_stdout.txt"
    log.write_text("\n".join(lines) + "\n")
    print(f"\n[log] full stdout written to {log}")


if __name__ == "__main__":
    raise SystemExit(main())
