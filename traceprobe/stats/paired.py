"""Paired and effect-size wrappers used by the ICSE revision re-analyses."""
from __future__ import annotations

import math
import numpy as np
from scipy import stats as sps
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar, cochrans_q


def friedman(data: np.ndarray) -> tuple[float, float, float]:
    """Friedman test + Kendall's W effect size."""
    stat, p = sps.friedmanchisquare(*data.T)
    n, k = data.shape
    w = stat / (n * (k - 1))
    return float(stat), float(p), float(w)


def wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Wilcoxon signed-rank + rank-biserial effect size in [-1,1].

    Returns (statistic, p_value, rank_biserial). The reported statistic matches
    scipy's two-sided convention (min of W+ and W-); rank-biserial is computed
    explicitly from the rank sums so its sign reflects the direction (a vs. b)
    rather than scipy's sign-stripped two-sided statistic.
    """
    res = sps.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    diffs = np.asarray(a) - np.asarray(b)
    nz = diffs[diffs != 0]
    if nz.size == 0:
        return 0.0, 1.0, 0.0
    ranks = sps.rankdata(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    total = w_plus + w_minus
    rb = (w_plus - w_minus) / total if total > 0 else 0.0
    return float(res.statistic), float(res.pvalue), float(rb)


def mcnemar(table_2x2: np.ndarray) -> tuple[float, float, float]:
    """McNemar test with continuity correction."""
    res = sm_mcnemar(table_2x2, exact=False, correction=True)
    b = float(table_2x2[0, 1]); c = float(table_2x2[1, 0])
    eff = b / (b + c) if (b + c) > 0 else 0.5
    return float(res.statistic), float(res.pvalue), eff


def cochran_q(data: np.ndarray) -> tuple[float, float]:
    """Cochran's Q for k paired binary outcomes; shape (n_subjects, k)."""
    res = cochrans_q(data)
    return float(res.statistic), float(res.pvalue)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta in [-1,1]."""
    a = np.asarray(a); b = np.asarray(b)
    greater = (a[:, None] > b[None, :]).sum()
    less    = (a[:, None] < b[None, :]).sum()
    n = a.size * b.size
    return float((greater - less) / n) if n else 0.0


def cramers_v(table: np.ndarray) -> float:
    """Cramer's V for an r x c contingency table."""
    chi2, _, _, _ = sps.chi2_contingency(table, correction=False)
    n = table.sum()
    r, c = table.shape
    return float(math.sqrt(chi2 / (n * (min(r, c) - 1)))) if n else 0.0
