#!/usr/bin/env python3
"""Deterministic Needleman-Wunsch (global) aligner over canonical actions."""

from __future__ import annotations

import math
from dataclasses import dataclass

from traceprobe.converge.canonical import (
    CanonicalAction,
    semantic_equivalent,
    _EFFECT_COMPAT,
)


# ---------------------------------------------------------------------------
# Cost parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NWCosts:
    """Typed NW cost matrix. All values are penalties (minimised)."""
    match: float
    gap: float
    same_type_sub: float
    type_mismatch_sub: float
    effect_incompat_surcharge: float

    @staticmethod
    def lcs_unit() -> "NWCosts":
        """Calibration: reproduces the shipped LCS aligner exactly.

        Infinite substitution cost => the optimiser never aligns a
        non-equivalent pair opposite each other; it always prefers gap+gap
        (cost 2) over a substitution (inf). Maximising zero-cost matches
        under that rule == LCS.
        """
        return NWCosts(
            match=0.0,
            gap=1.0,
            same_type_sub=math.inf,
            type_mismatch_sub=math.inf,
            effect_incompat_surcharge=0.0,
        )

    @staticmethod
    def typed() -> "NWCosts":
        """The 'better aligner': finite typed substitution costs.

        same_type_sub (0.9) < 2*gap (2.0): near-miss same-type actions are
        aligned across the diagonal rather than split into two gaps.
        type_mismatch_sub (2.5) > 2*gap (2.0): cross-type pairs still prefer
        gap+gap, so a FILE_WRITE is never substituted for a SEARCH.
        """
        return NWCosts(
            match=0.0,
            gap=1.0,
            same_type_sub=0.9,
            type_mismatch_sub=2.5,
            effect_incompat_surcharge=0.6,
        )


def _effect_compatible(a: CanonicalAction, b: CanonicalAction) -> bool:
    a_compat = _EFFECT_COMPAT.get(a.effect_label, {"off_anchor"})
    b_compat = _EFFECT_COMPAT.get(b.effect_label, {"off_anchor"})
    return (b.effect_label in a_compat) or (a.effect_label in b_compat)


def _substitution_cost(
    a: CanonicalAction, b: CanonicalAction, costs: NWCosts, fuzzy: bool
) -> tuple[float, bool]:
    """Return (cost, is_true_match) for aligning ref ``a`` opposite cmp ``b``."""
    if semantic_equivalent(a, b, fuzzy):
        return costs.match, True
    if costs.same_type_sub == math.inf and costs.type_mismatch_sub == math.inf:
        # lcs_unit mode: no finite substitution allowed.
        return math.inf, False
    if a.action_type == b.action_type:
        base = costs.same_type_sub
    else:
        base = costs.type_mismatch_sub
    if not _effect_compatible(a, b):
        base += costs.effect_incompat_surcharge
    return base, False


# ---------------------------------------------------------------------------
# Needleman-Wunsch global alignment
# ---------------------------------------------------------------------------

def nw_align_trajectories(
    reference: list[CanonicalAction],
    compared: list[CanonicalAction],
    costs: NWCosts,
    fuzzy_commands: bool = False,
) -> dict:
    """Global (Needleman-Wunsch) alignment, drop-in for align_trajectories.

    Returns ``{matched_pairs, unrecovered, extra}`` with the SAME semantics
    as the shipped LCS aligner: ``matched_pairs`` are ONLY true
    ``semantic_equivalent`` matches (so downstream divergence detection is
    unchanged in interpretation); substitution-aligned (near-miss) pairs are
    NOT reported as matched -- the cmp side goes to ``extra``, the ref side to
    ``unrecovered`` -- because they are genuine behavioural differences. What
    the typed costs change is the MONOTONE BACKBONE the optimiser commits to,
    and hence which actions remain in ``extra``.

    Additionally returns ``_spans`` diagnostics (substitution / gap counts)
    for alignment-level reporting.
    """
    ref_nr = [(i, a) for i, a in enumerate(reference) if a.action_type != "REASON"]
    cmp_nr = [(j, a) for j, a in enumerate(compared) if a.action_type != "REASON"]
    n, m = len(ref_nr), len(cmp_nr)

    if n == 0 or m == 0:
        return {
            "matched_pairs": [],
            "unrecovered": [i for i, _ in ref_nr],
            "extra": [j for j, _ in cmp_nr],
            "_spans": {"matched": 0, "substituted": 0,
                       "ref_gap": n, "cmp_gap": m},
        }

    INF = math.inf
    # dp[i][j] = min cost to align ref_nr[:i] with cmp_nr[:j]
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    # back[i][j] in {"M": diag, "U": up(ref gap), "L": left(cmp gap)}
    back = [[""] * (m + 1) for _ in range(n + 1)]
    # whether the diagonal move at (i,j) was a TRUE semantic match
    is_match = [[False] * (m + 1) for _ in range(n + 1)]
    sub_cost = [[INF] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i * costs.gap
        back[i][0] = "U"
    for j in range(1, m + 1):
        dp[0][j] = j * costs.gap
        back[0][j] = "L"

    for i in range(1, n + 1):
        ra = ref_nr[i - 1][1]
        for j in range(1, m + 1):
            cb = cmp_nr[j - 1][1]
            sc, matched = _substitution_cost(ra, cb, costs, fuzzy_commands)
            sub_cost[i][j] = sc
            is_match[i][j] = matched

            diag = dp[i - 1][j - 1] + sc
            up = dp[i - 1][j] + costs.gap     # ref action unmatched (deletion)
            left = dp[i][j - 1] + costs.gap   # cmp action unmatched (insertion)

            # Deterministic tie-break: prefer diagonal (M) >= up (U) >= left (L).
            best = diag
            choice = "M"
            if up < best or (up == best and choice != "M"):
                best, choice = up, "U"
            if left < best:
                best, choice = left, "L"
            dp[i][j] = best
            back[i][j] = choice

    # Backtrack.
    matched_pairs: list[tuple[int, int]] = []
    n_sub = 0
    n_ref_gap = 0
    n_cmp_gap = 0
    i, j = n, m
    while i > 0 or j > 0:
        move = back[i][j]
        if move == "M":
            if is_match[i][j]:
                matched_pairs.append((ref_nr[i - 1][0], cmp_nr[j - 1][0]))
            else:
                n_sub += 1
            i -= 1
            j -= 1
        elif move == "U":
            n_ref_gap += 1
            i -= 1
        else:  # "L"
            n_cmp_gap += 1
            j -= 1
    matched_pairs.reverse()

    matched_ref = {p[0] for p in matched_pairs}
    matched_cmp = {p[1] for p in matched_pairs}
    unrecovered = [i for i, _ in ref_nr if i not in matched_ref]
    extra = [j for j, _ in cmp_nr if j not in matched_cmp]

    return {
        "matched_pairs": matched_pairs,
        "unrecovered": unrecovered,
        "extra": extra,
        "_spans": {
            "matched": len(matched_pairs),
            "substituted": n_sub,
            "ref_gap": n_ref_gap,
            "cmp_gap": n_cmp_gap,
        },
    }


__all__ = ["NWCosts", "nw_align_trajectories", "_substitution_cost"]
