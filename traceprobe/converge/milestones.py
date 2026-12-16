"""Milestone extraction, segmentation, and per-segment comparison."""

from __future__ import annotations

from .canonical import (
    CanonicalAction,
    compute_action_cost,
    _normalize_target,
    _search_scope_touches_targets,
    DEFAULT_TOKEN_RATE,
)


# ---------------------------------------------------------------------------
# Default validation patterns
# ---------------------------------------------------------------------------

DEFAULT_VALIDATION_PATTERNS = {"test", "build", "lint", "check", "verify"}


def _action_anchor_target(a: CanonicalAction) -> str:
    """Return the path-like portion of an action's target for anchor matching.

    FILE_READ / FILE_WRITE store a normalized path in ``target`` directly.
    SEARCH uses the shape ``pattern@scope`` — the scope (a path) is what we
    want to match against the anchor set; the ``pattern`` is a regex/glob
    that never matches a file path. Returns an empty string when the action
    has no path-like target (e.g., ``SEARCH`` with no scope, ``COMMAND``).
    """
    if a.action_type == "SEARCH":
        return a.target.split("@", 1)[1] if "@" in a.target else ""
    return a.target or ""


# ---------------------------------------------------------------------------
# Milestone extraction
# ---------------------------------------------------------------------------

def extract_milestones(
    actions: list[CanonicalAction],
    validation_patterns: set[str] | None = None,
    target_files: set[str] | None = None,
) -> dict[str, int | None]:
    """Extract first-occurrence milestones from a canonical action sequence.

    Args:
        target_files: Set of normalized file paths from the patch footprint or anchor.
            When provided, first_relevant_file and first_edit are grounded to these files.

    Returns dict with milestone name → step_index or None.
    """
    if validation_patterns is None:
        validation_patterns = DEFAULT_VALIDATION_PATTERNS

    import os
    def _norm(p: str) -> str:
        return os.path.normpath(p) if p else p

    norm_targets = {_norm(f) for f in target_files} if target_files else None

    milestones: dict[str, int | None] = {
        "first_relevant_file": None,
        "first_edit": None,
        "first_surviving_edit": None,
        "first_passing_validation": None,
        "final_patch": None,
    }

    last_successful_write_step = None

    for a in actions:
        if a.action_type == "REASON":
            continue

        # first_relevant_file: earliest FILE_READ or SEARCH referencing a target file.
        # SEARCH targets are shaped ``pattern@scope``; we extract the scope via
        # _action_anchor_target. SEARCH scopes also match when they cover the
        # anchor's parent directory (a recursive grep over `src/` when the
        # anchor is `src/app.ts`), so we delegate to the shared scope-matching
        # helper for SEARCH instead of the suffix rule used for FILE_READ.
        if milestones["first_relevant_file"] is None:
            if a.action_type in ("FILE_READ", "SEARCH"):
                if norm_targets is not None:
                    path_target = _action_anchor_target(a)
                    nt = _norm(path_target) if path_target else ""
                    matched = False
                    if nt:
                        if a.action_type == "SEARCH":
                            matched = _search_scope_touches_targets(nt, norm_targets)
                        else:
                            matched = any(nt == t or nt.endswith("/" + t) or t.endswith("/" + nt) for t in norm_targets)
                    if matched:
                        milestones["first_relevant_file"] = a.step_index
                elif a.effect_label in ("justified", "survived"):
                    # Fallback: use effect label when no target_files provided
                    milestones["first_relevant_file"] = a.step_index

        # first_edit: earliest FILE_WRITE to a target file (or any file if no targets)
        if milestones["first_edit"] is None and a.action_type == "FILE_WRITE":
            if norm_targets is not None:
                nt = _norm(a.target)
                if any(nt == t or nt.endswith("/" + t) or t.endswith("/" + nt) for t in norm_targets):
                    milestones["first_edit"] = a.step_index
            else:
                milestones["first_edit"] = a.step_index

        # first_surviving_edit: earliest FILE_WRITE with effect_label=survived
        # Grounded to target files when available
        if milestones["first_surviving_edit"] is None:
            if a.action_type == "FILE_WRITE" and a.effect_label == "survived":
                if norm_targets is not None:
                    nt = _norm(a.target)
                    if any(nt == t or nt.endswith("/" + t) or t.endswith("/" + nt) for t in norm_targets):
                        milestones["first_surviving_edit"] = a.step_index
                else:
                    milestones["first_surviving_edit"] = a.step_index

        # first_passing_validation: earliest COMMAND matching validation pattern with success
        if milestones["first_passing_validation"] is None:
            if a.action_type == "COMMAND" and a.effect_label == "survived":
                base_cmd = a.target.split("/")[-1] if "/" in a.target else a.target
                if any(vp in base_cmd for vp in validation_patterns):
                    milestones["first_passing_validation"] = a.step_index

        # Track last successful write for final_patch
        if a.action_type == "FILE_WRITE" and a.effect_label == "survived":
            last_successful_write_step = a.step_index

    milestones["final_patch"] = last_successful_write_step
    return milestones


# ---------------------------------------------------------------------------
# RQ3.2 milestones (paper vocabulary)
# ---------------------------------------------------------------------------

RQ3_MILESTONE_KEYS = (
    "m1_first_anchor_read",
    "m2_first_anchor_write",
    "m3_all_anchors_written",
    "m4_first_passing_validation",
    "m5_first_justified",
)


def extract_rq3_milestones(
    actions: list[CanonicalAction],
    anchor_files: set[str] | None,
    validation_patterns: set[str] | None = None,
) -> dict[str, int | None]:
    """Extract the five oracle-grounded milestones used in paper RQ3.2.

    Returns a dict keyed by RQ3_MILESTONE_KEYS; each value is the smallest step
    index at which the milestone is reached, or None if never reached.

    M1: first FILE_READ or SEARCH whose target matches an anchor file
    M2: first FILE_WRITE whose target matches an anchor file
    M3: step at which every anchor file has received at least one FILE_WRITE
    M4: first COMMAND matching a validation pattern with effect_label=survived
    M5: first action (any type) with effect_label=justified

    When anchor_files is empty/None, M1--M3 are None. M4 and M5 are still computed.
    """
    from .anchor import _match_anchor
    if validation_patterns is None:
        validation_patterns = DEFAULT_VALIDATION_PATTERNS

    m: dict[str, int | None] = {k: None for k in RQ3_MILESTONE_KEYS}
    if anchor_files is None:
        anchor_files = set()

    remaining_anchors = set(anchor_files)

    for a in actions:
        if a.action_type == "REASON":
            continue

        if anchor_files:
            if m["m1_first_anchor_read"] is None and a.action_type in ("FILE_READ", "SEARCH"):
                # SEARCH target is ``pattern@scope``; match on the scope path.
                # SEARCH uses scope-intersection (same rule as effect-label
                # promotion) so a recursive grep over an anchor's directory
                # counts; FILE_READ uses the standard suffix/exact match via
                # _match_anchor.
                path_target = _action_anchor_target(a)
                if path_target:
                    if a.action_type == "SEARCH":
                        norm_anchors = {_normalize_target(f) for f in anchor_files}
                        if _search_scope_touches_targets(_normalize_target(path_target), norm_anchors):
                            m["m1_first_anchor_read"] = a.step_index
                    elif _match_anchor(path_target, anchor_files) is not None:
                        m["m1_first_anchor_read"] = a.step_index

            if a.action_type == "FILE_WRITE":
                matched = _match_anchor(a.target, anchor_files)
                if matched is not None:
                    if m["m2_first_anchor_write"] is None:
                        m["m2_first_anchor_write"] = a.step_index
                    if matched in remaining_anchors:
                        remaining_anchors.discard(matched)
                        if not remaining_anchors and m["m3_all_anchors_written"] is None:
                            m["m3_all_anchors_written"] = a.step_index

        if m["m4_first_passing_validation"] is None:
            if a.action_type == "COMMAND" and a.effect_label == "survived":
                base_cmd = a.target.split("/")[-1] if "/" in a.target else a.target
                if any(vp in base_cmd for vp in validation_patterns):
                    m["m4_first_passing_validation"] = a.step_index

        if m["m5_first_justified"] is None and a.effect_label == "justified":
            m["m5_first_justified"] = a.step_index

    return m


# ---------------------------------------------------------------------------
# Milestone deltas
# ---------------------------------------------------------------------------

def compute_milestone_deltas(
    ref_milestones: dict[str, int | None],
    cmp_milestones: dict[str, int | None],
) -> dict[str, int | None]:
    """Compute step-index deltas for milestones present in both trajectories."""
    deltas: dict[str, int | None] = {}
    for name in ref_milestones:
        ref_val = ref_milestones.get(name)
        cmp_val = cmp_milestones.get(name)
        if ref_val is not None and cmp_val is not None:
            deltas[f"{name}_delta"] = cmp_val - ref_val
        else:
            deltas[f"{name}_delta"] = None
    return deltas


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

def _milestone_order(milestones: dict[str, int | None]) -> list[str]:
    """Return milestone names in order of occurrence, excluding None."""
    present = [(name, step) for name, step in milestones.items() if step is not None]
    present.sort(key=lambda x: x[1])
    return [name for name, _ in present]


def segment_by_milestones(
    actions: list[CanonicalAction],
    milestones: dict[str, int | None],
) -> list[dict]:
    """Partition actions into segments between consecutive milestones.

    Returns list of {label, actions, start_step, end_step}.
    """
    order = _milestone_order(milestones)
    if not order:
        non_reason = [a for a in actions if a.action_type != "REASON"]
        return [{
            "label": "start → end",
            "actions": non_reason,
            "start_step": non_reason[0].step_index if non_reason else 0,
            "end_step": non_reason[-1].step_index if non_reason else 0,
        }]

    non_reason = [a for a in actions if a.action_type != "REASON"]
    boundaries = [("start", 0)]
    for name in order:
        boundaries.append((name, milestones[name]))
    boundaries.append(("end", non_reason[-1].step_index + 1 if non_reason else 0))

    segments = []
    for i in range(len(boundaries) - 1):
        label = f"{boundaries[i][0]} → {boundaries[i+1][0]}"
        start = boundaries[i][1]
        end = boundaries[i + 1][1]
        seg_actions = [a for a in non_reason if start <= a.step_index < end]
        segments.append({
            "label": label,
            "actions": seg_actions,
            "start_step": start,
            "end_step": end,
        })

    return segments


# ---------------------------------------------------------------------------
# Segment comparison
# ---------------------------------------------------------------------------

def _unique_step_count(actions: list[CanonicalAction]) -> int:
    """Count unique step indices (original trajectory steps, not action count)."""
    return len({a.step_index for a in actions})


def compare_segments(
    ref_segments: list[dict],
    cmp_segments: list[dict],
    ref_milestones: dict[str, int | None],
    cmp_milestones: dict[str, int | None],
    ref_actions: list[CanonicalAction],
    cmp_actions: list[CanonicalAction],
    token_rate: float = DEFAULT_TOKEN_RATE,
) -> dict:
    """Compare segments. Paired when milestone order matches, per-trajectory when not.

    Paired segments use real within-segment alignment to compute recall and precision.
    """
    from .alignment import align_trajectories
    from .alignment import compute_alignment_metrics

    ref_order = _milestone_order(ref_milestones)
    cmp_order = _milestone_order(cmp_milestones)

    if ref_order == cmp_order:
        # Paired comparison with real within-segment alignment
        paired = []
        for ref_seg, cmp_seg in zip(ref_segments, cmp_segments):
            ref_seg_actions = ref_seg["actions"]
            cmp_seg_actions = cmp_seg["actions"]

            if ref_seg_actions and cmp_seg_actions:
                seg_alignment = align_trajectories(ref_seg_actions, cmp_seg_actions)
                seg_metrics = compute_alignment_metrics(
                    seg_alignment, ref_seg_actions, cmp_seg_actions, token_rate)
                recall = seg_metrics["reference_recall"]
                precision = seg_metrics["behavioral_precision"]
                overhead = seg_metrics["overhead_ratio"]
            else:
                ref_cost = sum(compute_action_cost(a, token_rate) for a in ref_seg_actions)
                cmp_cost = sum(compute_action_cost(a, token_rate) for a in cmp_seg_actions)
                recall = 1.0 if not ref_seg_actions else 0.0
                precision = 1.0 if not cmp_seg_actions else 0.0
                overhead = cmp_cost / ref_cost if ref_cost > 0 else 0.0

            paired.append({
                "segment": ref_seg["label"],
                "recall": round(recall, 4),
                "precision": round(precision, 4),
                "overhead": round(overhead, 2),
            })
        return {
            "milestone_order_matches": True,
            "segment_comparison": paired,
        }
    else:
        # Per-trajectory segments — report step counts and tokens
        ref_segs = []
        for seg in ref_segments:
            ref_segs.append({
                "segment": seg["label"],
                "steps": _unique_step_count(seg["actions"]),
                "tokens": sum(a.cost.token_share for a in seg["actions"]),
            })
        cmp_segs = []
        for seg in cmp_segments:
            cmp_segs.append({
                "segment": seg["label"],
                "steps": _unique_step_count(seg["actions"]),
                "tokens": sum(a.cost.token_share for a in seg["actions"]),
            })
        return {
            "milestone_order_matches": False,
            "reference_segments": ref_segs,
            "compared_segments": cmp_segs,
        }


# ---------------------------------------------------------------------------
# Anchor patch
# ---------------------------------------------------------------------------

def apply_anchor_patch(
    actions: list[CanonicalAction],
    steps: list[dict],
    anchor_files: set[str],
) -> None:
    """Recompute effect_labels against an external anchor file set. Mutates in place."""
    from .canonical import assign_effect_labels
    assign_effect_labels(actions, steps, anchor_files)
