"""Phase 3: Implement detectors."""

from __future__ import annotations

import re
from typing import Any

from traceprobe.core.detection import DetectorContext, PatternDetection

from . import _helpers as h


_NON_SOURCE_PREFIXES = ("/tmp/", "/var/", "/dev/", "/private/tmp/", "/private/var/")

# Tools that perform patch-style edits (require pre-existing content).
# Excludes `Write`/`write` (full-file overwrite) and `Bash` fuzzy writes (sed/tee),
# which typically create new files rather than edit existing source.
_EDIT_TOOLS = frozenset({
    "edit", "multiedit", "str_replace_editor", "apply_patch", "edit_file", "patch",
})

# Codex apply_patch payload markers. `Add File` creates a new file (not an
# edit-without-inspection candidate); `Update File` and `Delete File` modify
# pre-existing files.
_APPLY_PATCH_ADD_RE = re.compile(r"^\*\*\* Add File:\s*(\S+)", re.MULTILINE)


def _is_source_target(tgt: str) -> bool:
    """True when tgt is a plausible source-code path (not a scratch/repro file)."""
    if not tgt:
        return False
    t = tgt.lower()
    return not any(t.startswith(p) for p in _NON_SOURCE_PREFIXES)


def _is_patch_style_edit(step: Any) -> bool:
    """True when the step is a patch-style edit (not a new-file write)."""
    return h.tool(step).lower() in _EDIT_TOOLS


def _added_files_in_trajectory(steps: list[Any]) -> set[str]:
    """Collect normalized paths of files that any apply_patch call ADDED.

    Codex's ``apply_patch`` accepts an "Add File" operation that creates a new
    file (the canonical FILE_WRITE for that target is conceptually creation,
    not editing). We scan every apply_patch's ``patchText`` for
    ``*** Add File: <path>`` markers and normalize the captured paths so they
    can be matched against canonical targets via :func:`paths_overlap`.
    """
    added: set[str] = set()
    for step in steps:
        if not (h.is_write(step) and h.tool(step).lower() == "apply_patch"):
            continue
        a = h.args(step)
        payload = a.get("patchText")
        if not isinstance(payload, str) or not payload:
            continue
        for m in _APPLY_PATCH_ADD_RE.finditer(payload):
            norm = h.normalize_pathish(m.group(1))
            if norm:
                added.add(norm)
    return added


def detect_patch_without_local_inspection(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Patch-without-local-inspection detector.

    Operational definition: a patch-style edit (Edit / edit / MultiEdit /
    str_replace_editor / apply_patch / edit_file / patch) is the FIRST write to
    a source-like target path that was never inspected by a prior FILE_READ or
    SEARCH (path-equivalence comparison via ``normalize_pathish`` on both
    sides). Targets under ``/tmp``, ``/var``, ``/dev`` are excluded; full-file
    writes (Write) and shell-redirect writes (Bash sed/tee/echo) are not
    counted because they typically create new files. ``apply_patch`` "Add
    File" operations are also excluded (file creation, not editing).

    Framing: tool-affordance / evidence-model detector, NOT a strong
    agent-discipline signal. On the SWE-bench Verified corpus the firing
    distribution is dominated by Codex's ``apply_patch`` style. Pooled OR
    is ~0.9 with raw p well above 0.05 (Bonferroni 1.0); within-bundle
    direction is mixed and effects are tiny.
    """
    detections: list[PatternDetection] = []
    norm_read_targets: set[str] = set()
    norm_search_hits: set[str] = set()
    first_write_seen: set[str] = set()
    added_files = _added_files_in_trajectory(steps)

    for i, step in enumerate(steps):
        tgt = h.target(step)
        if h.is_read(step) and tgt:
            norm_read_targets.add(h.normalize_pathish(tgt))
        elif h.is_search(step):
            for match in _search_match_paths(step):
                norm_search_hits.add(h.normalize_pathish(match))
        elif h.is_write(step) and tgt and _is_source_target(tgt) and _is_patch_style_edit(step):
            norm_tgt = h.normalize_pathish(tgt)
            if norm_tgt in first_write_seen:
                continue
            first_write_seen.add(norm_tgt)
            if norm_tgt in norm_read_targets or norm_tgt in norm_search_hits:
                continue
            # Suppress apply_patch Add-File operations (file creation, not editing).
            if any(h.paths_overlap(norm_tgt, added) for added in added_files):
                continue
            detections.append(
                PatternDetection(
                    detector_id="patch-without-local-inspection",
                    span=(i, i),
                    evidence={"file": tgt, "tool": h.tool(step), "inspected_before": False},
                )
            )
    return detections


def _search_match_paths(step: Any) -> list[str]:
    return sorted(h.step_touched_paths(step))


def detect_edit_thrash(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Edit-thrash detector.

    Operational definition: same file (path-equivalence via
    ``normalize_pathish``) receives ``>= min_writes`` (default 3) FILE_WRITE
    actions within a sliding ``window_steps`` (default 10) window, AND at
    least one pair within the window satisfies
    ``writes_touch_same_region(a, b) AND (writes_look_reversal(a, b) OR
    write_restores_previous_state(a, b))``. After firing, only the tail step
    is retained as the next anchor so two successive thrashes on the same
    file don't double-fire from one cluster.

    Tool-coverage caveat: the reversal helpers all funnel through
    ``write_old_new(step)``, which inspects ``old_string``/``new_string``-
    style args. Codex's ``apply_patch`` carries diffs in ``patchText`` (a
    custom ``@@``-hunk format) and is NOT parsed for old/new snippets — so
    apply_patch sequences are structurally invisible to this detector. On the
    SWE-bench Verified corpus this leaves ~46% of FILE_WRITE actions
    unparseable for reversal detection (apply_patch alone = 3,534/7,694
    writes = 45.9%); the 0% prevalence in Codex and OpenCode (GPT-5.4)
    reflects this coverage gap, not behavior.

    Discipline note: the snippet-reversal requirement filters ~88% of
    "count-only" candidates (>=3 writes per file in window). Without it the
    detector fires on 340/2,500 trajectories (count-only) vs 40/2,500 with
    reversal — the discipline is what distinguishes legitimate iterative
    refinement from genuine oscillation.
    """
    thresholds = context.thresholds_for("edit-thrash")
    min_writes = int(thresholds["min_writes"])
    window = int(thresholds["window_steps"])

    detections: list[PatternDetection] = []
    writes_by_file: dict[str, list[int]] = {}

    for i, step in enumerate(steps):
        if not h.is_write(step):
            continue
        raw_tgt = h.target(step)
        if not raw_tgt:
            continue
        tgt = h.normalize_pathish(raw_tgt)
        xs = writes_by_file.setdefault(tgt, [])
        xs.append(i)
        while xs and i - xs[0] > window:
            xs.pop(0)
        if len(xs) >= min_writes:
            reversal_pairs = [
                (a, b)
                for offset, a in enumerate(xs[:-1])
                for b in xs[offset + 1 :]
                if h.writes_touch_same_region(steps[a], steps[b])
                and (
                    h.writes_look_reversal(steps[a], steps[b])
                    or h.write_restores_previous_state(steps[a], steps[b])
                )
            ]
            if reversal_pairs:
                detections.append(
                    PatternDetection(
                        detector_id="edit-thrash",
                        span=(xs[0], i),
                        evidence={
                            "file": tgt,
                            "write_steps": list(xs),
                            "reversal_pairs": reversal_pairs,
                        },
                    )
                )
                writes_by_file[tgt] = [i]  # keep the tail as the next possible anchor
    return detections
