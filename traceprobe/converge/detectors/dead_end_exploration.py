"""Dead-end exploration divergence detector (tier MED)."""

from __future__ import annotations

from typing import Any

from traceprobe.core.catalog import by_id
from traceprobe.core.detection import DetectorContext, PatternDetection

from traceprobe.insight.detectors import _helpers as h


def detect(
    compared: list[Any], reference: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Dead-end exploration ([MED]).

    Operational definition (approach.tex Table 4):
    "Exploration span touches files that are never subsequently written or
    matched to reference-critical files."
    """
    tier = by_id("dead-end-exploration").tier

    reference_critical_files: set[str] = (
        {h.normalize_pathish(p) for p in context.anchor_set}
        if context.anchor_set
        else {
            h.normalize_pathish(h.target(s))
            for s in reference
            if h.is_write(s) and h.target(s)
        }
    )

    subsequent_write_targets: dict[int, set[str]] = {}
    acc: set[str] = set()
    for i in range(len(compared) - 1, -1, -1):
        subsequent_write_targets[i] = set(acc)
        if h.is_write(compared[i]) and h.target(compared[i]):
            acc.add(h.normalize_pathish(h.target(compared[i])))

    detections: list[PatternDetection] = []
    span_start: int | None = None
    dead_files: set[str] = set()
    for i, step in enumerate(compared):
        is_exploration = h.is_read(step) or h.is_search(step)
        if is_exploration:
            touched = h.step_touched_paths(step)
            if not touched:
                continue
            if h.any_path_overlaps(touched, reference_critical_files):
                _flush(detections, span_start, i - 1, dead_files, tier)
                span_start = None
                dead_files = set()
                continue
            if h.any_path_overlaps(touched, subsequent_write_targets.get(i, set())):
                _flush(detections, span_start, i - 1, dead_files, tier)
                span_start = None
                dead_files = set()
                continue
            if span_start is None:
                span_start = i
            dead_files.update(touched)
        else:
            # A write / command / reasoning ends any open span.
            _flush(detections, span_start, i - 1, dead_files, tier)
            span_start = None
            dead_files = set()

    _flush(detections, span_start, len(compared) - 1, dead_files, tier)
    return detections


# Gating: a dead-end span fires only when it is both *sustained* (>=3 actions)
# and *broad* (touches >=2 distinct off-anchor files). A single short read of one
# irrelevant file is routine; the intent is "span of exploration that never
# converges". Thresholds tuned from Codex-vs-OC+GPT pair distribution
# (p75 span_len=4, p50 file count=3).
_MIN_DEAD_END_ACTIONS = 3
_MIN_DEAD_END_FILES = 2


def _flush(
    out: list[PatternDetection],
    start: int | None,
    end: int,
    files: set[str],
    tier: str | None,
) -> None:
    if start is None or not files:
        return
    span_len = end - start + 1
    if span_len < _MIN_DEAD_END_ACTIONS or len(files) < _MIN_DEAD_END_FILES:
        return
    out.append(
        PatternDetection(
            detector_id="dead-end-exploration",
            span=(start, end),
            evidence={
                "dead_end_files": sorted(files),
                "count": len(files),
                "span_length": span_len,
            },
            tier=tier,
        )
    )
