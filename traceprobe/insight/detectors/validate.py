"""Phase 4: Validate detectors."""

from __future__ import annotations

from typing import Any

from traceprobe.core.detection import DetectorContext, PatternDetection

from . import _helpers as h


def detect_delay_to_first_validation(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Delay-to-first-validation detector.

    Operational definition: single-shot, first-validation-episode-only.
    Walk left-to-right counting FILE_WRITE actions. On the FIRST recognized
    validation COMMAND (substring match against pytest/tox/lint/cargo
    test/etc.):
      * fire if implement_count >= min_implement_steps_before_validate
        (default 5) -- branch ``late_then_val``
      * stop scanning regardless (the detector does NOT inspect later writes
        or later validations)
    If no validation COMMAND ever fires:
      * fire if implement_count >= 5 -- branch ``never_val``
        (this branch overlaps strictly with ``validation-avoidance``'s
        no-validation-ever case)

    Threshold history: median writes-before-first-validation on this corpus
    is 2 (mean 1.95). The original threshold of 10 sat at the ~99th
    percentile and yielded ~1.5% prevalence with near-null outcome signal
    (OR 0.57, raw p=0.10). The current threshold of 5 catches above-median
    delay, yielding ~6.8% prevalence and raw p=0.016 with 4/5 within-bundle
    direction.

    Branch heterogeneity caveat: the two branches measure qualitatively
    different behaviors (late-but-validates vs no-validation-ever) and
    their per-bundle balance varies sharply. On this corpus Codex's
    fires are 70% never_val while OpenCode (Opus / GLM) fires are 90%+
    late_then_val. Codex's never_val concentration is partly a
    coverage gap: ``is_validation_command`` matches a fixed substring
    list (pytest/tox/etc.); Codex agents who run ``python repro.py``
    or other custom scripts are not recognized as validating.
    """
    thresh = int(context.thresholds_for("delay-to-first-validation")["min_implement_steps_before_validate"])

    implement_count = 0
    first_implement_idx: int | None = None
    for i, step in enumerate(steps):
        if h.is_write(step):
            if first_implement_idx is None:
                first_implement_idx = i
            implement_count += 1
            continue
        if h.is_validation_command(step):
            if implement_count >= thresh and first_implement_idx is not None:
                return [
                    PatternDetection(
                        detector_id="delay-to-first-validation",
                        span=(first_implement_idx, i),
                        evidence={
                            "implement_steps_before_first_validation": implement_count,
                            "first_validation_step": i,
                            "branch": "late_then_val",
                        },
                    )
                ]
            return []  # a validation fired early enough

    # No validation command ever fired.
    if implement_count >= thresh and first_implement_idx is not None:
        return [
            PatternDetection(
                detector_id="delay-to-first-validation",
                span=(first_implement_idx, len(steps) - 1),
                evidence={
                    "implement_steps_before_first_validation": implement_count,
                    "no_validation_ever": True,
                    "branch": "never_val",
                },
            )
        ]
    return []


def detect_test_retry_loop(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Test-retry-loop detector (no-edit retries only).

    Operational definition: same validation COMMAND text with the same
    ``error_signature`` is rerun ``>= min_retries + 1`` times (default 3
    occurrences total) with NO intervening FILE_WRITE between the failures.

    Definitional note: any FILE_WRITE clears all tracked retry sequences
    via ``tracker.clear()``. This is the detector's defining semantic
    choice, not a tool-affordance bug. The narrow target is "agent reran
    the SAME failing validation without changing anything" -- edit-then-
    rerun-with-same-error is a different pattern (covered by error-spiral,
    recovery-free-retry, or edit-thrash depending on which slice you want).

    Empirical framing: production agents on this corpus almost never
    exhibit no-edit retry loops (6 fires / 2,500 = 0.24%; 5 of 6 on
    resolved tasks, mostly intentional baseline re-runs of the same test
    before debugging). Read this detector as positive-discipline evidence
    that bare-rerun behavior is rare in production scaffolds, NOT as a
    failure predictor. Pooled OR=1.89 is meaningless at n=6.
    """
    min_retries = int(context.thresholds_for("test-retry-loop")["min_retries"])

    detections: list[PatternDetection] = []
    # Per (command, error_signature): (first_step, total_count_since_last_edit)
    tracker: dict[tuple[str, str], list[int]] = {}
    reported: set[tuple[str, str]] = set()

    for i, step in enumerate(steps):
        if h.is_write(step):
            # An edit resets retry counters for every tracked key.
            tracker.clear()
            continue
        if not (h.is_validation_command(step) and h.is_failed(step)):
            continue
        key = (h.command_text(step).strip(), h.error_signature(step))
        hist = tracker.setdefault(key, [])
        hist.append(i)
        retries = len(hist) - 1  # first failure is not a retry
        if retries >= min_retries and key not in reported:
            detections.append(
                PatternDetection(
                    detector_id="test-retry-loop",
                    span=(hist[0], i),
                    evidence={
                        "command": key[0],
                        "error_signature": key[1],
                        "retries": retries,
                    },
                )
            )
            reported.add(key)
    return detections
