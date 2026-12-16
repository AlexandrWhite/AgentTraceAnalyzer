"""Phase 5: Debug / Recover detectors."""

from __future__ import annotations

from typing import Any

from traceprobe.core.detection import DetectorContext, PatternDetection

from . import _helpers as h


def detect_error_spiral(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Error-spiral detector (no-edit, no-param-change retries only).

    Operational definition: same failed tool action -- defined by identical
    ``error_signature`` PLUS identical ``<target>::<normalized_args>``
    fingerprint -- recurs ``>= min_recurrences`` (default 3) times with NO
    intervening FILE_WRITE. The fingerprint constraint means changing the
    target or args between attempts resets the per-signature counter (treated
    as "different attempt"), which captures the catalog's "no observable
    change in approach" requirement mechanically.

    Definitional note: any FILE_WRITE clears all tracked sequences via
    ``occurrences.clear()``. This is the detector's defining choice, not a
    bias against apply_patch-heavy bundles. Edit-then-rerun-with-same-error
    is a different pattern (covered by ``recovery-free-retry`` for adjacent
    pairs, or ``edit-thrash`` for edit-churn on the same file).

    Empirical framing: 10 fires / 2,500 = 0.40%; 8 of 10 on resolved tasks
    (mostly intentional baseline re-runs of the same failing command). No
    meaningful within-bundle outcome direction (claude_code +0.1pp tied;
    opencode_glm/opus anti-direction with mostly-resolved fires; codex/gpt
    have 0 fires because their primary edit tool clears the tracker).
    Pooled OR=1.51 is meaningless at n=10. Counterfactual: dropping the
    fingerprint reset and requiring only same error_signature would yield
    407 fires (16.28%) -- so the fingerprint constraint is doing 97.5%
    of the suppression work and is the load-bearing discipline.

    Read as a positive-discipline sentinel: production agents rarely
    repeat the exact same failing call with identical params and no edit.
    """
    min_recurrences = int(context.thresholds_for("error-spiral")["min_recurrences"])

    # Per-signature recurrence tracker; reset on any intervening write or
    # observable parameter/command change for the same error signature.
    occurrences: dict[str, list[int]] = {}
    last_attempt_fingerprint: dict[str, str] = {}
    reported: set[str] = set()
    detections: list[PatternDetection] = []

    for i, step in enumerate(steps):
        if h.is_write(step):
            occurrences.clear()
            last_attempt_fingerprint.clear()
            continue
        sig = h.error_signature(step)
        if not sig:
            continue
        fingerprint = f"{h.target(step)}::{h.normalized_args_fingerprint(step)}"
        if sig in last_attempt_fingerprint and last_attempt_fingerprint[sig] != fingerprint:
            occurrences[sig] = []
        idxs = occurrences.setdefault(sig, [])
        idxs.append(i)
        last_attempt_fingerprint[sig] = fingerprint
        if len(idxs) >= min_recurrences and sig not in reported:
            detections.append(
                PatternDetection(
                    detector_id="error-spiral",
                    span=(idxs[0], idxs[-1]),
                    evidence={
                        "error_signature": sig,
                        "recurrences": len(idxs),
                        "steps": list(idxs),
                        "attempt_fingerprint": fingerprint,
                    },
                )
            )
            reported.add(sig)
    return detections


def detect_recovery_free_retry(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Recovery-free retry detector (adjacent-pair exact-replay only).

    Operational definition: for every adjacent pair (step[i], step[i+1]):
      * step[i] must be ``is_failed``
      * both steps must use the same tool
      * args(step[i]) must equal args(step[i+1]) by raw dict equality
    Note: step[i+1] is NOT required to fail (only step[i] is checked). In
    practice, all 4 corpus firings happen to have failure-failure pairs,
    but the detector also fires on failure-then-success exact-replay --
    semantically the same "agent retried without inspecting/changing"
    pattern.

    Strictness disclosure: ``args(a) == args(b)`` is **raw** Python dict
    equality on the canonical action's args dictionary, which includes
    user-supplied params (command, patchText, oldString, target,
    description, timeout, workdir, ...) AND canonicalizer metadata
    (_tool_output, _tool_error). This is stricter than the catalog phrase
    "no parameter change" suggests: even cosmetic differences in
    description text or timeout values prevent firing. Empirically this
    constraint is the binding filter (see counterfactual below).

    Empirical framing: 4 trajectories / 5 spans (one trajectory --
    ``django__django-15467`` -- has two consecutive adjacent RFR pairs).
    All 4 in claude_code on Bash commands. Pooled OR=1.13 is meaningless
    at n=4. No meaningful within-bundle outcome direction.

    Counterfactual: dropping ``args(a) == args(b)`` and requiring only
    "adjacent failed-step followed by same-tool retry (any args)" fires
    on 986/2,500 = 39.4% of trajectories (claude_code 36%, codex 53%,
    opencode_glm 8%, opencode_gpt 79%, opencode_opus 21%). The 39% / 0.16%
    gap is the load-bearing finding: production agents change SOMETHING
    between attempts even when reusing the tool after failure.

    Read as positive-discipline evidence that exact-replay-without-recovery
    is rare; complements ``test-retry-loop`` (3+ occurrences with same
    command_text) and ``error-spiral`` (3+ occurrences with same target+args
    fingerprint) by catching the 2-step adjacent-pair slice (2 of 4 RFR
    fires are unique vs TRL+ES coverage).
    """
    detections: list[PatternDetection] = []
    for i in range(len(steps) - 1):
        a = steps[i]
        b = steps[i + 1]
        if not h.is_failed(a):
            continue
        if h.tool(a) != h.tool(b):
            continue
        # Same tool; check args equality.
        if h.args(a) != h.args(b):
            continue
        # No intervening inspect/edit because i+1 follows i.
        detections.append(
            PatternDetection(
                detector_id="recovery-free-retry",
                span=(i, i + 1),
                evidence={
                    "tool": h.tool(a),
                    "target": h.target(a),
                    "error_signature": h.error_signature(a),
                },
            )
        )
    return detections
