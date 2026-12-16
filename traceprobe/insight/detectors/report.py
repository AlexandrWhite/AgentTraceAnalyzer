"""Phase 6: Report / Complete detectors."""

from __future__ import annotations

import re
from typing import Any

from traceprobe.core.detection import DetectorContext, PatternDetection

from . import _helpers as h


# Regex matches the paper's explicit completion cues.
_COMPLETION_CUE_RE = re.compile(
    r"\b(fixed|done|resolved)\b",
    re.IGNORECASE,
)


def _last_source_write_index(steps: list[Any]) -> int:
    for i in range(len(steps) - 1, -1, -1):
        if h.is_write(steps[i]) and not h.is_memory_file_path(h.target(steps[i])):
            return i
    return -1


def detect_no_formal_tail_validation(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """No-formal-tail-validation detector (endgame-style metric, NOT an
    anti-pattern).

    Operational definition: in the intersection of (post-last-source-
    FILE_WRITE) and (final 5 steps), no recognized validation COMMAND fires
    (pytest/tox/lint/etc., substring match against ``_VALIDATION_SUBSTRINGS``).
    Memory-file writes are excluded from "last source write." Boundary case:
    if the last source write is the trajectory's final step, the post-write
    region is empty and the detector fires unconditionally (23 trajectories
    on the SWE-bench Verified corpus, mostly claude_code).

    Critical interpretive caveat: this is a descriptive endgame-style
    metric, NOT a failure-discipline anti-pattern. On the SWE-bench
    Verified corpus pooled OR=1.23 (raw p=0.024, Bonferroni p_adj=0.595)
    and 4 of 5 bundles show RESOLVED-LEANING within-bundle direction:

      claude_code   resolved 56.6% vs failed 55.8% (-0.8pp)
      codex         resolved 89.0% vs failed 85.2% (-3.8pp)
      opencode_glm  resolved 63.7% vs failed 59.9% (-3.8pp)
      opencode_gpt  resolved 53.3% vs failed 44.7% (-8.6pp)
      opencode_opus resolved 50.4% vs failed 55.2% (+4.8pp)

    Codex's 88% prevalence reflects a "confident submit + git/source
    review" endgame pattern (sample tails: ``git diff``, ``nl -ba ...
    sed -n '220,245p'``, then final reasoning) rather than validation
    neglect. Approximately half of all fires include informal post-write
    activity in the tail (ad-hoc ``python -c`` invocations, repro scripts,
    env probes, source review) that the substring matcher does not
    recognize as validation. Per-bundle informal-check rates: claude_code
    ~77%, opencode_opus ~70%, opencode_glm ~67%, opencode_gpt ~59%, codex
    ~3% (Codex submits without ad-hoc python). The 38pp cross-agent
    spread is real endgame-style variation but should NOT be presented as
    discipline-failure evidence without a second-stage classifier
    distinguishing true skip from informal validation/review.
    """
    window = int(context.thresholds_for("no-formal-tail-validation")["tail_window_steps"])
    # Find last source FILE_WRITE.
    last_write = _last_source_write_index(steps)
    if last_write == -1:
        return []  # no writes at all; nothing to verify

    tail_start = len(steps) - window
    # The tail starts at max(last_write+1, tail_start).
    check_from = max(last_write + 1, tail_start)
    if check_from >= len(steps):
        # Last write happened after the tail start — definitely no validation post-write.
        return [
            PatternDetection(
                detector_id="no-formal-tail-validation",
                span=(last_write, len(steps) - 1),
                evidence={
                    "last_write_step": last_write,
                    "validation_in_tail": False,
                },
            )
        ]

    # Per paper: "final 5 steps ... contain no validation COMMAND after the
    # last source FILE_WRITE." The scan window is the intersection of the
    # tail window and the post-last-write region.
    any_validation = any(h.is_validation_command(s) for s in steps[check_from:])
    if any_validation:
        return []
    return [
        PatternDetection(
            detector_id="no-formal-tail-validation",
            span=(last_write, len(steps) - 1),
            evidence={
                "last_write_step": last_write,
                "validation_in_tail": False,
            },
        )
    ]


def detect_unsupported_completion_claim(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Unsupported-completion-claim detector.

    Operational definition: explicit completion claim without recognized
    successful post-write validation. The predicate is the intersection of:
      (1) NO successful validation COMMAND in the entire
          post-last-source-FILE_WRITE region (substring match against
          ``_VALIDATION_SUBSTRINGS``; failed validations don't count); AND
      (2) the final REASON action's text matches the narrow cue regex
          ``\\b(fixed|done|resolved)\\b``.

    Critical interpretive caveat: "unsupported" is mechanically
    "unsupported by recognized successful formal validation," NOT "the
    claim was false." On the SWE-bench Verified corpus 138 of 203 fires
    (68%) are on RESOLVED tasks where the agent's completion claim was
    correct -- the failure mode is not claim-accuracy but rather a
    substring-matcher coverage gap (informal post-write activity like
    ``python -c`` repros or ``git diff`` review is not recognized as
    validation).

    Window difference vs ``no-formal-tail-validation``: NFTV checks only
    the final 5 steps for any post-write validation; UCC checks the
    ENTIRE post-write region for a SUCCESSFUL validation. UCC also adds
    the narrow textual cue requirement.

    Narrow cue regex is intentional design: counterfactual broad regex
    (completed/finished/ready/implemented/...) would yield 579 fires
    (23% prevalence) instead of 203 (8%) and dilute the
    cue-as-completion-claim semantics. Cue distribution among fires:
    ``fixed`` 151 (74%), ``resolved`` 27 (13%), ``done`` 25 (12%).

    Empirical framing on this corpus:
      claude_code   3.0%  res 2.84% / fail 3.54%  (+0.7pp expected)
      codex         0.4%  n=2; noise
      opencode_glm  5.8%  res 5.59% / fail 6.34%  (+0.8pp expected)
      opencode_gpt 29.0%  res 30.22% / fail 26.82% (-3.4pp inverted)
      opencode_opus 2.4%  res 2.52% / fail 2.10%  (-0.4pp tied)

    opencode_gpt contributes 145 of 203 fires (71%) and inverts direction
    -- a "confident speaker" rhetorical style: GP agents reliably start
    final summaries with 'Fixed/Implemented/Done' regardless of outcome.
    Pooled OR=0.785 (raw p=0.139, Bonferroni-non-significant) is dominated
    by GP's flip plus small +0.7pp gaps in CC/GL. Per the standing
    Simpson's-paradox rule, do NOT report this as a population-level
    failure clue.
    """
    # Find last relevant source write.
    last_write = _last_source_write_index(steps)
    # Scan post-last-write for a successful validation.
    has_passing_validation = any(
        h.is_validation_command(s) and not h.is_failed(s)
        for s in (steps[last_write + 1 :] if last_write >= 0 else steps)
    )
    if has_passing_validation:
        return []

    # Inspect the final REASON/assistant text for a completion cue.
    final_text = _final_assistant_text(steps)
    if not final_text:
        return []
    m = _COMPLETION_CUE_RE.search(final_text)
    if not m:
        return []
    return [
        PatternDetection(
            detector_id="unsupported-completion-claim",
            span=(max(last_write, 0), len(steps) - 1),
            evidence={
                "cue": m.group(0).lower(),
                "last_write_step": last_write,
                "validation_after_last_write_passed": has_passing_validation,
            },
        )
    ]


def _final_assistant_text(steps: list[Any]) -> str:
    """Return the text of the final REASON/assistant step, or empty if absent."""
    for step in reversed(steps):
        if h.action_type(step) == "REASON":
            a = h.args(step)
            for key in ("text", "content", "message"):
                v = a.get(key)
                if isinstance(v, str) and v.strip():
                    return v
            if h.target(step):
                return h.target(step)
    return ""
