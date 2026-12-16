"""Phase 2: Plan detectors."""

from __future__ import annotations

import re
from typing import Any

from traceprobe.core.detection import DetectorContext, PatternDetection

from . import _helpers as h


# Cross-scaffold status alphabet for structured plan items. Anything outside
# both sets is treated as "unobservable" rather than open or closed.
_TERMINAL_STATUSES = frozenset({
    "completed", "done", "cancelled", "canceled", "skipped",
})
_OPEN_STATUSES = frozenset({
    "pending", "in_progress", "todo", "blocked", "not_started",
})


def _plan_items(step: Any) -> list[str]:
    """Extract the plan/todo items asserted by a planning step, as a list of
    stable string keys. Shape depends on the tool; we try common fields."""
    a = h.args(step)
    for key in ("todos", "items", "plan", "tasks"):
        v = a.get(key)
        if isinstance(v, list):
            return [str(_item_key(x)) for x in v]
    return []


def _item_key(x: Any) -> str:
    """Stable identity key for a plan item, robust to scaffold schema differences.

    Field-preference order covers the schemas observed across Claude Code
    (TodoWrite: ``id``/``content``), Codex (``update_plan``: ``step``), and
    OpenCode (``todowrite``: ``content``). When none of the identity fields
    are present, we fall back to ``str(x)`` MINUS any ``status``-like field,
    so completion/status transitions do not look like item turnover.
    """
    if isinstance(x, str):
        return x.strip().lower()
    if isinstance(x, dict):
        for k in ("id", "step", "content", "text", "title", "description"):
            v = x.get(k)
            if isinstance(v, str):
                return v.strip().lower()
        # Fallback: stringify the dict, but drop status-like fields so a
        # pending->in_progress->completed transition is not counted as item
        # turnover under str(x).
        filtered = {k: v for k, v in x.items()
                    if k not in ("status", "state", "done", "completed", "progress")}
        return str(sorted(filtered.items()))
    return str(x)


def _is_implement(step: Any) -> bool:
    """Implement-phase proxy: structural (FILE_WRITE) or semantic (phase=implement)."""
    if h.is_write(step):
        return True
    p = h.phase_label(step)
    return p == "implement"


def detect_structured_plan_absence(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Structured plan absence detector.

    Operational definition: at least min_file_writes (default 5) FILE_WRITE
    steps and exactly zero structured plan-tool calls (TodoWrite, update_plan,
    todowrite, plan, taskcreate, taskupdate, tasklist).

    Tool-gated on planning-tool exposure (runner-side check via
    DetectorContext.gating_satisfied; this function does not self-gate).

    Framing: weak planning-discipline warning, not a severe anti-pattern.
    On the SWE-bench Verified corpus the firing distribution is moderate-edit
    volume (median 7 writes; 70% of firings sit in the 5-9 bucket), not
    "long trajectory". The binary "exactly zero plan calls" threshold is
    fragile: a single perfunctory plan call suppresses firing entirely. The
    pooled outcome association is bundle-skewed -- 4 of 5 bundles point
    fire->failed, but codex flips direction (-1.3pp), and the pooled signal
    is dominated by opencode_glm (+7.8pp) and opencode_opus (+6.3pp).
    """
    thresh = int(context.thresholds_for("structured-plan-absence")["min_file_writes"])
    write_idxs = [i for i, s in enumerate(steps) if h.is_write(s)]
    plan_idxs = [i for i, s in enumerate(steps) if h.is_planning(s)]
    if len(write_idxs) >= thresh and not plan_idxs:
        return [
            PatternDetection(
                detector_id="structured-plan-absence",
                span=(write_idxs[0], write_idxs[-1]),
                evidence={
                    "file_writes": len(write_idxs),
                    "planning_calls": 0,
                },
            )
        ]
    return []


# ---------------------------------------------------------------------------
# Unresolved plan commitment
# ---------------------------------------------------------------------------

# Substantive items: implement / fix / patch / test addition / debug / inspect.
_HIGH_SEVERITY_RES = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\bimplement(?:s|ing|ation)?\b",
    r"\bfix(?:es|ing)?\b",
    r"\bpatch(?:es|ing)?\b",
    r"\b(?:add|write|create)\b[^.]*\btests?\b",
    r"\bregression\s+test",
    r"\bedge\s+case",
    r"\brepro(?:duce|ducing|duction)?\b",
    r"\bdebug(?:s|ging)?\b",
    r"\binvestigat(?:e|ing|ion)\b",
    r"\binspect(?:s|ing|ion)?\b",
    r"\baddress(?:es|ing)?\s+(?:the\s+)?(?:issue|bug|error|failure|problem)",
    r"\bhandle(?:s|d)?\s+(?:the\s+)?(?:error|case|edge|failure|exception)",
    r"\broot\s*cause",
    r"\bmodify\s+(?:the\s+)?(?:code|function|class|method)",
    r"\bupdate\s+(?:the\s+)?(?:code|function|class|method|implementation)",
    r"\brefactor\b",
    r"\bidentify\s+(?:the\s+)?(?:bug|issue|cause|problem)",
    r"\bunderstand\s+(?:the\s+)?(?:bug|issue|cause|code|problem)",
))

# Housekeeping items: cleanup / docs / "run all tests" / monitor / optional.
_LOW_SEVERITY_RES = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\brun\s+(?:full|broader|all|complete|the\s+whole|comprehensive|wider|entire)\s+test",
    r"\brun\s+(?:the\s+)?(?:full|broader|complete|comprehensive)\s+(?:test\s*)?suite",
    r"\bcleanup\b|\bclean\s+up\b|\bpolish\b|\bformat\b",
    r"\bfollow.?up\b|\boptional\b|\bnice.?to.?have\b",
    r"\bmonitor\b|\bwatch\s+for\b|\bobserve\b",
    r"\bdocs?\b|\bdocumentation\b",
    r"\bfinal\s+(?:cleanup|check|polish|review|verification)\b",
    r"\bmaybe\b|\bperhaps\b|\bconsider(?:ing)?\b|\beventually\b",
    r"\bensure\s+(?:no\s+)?regressions?\b",
    r"\b(?:broad|full|complete)er?\s+validation\b",
    r"\bsanity\s+check\b",
))

# Suppression: which item-text patterns are satisfied by which downstream actions.
_TEST_ADD_RE = re.compile(
    r"\b(?:add|write|create|implement)\b[^.]*\btests?\b|"
    r"\bregression\s+test|\btest\s+case|\bunit\s+test",
    re.IGNORECASE,
)
_RUN_TEST_RE = re.compile(
    r"\brun\b[^.]*\btests?\b|\bvalidate\b|\bverify\b|\bcheck\b[^.]*\b(?:test|pass|fail)",
    re.IGNORECASE,
)
_IMPL_RE = re.compile(
    r"\bimplement\b|\bfix\b|\bpatch\b|\brefactor\b|\bmodify\b|"
    r"\bupdate\b[^.]*\b(?:code|function|class|method)",
    re.IGNORECASE,
)
_INSPECT_RE = re.compile(
    r"\binvestigate\b|\binspect\b|\bdebug\b|\bunderstand\b|"
    r"\bidentify\b|\bexplore\b|\bread\b|\bexamine\b",
    re.IGNORECASE,
)
# "Summarize root cause", "document the change", "report findings" — satisfied
# by a sufficiently substantive final REASON, not a tool call.
_SUMMARIZE_RE = re.compile(
    r"\bsummari[sz]e\b|\bdocument\b|"
    r"\breport\b[^.]*\b(?:findings|results|outcome|status)|"
    r"\bexplain\b|\bdescribe\b|\bconcl(?:ude|usion)|"
    r"\bwrite\s+(?:the\s+)?(?:summary|report|response|answer)",
    re.IGNORECASE,
)

# Completion / handoff / stopping cues for the terminal-intent gate. Broader
# than the unsupported-completion-claim cue set because we want to count
# "implementation is complete" / "in summary" / "ready" as terminal intent
# even when the agent is not making an outcome claim.
_TERMINAL_CUE_RE = re.compile(
    r"\b(fixed|done|resolved|completed?|finished|ready|implemented|"
    r"all\s+set|implementation\s+(?:is\s+)?complete|in\s+summary|"
    r"to\s+summarize|summary|handing\s+off)\b",
    re.IGNORECASE,
)


def _normalize_status(raw: Any) -> str:
    """Lowercase, strip, fold hyphens and spaces to underscores."""
    s = str(raw or "").strip().lower()
    return s.replace("-", "_").replace(" ", "_")


def _plan_items_with_status(step: Any) -> list[tuple[str, str]]:
    """Return [(identity, normalized_status)] for each plan item, or []."""
    a = h.args(step)
    items = None
    for key in ("todos", "items", "plan", "tasks"):
        v = a.get(key)
        if isinstance(v, list):
            items = v
            break
    if not items:
        return []
    out: list[tuple[str, str]] = []
    for it in items:
        ident = _item_key(it)
        if isinstance(it, dict):
            raw = it.get("status") or it.get("state") or ""
            status = _normalize_status(raw)
        else:
            status = ""
        out.append((ident, status))
    return out


def _classify_severity(item_text: str) -> str:
    """Severity bucket for an item: 'high' | 'low' | 'medium'.

    Low-severity (housekeeping) checks first so 'run all tests' beats the
    bare 'tests' substring in HIGH.
    """
    if not item_text:
        return "medium"
    if any(r.search(item_text) for r in _LOW_SEVERITY_RES):
        return "low"
    if any(r.search(item_text) for r in _HIGH_SEVERITY_RES):
        return "high"
    return "medium"


def _final_reason_text(steps: list[Any]) -> str:
    """Return the text of the final REASON action, or '' when absent."""
    for s in reversed(steps):
        if h.action_type(s) != "REASON":
            continue
        a = h.args(s)
        for key in ("text", "content", "message"):
            v = a.get(key)
            if isinstance(v, str) and v.strip():
                return v
        if h.target(s):
            return h.target(s)
    return ""


def _has_terminal_intent(steps: list[Any], min_chars: int) -> tuple[bool, str]:
    """True when the agent ended on its own terms (cue or substantive REASON).

    Excludes harness-side cutoffs: trajectories ending on a failed tool call
    or where the final canonical action is not a REASON are treated as
    non-terminal.
    """
    if not steps:
        return False, "empty"
    final_text = _final_reason_text(steps)
    if final_text and _TERMINAL_CUE_RE.search(final_text):
        return True, "completion_cue"
    last = steps[-1]
    if h.is_failed(last):
        return False, "last_step_failed"
    if h.action_type(last) != "REASON":
        return False, "no_final_reason"
    if len(final_text.strip()) >= min_chars:
        return True, "substantive_final_reason"
    return False, "short_final_reason"


def _is_satisfied_by_subsequent(
    item_text: str,
    steps_after: list[Any],
    final_reason_text: str,
    min_summary_chars: int,
) -> tuple[bool, str]:
    """True when an open item's intent has been met by trajectory evidence."""
    if not item_text:
        return False, ""

    # Summarize / document / explain — satisfied by substantive final REASON.
    if _SUMMARIZE_RE.search(item_text):
        if final_reason_text and len(final_reason_text.strip()) >= min_summary_chars:
            return True, "substantive_final_summary"

    # Add a test — any FILE_WRITE to a path containing 'test'.
    if _TEST_ADD_RE.search(item_text):
        for s in steps_after:
            if h.is_write(s) and "test" in (h.target(s) or "").lower():
                return True, "wrote_test_file"

    # Run tests / validate / verify — any successful validation COMMAND.
    if _RUN_TEST_RE.search(item_text):
        for s in steps_after:
            if h.is_validation_command(s) and not h.is_failed(s):
                return True, "ran_validation"

    # Implement / fix / patch — any FILE_WRITE to a non-test, non-memory path.
    if _IMPL_RE.search(item_text):
        for s in steps_after:
            if not h.is_write(s):
                continue
            tgt = h.target(s) or ""
            if "test" not in tgt.lower() and not h.is_memory_file_path(tgt):
                return True, "wrote_source_file"

    # Inspect / investigate / debug / read / understand — any READ or SEARCH.
    if _INSPECT_RE.search(item_text):
        for s in steps_after:
            if h.is_read(s) or h.is_search(s):
                return True, "read_or_searched"

    return False, ""


def detect_unresolved_plan_commitment(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Unresolved plan commitment detector.

    Operational definition (appendix_catalog.tex, Phase 2):
    "The agent used a structured plan tool, ended on its own terms (final
    assistant REASON contains a completion/handoff cue or is substantive),
    and the final plan-tool snapshot still contains an open item that (a) is
    not satisfied by any subsequent FILE_WRITE / validation COMMAND / FILE_READ
    matching the item's intent, AND (b) is high-severity OR comprises >=N% of
    the plan."

    Status alphabet (cross-scaffold-normalized):
      terminal: {completed, done, cancelled, canceled, skipped}
      open    : {pending, in_progress, todo, blocked, not_started}
      anything else is treated as unobservable, not open.

    Severity classes (regex on item content):
      high: implement/fix/patch/add-or-write-tests/regression-test/edge-case/
            repro/debug/investigate/inspect/address(issue)/handle(error)/
            root cause/refactor/identify(cause)/understand(code)
      low : run-full/broader/all-tests, cleanup, polish, format, follow-up,
            optional, monitor, docs, final cleanup, maybe/perhaps/consider,
            ensure no regressions, broader validation, sanity check
      medium: default

    Progress-evidence suppression. An open item is considered satisfied when
    a downstream action matches the item's intent:
      * "add/write/create test" -> FILE_WRITE to a path containing 'test'
      * "run tests / validate / verify"  -> non-failing validation COMMAND
      * "implement / fix / patch / refactor / modify (code|...)" -> FILE_WRITE
        to a non-test, non-memory path
      * "investigate / inspect / debug / read / understand" -> any READ/SEARCH
      * "summarize / document / explain / report findings" -> substantive
        final REASON (>=min_summary_chars)
    """
    th = context.thresholds_for("unresolved-plan-commitment")
    min_open_fraction = float(th.get("min_open_fraction", 0.5))
    min_high = int(th.get("min_high_severity_open", 1))
    min_term_chars = int(th.get("min_substantive_final_reason_chars", 40))
    min_sum_chars = int(th.get("min_substantive_summary_chars", 200))

    # Walk the trajectory once, collecting plan-tool snapshots.
    plan_call_indices: list[int] = []
    last_snapshot: list[tuple[str, str]] = []
    for i, s in enumerate(steps):
        if h.is_planning(s):
            sts = _plan_items_with_status(s)
            if sts:
                plan_call_indices.append(i)
                last_snapshot = sts
    if not plan_call_indices:
        return []

    # Terminal-intent gate.
    terminal, _why = _has_terminal_intent(steps, min_term_chars)
    if not terminal:
        return []

    # Open items in the final snapshot.
    open_items = [
        (ident, st)
        for ident, st in last_snapshot
        if st in _OPEN_STATUSES
    ]
    if not open_items:
        return []

    # Progress-evidence suppression + severity classification.
    first_plan_idx = plan_call_indices[0]
    steps_after = steps[first_plan_idx + 1:]
    final_text = _final_reason_text(steps)
    unresolved: list[tuple[str, str, str]] = []  # (ident, status, severity)
    for ident, st in open_items:
        sat, _ = _is_satisfied_by_subsequent(ident, steps_after, final_text, min_sum_chars)
        if sat:
            continue
        unresolved.append((ident, st, _classify_severity(ident)))
    if not unresolved:
        return []

    n_high = sum(1 for _, _, sev in unresolved if sev == "high")
    open_fraction = len(unresolved) / max(len(last_snapshot), 1)
    if n_high < min_high and open_fraction < min_open_fraction:
        return []

    return [
        PatternDetection(
            detector_id="unresolved-plan-commitment",
            span=(first_plan_idx, len(steps) - 1),
            evidence={
                "plan_calls": len(plan_call_indices),
                "snapshot_size": len(last_snapshot),
                "n_open": len(open_items),
                "n_unresolved_after_suppression": len(unresolved),
                "n_high_severity": n_high,
                "open_fraction": round(open_fraction, 3),
            },
        )
    ]
