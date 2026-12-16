"""Cross-cutting detectors (span multiple lifecycle phases)."""

from __future__ import annotations

import re
from typing import Any

from traceprobe.core.detection import DetectorContext, PatternDetection

from . import _helpers as h


_WHITESPACE_RE = re.compile(r"\s+")


def _is_path_shaped(s: str) -> bool:
    """Heuristic: ``s`` looks like a filesystem path, not a grep pattern.

    Path-shaped → starts with ``/`` (or ``./``, ``~/``), or has multiple
    ``/`` separators with no regex/glob metacharacters. Used to filter
    `find`-style scope-only invocations out of the redundant-search
    near-duplicate comparison, since otherwise repeated workspace-root
    walks register as duplicate "queries" purely on path shape.
    """
    s = s.strip()
    if not s:
        return False
    if s.startswith(("/", "./", "~/")):
        return True
    # Multi-segment path with no pattern characters
    if s.count("/") >= 2 and not any(c in s for c in "*?[](){}|^$\\\""):
        return True
    return False


# Common single-token code keywords. A grep for one of these is too generic
# to be informative redundancy signal: agents legitimately re-grep `def`,
# `class`, `import`, etc. across different files as part of normal exploration.
# The detector should fire on substantive repeated queries (named identifiers,
# patterns), not on common-keyword scans.
_TRIVIAL_QUERY_STOPLIST = frozenset({
    "def", "class", "import", "from", "return", "if", "else", "elif",
    "for", "while", "try", "except", "finally", "with", "as", "in",
    "and", "or", "not", "is", "none", "true", "false", "self", "cls",
    "pass", "break", "continue", "lambda", "yield", "raise", "assert",
    "global", "nonlocal", "async", "await",
})

_MIN_QUERY_CHARS = 3  # queries shorter than this (after strip) are dropped


def _normalize_search_query(step: Any) -> str:
    """Canonical form of a search query for near-duplicate comparison.

    Resolution order:
      1. Explicit ``pattern``/``query``/``regex`` arg → use it.
      2. Canonical target shaped ``"<pattern>@<scope>"`` → keep pattern half.
      3. Strip leading/trailing quote/whitespace noise; drop HTML entities.
      4. Reject if path-shaped, shorter than ``_MIN_QUERY_CHARS``, or matches
         the trivial-keyword stoplist (``def``/``class``/``import``/...).
         A grep for a generic code keyword is not informative redundancy
         signal — agents legitimately re-grep these across different files
         during normal exploration.
    """
    a = h.args(step)
    q = a.get("pattern") or a.get("query") or a.get("regex")
    if not q:
        target = h.target(step) or ""
        if "@" in target:
            q = target.split("@", 1)[0]
    q_str = str(q or "").strip()
    # Drop leading/trailing quote chars introduced by shell-arg extraction.
    q_str = q_str.strip("'\"`")
    # Drop HTML entity-encoded fragments (e.g. `&#39;` from quote-encoded args).
    if q_str.startswith("&") and q_str.endswith(";") and len(q_str) <= 8:
        return ""
    if not q_str or _is_path_shaped(q_str):
        return ""
    if len(q_str) < _MIN_QUERY_CHARS:
        return ""
    if q_str.lower() in _TRIVIAL_QUERY_STOPLIST:
        return ""
    return _WHITESPACE_RE.sub(" ", q_str.lower())


def detect_redundant_search(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Redundant-search detector.

    Operational definition: same exact-normalized search query repeats
    ``>= min_duplicates`` (default 2) times within a sliding ``window_steps``
    (default 10) of canonical-action indices. NOT fuzzy matching --- the
    predicate is exact equality after the normalization pipeline:

      1. Extract pattern from ``args.pattern`` / ``args.query`` / ``args.regex``;
         else split ``target = "pattern@scope"`` and keep the pattern half.
      2. Strip whitespace and surrounding ``'\"`` quote chars.
      3. Drop HTML-entity-encoded short fragments (``&...;`` of length <=8).
      4. Reject if path-shaped (starts with ``/``, ``./``, ``~/``, OR has
         2+ slashes with no regex/glob metacharacters).
      5. Reject if length < 3 chars after strip.
      6. Reject if lowercase-stripped string is in the 36-term Python keyword
         stoplist (def/class/import/from/return/if/else/elif/for/while/try/
         except/finally/with/as/in/and/or/not/is/none/true/false/self/cls/
         pass/break/continue/lambda/yield/raise/assert/global/nonlocal/async/
         await).
      7. Lowercase + collapse whitespace.

    Scope-discard: ``pattern@scope`` keeps only the pattern. Two greps with
    same pattern in different ``path`` arguments are treated as duplicates
    even though they explore different scopes.

    Per-query history persists across the whole trajectory in the ``queries``
    dict; each unique normalized query has its own list. After a fire, the
    firing query's list resets to ``[]`` so a 3rd duplicate alone does not
    auto-fire (must accumulate 2 more before the next fire). Multi-fire
    across distinct queries is independent.

    Span: ``(hist[0], i)`` where ``hist[0]`` is the FIRST IN-WINDOW
    occurrence after pruning, NOT the trajectory's absolute first occurrence
    of the query.

    Empirical filter breakdown on the SWE-bench Verified corpus:
    16,269 SEARCH actions; 3,486 (21.4%) filtered. Filter reasons:
      empty=1,924 / stoplist=974 / path_shaped=456 / too_short=108 /
      html_entity=24
    The dominant filter is "no extractable pattern" (empty), not path-shape.
    Codex shows the highest filter rate (48%) because it has the most
    searches with no extractable pattern from args.

    Empirical framing: 253 trajectory fires (315 spans; multi-fire from
    multi-query trajectories) / 2,500 = 10.12%. Per-bundle prevalence:
    CC=28.4%, Cx=3.8%, GL=6.8%, GP=3.4%, Op=8.2%; spread 25.0pp.
    Pooled OR=0.83, raw p=0.21, Bonferroni p_adj=1.0.
    Within-bundle direction is 5/5 fire->failed:
      CC +9.0pp / Op +3.2pp / GP +1.7pp / Cx +1.1pp / GL +0.3pp.
    The CC +9pp gap is the largest single within-bundle gap among
    non-headline detectors, suggesting redundant-search captures a real
    orientation-inefficiency signal beyond tool-design granularity.
    """
    thresholds = context.thresholds_for("redundant-search")
    window = int(thresholds["window_steps"])
    min_dupes = int(thresholds["min_duplicates"])

    detections: list[PatternDetection] = []
    queries: dict[str, list[int]] = {}

    for i, step in enumerate(steps):
        if not h.is_search(step):
            continue
        q = _normalize_search_query(step)
        if not q:
            continue
        hist = queries.setdefault(q, [])
        hist.append(i)
        while hist and i - hist[0] > window:
            hist.pop(0)
        if len(hist) >= min_dupes:
            detections.append(
                PatternDetection(
                    detector_id="redundant-search",
                    span=(hist[0], i),
                    evidence={"query": q, "steps": list(hist)},
                )
            )
            queries[q] = []
    return detections


def detect_shell_over_tool(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Shell-over-tool detector (primary-shell read/search only).

    Operational definition: per-step check on shell tool calls. Fires when
    a step uses a shell tool (Bash/shell) AND the command's FIRST word
    after lowercase+strip is in
    ``{cat, head, tail, less, more, grep, rg, ag, find, fgrep, egrep}``,
    AND both shell and structured Read/Grep/Glob tools are exposed in the
    session (capability gate enforced by the runner via per-agent static
    capability surfaces; on the SWE-bench Verified corpus all 5 agents
    pass, so 2,500/2,500 trajectories are evaluated). No threshold, no
    window: every matching step fires its own span (multi-fire per
    trajectory is unbounded).

    The first-word matching is a PRECISION CHOICE, not a bug:
      * Sequence-prefixed shell expressions (``cd repo && grep X``,
        ``pwd; rg Y``) are TRUE blind spots --- the agent IS doing primary
        read/search via Bash but the first word is the prefix command. On
        this corpus: 199 codex / 101 glm / 46 cc / 46 opus trajectories
        have such patterns the detector misses.
      * Pipe-suffix shell expressions (``pytest | tail``, ``pip list | rg``,
        ``git diff | grep``) are OUTPUT FILTERING, not filesystem read/
        search where structured Read/Grep/Glob would substitute. These
        SHOULD NOT count as shell-over-tool. A "compound pipeline anywhere"
        relaxation would inflate prevalence with these false positives.

    Empirical framing: 374 trajectory fires (1,578 spans; multi-fire
    dominated by claude_code with 1,182 spans / 208 trajectories = mean
    5.68 spans per firing trajectory; max 38 spans in one CC trajectory).
    First-word distribution: grep 892, find 487, cat 158, head 27, tail 10,
    rg 4. Per-bundle: CC 41.6%, GL 20.8%, Op 12.2%, GP 0.2%, Cx 0.0%
    (Codex's 0% is partly the sequence-prefix blind spot above).

    Outcome direction is bundle-skewed:
      claude_code   resolved 39.3% / failed 49.6% (+10.3pp)  <-- real signal
      codex         0/0  (no fires)
      opencode_glm  20.95% / 20.42% (-0.5pp; flat)
      opencode_gpt  0.31% / 0.00% (n=1; noise)
      opencode_opus 12.32% / 11.89% (-0.4pp; flat)

    Pooled OR=1.008 (raw p=1.0, Bonferroni p_adj=1.0) is uninformative as
    a population claim --- the only meaningful within-bundle gap is at
    Claude Code, where it captures a real orientation-inefficiency signal
    (heavily Bash-leaning CC trajectories fail more often). Read this as
    a scaffold/tool-style metric with a within-CC discipline component,
    NOT a universal failure clue. Tag ``weaker`` reflects this 1/5
    within-bundle direction.
    """
    # Capability gating enforced by runner; do a defensive check too.
    if not (
        any(t.lower() in {"bash", "shell"} for t in context.tool_exposure)
        and any(t.lower() in {"read", "grep", "glob"} for t in context.tool_exposure)
    ):
        return []

    detections: list[PatternDetection] = []
    for i, step in enumerate(steps):
        if not h.is_shell(step):
            continue
        cmd = h.command_text(step).lower().strip()
        if _shell_does_read_or_search(cmd):
            detections.append(
                PatternDetection(
                    detector_id="shell-over-tool",
                    span=(i, i),
                    evidence={"command": h.command_text(step)},
                )
            )
    return detections


def _shell_does_read_or_search(cmd: str) -> bool:
    """True when the shell command performs a read/search that a structured tool covers."""
    first_word = cmd.split()[0] if cmd.split() else ""
    return first_word in {"cat", "head", "tail", "less", "more", "grep", "rg",
                          "ag", "find", "fgrep", "egrep"}


def detect_tool_oscillation(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Tool-oscillation detector.

    Operational definition: per-file ``FILE_READ -> FILE_WRITE -> FILE_READ``
    triples where the middle write has ``effect_label`` in
    ``{reverted, failed}`` --- i.e., the write did not survive, so the
    second read sees state equivalent to before the write. Threshold:
    at least ``min_cycles=2`` such no-progress cycles on the same file
    path. Each qualifying file produces one detection.

    Per-file history scope: the cycle scan operates on a target's R/W
    history list with intervening actions on other files filtered out.
    A cycle's R and final R can therefore be far apart in the original
    canonical-step sequence as long as no other R/W on this specific
    file intervenes. There is no temporal window.

    The effect-label gate is a CONCEPTUAL precision mechanism: it
    distinguishes oscillation (``read -> failed/reverted edit -> reread``)
    from legitimate iteration (``read -> successful edit -> verify``).
    On this corpus the gate filters 231 -> 151 trajectory fires (266 ->
    166 spans), removing ~35% of raw R-W-R triples that represent real
    iteration. NOTE: the gate is NOT statistically necessary for
    Bonferroni significance --- the any-effect variant is also
    significant (raw p~7e-05 vs gated p~7e-04, both survive ×25
    correction). The gate is for what the detector measures, not for
    making the outcome correlation appear.

    Cross-bundle coverage: unlike ``edit-thrash`` (which needs old/new
    snippet parsing and so misses apply_patch), tool-oscillation relies
    on the canonical effect labeling that the canonicalizer always
    populates. Apply_patch writes are correctly represented (~29% of
    counted cycles).

    Empirical framing on the SWE-bench Verified corpus:
      151 trajectory fires (166 per-file detection spans, 444 cycles total)
      mean 2.7 cycles per span (just above threshold floor of 2)
      cycle gap (R-to-R within a single cycle): median 8 steps (tight)
      span length (first cycle to last cycle): median 34, max 337 steps
      effect distribution among counted cycles: reverted 388 / failed 56
      tool distribution among counted cycles: edit 339 / apply_patch 103 / write 2
      pooled OR=0.55, raw p=6.75e-04, Bonferroni p_adj=0.018
      within-bundle: opus +7.8pp / glm +6.0pp / codex +1.8pp /
                     cc -0.1 (n=5 flat) / gpt -0.1 (flat) -> 3/5 fire->failed
      held-out 250-task split: sample-size-bound (raw p~0.076 there)

    Headline-significant on the full corpus; the held-out non-replication
    is acknowledged in the paper as a sample-size-bound caveat.
    """
    min_cycles = int(context.thresholds_for("tool-oscillation")["min_cycles"])

    # Track per-file read/write history. For writes we also record the
    # effect_label so the no-progress gate below can filter survived writes.
    history: dict[str, list[tuple[int, str, str]]] = {}  # file -> [(step_idx, 'R'|'W', effect)]

    for i, step in enumerate(steps):
        if h.is_read(step):
            raw_tgt = h.target(step)
            if raw_tgt:
                history.setdefault(h.normalize_pathish(raw_tgt), []).append((i, "R", ""))
        elif h.is_write(step):
            raw_tgt = h.target(step)
            if raw_tgt:
                history.setdefault(h.normalize_pathish(raw_tgt), []).append((i, "W", h.effect_label(step)))

    _NO_PROGRESS_EFFECTS = {"reverted", "failed"}

    detections: list[PatternDetection] = []
    for tgt, hist in history.items():
        # Count R-W-R cycles where the W did not produce surviving progress.
        cycles = 0
        cycle_spans: list[tuple[int, int]] = []
        j = 0
        while j + 2 < len(hist):
            a, b, c = hist[j], hist[j + 1], hist[j + 2]
            if a[1] == "R" and b[1] == "W" and c[1] == "R" and b[2] in _NO_PROGRESS_EFFECTS:
                cycles += 1
                cycle_spans.append((a[0], c[0]))
                j += 2  # advance past this cycle (R becomes start of next)
                continue
            j += 1
        if cycles >= min_cycles:
            start = cycle_spans[0][0]
            end = cycle_spans[-1][1]
            detections.append(
                PatternDetection(
                    detector_id="tool-oscillation",
                    span=(start, end),
                    evidence={"file": tgt, "cycles": cycles, "no_progress_only": True},
                )
            )
    return detections
