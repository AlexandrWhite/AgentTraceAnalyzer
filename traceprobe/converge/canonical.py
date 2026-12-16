"""Canonical action model: canonicalization, effect labeling, semantic equivalence."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ActionCost:
    tokens: int = 0            # original step-level total tokens (for reference)
    latency_ms: int = 0
    token_share: int = 0       # this action's share of step tokens (step_tokens / N)


@dataclass
class CanonicalAction:
    """A single canonical action from an agent trajectory.

    Effect labels are **observable** (what happened within this run), not **evaluative**
    (whether the action was correct). The distinction:
    - `survived`: FILE_WRITE was not reverted within this run (does NOT mean "correct")
    - `failed`: tool call errored or exit code != 0 (applies to any tool-calling type)
    - `reverted`: subsequent write to same file overwrites before final state
    - `justified`: FILE_READ of a relevant file, validation COMMAND, or SEARCH whose
      scope intersects a target file (observable productive exploration of the
      task-relevant workspace)
    - `recorded`: successful meta-action whose effect is known and observable but
      lives outside the workspace — PLAN state mutation, NAVIGATE of cwd/env,
      FETCH of an external resource, or AGENT_SPAWN completing. Distinct from
      `off_anchor` (which is the residual for SEARCH/FILE_READ that did not
      intersect the gold-patch anchor set) so non-workspace successes are not
      conflated with off-anchor exploration.
    - `reasoning`: REASON action (assistant reasoning text); has no observable effect
    - `off_anchor`: residual — FILE_READ of a non-anchor file, SEARCH whose scope
      does not intersect any anchor file, or any other tool-calling action where
      we cannot decide between productive/harmful/no-op against the oracle path.
      (Renamed from `unknown` for clarity; semantics unchanged.)

    `reasoning` is excluded from effect-label percentage denominators by downstream
    consumers, since reasoning steps have no observable file/command effect.

    Evaluative judgments (was this action correct?) require anchor/oracle grounding.
    """
    step_index: int = 0
    # Action type taxonomy (9 types):
    #   FILE_READ | FILE_WRITE | SEARCH | COMMAND | AGENT_SPAWN | REASON
    #   PLAN     : explicit plan-state manipulation (TodoWrite, TaskCreate, ...)
    #   NAVIGATE : environment-only shell commands (cd, pwd, ls, echo, export, source)
    #   FETCH    : external information retrieval (WebFetch, WebSearch)
    action_type: str = ""
    target: str = ""            # normalized path, command, or pattern
    tool: str = ""              # original tool name
    tool_call_id: str = ""      # stable ID from parsed tool call (for 1:1 failure attribution)
    args: dict = field(default_factory=dict)
    start_time: int | float | None = None  # epoch ms (from tool call or step timing)
    end_time: int | float | None = None    # epoch ms
    status: str = ""            # raw tool status
    cost: ActionCost = field(default_factory=ActionCost)
    effect_label: str = "off_anchor"  # survived | failed | reverted | justified | recorded | reasoning | off_anchor
    effect_detail: dict = field(default_factory=dict)
    phase_label: str | None = None   # LLM-derived: understand | plan | implement | debug | validate | report
    action_label: str | None = None  # LLM-derived fine-grained action (e.g., code_reading, implement_runtime_logic)


# ---------------------------------------------------------------------------
# Action type mapping
# ---------------------------------------------------------------------------

_READ_TOOLS = {"Read", "read"}
_WRITE_TOOLS = {"Edit", "edit", "Write", "write", "NotebookEdit", "patch", "apply_patch", "multiedit", "MultiEdit", "str_replace_editor", "edit_file"}
# apply_patch takes a multi-file patch text and is expanded into one FILE_WRITE
# action per affected file (see _expand_apply_patch_calls below).
_APPLY_PATCH_HEADER_RE = re.compile(
    r"^\*\*\*\s+(?:Update|Add|Delete|Rename)\s+File:\s+(.+?)\s*$",
    re.M,
)
_SEARCH_TOOLS = {"Glob", "glob", "Grep", "grep", "find", "ToolSearch"}
_BASH_TOOLS = {"Bash", "bash", "BashCommand"}
_SPAWN_TOOLS = {"Agent", "agent", "task", "Task"}  # `task` is OpenCode's sub-agent tool
_PLANNING_TOOLS = {
    "todowrite", "TodoWrite",
    "TaskCreate", "TaskUpdate", "TaskList",
    "update_plan",  # Codex's planning tool
}
# External information retrieval tools — promoted to FETCH action type so
# that downstream analyses can distinguish them from generic SEARCH (which
# targets the local codebase). Low volume in the corpus but behaviorally
# distinct.
_FETCH_TOOLS = {
    "WebFetch", "webfetch", "web_fetch",
    "WebSearch", "websearch", "web_search",
}
# Navigation shell commands — promoted from REASON to NAVIGATE so that
# environment-only interactions (cd/ls/pwd/echo/...) are not conflated with
# assistant reasoning text. They produce no file effect but do mutate cwd/env,
# so successful invocations are labeled `recorded` (not `off_anchor`) by
# `assign_effect_labels`; see the `CanonicalAction.effect_label` docstring.
_NAVIGATION_COMMANDS = {"cd", "pwd", "ls", "echo", "export", "set", "source"}

# Fuzzy action classification for base shell commands. `sed` is handled as a
# special case downstream because it can be either a read (`sed -n ...`) or a
# write (`sed -i ...`); we default to FILE_READ here and the dispatcher checks
# for -i. `awk` is omitted because it is too ambiguous to map without parsing
# the script (can print, can redirect). `tee` is a write (writes stdin to file).
_FUZZY_KEYWORDS: dict[str, str] = {
    "grep": "SEARCH", "rg": "SEARCH", "ag": "SEARCH", "find": "SEARCH",
    "cat": "FILE_READ", "head": "FILE_READ", "tail": "FILE_READ", "less": "FILE_READ",
    "sed": "FILE_READ",   # overridden to FILE_WRITE if -i is present
    "tee": "FILE_WRITE",
}


_SHELL_SEQUENCE_SPLIT_RE = re.compile(r"\s*(?:&&);?\s*|\s*;\s*")
_OR_SPLIT_RE = re.compile(r"\s*\|\|\s*")

# Pure-reporter commands: produce only stdout / exit-code; carry no substantive
# intent when they appear as the trailing success/failure branch of a probe
# pattern. We exclude them when walking a composite chain so probes like
# ``ls path && echo "exists" || echo "not found"`` classify on ``ls path``,
# not on the literal ``exists`` report. If *every* segment is a reporter the
# command is legitimately navigational and the last segment is used as before.
_REPORT_COMMANDS = frozenset({"echo", "printf", "true", "false", ":"})


def _is_pure_report(segment: str) -> bool:
    """True when segment is pure reporting: an ``echo``/``printf``/``true``/
    ``false`` with no redirection. Redirections (``echo x > f``) would write
    to the filesystem, so those are not pure reporters."""
    seg = segment.strip()
    if not seg or ">" in seg or "<" in seg:
        return False
    return _extract_base_command(seg) in _REPORT_COMMANDS


def _substantive_stage(command: str) -> str:
    """Return the likely-substantive stage of a composite shell command.

    Shell composition rules differ by operator — each is split on its own
    because conflating them picks the wrong stage:

      - ``&&`` / ``;`` (sequential AND / ordered) — walk BACKWARD and pick
        the last segment that is not a pure reporter (``echo``/``printf``/
        ``true``/``false``). A trailing ``echo "exists"`` after a probe is
        diagnostic output, not the action's intent; the probe is. Falls back
        to the final segment when every stage is a reporter (a purely
        navigational chain).
      - ``||`` (fallback) — the FIRST segment is the preferred attempt;
        subsequent segments are error-recovery fallbacks (``which tox ||
        echo "absent"`` → ``which tox``; without this split we'd classify
        the echo as NAVIGATE and mislabel a fallback probe as navigation).
      - ``|`` (pipe) — the FIRST stage is the data source; downstream stages
        are filters (``cat foo | grep x`` → ``cat foo``).

    Precedence: pick the primary ``||`` segment first, then its last
    non-reporter ``&&``/``;`` segment, then its first pipe stage.
    """
    cmd = command.strip()
    if not cmd:
        return command
    # ``||`` — keep the preferred (first) attempt.
    or_parts = [p for p in _OR_SPLIT_RE.split(cmd) if p.strip()]
    primary = or_parts[0].strip() if or_parts else cmd
    # ``&&`` / ``;`` — keep the final intent, skipping trailing pure reporters.
    seq_parts = [p for p in _SHELL_SEQUENCE_SPLIT_RE.split(primary) if p.strip()]
    if seq_parts:
        chosen = seq_parts[-1]
        for seg in reversed(seq_parts):
            if not _is_pure_report(seg):
                chosen = seg
                break
        last_seq = chosen.strip()
    else:
        last_seq = primary
    # ``|`` — keep the data source.
    pipe_parts = [p for p in last_seq.split("|") if p.strip()]
    return pipe_parts[0].strip() if pipe_parts else last_seq


def _has_composite_operator(command: str) -> bool:
    """True when the command contains a shell chain operator (``&&``, ``||``,
    ``;``, ``|``). Composite commands are routed through the substantive-stage
    classifier instead of the simple single-command dispatcher.
    """
    return any(op in command for op in ("&&", "||", ";", "|"))


def _sed_is_inplace(command: str) -> bool:
    """Return True when a sed command contains an in-place flag (`-i` / `--in-place`).

    We look at space-delimited tokens (post-unwrap), so `sed -i` and `sed -si`
    both match while quoted content like `sed 's/-i//' file` does not (its `-i`
    is inside quotes).
    """
    tokens = command.strip().split()
    # Skip the command name itself.
    for t in tokens[1:]:
        if not t.startswith("-"):
            continue
        # Long form.
        if t in ("--in-place", "--inplace"):
            return True
        # Short form: -i, or combined flags containing `i` (e.g., -si, -ei).
        if t.startswith("-") and not t.startswith("--"):
            if "i" in t[1:]:
                return True
    return False

_VALIDATION_COMMAND_PATTERNS = (
    "pytest", "python -m pytest", "unittest", "tox", "nox", "go test",
    "cargo test", "npm test", "pnpm test", "yarn test", "jest", "vitest",
    "mvn test", "gradle test", "bazel test", "make test", "ctest", "ruff",
    "flake8", "pylint", "mypy", "eslint", "lint", "check", "verify",
)

_PATH_RE = re.compile(
    r"""(?:^|[\s=;|&(])           # boundary
        (                         # path candidates:
           /[^\s;|&)'"]+          #   absolute: /foo/bar
         | \.\.?/[^\s;|&)'"]+     #   explicit relative: ./foo or ../foo
         | (?:[\w.-]+/)+[\w.-]+   #   bare relative with >=1 separator: tests/runtests.py
        )""",
    re.VERBOSE,
)

# Bare-filename tokens that don't have a directory separator but are still
# valid file references (e.g., `cat Makefile`, `head pytest.ini`). Matched
# only when appearing after the command head so we don't grab command names.
_BARE_FILENAMES = frozenset({
    "Makefile", "makefile", "GNUmakefile",
    "Dockerfile", "dockerfile", "Containerfile",
    "README", "README.md", "README.rst", "README.txt",
    "LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING",
    "Procfile", "Gemfile", "Rakefile", "Podfile", "Vagrantfile",
    "CHANGELOG", "CHANGELOG.md", "CHANGES", "AUTHORS", "CONTRIBUTORS",
    "MANIFEST.in", "CMakeLists.txt", "BUILD", "WORKSPACE",
})

# Token shape for bare filenames with extensions or dotfiles:
#   - `foo.py`, `pytest.ini`, `some.file.yaml`   (filename with extension)
#   - `.env`, `.gitignore`, `.bashrc`            (single-dot dotfile)
#   - `.pre-commit-config.yaml`                  (dotfile with extension)
_BARE_FILE_TOKEN_RE = re.compile(
    r"""^(?:
        \.[\w-]+(?:\.[\w-]+)*       # dotfile: .env, .gitignore, .pre-commit.yaml
      | [\w-]+(?:\.[\w-]+)+         # filename with extension: foo.py, pytest.ini
    )$""",
    re.VERBOSE,
)


def _looks_like_bare_filename(tok: str) -> bool:
    """True when `tok` looks like a valid bare filename (no directory separator)."""
    if not tok or "/" in tok:
        return False
    if tok in _BARE_FILENAMES:
        return True
    return bool(_BARE_FILE_TOKEN_RE.match(tok))

# Matches the per-agent workdir layout: ".../workdirs/<instance_id>/<agent>/..."
# and keeps only the repo-relative portion. This lets cross-trajectory
# comparisons (divergence detectors) see the same canonical file identity
# regardless of which agent's sandbox produced the path.
_WORKDIR_RE = re.compile(r"^.*?/workdirs/[^/]+/[^/]+/(.*)$")


def _normalize_target(path: str) -> str:
    """Normalize a file path for comparison.

    - Strips per-agent workdir prefixes ('.../workdirs/<instance>/<agent>/...')
      so cross-trajectory comparisons see the repo-relative path.
    - Handles cross-platform paths (Windows backslashes -> forward slashes)
      and strips drive letters for portability.
    """
    if not path:
        return path
    import posixpath
    p = path.replace("\\", "/")
    if len(p) >= 2 and p[1] == ":" and p[0].isalpha():
        p = p[2:]
    # Strip the per-agent workdir prefix, keeping only the repo-relative path.
    m = _WORKDIR_RE.match(p)
    if m:
        p = m.group(1)
    return posixpath.normpath(p)


def _extract_base_command(command: str) -> str:
    """Extract the base command (first meaningful token) from a shell command."""
    cmd = command.strip()
    # Skip env var assignments
    while "=" in cmd.split()[0] if cmd.split() else False:
        cmd = cmd.split(None, 1)[1] if " " in cmd else cmd
        break
    return cmd.split()[0] if cmd.split() else cmd


def _strip_surrounding_quotes(tok: str) -> str:
    """Remove matched single/double quotes wrapping a token. Returns the token
    unchanged if it isn't quote-wrapped."""
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
        return tok[1:-1]
    return tok


def _extract_bash_paths(command: str) -> list[str]:
    """Extract file-path-like tokens from a bash command.

    Passes in order of preference:
      1. ``_PATH_RE`` on the raw command — matches unquoted absolute / relative /
         slash-bearing paths. Quoted content is skipped here because the regex
         uses ``"'`` as boundary characters, so sed patterns like
         ``'s/a/b/g'`` stay opaque (they're not paths).
      2. Quoted-path pass — tokens fully wrapped in ``"..."`` or ``'...'``.
         Unquote and keep if the result is itself a path (contains ``/`` or
         is a bare filename). This catches ``cat "/abs/path/file.pth"``
         without exposing the internals of ``'s/a/b/g'``.
      3. Bare-filename pass — tokens that look like ``Makefile`` /
         ``pytest.ini`` / ``.gitignore``. Only considered AFTER the command
         head so ``head`` itself is never extracted.
    """
    paths = []

    # Pass 1: unquoted path regex on the raw command.
    for m in _PATH_RE.finditer(command):
        p = m.group(1).rstrip(",:")
        if len(p) >= 2 and p not in ("/", "./", "../"):
            if "/" in p and any(c.isalnum() for c in p.split("/")[-1]):
                paths.append(p)

    tokens = command.split()

    # Pass 2: quoted-path tokens. For each token AFTER the head, if it is
    # wrapped in matching single/double quotes, unquote and admit it only
    # when the inner string looks like a path — `/abs/path`, `rel/path`, or
    # a bare filename like `Makefile`. Crucially, tokens with internal
    # whitespace after quote-strip (e.g., ``"not a path"``) are not admitted
    # because the shell split would have broken them into multiple tokens.
    for tok in tokens[1:]:
        tok_clean = tok.rstrip(",:;)")
        stripped = _strip_surrounding_quotes(tok_clean)
        if stripped == tok_clean:
            continue  # not a quoted token; Pass 1/3 handled it.
        if not stripped or " " in stripped:
            continue
        if stripped in paths:
            continue
        # Accept if it's a "real" path: absolute, slash-bearing, bare filename.
        if stripped.startswith("/") or "/" in stripped or _looks_like_bare_filename(stripped):
            paths.append(stripped)

    # Pass 3: bare-filename tokens (no quotes). Skip flags and already-matched.
    for tok in tokens[1:]:
        tok_clean = tok.rstrip(",:;)")
        if tok_clean.startswith("-") or tok_clean.startswith("'") or tok_clean.startswith('"'):
            continue
        if tok_clean in paths:
            continue
        if _looks_like_bare_filename(tok_clean):
            paths.append(tok_clean)
    return paths


def _search_scope_touches_targets(scope: str, target_files: set[str]) -> bool:
    """True when a SEARCH scope covers at least one target (anchor) file.

    Cases that count as intersection:
      - ``scope`` equals an anchor path (``grep pat src/app.ts`` → targeted read)
      - ``scope`` is a directory prefix of an anchor (``grep -r pat src/`` where
        ``src/app.ts`` is the anchor)
      - an anchor is a prefix of ``scope`` (anchor is a parent dir — rarer,
        but symmetric so we don't miss narrow scopes)

    Plain pattern-wide searches with no path scope (or scope ``.``) are NOT
    upgraded — we only promote when the search was explicitly pointed at a
    task-relevant location.
    """
    if not scope or scope == "." or not target_files:
        return False
    scope_prefix = scope if scope.endswith("/") else scope + "/"
    for t in target_files:
        if not t:
            continue
        if t == scope:
            return True
        if t.startswith(scope_prefix):
            return True
        t_prefix = t if t.endswith("/") else t + "/"
        if scope.startswith(t_prefix):
            return True
    return False


def _is_validation_command(command: str) -> bool:
    """Return True when a shell command appears to run validation."""
    lowered = " ".join(str(command).lower().split())
    if not lowered:
        return False
    return any(pattern in lowered for pattern in _VALIDATION_COMMAND_PATTERNS)


def _navigate_target(command: str, base_cmd: str) -> str:
    """Derive the NAVIGATE action target from a single-segment shell command.

    Distinguishes navigation granularity so downstream diffs can tell `cd tests/`
    apart from `cd src/`. We pick the first non-flag argument as the
    destination/scope; commands with no argument (`pwd`, bare `ls`) fall back to
    ``"."`` for cwd-centric ops and to the base command otherwise.
    """
    tokens = command.split()
    dest = next((t for t in tokens[1:] if not t.startswith("-")), "")
    if dest:
        return _normalize_target(_strip_surrounding_quotes(dest))
    if base_cmd in ("ls", "pwd", "cd"):
        return "."
    return base_cmd


def _plan_target(inp: dict, tool_name: str) -> str:
    """Build a PLAN action target that distinguishes distinct plan snapshots.

    Shape: ``{first_item_summary}#{hash8}`` where the hash is a stable SHA-1
    prefix over the canonicalized plan content (todos list or free-form text).
    An empty plan payload falls back to ``tool_name`` so divergence analysis
    can still see the call. The prefix stays human-readable; the hash suffix
    changes whenever any plan item is added/edited/reordered, so two snapshots
    that share the same first todo but differ later are no longer collapsed.
    """
    todos = inp.get("todos") or inp.get("items") or inp.get("plan")
    content = None
    first_summary = ""
    if isinstance(todos, list) and todos:
        content = todos
        first = todos[0]
        if isinstance(first, dict):
            # `content`/`title`: TodoWrite/TaskCreate. `step`: Codex update_plan.
            first_summary = str(first.get("content") or first.get("title") or first.get("step") or "")
        else:
            first_summary = str(first)
    elif isinstance(todos, (str, dict)):
        content = todos
        first_summary = str(todos) if isinstance(todos, str) else ""
    if content is None:
        return tool_name
    try:
        serialized = json.dumps(content, sort_keys=True, default=str)
    except (TypeError, ValueError):
        serialized = repr(content)
    digest = hashlib.sha1(serialized.encode("utf-8")).hexdigest()[:8]
    prefix = first_summary[:64].strip() if first_summary else tool_name
    return f"{prefix}#{digest}"


def _classify_bash_segment(command: str) -> tuple[str, str]:
    """Classify a single shell segment into (action_type, target).

    Used by the main dispatcher both for simple single-command inputs and for
    the substantive stage extracted from a composite chain. Does not look at
    ``&&``/``||``/``;`` — the caller is responsible for splitting before calling.
    Pipes are permitted because ``_substantive_stage`` strips trailing filters.
    """
    base_cmd = _extract_base_command(command)
    if base_cmd in _NAVIGATION_COMMANDS:
        return "NAVIGATE", _navigate_target(command, base_cmd)
    if base_cmd in _FUZZY_KEYWORDS:
        action_type = _FUZZY_KEYWORDS[base_cmd]
        if base_cmd == "sed" and _sed_is_inplace(command):
            action_type = "FILE_WRITE"
        paths = _extract_bash_paths(command)
        if action_type in ("FILE_READ", "FILE_WRITE") and paths:
            return action_type, _normalize_target(paths[0])
        if action_type == "SEARCH":
            parts = command.split()
            non_flag_args = [p for p in parts[1:] if not p.startswith("-")]
            pattern = non_flag_args[0] if non_flag_args else ""
            scope = _normalize_target(paths[0]) if paths else ""
            return action_type, (f"{pattern}@{scope}" if scope else pattern)
        return action_type, base_cmd
    return "COMMAND", base_cmd


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------

def canonicalize_steps(
    steps: list[dict],
    step_labels: dict[int, dict[str, str]] | None = None,
) -> list[CanonicalAction]:
    """Map parsed steps into a list of CanonicalAction.

    Args:
        step_labels: Optional mapping from step index to
            ``{"phase": ..., "action": ...}`` from the step labeler.
            When provided, each CanonicalAction gets ``phase_label`` and
            ``action_label`` set accordingly.

    Token cost is distributed equally across non-REASON actions within each step
    to prevent step-token duplication. REASON actions get token_share=0.
    """
    actions: list[CanonicalAction] = []

    for step in steps:
        step_idx = step["index"]
        step_tokens = step["tokens"]["total"]
        step_start = len(actions)  # track where this step's actions begin
        label = (step_labels or {}).get(step_idx, {})

        # Reasoning/text parts → REASON actions
        for part in step.get("parts", []):
            ptype = part.get("type", "")
            if ptype in ("text", "reasoning"):
                t_created = step.get("time_created_ms")
                t_completed = step.get("time_completed_ms")
                latency = 0
                if isinstance(t_created, (int, float)) and isinstance(t_completed, (int, float)):
                    latency = max(0, int(t_completed - t_created))
                # Preserve the reasoning text so downstream detectors
                # (unsupported-completion-claim, prompt-skim) can inspect it.
                reason_text = part.get("text") or part.get("content") or ""
                actions.append(CanonicalAction(
                    step_index=step_idx,
                    action_type="REASON",
                    target="",
                    tool=ptype,
                    args={"text": reason_text} if reason_text else {},
                    status="",
                    cost=ActionCost(tokens=step_tokens, latency_ms=latency, token_share=0),
                    effect_label="off_anchor",
                    effect_detail={},
                    phase_label=label.get("phase"),
                    action_label=label.get("action"),
                ))
                break  # One REASON per step max

        # Tool calls → typed actions
        for tc in step.get("tool_calls", []):
            tool_name = tc.get("tool_name", "")
            tc_id = tc.get("tool_id", "") or tc.get("id", "") or ""
            inp = tc.get("input", {})
            if not isinstance(inp, dict):
                inp = {}
            status = tc.get("status", "")

            # Malformed tool-call guard: a read/search/write call that errored
            # AND has no usable structured input is schema-malformed at the
            # scaffold boundary (e.g., the model emitted a JSON payload the
            # scaffold rejected). Classify it explicitly as a failed COMMAND
            # rather than an empty-target FILE_READ/SEARCH/FILE_WRITE — that
            # preserves the failure signal without corrupting file-target
            # statistics downstream.
            if (
                str(status).lower() in ("error", "failed", "failure")
                and tool_name
                and (
                    tool_name in _READ_TOOLS
                    or tool_name in _WRITE_TOOLS
                    or tool_name in _SEARCH_TOOLS
                )
            ):
                expected_keys: tuple[str, ...]
                if tool_name in _READ_TOOLS:
                    expected_keys = ("file_path", "filePath", "path")
                elif tool_name in _WRITE_TOOLS:
                    expected_keys = ("file_path", "filePath", "notebook_path", "path", "patchText")
                else:  # SEARCH
                    expected_keys = ("pattern", "query", "path")
                if not any(k in inp and inp.get(k) for k in expected_keys):
                    actions.append(CanonicalAction(
                        step_index=step_idx,
                        action_type="COMMAND",
                        target=f"<malformed:{tool_name}>",
                        tool=tool_name,
                        tool_call_id=tc_id,
                        args={"_tool_error": tc.get("error"),
                              "_tool_output": tc.get("output"),
                              "_malformed": True},
                        status=status,
                        cost=ActionCost(tokens=step_tokens, latency_ms=0, token_share=0),
                        effect_label="failed",
                        effect_detail={"malformed": True,
                                       "reason": "missing_structured_input",
                                       "expected_keys": list(expected_keys)},
                        phase_label=label.get("phase"),
                        action_label=label.get("action"),
                    ))
                    continue

            # apply_patch: one tool call modifies N files. Expand to N FILE_WRITEs
            # so cross-trajectory anchor matching sees each touched file individually.
            if tool_name == "apply_patch":
                patch_text = inp.get("patchText") or inp.get("input") or ""
                if isinstance(patch_text, str):
                    patch_files = [
                        _normalize_target(f) for f in _APPLY_PATCH_HEADER_RE.findall(patch_text)
                    ]
                else:
                    patch_files = []
                ts_pp = tc.get("time_start")
                te_pp = tc.get("time_end")
                latency_pp = 0
                if isinstance(ts_pp, (int, float)) and isinstance(te_pp, (int, float)) and te_pp >= ts_pp:
                    latency_pp = int(te_pp - ts_pp)
                elif isinstance(tc.get("duration_ms"), (int, float)) and tc.get("duration_ms") > 0:
                    latency_pp = int(tc["duration_ms"])
                if patch_files:
                    for i, pf in enumerate(patch_files):
                        actions.append(CanonicalAction(
                            step_index=step_idx,
                            action_type="FILE_WRITE",
                            target=pf,
                            tool=tool_name,
                            tool_call_id=tc_id,
                            args={**inp, "_tool_output": tc.get("output"), "_tool_error": tc.get("error")} if i == 0 else {"_apply_patch_expanded": True, "_apply_patch_target": pf},
                            start_time=ts_pp if isinstance(ts_pp, (int, float)) else None,
                            end_time=te_pp if isinstance(te_pp, (int, float)) else None,
                            status=status,
                            cost=ActionCost(tokens=step_tokens, latency_ms=latency_pp if i == 0 else 0, token_share=0),
                            effect_label="off_anchor",
                            effect_detail={"apply_patch_expanded": True, "apply_patch_files": patch_files} if i == 0 else {"apply_patch_expanded": True},
                            phase_label=label.get("phase"),
                            action_label=label.get("action"),
                        ))
                    continue
                # No parseable file list — fall through to generic FILE_WRITE below.

            # Determine action_type and target
            action_type = "COMMAND"
            target = ""

            if tool_name in _READ_TOOLS:
                action_type = "FILE_READ"
                # OpenCode's lowercase `read` sometimes uses `path` instead of
                # `file_path`; fall back to it last so it doesn't shadow the
                # canonical keys for tools that set both.
                target = _normalize_target(
                    inp.get("file_path", "")
                    or inp.get("filePath", "")
                    or inp.get("path", "")
                )
            elif tool_name in _WRITE_TOOLS:
                action_type = "FILE_WRITE"
                target = _normalize_target(
                    inp.get("file_path", "")
                    or inp.get("filePath", "")
                    or inp.get("notebook_path", "")
                    or inp.get("path", "")
                )
            elif tool_name in _SEARCH_TOOLS:
                action_type = "SEARCH"
                # Claude Code's ToolSearch uses `query`; Grep/Glob use `pattern`.
                # Fall back to `query` so ToolSearch doesn't produce empty targets.
                pattern = inp.get("pattern") or inp.get("query") or ""
                scope = _normalize_target(inp.get("path", ""))
                target = f"{pattern}@{scope}" if scope else pattern
            elif tool_name in _FETCH_TOOLS:
                # WebFetch / WebSearch — external information retrieval.
                # Semantically close to SEARCH but against external sources.
                action_type = "FETCH"
                # Prefer `url`, fall back to `query`/`prompt`/`pattern`.
                target = (inp.get("url") or inp.get("query")
                          or inp.get("prompt") or inp.get("pattern") or "")
            elif tool_name in _BASH_TOOLS:
                command = inp.get("command", "")
                # Composite chains (`cd X && python test.py`, `cat f | head`)
                # are classified by their substantive stage: sequential ops
                # carry the final intent in the last segment, pipes carry it
                # in the first (data source). Empirically, 9.7k composite
                # commands were previously mislabelled NAVIGATE because their
                # first token happened to be `cd`/`pwd`/`ls`.
                classify_src = _substantive_stage(command) if _has_composite_operator(command) else command
                action_type, target = _classify_bash_segment(classify_src)
            elif tool_name in _SPAWN_TOOLS:
                action_type = "AGENT_SPAWN"
                target = inp.get("description", inp.get("prompt", ""))[:80]
            elif tool_name in _PLANNING_TOOLS:
                # Plan-state manipulation (TodoWrite, update_plan, ...) is
                # behaviorally distinct from free-form assistant reasoning.
                action_type = "PLAN"
                # Target = first-item summary + stable 8-char hash of the full
                # plan so two distinct plan snapshots diverge (a bare prefix
                # would collide whenever the first todo is unchanged).
                target = _plan_target(inp, tool_name)
            else:
                action_type = "COMMAND"
                target = tool_name

            # Compute latency from tool timing
            ts = tc.get("time_start")
            te = tc.get("time_end")
            latency_ms = 0
            if isinstance(ts, (int, float)) and isinstance(te, (int, float)) and te >= ts:
                latency_ms = int(te - ts)
            else:
                dm = tc.get("duration_ms")
                if dm is None:
                    dm = (tc.get("metadata") or {}).get("totalDurationMs")
                if isinstance(dm, (int, float)) and dm > 0:
                    latency_ms = int(dm)

            actions.append(CanonicalAction(
                step_index=step_idx,
                action_type=action_type,
                target=target,
                tool=tool_name,
                tool_call_id=tc_id,
                args={
                    **inp,
                    "_tool_output": tc.get("output"),
                    "_tool_error": tc.get("error"),
                },
                start_time=ts if isinstance(ts, (int, float)) else None,
                end_time=te if isinstance(te, (int, float)) else None,
                status=status,
                cost=ActionCost(tokens=step_tokens, latency_ms=latency_ms, token_share=0),
                effect_label="off_anchor",
                effect_detail={},
                phase_label=label.get("phase"),
                action_label=label.get("action"),
            ))

        # Distribute token_share equally across non-REASON actions in this step.
        # If a step has only REASON actions (no tool calls), the REASON action
        # carries the full step tokens as token_share for conservation.
        step_actions = actions[step_start:]
        non_reason = [a for a in step_actions if a.action_type != "REASON"]
        if non_reason:
            share = step_tokens // len(non_reason)
            remainder = step_tokens - share * len(non_reason)
            for i, a in enumerate(non_reason):
                a.cost.token_share = share + (remainder if i == 0 else 0)
        elif step_actions:
            # REASON-only step: give tokens to the REASON action for conservation
            step_actions[0].cost.token_share = step_tokens

    return actions


# ---------------------------------------------------------------------------
# Effect labeling
# ---------------------------------------------------------------------------

def assign_effect_labels(
    actions: list[CanonicalAction],
    steps: list[dict],
    anchor_files: set[str] | None = None,
) -> None:
    """Assign effect_label to each action based on full trajectory context. Mutates in place."""
    # Determine target files (patch footprint)
    target_files: set[str] = set()
    if anchor_files is not None:
        target_files = {_normalize_target(f) for f in anchor_files}
    else:
        from traceprobe.insight.diagnostics import identify_target_files
        target_files = {_normalize_target(f) for f in identify_target_files(steps)}

    # Collect test/interface files for justification
    test_patterns = {"test_", "_test.", ".test.", "spec_", "_spec.", ".spec.", "tests/", "__tests__/"}
    import_files: set[str] = set()  # files imported by target files
    error_files: set[str] = set()   # files referenced in errors

    # Scan tool call outputs for import/require references to build import_files
    _IMPORT_RE = re.compile(
        r"""(?:import\s+.*?from\s+['"]([^'"]+)['"]"""  # JS/TS import from
        r"""|require\s*\(\s*['"]([^'"]+)['"]"""          # JS require
        r"""|from\s+([\w.]+)\s+import"""                 # Python from X import
        r"""|import\s+([\w.]+))""",                      # Python import X
        re.MULTILINE,
    )
    for step in steps:
        for tc in step.get("tool_calls", []):
            # Check if this tool call reads a target file — scan its output for imports
            inp = tc.get("input", {})
            if isinstance(inp, dict):
                fp = _normalize_target(inp.get("file_path", ""))
                if fp in target_files:
                    output = tc.get("output", "")
                    if isinstance(output, str):
                        for m in _IMPORT_RE.finditer(output):
                            imported = m.group(1) or m.group(2) or m.group(3) or m.group(4)
                            if imported:
                                # Normalize relative imports to potential file paths
                                norm = _normalize_target(imported.replace(".", "/"))
                                import_files.add(norm)
            error_text = tc.get("error", "")
            status = tc.get("status", "")
            if not error_text and status in ("error", "failed", "failure"):
                error_text = tc.get("output", "")
            if isinstance(error_text, str) and error_text:
                for path in _extract_bash_paths(error_text):
                    error_files.add(_normalize_target(path))

    # Build write sequence per target for reverted detection
    writes_by_target: dict[str, list[int]] = {}
    for i, a in enumerate(actions):
        if a.action_type == "FILE_WRITE":
            writes_by_target.setdefault(a.target, []).append(i)

    # Find the last write per target (surviving write)
    last_write_per_target: dict[str, int] = {}
    for target, indices in writes_by_target.items():
        last_write_per_target[target] = indices[-1]

    # Build step lookup for O(1) access by step_index
    step_by_index: dict[int, dict] = {s["index"]: s for s in steps}

    for i, a in enumerate(actions):
        if a.action_type == "REASON":
            a.effect_label = "reasoning"
            continue

        # Failed: tool errored or bad exit code
        if a.status in ("error", "failed", "failure", "cancelled", "timeout"):
            a.effect_label = "failed"
            a.effect_detail["reason"] = "tool_status_error"
            continue
        # Check exit code from original tool call metadata
        _found_failed = False
        step = step_by_index.get(a.step_index)
        if step is not None:
            for tc in step.get("tool_calls", []):
                tc_id = tc.get("tool_id", "") or tc.get("id", "") or ""
                if a.tool_call_id and tc_id:
                    if tc_id != a.tool_call_id:
                        continue
                else:
                    if tc.get("tool_name") != a.tool:
                        continue
                m = tc.get("metadata", {})
                if isinstance(m, dict) and m.get("exit") not in (None, 0):
                    a.effect_label = "failed"
                    a.effect_detail["reason"] = f"exit_code_{m['exit']}"
                    _found_failed = True
                    break
        if _found_failed:
            continue

        if a.action_type == "FILE_WRITE":
            if a.target in last_write_per_target and last_write_per_target[a.target] != i:
                a.effect_label = "reverted"
                a.effect_detail["reason"] = "overwritten_by_later_write"
                a.effect_detail["survives_to_final_patch"] = False
            else:
                a.effect_label = "survived"
                a.effect_detail["survives_to_final_patch"] = True
                a.effect_detail["reason"] = "survived_within_run"

        elif a.action_type == "COMMAND":
            command = ""
            if step is not None:
                for tc in step.get("tool_calls", []):
                    tc_id = tc.get("tool_id", "") or tc.get("id", "") or ""
                    if a.tool_call_id and tc_id and tc_id != a.tool_call_id:
                        continue
                    if not a.tool_call_id and tc.get("tool_name") != a.tool:
                        continue
                    inp = tc.get("input", {})
                    if isinstance(inp, dict):
                        command = inp.get("command", "")
                    break
            if command and _is_validation_command(command):
                a.effect_label = "justified"
                a.effect_detail["reason"] = "validation_command"
            else:
                a.effect_label = "survived"
                a.effect_detail["reason"] = "command_completed"

        elif a.action_type == "FILE_READ":
            nt = a.target
            if nt in target_files:
                a.effect_label = "justified"
                a.effect_detail["reason"] = "target_file"
            elif any(p in nt for p in test_patterns):
                a.effect_label = "justified"
                a.effect_detail["reason"] = "test_file"
            elif nt in error_files:
                a.effect_label = "justified"
                a.effect_detail["reason"] = "error_reference"
            elif any(nt.endswith(imp) or imp.endswith(nt.split("/")[-1].split(".")[0]) for imp in import_files if imp):
                a.effect_label = "justified"
                a.effect_detail["reason"] = "imported_by_target"
            else:
                a.effect_label = "off_anchor"

        elif a.action_type == "SEARCH":
            # Target shape for SEARCH is `pattern@scope` (see dispatcher).
            # A search whose scope intersects a target file is observable
            # productive exploration — same signal as FILE_READ of that file.
            scope = a.target.split("@", 1)[1] if "@" in a.target else ""
            scope_norm = _normalize_target(scope) if scope else ""
            if scope_norm and _search_scope_touches_targets(scope_norm, target_files):
                a.effect_label = "justified"
                a.effect_detail["reason"] = "scoped_to_target"
            else:
                a.effect_label = "off_anchor"

        elif a.action_type in ("PLAN", "NAVIGATE", "FETCH", "AGENT_SPAWN"):
            # Non-workspace meta-actions whose tool call succeeded: plan-state
            # mutation, cwd/env change, external fetch, or sub-agent dispatch.
            # `recorded` (not `off_anchor`) so downstream consumers can distinguish
            # "known non-workspace success" from truly undetermined outcomes.
            a.effect_label = "recorded"
            a.effect_detail["reason"] = f"{a.action_type.lower()}_completed"


# ---------------------------------------------------------------------------
# Cost computation
# ---------------------------------------------------------------------------

DEFAULT_TOKEN_RATE = 50.0


def compute_action_cost(action: CanonicalAction, token_rate: float = DEFAULT_TOKEN_RATE) -> float:
    """Compute scalar cost: token_share + (latency_ms / 1000 * token_rate).

    Uses token_share (the action's proportional share of step tokens) instead of
    the full step token count to prevent cost inflation.
    """
    return action.cost.token_share + (action.cost.latency_ms / 1000.0 * token_rate)


# ---------------------------------------------------------------------------
# Semantic equivalence
# ---------------------------------------------------------------------------

# Effect compatibility for semantic equivalence matching.
# Asymmetric by design:
#   - ``survived`` / ``justified`` are interchangeable (both "useful workspace
#     work") so an edit survived in one trajectory and justified in another
#     still count as the same behavior.
#   - ``failed`` / ``reverted`` / ``reasoning`` / ``recorded`` only match
#     themselves — same observable outcome category.
#   - ``off_anchor`` is a wildcard because we lack evidence to distinguish it
#     (the action succeeded but its productive value against the gold patch
#     is not observably scorable); tightening this would inflate divergence
#     detections on residual cases.
_EFFECT_COMPAT: dict[str, set[str]] = {
    "survived": {"survived", "justified"},
    "justified": {"survived", "justified"},
    "failed": {"failed"},
    "reverted": {"reverted"},
    "reasoning": {"reasoning"},
    "recorded": {"recorded"},
    "off_anchor": {"survived", "failed", "reverted", "justified", "reasoning", "recorded", "off_anchor"},
}


def _targets_match(a: str, b: str) -> bool:
    """Check if two targets match.

    Handles different repo roots by comparing path suffixes.
    '/home/user/repo/src/app.ts' and 'D:/other/repo/src/app.ts'
    both end with 'src/app.ts' and should match.
    """
    if not a or not b:
        return a == b
    na, nb = _normalize_target(a), _normalize_target(b)
    if na == nb:
        return True
    # Suffix match: check if one path ends with a significant suffix of the other
    if na.endswith("/" + nb) or nb.endswith("/" + na):
        return True
    # Cross-root match: find longest common suffix of path segments
    pa = na.split("/")
    pb = nb.split("/")
    common = 0
    for sa, sb in zip(reversed(pa), reversed(pb)):
        if sa == sb:
            common += 1
        else:
            break
    # Match if at least 2 common path segments (e.g., "core/v1/types.go" = 3)
    # and the common suffix includes the filename
    return common >= 2


def _normalize_spawn_target(target: str) -> str:
    """Canonicalize an AGENT_SPAWN description/prompt for equivalence checks.

    Two spawns match when their normalized descriptions match. Without this,
    ``semantic_equivalent`` used to return True for any spawn pair regardless
    of intent — ``explore repo``, ``write fix``, and ``run tests`` all
    collapsed during alignment, inflating recall/precision on
    delegation-heavy trajectories.

    Normalization: lowercase, collapse internal whitespace, strip trailing
    punctuation. Intentionally conservative — we do not do synonym or token
    overlap because a spawn's target is already truncated to 80 chars at
    canonicalization, so small textual variants typically reflect real
    intent differences rather than surface noise.
    """
    if not target:
        return ""
    cleaned = " ".join(target.split()).strip().lower()
    return cleaned.rstrip(".,;:!?")


def semantic_equivalent(
    a: CanonicalAction,
    b: CanonicalAction,
    fuzzy_commands: bool = False,
) -> bool:
    """Check if two canonical actions are semantically equivalent."""
    # Effect compatibility check
    a_compat = _EFFECT_COMPAT.get(a.effect_label, {"off_anchor"})
    b_compat = _EFFECT_COMPAT.get(b.effect_label, {"off_anchor"})
    if b.effect_label not in a_compat and a.effect_label not in b_compat:
        return False

    # Direct type+target match
    if a.action_type == b.action_type:
        if a.action_type == "COMMAND":
            return _extract_base_command(a.target) == _extract_base_command(b.target)
        if a.action_type == "SEARCH":
            return a.target == b.target
        if a.action_type in ("FILE_READ", "FILE_WRITE"):
            return _targets_match(a.target, b.target)
        if a.action_type == "AGENT_SPAWN":
            return _normalize_spawn_target(a.target) == _normalize_spawn_target(b.target)
        if a.action_type == "REASON":
            return True
        return a.target == b.target

    # Fuzzy command matching
    if fuzzy_commands and (a.action_type == "COMMAND" or b.action_type == "COMMAND"):
        cmd_action = a if a.action_type == "COMMAND" else b
        other = b if a.action_type == "COMMAND" else a
        reduced = reduce_composite_command(cmd_action)
        if reduced and reduced.action_type == other.action_type:
            if other.action_type in ("FILE_READ", "FILE_WRITE"):
                return _targets_match(reduced.target, other.target)
            if other.action_type == "SEARCH":
                return reduced.target == other.target
    return False


# ---------------------------------------------------------------------------
# Composite command reduction
# ---------------------------------------------------------------------------

def reduce_composite_command(action: CanonicalAction) -> CanonicalAction | None:
    """Attempt to reduce a COMMAND action to a finer-grained action type.

    Uses last-pipe-stage rule: in 'cat file | grep pattern', grep is the last stage.
    Returns a new CanonicalAction with the reduced type, or None if ambiguous.
    """
    if action.action_type != "COMMAND":
        return None

    command = action.args.get("command", "")
    if not command:
        return None

    # Split by pipe, take last stage
    stages = [s.strip() for s in command.split("|")]
    last_stage = stages[-1]
    first_token = last_stage.split()[0] if last_stage.split() else ""

    reduced_type = _FUZZY_KEYWORDS.get(first_token)
    if not reduced_type:
        return None

    # sed default in _FUZZY_KEYWORDS is FILE_READ; upgrade to FILE_WRITE when
    # the last-stage sed has `-i` (in-place edit). This matches the single-
    # command classifier above.
    if first_token == "sed" and _sed_is_inplace(last_stage):
        reduced_type = "FILE_WRITE"

    # Extract target path
    paths = _extract_bash_paths(command)
    if not paths:
        return None

    target = _normalize_target(paths[0])

    return CanonicalAction(
        step_index=action.step_index,
        action_type=reduced_type,
        target=target,
        tool=action.tool,
        args=action.args,
        status=action.status,
        cost=action.cost,
        effect_label=action.effect_label,
        effect_detail=action.effect_detail,
    )
