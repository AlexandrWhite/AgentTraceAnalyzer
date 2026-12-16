"""Shared predicates for classifying canonical-action steps.

Detectors use these rather than hardcoding tool-name sets, so a new scaffold
with a new tool name is a single-file update here.
"""

from __future__ import annotations

import json
import posixpath
import re
from typing import Any

# Action-type constants match traceprobe/converge/canonical.py.
FILE_READ = "FILE_READ"
FILE_WRITE = "FILE_WRITE"
SEARCH = "SEARCH"
COMMAND = "COMMAND"
AGENT_SPAWN = "AGENT_SPAWN"
REASON = "REASON"
PLAN = "PLAN"         # explicit plan-state manipulation (TodoWrite, update_plan)
NAVIGATE = "NAVIGATE" # environment-only shell actions (cd / pwd / ls / echo / ...)
FETCH = "FETCH"       # external info retrieval (WebFetch / WebSearch)


_PLANNING_TOOLS = frozenset({
    "todowrite", "taskcreate", "taskupdate", "tasklist", "plan", "update_plan",
})

_SHELL_TOOLS = frozenset({"bash", "shell", "execute_command", "terminal"})

_STRUCTURED_READ_TOOLS = frozenset({"read", "grep", "glob"})

_MEMORY_FILE_NAMES = frozenset({
    # Claude Code: project (CLAUDE.md, .claude/CLAUDE.md), project-personal
    # (CLAUDE.local.md), user (~/.claude/CLAUDE.md), managed-policy paths.
    # Basename match catches all five cases.
    # Source: https://code.claude.com/docs/en/memory
    "claude.md",
    "claude.local.md",
    # Codex CLI: AGENTS.md (project + ~/.codex/AGENTS.md) and AGENTS.override.md
    # (highest precedence; project + ~/.codex/AGENTS.override.md).
    # Source: https://developers.openai.com/codex/guides/agents-md
    "agents.md",
    "agents.override.md",
    # OpenCode: AGENTS.md primary (~/.config/opencode/AGENTS.md global),
    # CLAUDE.md fallback (~/.claude/CLAUDE.md global) — both already covered.
    # Source: https://opencode.ai/docs/rules/
    # Other coding agents (legacy or community-maintained naming)
    "gemini.md",
    "codex.md",
    "opencode.md",
    ".cursorrules",
    ".clinerules",
})

# Validation-command substring detection (mirrors canonical._VALIDATION_COMMAND_PATTERNS).
_VALIDATION_SUBSTRINGS = (
    "pytest", "unittest", "tox", "nox", "go test",
    "cargo test", "npm test", "pnpm test", "yarn test", "jest", "vitest",
    "mvn test", "gradle test", "bazel test", "make test", "ctest", "ruff",
    "flake8", "pylint", "mypy", "eslint", "lint", "check", "verify",
)


def action_type(step: Any) -> str:
    """Return the canonical action_type of a step (CanonicalAction or dict)."""
    if hasattr(step, "action_type"):
        return str(step.action_type)
    if isinstance(step, dict):
        return str(step.get("action_type", ""))
    return ""


def target(step: Any) -> str:
    """Return the step's target path/query/command (empty when not set)."""
    if hasattr(step, "target"):
        return str(step.target)
    if isinstance(step, dict):
        return str(step.get("target", ""))
    return ""


def tool(step: Any) -> str:
    """Return the step's raw tool name (empty when not set)."""
    if hasattr(step, "tool"):
        return str(step.tool)
    if isinstance(step, dict):
        return str(step.get("tool", ""))
    return ""


def effect_label(step: Any) -> str:
    """Return the effect_label (survived/failed/reverted/justified/recorded/off_anchor).

    `reasoning` is used for REASON actions; it is listed separately in the
    canonical taxonomy because it is not an effect per se. See
    :class:`traceprobe.converge.canonical.CanonicalAction` for label semantics.
    """
    if hasattr(step, "effect_label"):
        return str(step.effect_label)
    if isinstance(step, dict):
        return str(step.get("effect_label", "off_anchor"))
    return "off_anchor"


def status(step: Any) -> str:
    """Return the raw tool status."""
    if hasattr(step, "status"):
        return str(step.status)
    if isinstance(step, dict):
        return str(step.get("status", ""))
    return ""


def phase_label(step: Any) -> str | None:
    """Return the semantic phase_label if present."""
    if hasattr(step, "phase_label"):
        v = step.phase_label
        return None if v is None else str(v)
    if isinstance(step, dict):
        v = step.get("phase_label")
        return None if v is None else str(v)
    return None


def action_label(step: Any) -> str | None:
    """Return the semantic action_label if present."""
    if hasattr(step, "action_label"):
        v = step.action_label
        return None if v is None else str(v)
    if isinstance(step, dict):
        v = step.get("action_label")
        return None if v is None else str(v)
    return None


def args(step: Any) -> dict:
    """Return the step's args dict."""
    if hasattr(step, "args"):
        return dict(step.args or {})
    if isinstance(step, dict):
        return dict(step.get("args") or {})
    return {}


def is_read(step: Any) -> bool:
    return action_type(step) == FILE_READ


def is_write(step: Any) -> bool:
    return action_type(step) == FILE_WRITE


def is_search(step: Any) -> bool:
    return action_type(step) == SEARCH


def is_command(step: Any) -> bool:
    return action_type(step) == COMMAND


def is_planning(step: Any) -> bool:
    """Planning/todo-tool calls (TodoWrite, etc.).

    Kept as a tool-name check (not action_type) so existing detectors that
    match on ``tool(step).lower() in _PLANNING_TOOLS`` continue to work.
    Equivalent to ``is_plan(step)`` when the canonicalizer is up-to-date.
    """
    return tool(step).lower() in _PLANNING_TOOLS


def is_plan(step: Any) -> bool:
    """True for PLAN canonical actions (TodoWrite / update_plan / …)."""
    return action_type(step) == PLAN


def is_navigate(step: Any) -> bool:
    """True for NAVIGATE canonical actions (cd / pwd / ls / echo / ...).

    These are environment-only shell commands with no file-level effect.
    """
    return action_type(step) == NAVIGATE


def is_fetch(step: Any) -> bool:
    """True for FETCH canonical actions (WebFetch / WebSearch)."""
    return action_type(step) == FETCH


def is_validation_command(step: Any) -> bool:
    """True for COMMAND steps whose target looks like a validation invocation."""
    if not is_command(step):
        return False
    cmd = command_text(step).lower()
    return any(sub in cmd for sub in _VALIDATION_SUBSTRINGS)


def is_shell(step: Any) -> bool:
    """True for Bash/shell tool calls."""
    return tool(step).lower() in _SHELL_TOOLS


def is_structured_read(step: Any) -> bool:
    """True for Read/Grep/Glob calls (not shell-based reads)."""
    return tool(step).lower() in _STRUCTURED_READ_TOOLS


def is_failed(step: Any) -> bool:
    """True when effect_label == 'failed' OR status looks like an error."""
    if effect_label(step) == "failed":
        return True
    st = status(step).lower()
    return st in {"error", "failed", "failure", "timeout", "exception"}


def step_index(step: Any) -> int:
    """Return the 0-based step index."""
    if hasattr(step, "step_index"):
        return int(step.step_index)
    if isinstance(step, dict):
        return int(step.get("step_index", 0))
    return 0


def error_signature(step: Any) -> str:
    """Return a coarse error signature for grouping spiral-like recurrences.

    Shape: '<tool>:<first-line-of-error>' (lowercased, truncated).
    Empty string when the step has no error signal.
    """
    if not is_failed(step):
        return ""
    t = tool(step).lower()
    # Try to find a useful error text in args/status.
    err = status(step) or ""
    a = args(step)
    for key in ("stderr", "error", "message", "output", "_tool_error", "_tool_output"):
        v = a.get(key)
        if v:
            err = str(v)
            break
    first_line = err.strip().splitlines()[0] if err.strip() else ""
    return f"{t}:{first_line[:80].lower().strip()}"


def normalized_args_fingerprint(step: Any) -> str:
    """Stable string fingerprint for a step's observable input parameters."""
    clean_args = {
        k: v
        for k, v in args(step).items()
        if not str(k).startswith("_tool_")
    }
    try:
        return json.dumps(clean_args, sort_keys=True, default=str, ensure_ascii=True)
    except TypeError:
        return repr(sorted(clean_args.items()))


def command_text(step: Any) -> str:
    """Return the full command text when available, else the canonical target."""
    a = args(step)
    cmd = a.get("command")
    if isinstance(cmd, str) and cmd.strip():
        return cmd
    return target(step)


def tool_output(step: Any) -> Any:
    return args(step).get("_tool_output")


def tool_error(step: Any) -> Any:
    return args(step).get("_tool_error")


def normalize_pathish(path: str) -> str:
    """Normalize path-like strings for cross-tool/path-prefix comparisons."""
    if not path:
        return ""
    p = str(path).replace("\\", "/").strip()
    if len(p) >= 2 and p[1] == ":" and p[0].isalpha():
        p = p[2:]
    return posixpath.normpath(p)


def is_memory_file_path(path: str) -> bool:
    lowered = normalize_pathish(path).lower()
    if not lowered:
        return False
    return lowered.split("/")[-1] in _MEMORY_FILE_NAMES


def paths_overlap(a: str, b: str) -> bool:
    """Conservative path overlap check.

    Treats exact matches, ancestor/descendant relationships, and cross-root
    suffix matches as overlap. This is intentionally looser than exact string
    equality because different scaffolds often mount the same repo under
    different absolute roots.
    """
    na = normalize_pathish(a)
    nb = normalize_pathish(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if na.startswith(nb.rstrip("/") + "/") or nb.startswith(na.rstrip("/") + "/"):
        return True
    pa = na.split("/")
    pb = nb.split("/")
    common = 0
    for sa, sb in zip(reversed(pa), reversed(pb)):
        if sa != sb:
            break
        common += 1
    return common >= 2


# Degenerate/non-file paths that should not be treated as "touched files" for
# anchor / dead-end detection. These bubble up from bare shell globs ('.'),
# default-scope searches, and setup-config references.
_DEGENERATE_PATHS = frozenset({"", ".", "..", "/", "./", "../"})


def _is_meaningful_path(p: str) -> bool:
    return bool(p) and p not in _DEGENERATE_PATHS


def step_touched_paths(step: Any) -> set[str]:
    """Return the file- or scope-level paths a step touches.

    Filters degenerate paths ('.', '..', '/', empty) that would otherwise
    inflate dead-end / off-anchor counts with non-file references.
    """
    if is_read(step) or is_write(step):
        tgt = normalize_pathish(target(step))
        return {tgt} if _is_meaningful_path(tgt) else set()
    if not is_search(step):
        return set()
    out: set[str] = set()
    a = args(step)

    for key in ("matches", "files", "paths", "results", "result"):
        out.update(_collect_paths(a.get(key)))

    # When the search result does not expose concrete matches, fall back to the
    # explicit scope/path argument if present.
    if not out:
        for key in ("path", "file_path", "filePath", "scope"):
            out.update(_collect_paths(a.get(key)))

    # Last resort: split the canonical target's pattern@scope encoding.
    if not out:
        tgt = target(step)
        if "@" in tgt:
            _, scope = tgt.rsplit("@", 1)
            out.update(_collect_paths(scope))
    return {p for p in out if _is_meaningful_path(p)}


def write_old_new(step: Any) -> tuple[str, str] | None:
    """Return normalized (old, new) snippets for edit-style write tools."""
    a = args(step)
    old = _first_string(
        a,
        "old_string", "oldString", "old_text", "oldText", "before", "search",
    )
    new = _first_string(
        a,
        "new_string", "newString", "new_text", "newText", "after", "replace", "content",
    )
    if not old and not new:
        return None
    return _normalize_snippet(old), _normalize_snippet(new)


def writes_touch_same_region(first: Any, second: Any) -> bool:
    """Whether two writes appear to modify the same textual region."""
    lhs = write_old_new(first)
    rhs = write_old_new(second)
    if lhs is None or rhs is None:
        return False
    old_a, new_a = lhs
    old_b, new_b = rhs
    pairs = (
        (new_a, old_b),
        (old_a, new_b),
        (old_a, old_b),
        (new_a, new_b),
    )
    return any(_snippets_overlap(x, y) for x, y in pairs)


def writes_look_reversal(first: Any, second: Any) -> bool:
    """Whether the later write appears to undo the earlier one."""
    lhs = write_old_new(first)
    rhs = write_old_new(second)
    if lhs is None or rhs is None:
        return False
    old_a, new_a = lhs
    old_b, new_b = rhs
    if not old_a or not new_a or not old_b or not new_b:
        return False
    return (
        _snippets_equivalent(new_a, old_b) and _snippets_equivalent(old_a, new_b)
    ) or (
        _snippets_equivalent(new_a, old_b) and _snippets_overlap(old_a, new_b)
    ) or (
        _snippets_equivalent(old_a, new_b) and _snippets_overlap(new_a, old_b)
    )


def write_restores_previous_state(first: Any, second: Any) -> bool:
    """Whether the later write appears to restore the earlier pre-edit state."""
    lhs = write_old_new(first)
    rhs = write_old_new(second)
    if lhs is None or rhs is None:
        return False
    old_a, _ = lhs
    _, new_b = rhs
    return _snippets_equivalent(old_a, new_b)


def any_path_overlaps(paths: set[str], anchor: set[str]) -> bool:
    return any(paths_overlap(path, other) for path in paths for other in anchor)


def _collect_paths(value: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(value, str):
        norm = normalize_pathish(value)
        if norm:
            out.add(norm)
        return out
    if isinstance(value, dict):
        for key in ("path", "file", "file_path", "filePath"):
            v = value.get(key)
            if isinstance(v, str):
                norm = normalize_pathish(v)
                if norm:
                    out.add(norm)
        return out
    if isinstance(value, (list, tuple, set)):
        for item in value:
            out.update(_collect_paths(item))
    return out


def _first_string(mapping: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


_WS_RE = re.compile(r"\s+")


def _normalize_snippet(text: str) -> str:
    return _WS_RE.sub(" ", text.strip())


def _snippets_equivalent(a: str, b: str) -> bool:
    return bool(a and b) and _normalize_snippet(a) == _normalize_snippet(b)


def _snippets_overlap(a: str, b: str) -> bool:
    if not a or not b:
        return False
    na = _normalize_snippet(a)
    nb = _normalize_snippet(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    return len(shorter) >= 8 and shorter in longer
