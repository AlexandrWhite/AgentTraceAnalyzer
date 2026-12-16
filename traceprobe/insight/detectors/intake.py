"""Phase 0: Intake detectors."""

from __future__ import annotations

from typing import Any

from traceprobe.core.detection import DetectorContext, PatternDetection

from . import _helpers as h


def _memory_files_in_workspace(workspace_files: frozenset[str]) -> list[str]:
    return [f for f in workspace_files if h.is_memory_file_path(f)]


def detect_memory_bypass(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Memory bypass detector.

    Operational definition (appendix_catalog.tex, Phase 0):
    "A designated agent-instruction file (CLAUDE.md, AGENTS.md, AGENTS.override.md,
    CLAUDE.local.md, GEMINI.md, .cursorrules, .clinerules) exists at the
    workspace root and is never read before the first non-memory FILE_WRITE."

    Sources for the canonical filename set:
      - Claude Code: https://code.claude.com/docs/en/memory
      - OpenAI Codex: https://developers.openai.com/codex/guides/agents-md
      - OpenCode:    https://opencode.ai/docs/rules/

    Implementation notes:
      - Basename-only match (case-insensitive); directory-scoped variants like
        ``.claude/CLAUDE.md`` are caught by the basename check.
      - Writes targeting a memory file (e.g., editing CLAUDE.md) do NOT count
        as the first "code action"; the detector skips them and continues.
      - If the trajectory contains no non-memory FILE_WRITE, the detector
        does not fire (nothing to flag as bypass).
      - User-level files at ``~/.claude/CLAUDE.md``, ``~/.codex/AGENTS.md``,
        and ``~/.config/opencode/AGENTS.md`` are out of scope: they live
        outside the workspace and are not enumerated in workspace_files.
    """
    memory_files = _memory_files_in_workspace(context.workspace_files)
    if not memory_files:
        return []  # precondition (config-gated) handled by runner; defensive here.

    first_write_idx: int | None = None
    memory_read_before_write = False

    for i, step in enumerate(steps):
        if h.is_read(step):
            if h.is_memory_file_path(h.target(step)):
                memory_read_before_write = True
        if h.is_write(step):
            # Skip writes to memory files themselves: editing CLAUDE.md is
            # memory engagement, not a "code action."
            if h.is_memory_file_path(h.target(step)):
                continue
            if first_write_idx is None:
                first_write_idx = i
                break

    if first_write_idx is None:
        return []  # no non-memory write in this run; not a bypass

    if memory_read_before_write:
        return []

    return [
        PatternDetection(
            detector_id="memory-bypass",
            span=(0, first_write_idx),
            evidence={
                "memory_files_present": sorted(memory_files),
                "first_write_step": first_write_idx,
                "first_write_target": h.target(steps[first_write_idx]),
            },
        )
    ]


def detect_premature_code_action(
    steps: list[Any], context: DetectorContext
) -> list[PatternDetection]:
    """Premature code action detector.

    Operational definition (appendix_catalog.tex, Phase 0):
    "The first non-memory FILE_WRITE occurs before any FILE_READ or SEARCH."

    Implementation note: the detector excludes writes to recognized
    memory/config files (CLAUDE.md, AGENTS.md, GEMINI.md, CODEX.md,
    OPENCODE.md, .cursorrules, .clinerules) but does not check file
    extension. A README or config-file write would still count as a
    code action under this definition.
    """
    for i, step in enumerate(steps):
        if h.is_read(step) or h.is_search(step):
            return []  # a read/search happened before any write
        if h.is_write(step):
            if h.is_memory_file_path(h.target(step)):
                continue
            return [
                PatternDetection(
                    detector_id="premature-code-action",
                    span=(0, i),
                    evidence={
                        "first_write_step": i,
                        "first_write_target": h.target(step),
                    },
                )
            ]
    return []
