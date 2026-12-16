#!/usr/bin/env python3
"""Emit the LaTeX body for Table II (the anti-pattern detector catalog)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from traceprobe.core.catalog import PatternRecord, by_band  # noqa: E402

OUT_PATH = (
    REPO_ROOT / "_detector_table.tex"
)

DEF_MAX_CHARS = 92  # keep each definition to one line (page budget); full definitions ship in the package

PHASE_ORDER: tuple[str, ...] = (
    "intake", "understand", "plan", "implement",
    "validate", "debug", "report", "cross-cutting",
)
PHASE_COLOR: dict[str, str] = {
    "intake": "blue!70!black",
    "understand": "teal!70!black",
    "plan": "orange!75!black",
    "implement": "green!50!black",
    "validate": "purple!75!black",
    "debug": "red!75!black",
    "report": "brown!80!black",
    "cross-cutting": "gray!60!black",
}
# Failure-mode label for each lifecycle phase (merges the former coverage table:
# the phase a detector fires in IS the failure mode it targets).
FAILURE_MODE: dict[str, str] = {
    "intake": "Context-intake neglect",
    "understand": r"Retrieval \& exploration failure",
    "plan": r"Planning \& decomposition failure",
    "implement": "Edit instability",
    "validate": "Validation neglect",
    "debug": r"Debugging \& recovery failure",
    "report": r"Completion \& reporting failure",
    "cross-cutting": r"Tool \& environment misuse",
}


def _latex_escape(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
        .replace(">=", r"$\geq$")
        .replace("<=", r"$\leq$")
    )


def first_sentence(description: str) -> str:
    text = description.strip()
    idx = text.find(". ")
    if not (0 < idx < 320):
        if len(text) > 200:
            return text[:200].rsplit(" ", 1)[0] + "..."
        return text
    head = text[: idx + 1].strip()
    HEADER_PREFIXES = ("Endgame-style", "Header:", "Note:")
    looks_like_header = any(head.startswith(p) for p in HEADER_PREFIXES)
    if len(head) >= 60 and not looks_like_header:
        return head
    rest = text[idx + 2 :]
    next_idx = rest.find(". ")
    return (
        head + " " + (rest[: next_idx + 1].strip() if 0 < next_idx < 280 else rest)
    ).strip()


def render_threshold_cell(thresholds: Mapping[str, int | float]) -> str:
    if not thresholds:
        return r"\textemdash"
    items = dict(thresholds)
    keys = tuple(sorted(items.keys()))
    if keys == ("min_consecutive_empty",):
        return rf"\texttt{{$\geq${items['min_consecutive_empty']} empty}}"
    if keys == ("min_consecutive_steps",):
        return rf"\texttt{{$\geq${items['min_consecutive_steps']} steps}}"
    if keys == ("min_file_writes",):
        return rf"\texttt{{$\geq${items['min_file_writes']} writes}}"
    if keys == ("min_retries",):
        return rf"\texttt{{$\geq${items['min_retries']} retries}}"
    if keys == ("min_recurrences",):
        return rf"\texttt{{$\geq${items['min_recurrences']} recur.}}"
    if keys == ("tail_window_steps",):
        return rf"\texttt{{tail={items['tail_window_steps']} steps}}"
    if keys == ("min_implement_steps_before_validate",):
        return rf"\texttt{{$\geq${items['min_implement_steps_before_validate']} writes}}"
    if keys == ("min_cycles",):
        return rf"\texttt{{$\geq${items['min_cycles']} cycles}}"
    if set(keys) == {"min_reads", "window_steps"}:
        return rf"\texttt{{$\geq${items['min_reads']} reads / {items['window_steps']} steps}}"
    if set(keys) == {"min_writes", "window_steps"}:
        return rf"\texttt{{$\geq${items['min_writes']} writes / {items['window_steps']} steps}}"
    if set(keys) == {"min_duplicates", "window_steps"}:
        return rf"\texttt{{$\geq${items['min_duplicates']} dups / {items['window_steps']} steps}}"
    if "min_open_fraction" in items:
        return (
            rf"\texttt{{open$\geq${items['min_open_fraction']:g}, "
            rf"high$\geq${items['min_high_severity_open']}}}"
        )
    # [H] semantic-detector thresholds (compact, to fit the narrow column).
    if set(keys) == {"min_code_reads", "min_unused_files"}:
        return rf"\texttt{{$\geq${items['min_code_reads']} reads, {items['min_unused_files']} unused}}"
    if keys == ("min_plan_steps",):
        return rf"\texttt{{$\geq${items['min_plan_steps']} plan steps}}"
    if keys == ("min_reproduce_steps",):
        return rf"\texttt{{$\geq${items['min_reproduce_steps']} repro}}"
    if set(keys) == {"min_transitions", "window_steps"}:
        return rf"\texttt{{$\geq${items['min_transitions']} / {items['window_steps']} steps}}"
    # Generic fallback: escape underscores ([H] keys are snake_case).
    parts = [f"{k}={v}".replace("_", r"\_") for k, v in items.items()]
    return r"\texttt{" + ", ".join(parts) + "}"


def render_detector_cell(record: PatternRecord) -> str:
    """Display name (hyphens -> spaces so it wraps), colored by lifecycle phase."""
    display = record.id.replace("-", " ")
    color = PHASE_COLOR.get(record.phase or "")
    return rf"\textcolor{{{color}}}{{{display}}}" if color else display


def render_type_cell(record: PatternRecord) -> str:
    return "LLM" if record.band == "[H]" else "RULE"


def render_row(record: PatternRecord) -> str:
    detector_cell = render_detector_cell(record)
    raw_def = first_sentence(record.description)
    if len(raw_def) > DEF_MAX_CHARS:
        raw_def = raw_def[:DEF_MAX_CHARS].rsplit(" ", 1)[0] + "..."
    definition = _latex_escape(raw_def)
    threshold_cell = render_threshold_cell(record.thresholds)
    type_cell = render_type_cell(record)
    return f"{detector_cell} & {definition} & {threshold_cell} & {type_cell} \\\\"


def _sort_key(r: PatternRecord) -> tuple[int, int]:
    # Group by lifecycle phase; within a phase, rule ([S]) before LLM ([H]).
    phase_idx = PHASE_ORDER.index(r.phase) if r.phase in PHASE_ORDER else len(PHASE_ORDER)
    return (phase_idx, 0 if r.band == "[S]" else 1)


TABLE_TEMPLATE = r"""% Auto-generated by experiments/analyze/emit_detector_table.py. Do not hand-edit.
\begin{table*}[!t]
\centering
\caption{The anti-pattern detector catalog: 18 structural \textbf{[S]} detectors (\texttt{RULE}; deterministic, the headline subset) and 7 semantic \textbf{[H]} detectors (\texttt{LLM}; labeler-derived, exploratory), grouped by target failure mode. \textit{Definition} is the operational signature (full definitions, calibration provenance, and firing gates in the replication package); \textit{Threshold} reports calibrated firing parameters. \tool does not judge code-semantic correctness or model hallucination (only weak \textbf{[H]} proxies).}
\label{tab:detector-catalog}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash\hyphenpenalty=10000\exhyphenpenalty=10000}p{2.0cm}X>{\raggedright\arraybackslash\hyphenpenalty=10000\exhyphenpenalty=10000}p{1.55cm}l@{}}
\toprule
\textbf{Detector} & \textbf{Definition} & \textbf{Threshold} & \textbf{Type} \\
\midrule
__BODY_ROWS__
\bottomrule
\end{tabularx}
\end{table*}
"""


def emit(records: list[PatternRecord]) -> str:
    by_phase: dict[str, list[PatternRecord]] = {ph: [] for ph in PHASE_ORDER}
    for r in records:
        by_phase.setdefault(r.phase, []).append(r)
    lines: list[str] = []
    for ph in PHASE_ORDER:
        rs = by_phase.get(ph) or []
        if not rs:
            continue
        rs = sorted(rs, key=lambda r: 0 if r.band == "[S]" else 1)  # RULE before LLM
        if lines:
            lines.append(r"\midrule")
        lines.append(
            rf"\multicolumn{{4}}{{@{{}}l}}{{\textcolor{{{PHASE_COLOR[ph]}}}"
            rf"{{\textbf{{{FAILURE_MODE[ph]}}}}}}} \\"
        )
        lines.extend(render_row(r) for r in rs)
    return TABLE_TEMPLATE.replace("__BODY_ROWS__", "\n".join(lines))


def main() -> int:
    s_records = by_band("[S]")
    h_records = by_band("[H]")
    if len(s_records) != 18:
        raise RuntimeError(f"Expected 18 [S] detectors per audit, got {len(s_records)}")
    if len(h_records) != 7:
        raise RuntimeError(f"Expected 7 [H] detectors per audit, got {len(h_records)}")
    records = sorted([*s_records, *h_records], key=_sort_key)
    for r in records:
        if r.phase not in PHASE_ORDER:
            raise RuntimeError(f"Detector {r.id} has unknown phase {r.phase!r}")
    text = emit(records)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(text, encoding="utf-8")
    # Self-check: 25 data rows, each 4 columns (3 separators).
    body_lines = [
        ln for ln in text.splitlines()
        if ln.startswith(r"\textcolor{") and ln.endswith(r"\\")
    ]
    if len(body_lines) != 25:
        raise RuntimeError(f"Self-check failed: emitted {len(body_lines)} rows, expected 25")
    for ln in body_lines:
        if ln.count(" & ") != 3:
            raise RuntimeError(f"Self-check failed: wrong column count: {ln!r}")
    print(f"wrote {OUT_PATH} ({len(body_lines)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
