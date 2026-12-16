"""Resolve the nearest enclosing symbol(s) touched by each hunk of a unified diff."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_DIFF_GIT = re.compile(r"^diff --git a/(\S+) b/\S+")
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@(.*)$")
_DECL = re.compile(r"^(\s*)(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)")


@dataclass
class SymbolResult:
    pairs: set = field(default_factory=set)  # set[(file_path, symbol)]
    n_hunks: int = 0
    n_resolved: int = 0


def _indent(text: str) -> int:
    return len(text) - len(text.lstrip(" "))


def _decl_of(text: str):
    """Return (indent, name) if `text` declares a def/class, else None. No diff marker."""
    m = _DECL.match(text)
    if not m:
        return None
    return (len(m.group(1)), m.group(2))


def _hunk_symbols(heading: str, body: list[str]) -> set:
    """Symbols touched by one hunk: the most-specific enclosing def/class of the first
    changed line, plus any def/class the change itself adds or removes."""
    out: set = set()
    decls: list = []  # (indent, name) candidates visible before the first change

    head_text = heading[1:] if heading[:1] == " " else heading  # drop the @@ separator space
    hd = _decl_of(head_text)
    if hd:
        decls.append(hd)

    first_change_indent = None
    for bl in body:
        if not bl:
            continue
        marker, text = bl[0], bl[1:]
        if marker in "+-":
            d = _decl_of(text)
            if d:
                out.add(d[1])  # symbol the change defines/removes
            if first_change_indent is None:
                first_change_indent = _indent(text)
        elif marker == " " and first_change_indent is None:
            d = _decl_of(text)
            if d:
                decls.append(d)
        # other markers ("\ No newline at end of file") are ignored

    if first_change_indent is not None:
        candidates = [d for d in decls if d[0] < first_change_indent]
        if candidates:
            # most specific = largest indent; tie-break by latest occurrence
            best = max(range(len(candidates)),
                       key=lambda k: (candidates[k][0], k))
            out.add(candidates[best][1])
    return out


def resolve_patch_symbols(diff_text: str) -> SymbolResult:
    """Parse a unified diff and return the set of (file_path, symbol) it touches."""
    res = SymbolResult()
    if not diff_text:
        return res
    lines = diff_text.splitlines()
    cur_file = None
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        mg = _DIFF_GIT.match(line)
        if mg:
            cur_file = mg.group(1)
            i += 1
            continue
        mh = _HUNK.match(line)
        if mh and cur_file is not None:
            heading = mh.group(1)
            i += 1
            body = []
            while i < n and not lines[i].startswith("@@ ") and not lines[i].startswith("diff --git "):
                body.append(lines[i])
                i += 1
            res.n_hunks += 1
            syms = _hunk_symbols(heading, body)
            if syms:
                res.n_resolved += 1
                for s in syms:
                    res.pairs.add((cur_file, s))
            continue
        i += 1
    return res
