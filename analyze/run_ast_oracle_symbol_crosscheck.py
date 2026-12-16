"""AST-oracle cross-check of the regex symbol resolver (TIER-1 #2)."""
from __future__ import annotations

import ast
import csv
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

# reconstructed snippets are arbitrary agent/gold source (regex literals with \s, \w,
# etc.); silence the harmless deprecation noise from ast.parse-ing them.
warnings.filterwarnings("ignore", category=SyntaxWarning)

TraceProbe = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TP = TraceProbe / "experiments" / "analyze"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TP))

import probe_symbol_fileselection as probe  # noqa: E402
import run_success_vs_fail as svf  # noqa: E402
from symbol_resolve import _DIFF_GIT, _HUNK, _hunk_symbols  # noqa: E402

# repoint the probe at canonical TraceProbe-root data/ (written for the TraceProbe tree)
probe.REQ_DIR = TraceProbe / "data" / "requirements"
probe.PATCH_DIR = TraceProbe / "data" / "patch"

_DECL = re.compile(r"^(\s*)(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)")


# ---------------------------------------------------------------------------
# AST oracle: reconstruct post-patch region for one hunk, parse, walk enclosing
# ---------------------------------------------------------------------------

_SYN_OUTER = "__ast_oracle_outer__"  # neutral synthetic scope; never a real symbol


def _ast_hunk_symbols(heading: str, body: list[str]):
    """Enclosing-symbol set for one hunk via the AST oracle.

    Reconstruction (independent of the regex resolver, same input):
      * post-patch region = context (` `) + added (`+`) lines, removed (`-`) dropped;
      * keep the hunk-header decl ONLY when it nests cleanly above the body (its indent
        < the body's min indent) -- otherwise it is a misleading outer scope (e.g. the
        top-level class for an edit deep inside a method) that would dedent-conflict;
      * strip the common indent, wrap the region in a single neutral synthetic scope
        ``def __ast_oracle_outer__():`` so any def/class header in the window has a
        legal enclosing block and a bare-statement region is not mistaken for a func;
      * balance window-cut triple-quoted strings and brackets, and append ``pass`` to
        satisfy trailing dangling block openers (def/if/for/.../except).
    NO function/class *names* are ever synthesized, so the enclosing-symbol set is
    determined purely by the diff's own declarations.

    Returns (symbols: set[str], parsed_ok: bool). ``parsed_ok`` is False when the
    reconstructed region still cannot be parsed (genuinely partial context, e.g. an
    enclosing block opened outside the window); such hunks are excluded from the
    agreement denominators and reported as un-covered.
    """
    region = []  # (text_without_marker, is_changed)
    for bl in body:
        if not bl:
            region.append(("", False))
            continue
        m, txt = bl[0], bl[1:]
        if m == "+":
            region.append((txt, True))
        elif m == " ":
            region.append((txt, False))
        elif m == "-":
            continue  # removed line: not present in the post-patch region
        # other markers ("\ No newline at end of file") ignored

    def ind(t: str) -> int:
        return len(t) - len(t.lstrip(" "))

    nonblank = [t for (t, _) in region if t.strip()]
    if not nonblank:
        return set(), False
    body_min = min(ind(t) for t in nonblank)

    head_text = heading[1:] if heading[:1] == " " else heading
    head_decl = head_text.rstrip() if _DECL.match(head_text) else None
    use_head = head_decl is not None and ind(head_decl) < body_min

    seq = ([(head_decl, False)] if use_head else []) + region  # source order
    base = min(ind(t) for (t, _) in seq if t.strip())
    stripped = [(t[base:] if t.strip() else "") for (t, _) in seq]

    # one neutral synthetic outer scope; region re-indented by 4
    inner = ["    " + s if s.strip() else "" for s in stripped]
    text = "\n".join([f"def {_SYN_OUTER}():"] + inner)

    # balance window-cut triple-quoted strings, then brackets
    for q in ('"""', "'''"):
        if text.count(q) % 2 == 1:
            text += "\n    " + q
    for op, cl in (("(", ")"), ("[", "]"), ("{", "}")):
        d = text.count(op) - text.count(cl)
        if d > 0:
            text += "\n    " + cl * d

    tree = None
    for _ in range(8):  # append `pass` for trailing dangling block openers
        try:
            tree = ast.parse(text)
            break
        except SyntaxError as e:
            msg = str(e)
            if ("expected an indented block" in msg
                    or "expected 'except' or 'finally'" in msg):
                text += "\n        pass"
                continue
            return set(), False
        except ValueError:
            return set(), False
    if tree is None:
        return set(), False

    # changed-line numbers in `tree` coordinates (1 synthetic line prepended)
    changed_lines = set()
    pos = 1  # line 1 is `def __ast_oracle_outer__():`
    for (t, c) in seq:
        pos += 1
        if c and t.strip():
            changed_lines.add(pos)
    if not changed_lines:
        return set(), True

    # collect every FunctionDef/AsyncFunctionDef/ClassDef interval (def OR class:
    # the regex resolver also attributes a hunk to its enclosing class when the edit
    # is at class body level, so the comparison is apples-to-apples)
    intervals = []  # (start, end, name)

    class V(ast.NodeVisitor):
        def _rec(self, node):
            end = getattr(node, "end_lineno", None)
            intervals.append((node.lineno, end, node.name))
            self.generic_visit(node)

        visit_FunctionDef = _rec
        visit_AsyncFunctionDef = _rec
        visit_ClassDef = _rec

    V().visit(tree)

    # Guard against a dangling-docstring-tail window: if the window opens mid-docstring,
    # triple-quote balancing can swallow real def/class declarations into a string
    # literal, silently mis-resolving the changed lines to the enclosing class. Detect
    # it: every def/class declared (by regex) in the region body must appear as an AST
    # node; otherwise the reconstruction is unreliable -> report un-parseable, not wrong.
    decl_names = {m.group(2) for (t, _) in seq
                  for m in [_DECL.match(t)] if m}
    node_names = {name for (_s, _e, name) in intervals if name != _SYN_OUTER}
    if decl_names - node_names:
        return set(), False

    out: set = set()
    for ln in changed_lines:
        best = None
        for s, e, name in intervals:
            if e is None or name == _SYN_OUTER:
                continue  # never attribute to the synthetic wrapper
            if s <= ln <= e and (best is None or s > best[0]):
                best = (s, e, name)
        if best:
            out.add(best[2])
    return out, True


# ---------------------------------------------------------------------------
# Whole-patch resolution via the AST oracle, mirroring resolve_patch_symbols
# ---------------------------------------------------------------------------

@dataclass
class AstResult:
    pairs: set = field(default_factory=set)  # (file_path, symbol)
    n_hunks: int = 0
    n_parsed: int = 0


def ast_resolve_patch_symbols(diff_text: str):
    """AST-oracle analogue of resolve_patch_symbols, using the SAME hunk iteration."""
    res = AstResult()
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
            syms, ok = _ast_hunk_symbols(heading, body)
            if ok:
                res.n_parsed += 1
            for s in syms:
                res.pairs.add((cur_file, s))
            continue
        i += 1
    return res


def hybrid_resolve_patch_symbols(diff_text: str):
    """AST-oracle symbols on every hunk the oracle CAN parse, regex resolver on the
    rest. Isolates the question: where the AST oracle can independently adjudicate,
    does swapping it in for the regex resolver change anything downstream?"""
    res = AstResult()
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
            syms, ok = _ast_hunk_symbols(heading, body)
            if ok:
                res.n_parsed += 1
            else:  # fall back to the regex resolver for un-parseable hunks
                syms = _hunk_symbols(heading[1:] if heading[:1] == " " else heading, body)
            for s in syms:
                res.pairs.add((cur_file, s))
            continue
        i += 1
    return res


# ---------------------------------------------------------------------------
# (1) Hunk-level agreement between regex resolver and AST oracle
# ---------------------------------------------------------------------------

def iter_hunks(diff_text: str):
    """Yield (file, heading, body) per hunk, identical to symbol_resolve's parse."""
    if not diff_text:
        return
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
            yield cur_file, heading, body
            continue
        i += 1


def agreement_over_patches(diffs):
    """Hunk-level agreement stats over an iterable of diff strings."""
    n_hunks = n_parsed = 0
    n_exact = n_overlap = n_nonempty_both = 0
    for d in diffs:
        for _f, heading, body in iter_hunks(d):
            n_hunks += 1
            regex_syms = _hunk_symbols(heading[1:] if heading[:1] == " " else heading, body)
            ast_syms, ok = _ast_hunk_symbols(heading, body)
            if not ok:
                continue
            n_parsed += 1
            if regex_syms == ast_syms:
                n_exact += 1
            if regex_syms and ast_syms:
                n_nonempty_both += 1
                if regex_syms & ast_syms:
                    n_overlap += 1
    return dict(n_hunks=n_hunks, n_parsed=n_parsed, n_exact=n_exact,
                n_overlap=n_overlap, n_nonempty_both=n_nonempty_both)


# ---------------------------------------------------------------------------
# (2) Verdict stability under AST-sourced symbols
# ---------------------------------------------------------------------------

def _make_pair_processor(resolver):
    """probe.process_pair, but every symbol set comes from `resolver` (pure-AST or
    hybrid) instead of the regex resolve_patch_symbols."""
    def _proc(iid, ref_agent, cmp_agent):
        gold = probe._gold_patch(iid)
        ref = probe._agent_patch(ref_agent, iid)
        cmp = probe._agent_patch(cmp_agent, iid)
        anchor_files = set(probe._GOLD_FILE_RE.findall(gold))
        gold_syms = {(f, s) for (f, s) in resolver(gold).pairs if f in anchor_files}
        return probe.symbol_selection_verdict(
            anchor_files=anchor_files,
            ref_files=probe._files_in_patch(ref),
            cmp_files=probe._files_in_patch(cmp),
            gold_syms=gold_syms,
            ref_syms=resolver(ref).pairs,
            cmp_syms=resolver(cmp).pairs,
        )
    return _proc


_process_pair_ast = None      # set in main()
_process_pair_hybrid = None


def rate(pairs, processor):
    opp = ns = 0
    for iid, ref, cmp in pairs:
        v = processor(iid, ref, cmp)
        if v["verdict"] == "no_opportunity":
            continue
        opp += 1
        if v["verdict"] == "non_strong":
            ns += 1
    return ns, opp


def main():
    global _process_pair_ast, _process_pair_hybrid
    import run_function_rr_control as rr  # build_rr_pairs (needs the repointed probe)

    _process_pair_ast = _make_pair_processor(ast_resolve_patch_symbols)
    _process_pair_hybrid = _make_pair_processor(hybrid_resolve_patch_symbols)

    resolved = svf.load_resolved()
    fr = svf.build_pooled(resolved)          # failed-vs-resolved (the 81-opportunity set)
    rr_pairs = rr.build_rr_pairs(resolved)   # resolved-vs-resolved control

    # ---- (1) agreement over every gold+agent patch touched by the FR pairs ----
    diffs = []
    seen_gold = set()
    for iid, ref, cmp in fr:
        if iid not in seen_gold:
            diffs.append(probe._gold_patch(iid))
            seen_gold.add(iid)
        diffs.append(probe._agent_patch(ref, iid))
        diffs.append(probe._agent_patch(cmp, iid))
    agg = agreement_over_patches(d for d in diffs if d)

    def pct(k, n):
        return 100 * k / n if n else float("nan")

    cov = pct(agg["n_parsed"], agg["n_hunks"])
    exact = pct(agg["n_exact"], agg["n_parsed"])
    overlap = pct(agg["n_overlap"], agg["n_nonempty_both"])

    # ---- (2) verdict stability: regex vs AST-hybrid vs pure-AST, FR and RR ----
    fr_ns_rx, fr_opp_rx = rate(fr, probe.process_pair)
    fr_ns_hy, fr_opp_hy = rate(fr, _process_pair_hybrid)
    fr_ns_ast, fr_opp_ast = rate(fr, _process_pair_ast)
    rr_ns_rx, rr_opp_rx = rate(rr_pairs, probe.process_pair)
    rr_ns_hy, rr_opp_hy = rate(rr_pairs, _process_pair_hybrid)

    # per-pair verdict concordance on the FR opportunities (regex vs hybrid)
    same = both_opp = 0
    for iid, ref, cmp in fr:
        a = probe.process_pair(iid, ref, cmp)["verdict"]
        b = _process_pair_hybrid(iid, ref, cmp)["verdict"]
        if a != "no_opportunity" and b != "no_opportunity":
            both_opp += 1
            if a == b:
                same += 1

    fr_p_rx, fr_lo_rx, fr_hi_rx = probe.wilson(fr_ns_rx, fr_opp_rx)
    fr_p_hy, fr_lo_hy, fr_hi_hy = probe.wilson(fr_ns_hy, fr_opp_hy)

    L = []
    L.append("AST-oracle cross-check of the symbol resolver (TIER-1 #2)")
    L.append("=" * 68)
    L.append("(1) HUNK-LEVEL AGREEMENT  (regex resolver vs Python-ast oracle)")
    L.append(f"    hunks total                 : {agg['n_hunks']}")
    L.append(f"    ast-parseable (coverage)    : {agg['n_parsed']}/{agg['n_hunks']} = {cov:.1f}%")
    L.append(f"    exact enclosing-symbol-set  : {agg['n_exact']}/{agg['n_parsed']} = {exact:.1f}%")
    L.append(f"    any-overlap (both non-empty): {agg['n_overlap']}/{agg['n_nonempty_both']} = {overlap:.1f}%")
    L.append("    [un-parseable hunks = genuinely partial context (enclosing block")
    L.append("     opened outside the window); reported, not silently dropped.]")
    L.append("")
    L.append("(2) VERDICT STABILITY  (function-granular symbol-non-strong rate)")
    L.append(f"    FR failed-vs-resolved  regex  : {fr_ns_rx}/{fr_opp_rx} = {pct(fr_ns_rx,fr_opp_rx):.1f}%  "
             f"[Wilson95 {fr_lo_rx*100:.1f},{fr_hi_rx*100:.1f}]   (paper 32.1%)")
    L.append(f"    FR failed-vs-resolved  hybrid : {fr_ns_hy}/{fr_opp_hy} = {pct(fr_ns_hy,fr_opp_hy):.1f}%  "
             f"[Wilson95 {fr_lo_hy*100:.1f},{fr_hi_hy*100:.1f}]  (AST where parseable, regex else)")
    L.append(f"    FR failed-vs-resolved  ast*   : {fr_ns_ast}/{fr_opp_ast} = {pct(fr_ns_ast,fr_opp_ast):.1f}%  "
             f"(*pure-AST: fewer opportunities, coverage-limited)")
    L.append(f"    RR resolved-vs-resolved regex : {rr_ns_rx}/{rr_opp_rx} = {pct(rr_ns_rx,rr_opp_rx):.1f}%   (paper 9.3%)")
    L.append(f"    RR resolved-vs-resolved hybrid: {rr_ns_hy}/{rr_opp_hy} = {pct(rr_ns_hy,rr_opp_hy):.1f}%")
    L.append("")
    L.append(f"    per-pair verdict concordance (regex vs hybrid, shared opps): "
             f"{same}/{both_opp} = {pct(same,both_opp):.1f}%")
    summary = "\n".join(L)
    print(summary)
    (HERE / "ast_oracle_symbol_crosscheck.txt").write_text(summary + "\n")

    # machine-readable rows for downstream
    with (HERE / "ast_oracle_symbol_crosscheck.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "k", "n", "pct"])
        w.writerow(["hunk_coverage", agg["n_parsed"], agg["n_hunks"], f"{cov:.1f}"])
        w.writerow(["exact_agreement", agg["n_exact"], agg["n_parsed"], f"{exact:.1f}"])
        w.writerow(["overlap_agreement", agg["n_overlap"], agg["n_nonempty_both"], f"{overlap:.1f}"])
        w.writerow(["FR_regex", fr_ns_rx, fr_opp_rx, f"{pct(fr_ns_rx,fr_opp_rx):.1f}"])
        w.writerow(["FR_hybrid", fr_ns_hy, fr_opp_hy, f"{pct(fr_ns_hy,fr_opp_hy):.1f}"])
        w.writerow(["FR_ast_pure", fr_ns_ast, fr_opp_ast, f"{pct(fr_ns_ast,fr_opp_ast):.1f}"])
        w.writerow(["RR_regex", rr_ns_rx, rr_opp_rx, f"{pct(rr_ns_rx,rr_opp_rx):.1f}"])
        w.writerow(["RR_hybrid", rr_ns_hy, rr_opp_hy, f"{pct(rr_ns_hy,rr_opp_hy):.1f}"])
        w.writerow(["pair_concordance", same, both_opp, f"{pct(same,both_opp):.1f}"])
    return agg


if __name__ == "__main__":
    main()
