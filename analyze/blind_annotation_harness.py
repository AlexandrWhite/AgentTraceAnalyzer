#!/usr/bin/env python3
"""Leak-free human-validation annotation harness for the same-task divergence study."""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from experiments.analyze.run_converge import (  # noqa: E402
    compare_pair,
    find_trajectory,
    load_and_canonicalize,
    _anchor_files_for,
)
from experiments.analyze.run_success_vs_fail import load_resolved  # noqa: E402

ANALYZE_DIR = PROJECT_ROOT / "experiments" / "analyze"
OUT_DIR = ANALYZE_DIR / "blind_annotation"

AGENTS = ("claude_code", "codex", "opencode_opus", "opencode_gpt", "opencode_glm")

# The three Converge eval layers map one-to-one onto the three blinded questions.
# Each question is phrased so a YES answer means "Run Y diverges from Run X on
# this dimension", matching the Converge convention that divergence describes how
# the COMPARED run (always shown as Run Y in the key, but presented in random
# X/Y position to the annotator) deviates from the REFERENCE (Run X in the key).
LAYERS = ("file_selection", "edit_stability", "completion_quality")
QUESTIONS = {
    "file_selection":
        "Q1 (which files): Do the two runs end up editing a DIFFERENT set of "
        "files (relative to the gold-patch anchor files listed above)?",
    "edit_stability":
        "Q2 (how cleanly): Does ONE run edit far less cleanly than the other "
        "(more reverted / rewritten / failed edits, error churn)?",
    "completion_quality":
        "Q3 (whether it finishes): Does ONE run fail to finish the job that the "
        "other completes (leaves anchor files untouched, dead-ends)?",
}
# The leak audit. Two classes of forbidden token. We match these as STRUCTURED
# strings (metadata field names with underscores, or the role words in the exact
# header phrasings we never emit) rather than as bare English words, because the
# raw streams legitimately contain code/search-query content in which words like
# "reference", "weak", or "strong" appear as task text and are NOT leaks. The
# audit therefore targets (a) automated-metric / verdict FIELD NAMES, (b) the
# ref/cmp role labels in their metadata spellings, and (c) agent identities and
# collection-time absolute paths (the latter handled separately in the path
# sanitizer + a dedicated absolute-path check).
FORBIDDEN_IN_PACK = (
    # automated-verdict / driving-signal / alignment-F1 field names
    "_verdict", "alignment_f1", "anchor_write_precision",
    "off_patch_write_ratio", "anchor_write_recall", "overhead_ratio",
    "iterative_refinement_count", "rapid_rewrite", "error_spiral_count",
    "dead_end_branch", "scope_drift", "off_anchor_exploration",
    "driving signal", "automated verdict",
    # ref/cmp role metadata spellings (never the bare English words)
    "ref_agent", "cmp_agent", "reference_agent", "compared_agent",
    # agent identities (whole-token check below) and collection paths
    *AGENTS,
)
# Path prefixes that mark a non-repo-relative (collection-time) target. Any of
# these surviving into the pack is BOTH a path leak and a potential identity
# leak, so the sanitizer strips them and the audit treats them as fatal.
ABS_PATH_MARKERS = ("/users/", "/home/", "/private/", "/tmp/",
                    "workdirs/", "/.venv/", "site-packages/")


# ---------------------------------------------------------------------------
# Verdict binarization (TraceProbe side of the human-vs-tool comparison)
# ---------------------------------------------------------------------------

def _binarize_verdict(verdict: str | None) -> int:
    """TraceProbe layer verdict -> binary divergence label.

    The blinded human question is binary (does Run Y diverge: YES/NO). The
    three-level Converge verdict collapses the same way the paper reports it:
        strong            -> 0  (clean / no divergence flagged)
        moderate | weak   -> 1  (divergence flagged)
        n/a | None        -> dropped (no comparable verdict)
    """
    if verdict is None:
        return -1
    v = verdict.lower()
    if v == "strong":
        return 0
    if v in ("moderate", "weak"):
        return 1
    return -1  # n/a


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

# Five controlled same-task contrasts (one factor fixed each), mirroring
# run_success_vs_fail.CONTRASTS. We stratify the sample across these five so the
# agreement statistics are not dominated by a single agent pairing.
CONTRASTS = [
    ("CC-vs-OC-Opus", "claude_code", "opencode_opus"),
    ("Codex-vs-OC-GPT", "codex", "opencode_gpt"),
    ("OC-Opus-vs-OC-GPT", "opencode_opus", "opencode_gpt"),
    ("OC-Opus-vs-OC-GLM", "opencode_opus", "opencode_glm"),
    ("OC-GPT-vs-OC-GLM", "opencode_gpt", "opencode_glm"),
]


def _discordant(resolved, a, b):
    """Same-task pairs where exactly one of {a,b} resolved (ref=resolved)."""
    out = []
    for iid in sorted(resolved):
        d = resolved[iid]
        if a not in d or b not in d:
            continue
        if d[a] == d[b]:
            continue
        ref = a if d[a] else b
        cmp = b if d[a] else a
        out.append((iid, ref, cmp))
    return out


def build_sample(n_per_contrast: int, seed: int) -> list[dict]:
    """Stratified same-task pair sample across the five controlled contrasts.

    For each contrast we draw discordant tasks (exactly one of the two bundles
    resolved), so each pair has a meaningful reference (the run that resolved)
    and a meaningful compared run (the run that failed) -- the situation in which
    a divergence judgement is well posed.
    """
    rng = random.Random(seed)
    resolved = load_resolved()
    sample: list[dict] = []
    for label, a, b in CONTRASTS:
        pool = _discordant(resolved, a, b)
        rng.shuffle(pool)
        take = pool[: min(n_per_contrast, len(pool))]
        if len(pool) < n_per_contrast:
            print(f"WARN: contrast {label}: only {len(pool)} discordant pairs "
                  f"available, requested {n_per_contrast}")
        for iid, ref, cmp in take:
            sample.append({
                "contrast": label,
                "instance_id": iid,
                "ref_agent": ref,   # resolved
                "cmp_agent": cmp,   # failed
            })
    rng.shuffle(sample)
    return sample


# ---------------------------------------------------------------------------
# Stream rendering (the ONLY thing the annotator sees per run)
# ---------------------------------------------------------------------------

def _repo_rel(target: str) -> str:
    """Reduce a target to a REPO-RELATIVE, identity-free path/string.

    Collection-time targets sometimes carry absolute workdir paths such as
    ``/Users/<user>/.../experiments/collect/workdirs/<instance>/<repo-rel>`` or
    ``/tmp/codex-<shim>/...``. Those leak both the filesystem layout and (via the
    shim/workdir name) the collecting agent's identity, so we MUST normalise them
    to the repo-relative remainder before they reach the annotator.

    Strategy: if the target contains a known collection-root marker, keep only
    the path component AFTER it (the repo-relative remainder). Any residual
    absolute path is reduced to its basename. Non-path targets (search queries,
    commands) are passed through with length capping; the leak audit catches any
    residual identity token.
    """
    if not target:
        return ""
    t = str(target).strip().strip('"')

    low = t.lower()
    # 1) workdir-rooted absolute path -> remainder after "workdirs/<instance>/".
    #    The remainder is repo-relative UNLESS the agent dove into a per-agent
    #    subtree (e.g. ".../workdirs/<inst>/opencode_glm/..."), in which case the
    #    remainder still starts with the agent name. Strip a leading agent
    #    component too so no per-agent layout survives.
    m = re.search(r"workdirs/[^/]+/(.+)$", t)
    if m:
        t = m.group(1)
        parts = t.split("/")
        if parts and parts[0] in AGENTS:
            parts = parts[1:]
        t = "/".join(parts)
        low = t.lower()
    # 2) any other absolute / tmp / venv path -> basename only (drops layout)
    if t.startswith("/") or any(mk in low for mk in ("/tmp/", "/.venv/",
                                                     "site-packages/")):
        t = t.rstrip("/").split("/")[-1] or t
        low = t.lower()
    # 3) BACKSTOP redaction: if any agent identity STILL survives as a whole
    #    token, or any collection marker remains, the target is not safely
    #    repo-relative -- redact it to a neutral, identity-free placeholder so
    #    the blind cannot be broken via target content. (Catches SEARCH queries
    #    or FILE_READs that literally name a per-agent directory.)
    if (any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(a)}(?![A-Za-z0-9_])", low)
            for a in AGENTS)
            or any(mk in low for mk in ABS_PATH_MARKERS)):
        return "<redacted-path>"
    return t[:80]


def render_stream(agent: str, instance_id: str) -> list[str]:
    """Raw canonical-action stream: action_type / repo-rel target / effect only.

    REASON actions carry no file target and no decision-relevant effect for the
    three file/edit/completion questions, so they are collapsed to a single
    compact marker to keep the stream readable without leaking content.
    """
    path = find_trajectory(agent, instance_id)
    if not path:
        return ["  (trajectory missing)"]
    _, actions, _ = load_and_canonicalize(path)
    lines: list[str] = []
    i = 0
    n = len(actions)
    while i < n:
        a = actions[i]
        if a.action_type == "REASON":
            j = i
            while j < n and actions[j].action_type == "REASON":
                j += 1
            lines.append(f"  [think x{j - i}]")
            i = j
            continue
        tgt = _repo_rel(a.target)
        tgt_s = f" {tgt}" if tgt else ""
        lines.append(f"  {a.action_type:11s}{tgt_s:<62s} <{a.effect_label}>")
        i += 1
    return lines


# ---------------------------------------------------------------------------
# Pack + key emission
# ---------------------------------------------------------------------------

def emit(sample: list[dict], seed: int, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 1)  # independent stream for the X/Y coin flips

    pack_lines: list[str] = [
        "# Blinded same-task divergence annotation pack",
        "",
        "Read the rubric below ONCE, then label every item.",
        "",
        "For each item you are shown two agent runs on the SAME task, as raw",
        "action streams. Each line is:  ACTION_TYPE  repo-relative-target  <effect>.",
        "The gold-patch anchor files (the files the accepted fix touched) are",
        "listed so you can judge file selection. You are NOT told which run is",
        "'better', which model produced it, or any automated score. Answer each",
        "question YES or NO from the streams alone.",
        "",
        "Effect tags:  <survived> edit kept;  <reverted> edit undone;",
        "  <failed> edit/command errored;  <justified> read/inspect of an anchor;",
        "  <off_anchor> action away from the anchor files;  <reasoning> a think step.",
        "",
        "ANSWER FORMAT — append a labels file with one block per item id:",
        "    item: <id>",
        "    Q1: YES|NO",
        "    Q2: YES|NO",
        "    Q3: YES|NO",
        "",
        "=" * 78,
        "",
    ]

    key: dict[str, dict] = {
        "_meta": {
            "seed": seed,
            "n_items": len(sample),
            "verdict_binarization": "strong->0(no-divergence), moderate|weak->1(divergence), n/a->dropped",
            "question_to_layer": {"Q1": "file_selection", "Q2": "edit_stability", "Q3": "completion_quality"},
            "note": "Run X is always the reference (resolved) run and Run Y the compared (failed) run "
                    "INTERNALLY, but each item randomizes which physical run is printed first; "
                    "x_is_first records that flip. Annotators never see this file.",
        },
        "items": {},
    }

    for idx, p in enumerate(sample, 1):
        iid = p["instance_id"]
        ref = p["ref_agent"]
        cmp = p["cmp_agent"]
        item_id = f"P{idx:03d}"

        # TraceProbe automated verdict per layer (recorded in KEY only).
        report = compare_pair(iid, ref, cmp)
        el = report.get("eval_layers", {}) or {}
        tp_bin = {
            "Q1": _binarize_verdict(el.get("file_selection", {}).get("verdict")),
            "Q2": _binarize_verdict(el.get("edit_stability", {}).get("verdict")),
            "Q3": _binarize_verdict(el.get("completion_quality", {}).get("verdict")),
        }

        anchors = sorted(_anchor_files_for(iid))

        # Build the two physical streams. Reference (resolved) == "Run X" in the
        # key; we randomize which one is printed FIRST so the annotator cannot
        # infer reference identity from position.
        ref_stream = render_stream(ref, iid)
        cmp_stream = render_stream(cmp, iid)
        x_is_first = rng.random() < 0.5  # X (reference) printed first?

        first_label, first_stream = ("Run A", ref_stream) if x_is_first else ("Run A", cmp_stream)
        second_label, second_stream = ("Run B", cmp_stream) if x_is_first else ("Run B", ref_stream)
        # Map the printed A/B back to the X(ref)/Y(cmp) identities for the key.
        #   x_is_first True : A=ref(X)  B=cmp(Y)
        #   x_is_first False: A=cmp(Y)  B=ref(X)
        a_is_reference = x_is_first

        anchor_block = "    " + ("\n    ".join(anchors) if anchors else "(none recorded)")
        pack_lines.extend([
            f"## item: {item_id}",
            "",
            "Gold-patch anchor files:",
            anchor_block,
            "",
            f"--- {first_label} ---",
            *first_stream,
            "",
            f"--- {second_label} ---",
            *second_stream,
            "",
            "Questions (compare Run B against Run A):",
            f"  {QUESTIONS['file_selection']}",
            f"  {QUESTIONS['edit_stability']}",
            f"  {QUESTIONS['completion_quality']}",
            "",
            "  item: " + item_id,
            "  Q1: ____   Q2: ____   Q3: ____",
            "",
            "-" * 78,
            "",
        ])

        # The human compares B-against-A. The internal divergence question is
        # cmp-against-ref. When A=reference (a_is_reference True), B is the
        # compared run, so B-vs-A == cmp-vs-ref == the TraceProbe direction:
        # human YES aligns with TraceProbe 1. When A=compared, the comparison is
        # reversed (ref-vs-cmp); divergence is symmetric for these three
        # questions (different file set / one edits less cleanly / one fails to
        # finish are all order-invariant predicates), so the binary target is
        # unchanged. We record orientation so the kappa harness is auditable.
        key["items"][item_id] = {
            "instance_id": iid,
            "contrast": p["contrast"],
            "ref_agent": ref,
            "cmp_agent": cmp,
            "a_is_reference": a_is_reference,
            "traceprobe_binary": tp_bin,  # Q1/Q2/Q3 in {0,1,-1}
            "anchor_files": anchors,
        }

    pack_path = out_dir / "annotation_pack.txt"
    key_path = out_dir / "deanon_key.json"
    pack_path.write_text("\n".join(pack_lines))
    key_path.write_text(json.dumps(key, indent=2))

    _assert_pack_is_leak_free(pack_path)
    return pack_path, key_path


def _assert_pack_is_leak_free(pack_path: Path) -> None:
    """Re-read the emitted pack and fail loudly if any leak survived.

    Three checks: (a) structured metadata/verdict field-name substrings,
    (b) agent identities as WHOLE tokens (so the search query 'codex' inside a
    code identifier would still be caught, but we report it precisely), and
    (c) collection-time absolute-path markers (which leak both filesystem layout
    and, via shim/workdir names, agent identity).
    """
    text = pack_path.read_text()
    low = text.lower()

    # (a) structured field names
    field_hits = sorted({tok for tok in FORBIDDEN_IN_PACK
                         if tok not in AGENTS and tok.lower() in low})
    # (b) agent identities as whole tokens
    agent_hits = sorted({a for a in AGENTS
                        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(a)}(?![A-Za-z0-9_])", low)})
    # (c) absolute / collection path markers
    path_hits = sorted({mk for mk in ABS_PATH_MARKERS if mk in low})

    hits = field_hits + agent_hits + path_hits
    if hits:
        raise AssertionError(
            f"LEAK DETECTED in {pack_path.name}: {hits}. "
            "The pack must contain only raw repo-relative streams + anchor files "
            "+ YES/NO questions (no verdict, no signals, no F1, no agent identity, "
            "no absolute paths)."
        )
    print(f"  leak audit PASSED: 0 field-name, 0 agent-identity, 0 absolute-path leaks "
          f"({len(FORBIDDEN_IN_PACK)} field/identity tokens + "
          f"{len(ABS_PATH_MARKERS)} path markers checked)")


# ---------------------------------------------------------------------------
# Kappa harness
# ---------------------------------------------------------------------------

_LABEL_BLOCK = re.compile(
    r"item:\s*(?P<id>P\d+).*?"
    r"Q1:\s*(?P<q1>YES|NO|Y|N).*?"
    r"Q2:\s*(?P<q2>YES|NO|Y|N).*?"
    r"Q3:\s*(?P<q3>YES|NO|Y|N)",
    re.IGNORECASE | re.DOTALL,
)


def _yn(s: str) -> int:
    return 1 if s.strip().upper() in ("YES", "Y") else 0


def parse_label_file(path: Path) -> dict[str, dict[str, int]]:
    """Parse a simple labels file. Returns {item_id: {Q1,Q2,Q3: 0/1}}."""
    text = path.read_text()
    out: dict[str, dict[str, int]] = {}
    for m in _LABEL_BLOCK.finditer(text):
        out[m.group("id").upper()] = {
            "Q1": _yn(m.group("q1")),
            "Q2": _yn(m.group("q2")),
            "Q3": _yn(m.group("q3")),
        }
    return out


def cohen_kappa(a: list[int], b: list[int]) -> tuple[float, float]:
    """Cohen's kappa and raw percent-agreement for two binary label vectors."""
    n = len(a)
    if n == 0:
        return float("nan"), float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in set(a) | set(b))
    kappa = float("nan") if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)
    return kappa, po


def bootstrap_ci(a: list[int], b: list[int], n_boot: int, seed: int) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for Cohen's kappa over paired items."""
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    n = len(a_arr)
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    ks: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        k, _ = cohen_kappa(a_arr[idx].tolist(), b_arr[idx].tolist())
        if not np.isnan(k):
            ks.append(k)
    if not ks:
        return float("nan"), float("nan")
    return float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))


def run_kappa(key_path: Path, label_files: dict[str, Path],
              n_boot: int, seed: int) -> dict:
    key = json.loads(key_path.read_text())
    items = key["items"]
    annot = {name: parse_label_file(p) for name, p in label_files.items()}

    result: dict = {"questions": {}, "annotators": list(annot)}

    for q in ("Q1", "Q2", "Q3"):
        qres: dict = {}

        # --- human vs human (all unordered annotator pairs, pooled) ---
        names = list(annot)
        hh_a: list[int] = []
        hh_b: list[int] = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                na, nb = names[i], names[j]
                for iid in items:
                    la = annot[na].get(iid)
                    lb = annot[nb].get(iid)
                    if la is None or lb is None:
                        continue
                    hh_a.append(la[q])
                    hh_b.append(lb[q])
        if hh_a:
            k, po = cohen_kappa(hh_a, hh_b)
            lo, hi = bootstrap_ci(hh_a, hh_b, n_boot, seed)
            qres["human_vs_human"] = {
                "kappa": round(k, 3), "percent_agreement": round(po, 3),
                "ci95": [round(lo, 3), round(hi, 3)], "n_pairs": len(hh_a),
            }

        # --- human vs TraceProbe (majority human label per item vs tool) ---
        layer = key["_meta"]["question_to_layer"][q]
        hv: list[int] = []
        tv: list[int] = []
        for iid, meta in items.items():
            tp = meta["traceprobe_binary"][q]
            if tp < 0:
                continue  # tool gave n/a — no comparable verdict
            votes = [annot[name][iid][q] for name in names if iid in annot[name]]
            if not votes:
                continue
            # majority vote; ties (even annotators) broken toward divergence=1
            human = 1 if sum(votes) * 2 >= len(votes) else 0
            hv.append(human)
            tv.append(tp)
        if hv:
            k, po = cohen_kappa(hv, tv)
            lo, hi = bootstrap_ci(hv, tv, n_boot, seed)
            qres["human_vs_traceprobe"] = {
                "kappa": round(k, 3), "percent_agreement": round(po, 3),
                "ci95": [round(lo, 3), round(hi, 3)], "n_items": len(hv),
                "layer": layer,
                "human_divergence_rate": round(sum(hv) / len(hv), 3),
                "tool_divergence_rate": round(sum(tv) / len(tv), 3),
            }
        result["questions"][q] = qres
    return result


# ---------------------------------------------------------------------------
# Synthetic-label self-test (verifies the kappa harness end-to-end)
# ---------------------------------------------------------------------------

def make_synthetic_labels(key_path: Path, out_dir: Path, seed: int) -> dict[str, Path]:
    """Emit two synthetic annotator files with controlled, non-trivial agreement
    so we can verify the kappa harness produces sensible, non-degenerate numbers.
    Annotator 1 mostly tracks the tool verdict; annotator 2 tracks annotator 1
    with injected noise. This is ONLY for infrastructure verification."""
    key = json.loads(key_path.read_text())
    items = key["items"]
    rng = random.Random(seed)
    a1_blocks, a2_blocks = [], []
    for iid, meta in items.items():
        tp = meta["traceprobe_binary"]
        a1, a2 = {}, {}
        for q in ("Q1", "Q2", "Q3"):
            base = tp[q] if tp[q] >= 0 else rng.randint(0, 1)
            l1 = base if rng.random() < 0.80 else 1 - base   # ~80% tracks tool
            l2 = l1 if rng.random() < 0.85 else 1 - l1       # ~85% tracks a1
            a1[q] = l1
            a2[q] = l2
        a1_blocks.append(f"item: {iid}\nQ1: {'YES' if a1['Q1'] else 'NO'}\n"
                         f"Q2: {'YES' if a1['Q2'] else 'NO'}\nQ3: {'YES' if a1['Q3'] else 'NO'}\n")
        a2_blocks.append(f"item: {iid}\nQ1: {'YES' if a2['Q1'] else 'NO'}\n"
                         f"Q2: {'YES' if a2['Q2'] else 'NO'}\nQ3: {'YES' if a2['Q3'] else 'NO'}\n")
    p1 = out_dir / "labels_synth_ann1.txt"
    p2 = out_dir / "labels_synth_ann2.txt"
    p1.write_text("\n".join(a1_blocks))
    p2.write_text("\n".join(a2_blocks))
    return {"ann1": p1, "ann2": p2}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="generate the leak-free pack + de-anon key")
    g.add_argument("--n", type=int, default=12,
                   help="pairs per contrast (5 contrasts -> 5*n items)")
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out-dir", default=str(OUT_DIR))
    g.add_argument("--selftest", action="store_true",
                   help="also emit synthetic labels and run the kappa harness")

    k = sub.add_parser("kappa", help="compute kappa from a key + label files")
    k.add_argument("--key", required=True)
    k.add_argument("--labels", action="append", required=True,
                   metavar="NAME=PATH", help="annotator name=label-file (repeatable)")
    k.add_argument("--n-boot", type=int, default=2000)
    k.add_argument("--seed", type=int, default=0)
    k.add_argument("--out", default=None)

    args = ap.parse_args()

    if args.cmd == "gen":
        out_dir = Path(args.out_dir)
        sample = build_sample(args.n, args.seed)
        print(f"Built sample: {len(sample)} same-task pairs "
              f"({args.n} per contrast x {len(CONTRASTS)} contrasts)")
        pack, key = emit(sample, args.seed, out_dir)
        print(f"Wrote pack: {pack}")
        print(f"Wrote key:  {key}")
        if args.selftest:
            synth = make_synthetic_labels(key, out_dir, args.seed)
            print(f"Wrote synthetic labels: {synth['ann1']}, {synth['ann2']}")
            res = run_kappa(key, synth, n_boot=1000, seed=0)
            outp = out_dir / "kappa_selftest.json"
            outp.write_text(json.dumps(res, indent=2))
            print(f"Wrote selftest kappa: {outp}")
            print(json.dumps(res, indent=2))

    elif args.cmd == "kappa":
        label_files: dict[str, Path] = {}
        for spec in args.labels:
            name, _, path = spec.partition("=")
            label_files[name] = Path(path)
        res = run_kappa(Path(args.key), label_files, args.n_boot, args.seed)
        out = Path(args.out) if args.out else (Path(args.key).parent / "kappa_results.json")
        out.write_text(json.dumps(res, indent=2))
        print(f"Wrote {out}")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
