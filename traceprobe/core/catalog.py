"""Pattern catalog: single source of truth for all anti-pattern and divergence-pattern definitions.

Every record is a frozen dataclass. Downstream consumers (insight detectors, converge
detectors, batch runner, paper-table generators) import from this module rather than
hardcoding detector IDs, thresholds, or bands. Renaming a detector is a single-file change.

Record counts (locked to the paper's appendix catalog and Table 4):
    18 structural deterministic anti-patterns ([S])
     7 intent-dependent hypothesis anti-patterns ([H])
     6 cross-trajectory divergence patterns
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping


Band = str  # "[S]" | "[H]" | "divergence"
Phase = str  # "intake" | "understand" | "plan" | "implement" | "validate" | "debug" | "report" | "cross-cutting" | None
Tier = str  # "high" | "med" | "low" (divergence only)
Gating = str  # "config-gated" | "tool-gated" | "capability-gated" | "weaker"


@dataclass(frozen=True)
class PatternRecord:
    """Immutable metadata for one pattern detector.

    Fields:
      id: stable kebab-case identifier used everywhere downstream.
      name: human-readable label matching the paper's table row.
      band: "[S]" | "[H]" | "divergence".
      phase: lifecycle phase for anti-patterns; None for divergence.
      gating: tuple of gating tags (empty when not gated).
      requires_semantic_labels: True for [H] detectors that need the labeler.
      requires_judge_layer: True for detectors that need an LLM judge pass
        beyond the step labeler (e.g., "is this prompt re-referenced?",
        "is this memory write incorrect?"). When True, the runner gate-skips
        the detector with reason "requires_judge_layer" so it cannot misfire
        on absence of taxonomy labels it could never have received.
      thresholds: default threshold map (CLI/tests may override).
      tier: divergence only — "high" | "med" | "low".
      required_signals: divergence only — signals the detector consumes (Table 4 column).
      description: paper's operational definition, copied verbatim.
      legacy_aliases: old detector names in prior code (for migration).
    """

    id: str
    name: str
    band: Band
    description: str
    phase: Phase | None = None
    gating: tuple[Gating, ...] = ()
    requires_semantic_labels: bool = False
    requires_judge_layer: bool = False
    thresholds: Mapping[str, int | float] = field(default_factory=lambda: MappingProxyType({}))
    tier: Tier | None = None
    required_signals: tuple[str, ...] = ()
    legacy_aliases: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# [S] Structural deterministic anti-patterns (18)
# Definitions copied from appendix_catalog.tex.
# ---------------------------------------------------------------------------

_S_PATTERNS: tuple[PatternRecord, ...] = (
    # Phase 0: Intake
    PatternRecord(
        id="memory-bypass",
        name="Memory bypass",
        band="[S]",
        phase="intake",
        gating=("config-gated",),
        thresholds=MappingProxyType({}),
        description=(
            "A designated agent-instruction file (CLAUDE.md, AGENTS.md, "
            "AGENTS.override.md, CLAUDE.local.md, GEMINI.md, .cursorrules, "
            ".clinerules) exists at the workspace root and is never read "
            "before the first non-memory FILE_WRITE. Sources for the "
            "canonical filename set: Claude Code memory docs "
            "(code.claude.com/docs/en/memory), OpenAI Codex AGENTS.md guide "
            "(developers.openai.com/codex/guides/agents-md), and OpenCode "
            "rules (opencode.ai/docs/rules/)."
        ),
    ),
    PatternRecord(
        id="premature-code-action",
        name="Premature code action",
        band="[S]",
        phase="intake",
        description=(
            "The first non-memory FILE_WRITE occurs before any FILE_READ or SEARCH. "
            "Writes to recognized memory/config files (e.g., CLAUDE.md, AGENTS.md, "
            ".cursorrules) are excluded; the detector does not check file extension."
        ),
    ),
    # Phase 1: Understand
    PatternRecord(
        id="empty-result-churn",
        name="Empty-result churn",
        band="[S]",
        phase="understand",
        thresholds=MappingProxyType({"min_consecutive_empty": 2}),
        description=(
            ">=2 consecutive SEARCH steps return zero matches."
        ),
    ),
    PatternRecord(
        id="search-loop",
        name="Search loop",
        band="[S]",
        phase="understand",
        # Threshold tuned from data: at threshold=4 firing was ~99% (non-discriminating);
        # at threshold=10 firing spreads 33-78% across configs (45pp), matching the
        # intent of flagging *unusually long* exploration without productive action.
        thresholds=MappingProxyType({"min_consecutive_steps": 10}),
        description=(
            ">=10 consecutive SEARCH/FILE_READ steps with no FILE_WRITE or validation "
            "COMMAND in between."
        ),
        legacy_aliases=("fruitless_streak", "search_exploration_loop"),
    ),
    PatternRecord(
        id="re-read-churn",
        name="Re-read churn",
        band="[S]",
        phase="understand",
        thresholds=MappingProxyType({"min_reads": 3, "window_steps": 10}),
        description=(
            "Same canonical file path is read at least 3 times within 10 "
            "canonical actions, with no intervening write to that file."
        ),
    ),
    # Phase 2: Plan
    PatternRecord(
        id="structured-plan-absence",
        name="Structured plan absence",
        band="[S]",
        phase="plan",
        gating=("tool-gated", "weaker"),
        thresholds=MappingProxyType({"min_file_writes": 5}),
        description=(
            "Trajectory has >=5 FILE_WRITE steps but no structured plan-tool "
            "call (TodoWrite, update_plan, todowrite). Tool-gated on "
            "planning-tool exposure. Weak planning-discipline warning, not a "
            "severe anti-pattern: the binary 'exactly zero plan calls' "
            "threshold is suppressed by a single perfunctory call, and the "
            "pooled outcome association on this corpus is bundle-skewed "
            "(opencode_glm and opencode_opus dominate; codex flips direction)."
        ),
        legacy_aliases=("plan-less-execution",),
    ),
    PatternRecord(
        id="unresolved-plan-commitment",
        name="Unresolved plan commitment",
        band="[S]",
        phase="plan",
        gating=("tool-gated",),
        thresholds=MappingProxyType({
            "min_open_fraction": 0.5,
            "min_high_severity_open": 1,
            "min_substantive_final_reason_chars": 40,
            "min_substantive_summary_chars": 200,
        }),
        description=(
            "Plan tool used; agent ended on its own terms (final REASON has a "
            "completion/handoff cue or is substantive >=40 chars); final plan "
            "snapshot has at least one open item (status in pending, "
            "in_progress, todo, blocked, not_started) that is NOT satisfied by "
            "any subsequent action matching the item's intent (FILE_WRITE for "
            "implement/test, validation COMMAND for run/verify, FILE_READ or "
            "SEARCH for inspect/investigate, substantive REASON for summarize/"
            "document); after suppression, at least one high-severity item "
            "remains OR open-fraction >= 0.5. Status alphabet normalized "
            "across scaffolds."
        ),
    ),
    # Phase 3: Implement
    PatternRecord(
        id="patch-without-local-inspection",
        name="Patch without local inspection",
        band="[S]",
        phase="implement",
        description=(
            "First patch-style edit (Edit, MultiEdit, str_replace_editor, "
            "apply_patch, edit_file, patch) to a source-like target was never "
            "inspected by a prior FILE_READ or SEARCH on the same path "
            "(normalize_pathish equivalence). Excludes /tmp, /var, /dev "
            "scratch paths; full-file writes (Write) and shell writes "
            "(Bash sed/tee/echo) are not counted because they typically "
            "create new files; apply_patch 'Add File' operations are also "
            "excluded as creation, not editing. Tool-affordance / evidence-"
            "model signal: dominated by Codex's apply_patch style; pooled "
            "outcome association is essentially zero (OR ~0.9, p_adj=1.0)."
        ),
        legacy_aliases=("edit-without-inspection",),
    ),
    PatternRecord(
        id="edit-thrash",
        name="Edit thrash",
        band="[S]",
        phase="implement",
        gating=("weaker",),
        thresholds=MappingProxyType({"min_writes": 3, "window_steps": 10}),
        description=(
            "Same file (path-equivalence) receives >=3 writes within 10 "
            "canonical steps, with observable old/new snippet evidence that a "
            "later write reverses or restores an earlier edit. Currently only "
            "reliable for write tools exposing old/new replacement snippets "
            "(Edit, MultiEdit, str_replace_editor, OpenCode edit); apply_patch "
            "hunks are not parsed for reversal, leaving ~46% of corpus "
            "FILE_WRITE actions unparseable. Weaker variant: 0% prevalence in "
            "Codex and OpenCode (GPT-5.4) reflects this tool-coverage gap, "
            "not behavior."
        ),
    ),
    # Phase 4: Validate
    PatternRecord(
        id="delay-to-first-validation",
        name="Delay to first validation",
        band="[S]",
        phase="validate",
        gating=("weaker",),
        thresholds=MappingProxyType({"min_implement_steps_before_validate": 5}),
        description=(
            "First-validation-episode-only check. The trajectory's first "
            "recognized validation COMMAND (pytest, tox, lint, etc.) occurs "
            "after >=5 FILE_WRITE steps; OR no validation COMMAND fires at "
            "all and total FILE_WRITE >=5. Two firing branches: "
            "late_then_val (eventually validates but waits too long) and "
            "never_val (no validation observed). The never_val branch "
            "overlaps strictly with validation-avoidance's "
            "no-validation-ever case. Threshold tuned from data: median "
            "writes-before-first-validation = 2 on this corpus. The prior "
            "threshold of 10 caught only the ~99th percentile and yielded "
            "near-null signal (pooled OR 0.57, raw p=0.10). Threshold 5 "
            "catches above-median delay and produces 4/5 within-bundle "
            "direction with raw p=0.016 (pooled OR 0.66; Bonferroni still "
            "non-significant). Weaker variant; not in the headline list."
        ),
        legacy_aliases=("late-validation",),
    ),
    PatternRecord(
        id="test-retry-loop",
        name="Test retry loop",
        band="[S]",
        phase="validate",
        gating=("weaker",),
        thresholds=MappingProxyType({"min_retries": 2}),
        description=(
            "No-edit retry loop. Same validation COMMAND text with the same "
            "error_signature is rerun >=3 times with NO intervening "
            "FILE_WRITE between the failures. Any FILE_WRITE clears all "
            "tracked retry sequences -- this is the detector's defining "
            "choice, not a bias: edit-then-rerun-with-same-error is a "
            "different pattern (covered by error-spiral / "
            "recovery-free-retry / edit-thrash, depending on slice). "
            "Weaker variant: production agents on this corpus almost never "
            "rerun the exact same failing validation 3 times without "
            "editing (6/2,500 fires; 5/6 on resolved tasks, mostly "
            "intentional baseline re-runs). Read as positive-discipline "
            "evidence, not a failure predictor."
        ),
    ),
    # Phase 5: Debug / Recover
    PatternRecord(
        id="error-spiral",
        name="Error spiral",
        band="[S]",
        phase="debug",
        gating=("weaker",),
        thresholds=MappingProxyType({"min_recurrences": 3}),
        description=(
            "Same failed tool action, defined by identical error signature "
            "plus identical target/args fingerprint, recurs at least 3 times "
            "with no intervening FILE_WRITE. Any FILE_WRITE clears all "
            "tracked sequences; any change in target or args resets the "
            "per-signature counter -- this is the detector's defining choice. "
            "Edit-then-rerun-with-same-error is a different pattern (covered "
            "by recovery-free-retry / edit-thrash). Production agents on this "
            "corpus rarely exhibit no-edit-no-param-change error spirals "
            "(10/2,500 fires; 8/10 on resolved tasks, mostly intentional "
            "baseline re-runs). No meaningful within-bundle outcome direction. "
            "Read as positive-discipline evidence, not a failure predictor."
        ),
        legacy_aliases=("error_recurrence",),
    ),
    PatternRecord(
        id="recovery-free-retry",
        name="Recovery-free retry",
        band="[S]",
        phase="debug",
        gating=("weaker",),
        description=(
            "Adjacent pair (step[i], step[i+1]) where step[i] is_failed, "
            "both share the same tool, and args(step[i]) == args(step[i+1]) "
            "(raw dict equality). Note: step[i+1] need NOT be failed -- only "
            "step[i] is required to fail. The 'no parameter change' "
            "requirement is implemented as raw args dict equality, which is "
            "stricter than the prose suggests (compares all args keys "
            "including timeout, workdir, description, _tool_output, etc.). "
            "Of 2,500 trajectories, 986 (39.4%) have at least one adjacent "
            "failed-step followed by same-tool retry, but only 4 (0.16%) "
            "feature exact-replay (5 spans, since one trajectory has two "
            "consecutive adjacent pairs). The 39% / 0.16% gap is the "
            "load-bearing finding: production agents change SOMETHING "
            "between attempts even when reusing the tool after failure. "
            "Read as positive-discipline evidence."
        ),
    ),
    # Phase 6: Report / Complete
    PatternRecord(
        id="no-formal-tail-validation",
        name="No formal tail validation",
        band="[S]",
        phase="report",
        gating=("weaker",),
        thresholds=MappingProxyType({"tail_window_steps": 5}),
        description=(
            "Endgame-style descriptive metric, NOT an anti-pattern / failure "
            "clue. Mechanically: in the intersection of (post-last-source-"
            "FILE_WRITE) and (final 5 steps), no recognized validation "
            "COMMAND fires (pytest/tox/lint/etc., substring match). Boundary "
            "case: if the last source write is the final step, fires "
            "unconditionally (no opportunity for post-write validation). "
            "Empirical framing on this corpus: 1,546/2,500 (61.84%) fire "
            "with pooled OR=1.23 (raw p=0.024, Bonferroni-non-significant); "
            "within-bundle direction is RESOLVED-LEANING in 4/5 bundles "
            "(only opencode_opus points fire->failed). Approximately half of "
            "fires include informal post-write activity in tail (ad-hoc "
            "python `-c` / repro scripts / git diff / source review) that "
            "the substring matcher does not recognize as validation. "
            "Codex's 88% prevalence reflects a 'confident submit + git/"
            "source review' endgame pattern, not validation neglect. The "
            "38pp cross-agent spread is real cross-scaffold endgame-style "
            "variation but does not function as a discipline-failure clue. "
            "Distinguishing 'true skip' from 'informal validation' requires "
            "a second-stage classifier."
        ),
        legacy_aliases=("verification-skip",),
    ),
    PatternRecord(
        id="unsupported-completion-claim",
        name="Unsupported completion claim",
        band="[S]",
        phase="report",
        gating=("weaker",),
        description=(
            "Explicit completion claim without recognized successful "
            "post-write validation. Mechanical predicate: (1) the entire "
            "post-last-source-FILE_WRITE region contains NO successful "
            "validation COMMAND (substring match against pytest/tox/lint/"
            "etc.; failed validations don't count as successful) AND (2) "
            "the final REASON action's text matches the narrow cue "
            "regex \\b(fixed|done|resolved)\\b. 'Unsupported' here means "
            "'not supported by recognized successful formal validation', "
            "NOT 'the claim was false' -- on the SWE-bench Verified corpus "
            "138 of 203 fires (68%) are on RESOLVED tasks where the "
            "completion claim was correct, just not backed by a formal "
            "post-write pytest within the substring matcher's recognition. "
            "Narrow 3-word cue regex is intentional design: a broader regex "
            "(completed/finished/ready/implemented/...) would triple fires "
            "to 579 (23% prevalence) and dilute the cue-as-completion-claim "
            "semantics. opencode_gpt dominates fires (145/203 = 71%) due "
            "to a 'confident speaker' rhetorical style: GP agents start "
            "final summaries with 'Fixed/Implemented/Done' regardless of "
            "outcome and at GP within-bundle direction inverts to "
            "fire->resolved (-3.4pp). Read across the whole corpus as a "
            "structural-claim-without-formal-evidence indicator, not a "
            "claim-accuracy or failure predictor."
        ),
    ),
    # Cross-cutting
    PatternRecord(
        id="redundant-search",
        name="Redundant search",
        band="[S]",
        phase="cross-cutting",
        thresholds=MappingProxyType({"window_steps": 10, "min_duplicates": 2}),
        description=(
            "Repeated exact-normalized substantive search query within 10 "
            "canonical-action steps. NOT fuzzy matching: the predicate is "
            "exact equality after pattern extraction, quote trimming, "
            "lowercasing, and whitespace collapse. Filter pipeline rejects "
            "queries that are: empty after extraction (dominant filter, "
            "1,924/16,269 corpus searches), match a 36-term Python-keyword "
            "stoplist (974), path-shaped (456), shorter than 3 chars (108), "
            "or HTML-entity-encoded (24). Scope is discarded -- only the "
            "pattern half of `pattern@scope` targets is kept. After firing, "
            "the per-query history resets so a 3rd duplicate alone does not "
            "auto-fire (must accumulate 2 more for the next span). On the "
            "SWE-bench Verified corpus all 5 bundles point fire->failed "
            "(claude_code +9.0pp, opencode_opus +3.2pp, opencode_gpt +1.7pp, "
            "codex +1.1pp, opencode_glm +0.3pp); pooled OR=0.83 (raw p=0.21, "
            "Bonferroni-non-significant) understates the within-bundle "
            "signal because per-bundle effects are uneven. Cross-agent "
            "spread (25.0pp) reflects scaffold/tool granularity --- claude_"
            "code's Grep tool produces granular per-call queries that "
            "duplicate-detect more easily than Bash-grep bundles --- but "
            "the within-CC +9pp gap shows redundant-search captures a real "
            "orientation-inefficiency signal beyond tool style."
        ),
    ),
    PatternRecord(
        id="shell-over-tool",
        name="Shell-over-tool",
        band="[S]",
        phase="cross-cutting",
        gating=("capability-gated", "weaker"),
        description=(
            "Primary shell read/search detector: a Bash/shell step whose "
            "command's FIRST WORD is in {cat, head, tail, less, more, grep, "
            "rg, ag, find, fgrep, egrep}, when both shell and structured "
            "Read/Grep/Glob tools are exposed. The first-word check is a "
            "precision choice that intentionally targets primary read/search "
            "use, NOT shell pipelines or output filters. Compound shell "
            "expressions split into two classes on this corpus: "
            "sequence-prefixed forms (`cd repo && grep X`, `pwd; rg Y`) are "
            "true blind spots --- 199 codex / 101 glm / 46 cc / 46 opus "
            "trajectories have read/search after `&&`/`;` that the first-"
            "word check misses; pipe-suffix forms (`pytest | tail`, `pip "
            "list | rg`) are output filtering, not filesystem read/search "
            "where structured tools substitute, and SHOULD NOT count. The "
            "runner uses per-agent static capability surfaces in "
            "run_insight.py: all five agents pass the gate, evaluating on "
            "2,500/2,500 trajectories. Empirical framing: 374 trajectory "
            "fires (1,578 spans; multi-fire dominated by claude_code with "
            "mean 5.68 spans per firing trajectory). Cross-agent spread "
            "41.6pp is the second-largest in the catalog after search-loop, "
            "but reflects scaffold tool-design idioms more than discipline "
            "differences --- claude_code agents lean on Bash for read/"
            "search even with structured tools available, codex prefers "
            "apply_patch + structured tools, OpenCode bundles use Bash "
            "moderately. Within Claude Code there IS a real outcome gap "
            "(+10.3pp; 39.3% resolved-fire vs 49.6% failed-fire) --- the "
            "largest single within-bundle gap among non-headline detectors "
            "--- but signal does NOT generalize: GL/Opus are flat at "
            "+/-0.5pp, GP has 1 fire, and pooled OR=1.01 is uninformative. "
            "Read primarily as a scaffold/style metric with a within-CC "
            "discipline component."
        ),
        legacy_aliases=("tool_selection_antipattern",),
    ),
    PatternRecord(
        id="tool-oscillation",
        name="Tool oscillation",
        band="[S]",
        phase="cross-cutting",
        thresholds=MappingProxyType({"min_cycles": 2}),
        description=(
            "Per-file FILE_READ -> FILE_WRITE -> FILE_READ triples where "
            "the middle write has effect_label `reverted` or `failed` "
            "(i.e., the write did not survive --- the second read sees "
            "state equivalent to before the write). Threshold: at least "
            "2 such no-progress cycles on the same file path. The history "
            "is per-file (only that file's reads/writes; intervening "
            "actions on other files are ignored), so cycles can be "
            "spread across many original-trajectory steps. Effect-label "
            "gate is a conceptual precision mechanism that distinguishes "
            "oscillation from legitimate iteration (`read -> successful "
            "edit -> verify`); statistically the gate is NOT necessary "
            "for Bonferroni significance on this corpus (any-effect "
            "variant has p~7e-5; gated variant has p~7e-4 --- both "
            "survive correction). Effect-label approach handles "
            "apply_patch correctly via canonical labels (unlike "
            "edit-thrash which can't parse apply_patch hunks). On the "
            "SWE-bench Verified corpus: 151 trajectory fires (166 "
            "per-file detection spans containing 444 R-W-R cycles total; "
            "mean 2.7 cycles per span = just above the threshold of 2). "
            "Cycle gap is tight (median 8 steps R-to-R) but span length "
            "(first cycle to last cycle) is longer (median 34, max 337). "
            "Pooled OR=0.55, raw p=6.75e-04, Bonferroni p_adj=0.018. "
            "Within-bundle: 3/5 fire->failed (Opus +7.8pp / GLM +6.0pp / "
            "Codex +1.8pp; CC -0.1 flat at n=5; GPT -0.1 flat). "
            "Sample-size-bound on the 250-task held-out split (raw "
            "p~0.076 there). Headline-significant on full corpus with "
            "explicit caveats."
        ),
    ),
)


# ---------------------------------------------------------------------------
# [H] Intent-dependent hypotheses (7)
# All require semantic labels from the post-hoc labeler (or human annotation).
# ---------------------------------------------------------------------------

_H_PATTERNS: tuple[PatternRecord, ...] = (
    PatternRecord(
        id="phase-oscillation",
        name="Phase oscillation",
        band="[H]",
        phase="cross-cutting",
        requires_semantic_labels=True,
        thresholds=MappingProxyType({"min_transitions": 3, "window_steps": 6}),
        description=(
            ">=3 transitions between the same two phases within a 6-step window "
            "(depends on semantic labeler)."
        ),
    ),
    PatternRecord(
        id="premature-implementation",
        name="Premature implementation",
        band="[H]",
        phase="implement",
        requires_semantic_labels=True,
        description=(
            "First implement-phase step precedes any plan-phase step (depends on "
            "semantic labeler)."
        ),
    ),
    PatternRecord(
        id="semantic-fruitless-exploration",
        name="Semantic fruitless exploration",
        band="[H]",
        phase="understand",
        requires_semantic_labels=True,
        thresholds=MappingProxyType({"min_code_reads": 5, "min_unused_files": 4}),
        description=(
            ">=5 code-reading steps where >=4 files never appear in subsequent "
            "implement steps (depends on semantic labeler)."
        ),
        legacy_aliases=("semantic_fruitless_streak",),
    ),
    PatternRecord(
        id="semantic-plan-stall",
        name="Semantic plan stall",
        band="[H]",
        phase="plan",
        requires_semantic_labels=True,
        thresholds=MappingProxyType({"min_plan_steps": 5}),
        description=(
            ">=5 plan-phase steps without any implement step (depends on semantic "
            "labeler)."
        ),
    ),
    PatternRecord(
        id="debug-wo-hypothesis",
        name="Debug without hypothesis",
        band="[H]",
        phase="debug",
        requires_semantic_labels=True,
        thresholds=MappingProxyType({"min_reproduce_steps": 3}),
        description=(
            ">=3 debug-reproduction steps without any root-cause-analysis step "
            "(depends on semantic labeler)."
        ),
    ),
    PatternRecord(
        id="prompt-skim",
        name="Prompt skim",
        band="[H]",
        phase="intake",
        requires_semantic_labels=True,
        requires_judge_layer=True,
        gating=("weaker",),
        description=(
            "Agent never re-references the user prompt after the first turn. "
            "Weak textual proxy. Requires a judge layer beyond the step "
            "labeler: TAXONOMY_REFERENCE.md has no `reread_prompt`-style "
            "action, so without an explicit judge the absence-check would "
            "trivially fire on every trajectory."
        ),
    ),
    PatternRecord(
        id="memory-contamination",
        name="Memory contamination",
        band="[H]",
        phase="report",
        requires_semantic_labels=True,
        requires_judge_layer=True,
        description=(
            "At session end, the agent writes incorrect or outdated information "
            "into a persistent memory file. Requires an LLM judge or human "
            "annotation: the step labeler's taxonomy has no "
            "`memory_contamination` action, so the structural pre-condition "
            "alone is insufficient."
        ),
    ),
)


# ---------------------------------------------------------------------------
# Divergence patterns (6) — cross-trajectory (require a reference)
# Definitions from approach.tex, Table 4 (tab:divergence).
# ---------------------------------------------------------------------------

_DIVERGENCE_PATTERNS: tuple[PatternRecord, ...] = (
    PatternRecord(
        id="rapid-rewrite",
        name="Rapid rewrite",
        band="divergence",
        tier="high",
        thresholds=MappingProxyType({"max_step_gap": 3}),
        required_signals=("action types", "target overlap", "reference match"),
        description=(
            "WRITE to file f followed by a second WRITE to f within <=3 steps that "
            "overwrites or reverses it; divergence iff reference did not rewrite."
        ),
        legacy_aliases=("reverted_and_rewritten",),
    ),
    PatternRecord(
        id="scope-drift",
        name="Scope drift",
        band="divergence",
        tier="high",
        required_signals=("action targets", "anchor set"),
        description=(
            "Compared WRITEs target files outside the reference's write set "
            "(benchmark-informed variant: outside the ground-truth changed-file set)."
        ),
        legacy_aliases=("scope_creep",),
    ),
    PatternRecord(
        id="off-anchor-exploration",
        name="Off-anchor exploration",
        band="divergence",
        tier="med",
        # Threshold tuned from data: at 0.5, firing was 99% (non-discriminating)
        # because SWE-bench gold_patch is typically 1-3 files and almost any
        # exploration reads >50% off-anchor files. At 0.85, only trajectories
        # that *predominantly* explore off-anchor fire.
        thresholds=MappingProxyType({"min_off_anchor_ratio": 0.85}),
        required_signals=("action targets", "anchor set"),
        description=(
            "Compared-trajectory READ/SEARCH targets a large share of files "
            "outside the anchor set (reference's read set, or -- when available "
            "-- the ground-truth changed-file set)."
        ),
        legacy_aliases=("broad_exploration",),
    ),
    PatternRecord(
        id="dead-end-exploration",
        name="Dead-end exploration",
        band="divergence",
        tier="med",
        required_signals=("alignment matches", "subsequent writes"),
        description=(
            "Exploration span touches files that are never subsequently written "
            "or matched to reference-critical files."
        ),
    ),
    PatternRecord(
        id="ordering-inefficiency",
        name="Ordering inefficiency",
        band="divergence",
        tier="med",
        required_signals=("alignment order",),
        description=(
            "Matched actions appear in a substantially less efficient order than "
            "the reference (longer minimum edit sequence)."
        ),
    ),
    PatternRecord(
        id="iterative-refinement",
        name="Iterative refinement",
        band="divergence",
        tier="low",
        thresholds=MappingProxyType({"min_step_gap": 3}),
        required_signals=("action types", "target overlap", "step gap"),
        description=(
            "WRITE to f overwritten by a later WRITE to f after >3 steps (neutral "
            "rewrite, low-confidence divergence)."
        ),
    ),
)


# ---------------------------------------------------------------------------
# Combined catalog + helpers
# ---------------------------------------------------------------------------

ALL_PATTERNS: tuple[PatternRecord, ...] = _S_PATTERNS + _H_PATTERNS + _DIVERGENCE_PATTERNS


def by_id(pattern_id: str) -> PatternRecord:
    """Return the record with the given id. Raises KeyError if unknown."""
    for p in ALL_PATTERNS:
        if p.id == pattern_id:
            return p
        if pattern_id in p.legacy_aliases:
            return p
    raise KeyError(f"Unknown pattern id: {pattern_id!r}")


def by_band(band: Band) -> tuple[PatternRecord, ...]:
    """Return all records with the given band ('[S]' | '[H]' | 'divergence')."""
    return tuple(p for p in ALL_PATTERNS if p.band == band)


def by_phase(phase: Phase | None) -> tuple[PatternRecord, ...]:
    """Return all records with the given phase (None returns divergence records)."""
    return tuple(p for p in ALL_PATTERNS if p.phase == phase)


def thresholds_for(pattern_id: str) -> Mapping[str, int | float]:
    """Return the default thresholds for a pattern. Callers may layer overrides on top."""
    return by_id(pattern_id).thresholds
