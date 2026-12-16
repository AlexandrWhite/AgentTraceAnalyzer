#!/usr/bin/env python3
"""Generate publication-quality charts for the TraceProbe paper."""
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FEATURES_DIR = PROJECT_ROOT / "experiments" / "analyze" / "features"
FIGURES_DIR = PROJECT_ROOT / "figures"

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    print("Install matplotlib: pip install matplotlib")
    sys.exit(1)

# -------------------------------------------------------------------------
# Publication style. No external deps — careful matplotlib rc + Okabe-Ito.
# Okabe-Ito is the Nature-recommended 8-color palette: colorblind-safe and
# distinguishable in grayscale. Matches the restrained aesthetic of ICSE/FSE
# papers (serif typography, thin axes, minimal grid).
# -------------------------------------------------------------------------
plt.rcParams.update({
    # Typography: match IEEEtran's Times-like main text.
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    # Axes & spines: remove top/right, thin the rest.
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#1f2937",
    "xtick.color": "#1f2937",
    "ytick.color": "#1f2937",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    # Grid: subtle horizontal only.
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#d1d5db",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.6,
    # Lines & legend.
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    # Output.
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,  # TrueType — avoids Type 3 embed warnings at submission.
    "ps.fonttype": 42,
})

# Okabe-Ito palette (Wong 2011, Nature Methods).
OKABE = {
    "blue":    "#0072B2",
    "orange":  "#E69F00",
    "green":   "#009E73",
    "purple":  "#CC79A7",
    "vermillion": "#D55E00",
    "sky":     "#56B4E9",
    "yellow":  "#F0E442",
    "gray":    "#666666",
}

# Per-agent color map, applied consistently across every chart.
AGENT_COLORS = {
    "claude_code":   OKABE["blue"],
    "codex":         OKABE["orange"],
    "opencode_glm":  OKABE["green"],
    "opencode_gpt":  OKABE["purple"],
    "opencode_opus": OKABE["vermillion"],
}
AGENT_LINESTYLES = {
    "claude_code":   "-",
    "codex":         "--",
    "opencode_glm":  "-.",
    "opencode_gpt":  ":",
    "opencode_opus": (0, (1, 1)),
}
AGENT_LABELS = {
    "claude_code":   "CC+Opus",
    "codex":         "Cdx+GPT",
    "opencode_glm":  "OC+GLM",
    "opencode_gpt":  "OC+GPT",
    "opencode_opus": "OC+Opus",
}

# Effect-label palette: positive / negative / neutral tinted.
EFFECT_COLORS = {
    "survived":  OKABE["green"],
    "justified": OKABE["sky"],
    "recorded":  "#CC79A7",          # Okabe-Ito reddish-purple (meta-action success)
    "failed":    OKABE["vermillion"],
    "reverted":  OKABE["orange"],
    "off_anchor": "#9ca3af",
}

# Backwards-compat shims (old constants used in chart functions; resolve to the
# new palette so existing call sites keep working without a big refactor).
CC_COLOR      = AGENT_COLORS["claude_code"]
CX_COLOR      = AGENT_COLORS["codex"]
OC_GLM_COLOR  = AGENT_COLORS["opencode_glm"]
OC_GPT_COLOR  = AGENT_COLORS["opencode_gpt"]
OC_OPUS_COLOR = AGENT_COLORS["opencode_opus"]


def load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def chart_steps_comparison(traj_features):
    """ECDF of steps/task, one line per agent. Replaces the per-task bar chart
    (unreadable at n=500) with a cumulative-distribution view that scales to
    any corpus size and exposes median, IQR, and tail behavior simultaneously.
    """
    agent_cfg = [
        ("claude_code",  CC_COLOR,      "Claude Code+Opus 4.6", "-"),
        ("codex",        CX_COLOR,      "Codex+GPT-5.4",        "--"),
        ("opencode_gpt", OC_GPT_COLOR,  "OpenCode+GPT-5.4",     "-."),
        ("opencode_glm", OC_GLM_COLOR,  "OpenCode+GLM-5",       ":"),
        ("opencode_opus", OC_OPUS_COLOR, "OpenCode+Opus 4.6",   (0, (1, 1))),
    ]

    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for key, color, label, ls in agent_cfg:
        steps = sorted(int(r["num_steps"]) for r in traj_features if r["agent"] == key and int(r["num_steps"]) > 0)
        if not steps:
            continue
        n = len(steps)
        y = np.arange(1, n + 1) / n
        ax.plot(steps, y, color=color, ls=ls, lw=1.4, label=f"{label} ($n$={n})")
        # Mark median with a small tick on the line
        median = steps[n // 2]
        ax.plot(median, 0.5, marker="o", color=color, markersize=4, markeredgecolor="white", markeredgewidth=0.6)

    ax.set_xscale("log")
    ax.set_xlabel("Steps per task (log scale)")
    ax.set_ylabel("Fraction of tasks $\\leq$ steps")
    ax.set_title("Steps-per-task ECDF by Agent Configuration")
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color="gray", alpha=0.3, lw=0.6, ls=":")
    ax.legend(loc="lower right", fontsize=7, framealpha=0.9)
    ax.grid(alpha=0.3, which="both")

    plt.tight_layout()
    out = FIGURES_DIR / "rq3-steps-comparison.pdf"
    plt.savefig(out)
    plt.close()
    print(f"  {out}")


def chart_effect_distribution(traj_features):
    """Horizontal stacked bar: effect-label distribution per bundle over the
    NON-reasoning canonical actions, which the six labels partition exactly so
    each bar sums to 100%. `off_anchor` is the anchor-grounded residual
    (non-anchor reads/searches); the other five are oracle-free. The reasoning
    fraction is a separate process-scale metric, annotated per bar."""
    agent_cfg = [
        ("claude_code",   "Claude Code\nOpus 4.6"),
        ("codex",         "Codex\nGPT-5.4"),
        ("opencode_gpt",  "OpenCode\nGPT-5.4"),
        ("opencode_glm",  "OpenCode\nGLM-5"),
        ("opencode_opus", "OpenCode\nOpus 4.6"),
    ]
    # all six mutually-exclusive labels (recorded included -> bars sum to 100%);
    # ordered good -> bad -> neutral/residual
    labels = ["survived", "justified", "failed", "reverted", "recorded", "off_anchor"]
    leg = {"survived": "survived", "justified": "justified", "recorded": "recorded",
           "failed": "failed", "reverted": "reverted", "off_anchor": "off-anchor"}
    colors = [EFFECT_COLORS[l] for l in labels]
    light_text = {"survived", "failed"}          # white % labels on dark fills

    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    n = len(agent_cfg)
    ticks = []
    for i, (agent, name) in enumerate(agent_cfg):
        y = n - 1 - i                            # render top-to-bottom
        rows = [r for r in traj_features if r["agent"] == agent]
        totals = {l: sum(int(r.get(f"eff_{l}", 0) or 0) for r in rows) for l in labels}
        nonreas = sum(totals.values())
        ticks.append((y, name))           # reasoning fraction stated in caption
        if nonreas == 0:
            continue
        bottom = 0.0
        for l, c in zip(labels, colors):
            pct = totals[l] / nonreas * 100
            ax.barh(y, pct, left=bottom, color=c, alpha=0.92, height=0.82,
                    edgecolor="white", linewidth=0.5,
                    label=leg[l] if i == 0 else None)
            if pct >= 1.5:                        # a number on every segment
                fs = 6.6 if pct >= 10 else (5.6 if pct >= 4 else 4.6)
                ax.text(bottom + pct / 2, y, f"{pct:.0f}", ha="center", va="center",
                        fontsize=fs, color="white" if l in light_text else "#1a1a1a")
            bottom += pct

    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks], fontsize=6.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of non-reasoning actions (%)", fontsize=7.5, labelpad=3)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#ebebeb", linewidth=0.6)   # match Fig 3 polish
    ax.tick_params(axis="both", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bcbcbc")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=6,
              fontsize=5.5, frameon=False, columnspacing=0.8,
              handlelength=1.0, handletextpad=0.3)

    plt.tight_layout()
    out = FIGURES_DIR / "rq2-effect-distribution.png"
    plt.savefig(out, dpi=400)
    plt.close()
    print(f"  {out}")


def chart_divergence_patterns(pair_features):
    """Horizontal bar: divergence pattern frequency.

    Columns match build_features.py output (`div_<id>` with the catalog's
    kebab→snake names). The 6-pattern catalog set replaces the legacy
    classify_divergences pattern names.
    """
    patterns = [
        ("div_dead_end_exploration",   "Dead-end exploration"),
        ("div_off_anchor_exploration", "Off-anchor exploration"),
        ("div_scope_drift",            "Scope drift"),
        ("div_ordering_inefficiency",  "Ordering inefficiency"),
        ("div_iterative_refinement",   "Iterative refinement"),
        ("div_rapid_rewrite",          "Rapid rewrite"),
    ]

    fig, ax = plt.subplots(figsize=(4, 2.5))

    counts = []
    labels = []
    for col, label in patterns:
        total = sum(int(r.get(col, 0)) for r in pair_features)
        tasks = sum(1 for r in pair_features if int(r.get(col, 0)) > 0)
        counts.append(tasks)
        labels.append(f"{label}\n({total} inst.)")

    y = np.arange(len(labels))
    bars = ax.barh(y, counts, color=CC_COLOR, alpha=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel(f"Tasks with pattern (out of {len(pair_features)})")
    ax.set_title("Divergence Pattern Prevalence")
    ax.set_xlim(0, len(pair_features) + 1)

    for bar, count in zip(bars, counts):
        if count > 0:
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                    f"{count}/{len(pair_features)}", va="center", fontsize=7)

    plt.tight_layout()
    out = FIGURES_DIR / "rq3-divergence-patterns.pdf"
    plt.savefig(out)
    plt.close()
    print(f"  {out}")


def chart_resolve_vs_steps(traj_features):
    """Seaborn split-violin of the step distribution per bundle, resolved (green,
    left) vs failed (red, right), log scale with quartile lines. Shows the
    failed>resolved step shift and the heavy overlap that makes step count a
    population-level cost signal, not a per-run diagnosis. Single-column.
    (Requires seaborn; styling is scoped so other charts keep the module rcParams.)"""
    import seaborn as sns
    import pandas as pd

    cfg = [
        ("claude_code",   "Claude Code\nOpus 4.6"),
        ("codex",         "Codex\nGPT-5.4"),
        ("opencode_gpt",  "OpenCode\nGPT-5.4"),
        ("opencode_glm",  "OpenCode\nGLM-5"),
        ("opencode_opus", "OpenCode\nOpus 4.6"),
    ]
    nm = {k: v for k, v in cfg}
    order = [v for _, v in cfg]
    rec = []
    for r in traj_features:
        a = r["agent"]
        if a not in nm:
            continue
        try:
            ns = int(r["num_steps"])
        except (TypeError, ValueError):
            continue
        if ns <= 0 or r["resolved"] not in ("True", "False"):
            continue
        rec.append({"bundle": nm[a],
                    "outcome": "Resolved" if r["resolved"] == "True" else "Failed",
                    "steps": ns})
    df = pd.DataFrame(rec)
    cnt = {b: (int(((df.bundle == b) & (df.outcome == "Resolved")).sum()),
               int(((df.bundle == b) & (df.outcome == "Failed")).sum())) for b in order}
    xl = [f"{b}\nR={cnt[b][0]}/F={cnt[b][1]}" for b in order]

    # ---- panel (b): same steps, faceted by SWE-bench Verified human difficulty
    # (Easy/Medium/Hard) instead of setting. Shows steps rise with difficulty AND
    # the resolved/failed gap collapses within a bucket (the pooled gap is
    # composition: failures concentrate in hard, long tasks). Difficulty map is
    # the frozen Verified time-to-fix label, persisted next to the features CSV.
    import json
    diff = json.load(open(FEATURES_DIR / "verified_difficulty.json"))
    lvl = {"<15 min fix": "Easy", "15 min - 1 hour": "Medium",
           "1-4 hours": "Hard", ">4 hours": "Hard"}
    recd = []
    for r in traj_features:
        if r["agent"] not in nm:
            continue
        try:
            ns = int(r["num_steps"])
        except (TypeError, ValueError):
            continue
        if ns <= 0 or r["resolved"] not in ("True", "False"):
            continue
        d = lvl.get(diff.get(r["instance_id"]))
        if d is None:
            continue
        recd.append({"diff": d,
                     "outcome": "Resolved" if r["resolved"] == "True" else "Failed",
                     "steps": ns})
    dd = pd.DataFrame(recd)
    dorder = ["Easy", "Medium", "Hard"]
    dcnt = {d: (int(((dd["diff"] == d) & (dd.outcome == "Resolved")).sum()),
                int(((dd["diff"] == d) & (dd.outcome == "Failed")).sum())) for d in dorder}
    dl = [f"{d}\nR={dcnt[d][0]}/F={dcnt[d][1]}" for d in dorder]

    # Light blue / light orange: same blue-vs-orange family as the house palette
    # (Fig 4/5) but soft, airy fills rather than the dark Okabe tones.
    pal = {"Resolved": "#6baed6", "Failed": "#fdae6b"}
    style_rc = {"grid.linewidth": 0.5, "grid.color": "#ebebeb",
                "axes.edgecolor": "#bcbcbc", "axes.linewidth": 0.8,
                # seaborn's axes_style injects font.family=sans-serif; force the
                # paper's serif (Times) so this chart matches the body font.
                "font.family": "serif",
                "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"]}
    with sns.axes_style("whitegrid", style_rc), sns.plotting_context("paper", font_scale=0.8):
        fig, (axa, axb) = plt.subplots(2, 1, figsize=(3.5, 3.75))
        # panel (a): by setting
        sns.violinplot(df, x="bundle", y="steps", hue="outcome", order=order,
                       hue_order=["Resolved", "Failed"], split=True, inner="quart",
                       cut=0, density_norm="width", log_scale=True, palette=pal,
                       saturation=0.95, linewidth=0.6, ax=axa)
        axa.set_xlabel("")
        axa.set_ylabel("Steps per task (log)", fontsize=8)
        axa.set_xticks(range(len(order)))
        axa.set_xticklabels(xl, fontsize=6)
        axa.tick_params(axis="y", labelsize=7, length=0)
        axa.grid(axis="x", visible=False)
        axa.set_title("(a) By setting", fontsize=8, loc="left")
        sns.move_legend(axa, "upper center", bbox_to_anchor=(0.5, 1.28), ncol=2,
                        title=None, frameon=False, fontsize=7.5)
        sns.despine(ax=axa, left=True)
        # panel (b): by SWE-bench Verified difficulty
        sns.violinplot(dd, x="diff", y="steps", hue="outcome", order=dorder,
                       hue_order=["Resolved", "Failed"], split=True, inner="quart",
                       cut=0, density_norm="width", log_scale=True, palette=pal,
                       saturation=0.95, linewidth=0.6, legend=False, ax=axb)
        axb.set_xlabel("")
        axb.set_ylabel("Steps per task (log)", fontsize=8)
        axb.set_xticks(range(len(dorder)))
        axb.set_xticklabels(dl, fontsize=7)
        axb.tick_params(axis="y", labelsize=7, length=0)
        axb.grid(axis="x", visible=False)
        axb.set_title("(b) By SWE-bench Verified task difficulty", fontsize=8, loc="left")
        sns.despine(ax=axb, left=True)
        plt.tight_layout()
        out = FIGURES_DIR / "rq1-steps-vs-outcome.png"
        plt.savefig(out, dpi=400, bbox_inches="tight")
        plt.close()
    print(f"  {out}")


def chart_leadtime(_=None):
    """Violin of the earliest reference-vs-compared divergence's LEAD TIME (steps
    before the observed failure) per same-task contrast. The function-level
    divergence precedes the failure by a median ~20 steps (and at ~5% of the run),
    so the signal localizes WHERE the process diverged before the outcome is known.
    Reads precedence_leadtime_results/leadtime.json (uncensored subset)."""
    import seaborn as sns
    import pandas as pd
    import json
    from matplotlib.patches import Patch

    LT = json.load(open(PROJECT_ROOT / "experiments" / "analyze" /
                        "precedence_leadtime_results" / "leadtime.json"))
    # full setting names, matching Table IV (tab:svf); horizontal layout so they fit.
    cfg = [
        ("CC-vs-OC-Opus",     "Claude Code (Opus 4.6)\nvs. OpenCode (Opus 4.6)", "Model"),
        ("Codex-vs-OC-GPT",   "Codex (GPT-5.4)\nvs. OpenCode (GPT-5.4)",         "Model"),
        ("OC-Opus-vs-OC-GPT", "OpenCode (Opus 4.6)\nvs. OpenCode (GPT-5.4)",     "Scaffold"),
        ("OC-Opus-vs-OC-GLM", "OpenCode (Opus 4.6)\nvs. OpenCode (GLM-5)",       "Scaffold"),
        ("OC-GPT-vs-OC-GLM",  "OpenCode (GPT-5.4)\nvs. OpenCode (GLM-5)",        "Scaffold"),
    ]
    C_MODEL, C_SCAF = "#6baed6", "#fdae6b"   # house palette: soft blue / soft orange (matches Fig 3)
    rec, order, factor_of, med_of, n_of = [], [], {}, {}, {}
    for key, label, factor in cfg:
        c = LT["contrasts"][key]
        order.append(label)
        factor_of[label] = factor
        med_of[label] = c["lead_steps"]["median"]
        n_of[label] = c["n_uncensored"]
        for v in c["uncensored_leads"]:
            rec.append({"contrast": label, "lead": v})
    df = pd.DataFrame(rec)
    pooled_med = LT["contrasts"]["POOLED"]["lead_steps"]["median"]
    pal = {lab: (C_MODEL if factor_of[lab] == "Model" else C_SCAF) for lab in order}
    style_rc = {"grid.linewidth": 0.5, "grid.color": "#ededed",
                "axes.edgecolor": "#b8b8b8", "axes.linewidth": 0.8,
                "font.family": "serif",
                "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"]}
    with sns.axes_style("whitegrid", style_rc), sns.plotting_context("paper", font_scale=0.8):
        fig, ax = plt.subplots(figsize=(3.6, 3.0))
        sns.violinplot(df, y="contrast", x="lead", order=order, hue="contrast",
                       palette=pal, legend=False, cut=0, density_norm="width",
                       inner="box", orient="h", saturation=0.9, linewidth=0.7,
                       inner_kws={"box_width": 3.5, "whis_width": 0.9, "color": "#2a2a2a"},
                       ax=ax)
        # baseline (divergence at the failure step) + pooled-median reference
        ax.axvline(0, color="#888888", lw=0.8, zorder=0)
        ax.axvline(pooled_med, color="#c0392b", lw=0.9, ls=(0, (5, 3)), zorder=0)
        ax.text(pooled_med + 1.5, len(order) - 0.42, f"pooled median {pooled_med:.0f}",
                fontsize=6, color="#c0392b", ha="left", va="center", style="italic")
        # per-violin median value (white pill) + sample size at the right edge
        for i, lab in enumerate(order):
            ax.text(med_of[lab], i, f"{med_of[lab]:.0f}", fontsize=6.5, ha="center",
                    va="center", color="#1a1a1a", fontweight="bold", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#cccccc", lw=0.4, alpha=0.92))
        for i, lab in enumerate(order):
            ax.text(90.5, i - 0.34, f"n={n_of[lab]}", fontsize=5.5, ha="right", va="center", color="#999999")
        ax.set_xlim(0, 92)
        ax.set_ylabel("")
        ax.set_xlabel("Steps before failure", fontsize=9)
        ax.tick_params(axis="y", labelsize=6.4, length=0)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="y", visible=False)
        ax.legend(handles=[Patch(facecolor=C_MODEL, label="Model fixed"),
                           Patch(facecolor=C_SCAF, label="Scaffold fixed")],
                  loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=2,
                  frameon=False, fontsize=7, handlelength=1.1, columnspacing=1.4)
        sns.despine(ax=ax, left=True)
        plt.tight_layout()
        out = FIGURES_DIR / "rq1-leadtime.png"
        plt.savefig(out, dpi=400, bbox_inches="tight")
        plt.close()
    print(f"  {out}")


def chart_tool_calls_comparison(traj_features):
    """Bar chart: canonical actions (tool calls) per task, grouped by agent."""
    agent_keys = ["claude_code", "codex", "opencode_gpt", "opencode_glm", "opencode_opus"]
    agent_labels = ["Claude Code", "Codex", "OC+GPT", "OC+GLM", "OC+Opus"]
    agent_colors = [CC_COLOR, CX_COLOR, OC_GPT_COLOR, OC_GLM_COLOR, OC_OPUS_COLOR]

    maps = {}
    for key in agent_keys:
        rows = sorted([r for r in traj_features if r["agent"] == key],
                       key=lambda r: r["instance_id"])
        maps[key] = {r["instance_id"]: int(r["eff_total_actions"]) for r in rows}

    shared = sorted(set.intersection(*(set(m) for m in maps.values())))

    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    x = np.arange(len(shared))
    n = len(agent_keys)
    w = 0.8 / n

    for i, (key, label, color) in enumerate(zip(agent_keys, agent_labels, agent_colors)):
        vals = [maps[key][iid] for iid in shared]
        ax.bar(x + (i - (n-1)/2) * w, vals, w, label=label, color=color, alpha=0.85)

    tick_labels = [iid.split("__")[-1][:12] for iid in shared]
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("Canonical Actions")
    ax.set_title("Canonical Actions per Task by Agent")
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = FIGURES_DIR / "rq3-tokens-comparison.pdf"
    plt.savefig(out)
    plt.close()
    print(f"  {out}")


def chart_milestone_reach_curves(traj_features):
    """Median step to the first-anchor-write milestone (M2) with IQR, raw vs.
    length-normalized (1x2: columns = raw steps / % of run length). The
    normalized column shows the FLIP: OpenCode/GLM is mid-pack by raw step yet
    earliest as a fraction of its longer run. M3 (all anchors written) coincides
    with M2 for the single-file tasks that dominate the benchmark (~86%), so only
    one write milestone is shown; M1/M5 saturate by step ~2 and M4 is reached by
    <3% of runs (reach% for all milestones is in tab:rq3-milestones)."""
    agent_cfg = [
        ("claude_code",   CC_COLOR,      "Claude Code (Opus 4.6)"),
        ("codex",         CX_COLOR,      "Codex (GPT-5.4)"),
        ("opencode_glm",  OC_GLM_COLOR,  "OpenCode (GLM-5)"),
        ("opencode_gpt",  OC_GPT_COLOR,  "OpenCode (GPT-5.4)"),
        ("opencode_opus", OC_OPUS_COLOR, "OpenCode (Opus 4.6)"),
    ]
    rows = [("m2_first_anchor_write_step", "First anchor write (M2)")]
    cols = [(False, "Raw steps",          "{:.0f}"),
            (True,  "As % of run length",  "{:.0f}%")]

    def stat(agent, col, normalize):
        vals = []
        for r in traj_features:
            if r["agent"] != agent:
                continue
            v = r.get(col, "")
            if v in ("", "None"):
                continue
            v = int(v)
            if v < 0:
                continue
            if normalize:
                ns = int(r.get("num_steps", 0) or 0)
                if ns > 0:
                    vals.append(v / ns * 100)
            else:
                vals.append(v)
        return float(np.median(vals)), float(np.percentile(vals, 25)), float(np.percentile(vals, 75))

    # one fixed bundle order, by raw M2 median (fastest at top)
    order = sorted(agent_cfg, key=lambda t: stat(t[0], rows[0][0], False)[0])
    names = [t[2] for t in order]

    col, rlab = rows[0]
    fig, axes = plt.subplots(1, 2, figsize=(3.7, 2.4), sharey=True)
    for ci, (normalize, ctitle, fmt) in enumerate(cols):
        ax = axes[ci]
        xmax = 0
        for i, (agent, color, _name) in enumerate(order):
            y = len(order) - 1 - i
            med, q1, q3 = stat(agent, col, normalize)
            xmax = max(xmax, q3)
            ax.plot([q1, q3], [y, y], color=color, lw=2.4, alpha=0.5, solid_capstyle="round")
            ax.plot([med], [y], "o", color=color, ms=4.9, zorder=3, mec="white", mew=0.5)
            ax.annotate(fmt.format(med), (q3, y), textcoords="offset points",
                        xytext=(2.5, 0), ha="left", va="center",
                        fontsize=6.2, color=color, fontweight="bold")
        ax.set_xlim(0, xmax * 1.32)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.tick_params(axis="x", labelsize=7.2)
        ax.grid(axis="x", alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(ctitle, fontsize=8.5)
    axes[0].set_ylabel(rlab, fontsize=8.5)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(names[::-1], fontsize=6.9)

    plt.tight_layout(w_pad=0.6)
    out = FIGURES_DIR / "rq3-milestone-timing.png"
    plt.savefig(out, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"  {out}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    traj_features = load_csv(FEATURES_DIR / "trajectory_features.csv")
    pair_features = load_csv(FEATURES_DIR / "pair_features.csv")

    print("Generating charts...\n")
    chart_steps_comparison(traj_features)
    chart_effect_distribution(traj_features)
    chart_divergence_patterns(pair_features)
    chart_resolve_vs_steps(traj_features)
    chart_tool_calls_comparison(traj_features)
    chart_milestone_reach_curves(traj_features)
    print("\nDone.")


if __name__ == "__main__":
    main()
