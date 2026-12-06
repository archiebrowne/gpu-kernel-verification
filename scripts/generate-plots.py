#!/usr/bin/env python3
"""generate-plots.py -- paper figures & tables for the two-model campaign study.

Produces the exact deliverables agreed for the NeurIPS-workshop write-up,
comparing GPT-5-fast and Opus-5-fast over the 30 compiled-spec problems:

  Tables (LaTeX booktabs fragments, \\input-able):
    T2  tab_aggregate.tex   -- joint/per-axis pass rates by spec family + overall
    T3  tab_taxonomy.tex    -- round-level failure taxonomy (Lean x VerCors)
    T4  tab_cost.tex        -- cost per model (total, per-problem, gen/prover split)

  Figures (PDF for LaTeX + PNG preview):
    F2  fig_conversion.{pdf,png}  -- pass@valid-round conversion curve (feedback loop)
    F3  fig_outcome_grid.{pdf,png}-- problem x round outcome grid, one panel per model
    F4  fig_cost_split.{pdf,png}  -- per-problem cost, per model, generator/prover split
                                     (full-page-width; the F4 the user specified)

Data sources (all local, read-only):
  - campaign logs   logging/<tag>/prod/level-*/<slug>/round-*/summary.json
  - spec families   KernelValidationSpecs/Level*/S<slug>.json  (spec_kind)
  - cost / tokens   ~/.local/share/opencode/opencode.db  (per-message cost+agent)
  - problem windows logging/timeline.log  (problem START lines, per model)

Palette and Matplotlib style are taken verbatim from the Hochster cost-analysis
report (reports/hochster_cost_analysis/code/common.py): pastel yellow/red/blue/
green, booktabs-compatible.  NeurIPS single-column textwidth is 5.5in.

Usage:  .venv/bin/python scripts/generate-plots.py
        [--models gpt-5-fast opus-5-fast] [--experiment prod] [--out reports/campaign_paper]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import os
import re
import sqlite3
from collections import defaultdict, Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# ---- the two models under study --------------------------------------------
# campaign log tag  ->  (display name, opencode modelID for cost lookup)
MODELS = {
    "gpt-5-fast":  ("GPT-5-fast",  "gpt-5.6-terra-fast"),
    "opus-5-fast": ("Opus-5-fast", "claude-opus-5-fast"),
}

# Cost rates ($ per 1M tokens) used ONLY when opencode recorded $0 for a model
# (i.e. it was billed through a subscription/OAuth seat rather than metered
# API). Edit these to match the provider's list price. Opus is metered, so its
# recorded per-message cost is used directly and these rates are ignored.
# gpt-5.6-terra-fast estimate: back-solved from opencode's gpt-5.5-fast entries.
EST_RATES = {
    "gpt-5.6-terra-fast": {"in": 1.25, "out": 10.0, "cache_w": 1.25, "cache_r": 0.125},
}

# spec_kind -> (family key, display label, order)
FAMILY = {
    "elementwise":         ("elementwise", "Elementwise", 0),
    None:                  ("elementwise", "Elementwise", 0),   # sidecar spec_kind null == elementwise
    "matmul_2d":           ("matmul",      "Matmul",      1),
    "linear_elementwise":  ("linear",      "Gemm+epilogue", 2),
    "rowwise_reduction":   ("reduction",   "Reduction",   3),
    "global_reduction":    ("reduction",   "Reduction",   3),
}
FAMILY_ORDER = ["elementwise", "matmul", "linear", "reduction"]
FAMILY_LABEL = {"elementwise": "Elementwise", "matmul": "Matmul",
                "linear": "Gemm+epilogue", "reduction": "Reduction"}

# ---- Hochster palette (verbatim) -------------------------------------------
COL = {
    "input":       "#FFE082",  # pastel yellow
    "output":      "#EF9A9A",  # pastel red
    "cache_write": "#90CAF9",  # pastel blue
    "cache_read":  "#A5D6A7",  # pastel green
    "blue":   "#90CAF9", "green": "#A5D6A7", "red": "#EF9A9A", "yellow": "#FFE082",
}
GRID = "#B0B0B0"
EDGE = "#333333"

# outcome-grid category colours (pastels + neutrals)
CAT_COL = {
    "joint":     "#A5D6A7",  # green  - Lean PASS & VerCors PASS
    "lean":      "#90CAF9",  # blue   - Lean PASS only
    "vercors":   "#FFE082",  # yellow - VerCors PASS only
    "both_fail": "#EF9A9A",  # red    - neither axis passed (valid round)
    "invalid":   "#E0E0E0",  # grey   - import failed / no round
}


def set_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "font.family": "sans-serif",      # matches the Hochster report figures
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlepad": 8, "axes.labelsize": 9.5, "axes.labelpad": 5,
        "axes.linewidth": 0.8, "axes.edgecolor": EDGE,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.alpha": 0.35,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.labelsize": 7.5, "ytick.labelsize": 8,
        "legend.frameon": True, "legend.framealpha": 0.95,
        "legend.edgecolor": "#BBBBBB", "legend.fancybox": False,
        "legend.borderpad": 0.5, "legend.fontsize": 8,
    })


# ============================================================================
# Data loading
# ============================================================================

def load_family_map() -> dict[str, str]:
    """problem slug (e.g. '19_ReLU') -> family key."""
    fam = {}
    for jf in glob.glob(str(REPO / "KernelValidationSpecs" / "Level*" / "S*.json")):
        slug = Path(jf).stem[1:]          # strip leading 'S'
        try:
            kind = json.load(open(jf)).get("spec_kind")
        except Exception:
            kind = None
        fam[slug] = FAMILY.get(kind, FAMILY[None])[0]
    return fam


def load_rounds(tag: str, experiment: str) -> dict[str, list[dict]]:
    """problem slug -> ordered list of round summaries."""
    base = REPO / "logging" / tag / experiment
    out: dict[str, list[dict]] = {}
    for sf in glob.glob(str(base / "level-*" / "*" / "round-*" / "summary.json")):
        slug = Path(sf).parents[1].name
        try:
            d = json.load(open(sf))
        except Exception:
            continue
        out.setdefault(slug, []).append(d)
    for slug in out:
        out[slug].sort(key=lambda r: r.get("round", 0))
    return out


def problem_status(rounds: list[dict]) -> dict:
    """Per-problem roll-up: joint pass?, valid-attempt index of pass, best axes."""
    vcount = 0
    pass_at = None
    lean_ok = verc_ok = False
    for r in rounds:
        if r.get("valid_attempt"):
            vcount += 1
        if r.get("lean") == "PASS":
            lean_ok = True
        if r.get("vercors") == "PASS":
            verc_ok = True
        if r.get("outcome") == "PASS" and pass_at is None:
            pass_at = vcount
    return {"joint": pass_at is not None, "pass_at": pass_at,
            "lean_any": lean_ok, "vercors_any": verc_ok,
            "n_rounds": len(rounds),
            "n_valid": sum(1 for r in rounds if r.get("valid_attempt"))}


# ---- cost via opencode DB + timeline windows -------------------------------

def _ts(iso: str) -> int:
    return int(_dt.datetime.fromisoformat(iso).timestamp() * 1000)


def problem_windows(tag: str) -> list[tuple[int, str]]:
    """Sorted (start_ms, slug) from timeline 'problem START' lines for this tag.
    Resumes/false-starts appear as repeated slugs; each message is attributed to
    the latest START <= its timestamp, so repeats accumulate to the same slug."""
    tl = REPO / "logging" / "timeline.log"
    if not tl.exists():
        return []
    pat = re.compile(
        rf"^(\S+) \[{re.escape(tag)}/[^\]]+\] problem START \d+/\d+: level \d+ / (\S+)")
    wins = []
    for line in tl.read_text().splitlines():
        m = pat.match(line)
        if m:
            wins.append((_ts(m.group(1)), m.group(2)))
    wins.sort()
    return wins


def cost_by_problem_stage(tag: str, model_id: str) -> dict[str, dict[str, float]]:
    """slug -> {'generator': $, 'prover': $} attributed by time window.
    Uses recorded per-message cost; if the model was billed $0 (subscription),
    estimates from tokens via EST_RATES."""
    dbp = Path.home() / ".local/share/opencode/opencode.db"
    out: dict[str, dict[str, float]] = defaultdict(lambda: {"generator": 0.0, "prover": 0.0})
    if not dbp.exists():
        return out
    wins = problem_windows(tag)
    if not wins:
        return out
    starts = [w[0] for w in wins]
    slugs = [w[1] for w in wins]
    import bisect
    rate = EST_RATES.get(model_id)
    db = sqlite3.connect(str(dbp))
    for (data, tc) in db.execute("SELECT data, time_created FROM message WHERE time_created >= ?",
                                 (starts[0],)):
        try:
            d = json.loads(data)
        except Exception:
            continue
        if d.get("role") != "assistant" or d.get("modelID") != model_id:
            continue
        agent = d.get("agent")
        if agent not in ("generator", "prover"):
            continue
        cost = d.get("cost") or 0.0
        if cost == 0.0 and rate:
            tok = d.get("tokens") or {}
            cache = tok.get("cache") or {}
            cost = (tok.get("input", 0) * rate["in"]
                    + tok.get("output", 0) * rate["out"]
                    + cache.get("write", 0) * rate["cache_w"]
                    + cache.get("read", 0) * rate["cache_r"]) / 1e6
        i = bisect.bisect_right(starts, tc) - 1
        if i < 0:
            continue
        out[slugs[i]][agent] += cost
    db.close()
    return out


# ============================================================================
# Tables
# ============================================================================

def esc(s: str) -> str:
    return s.replace("_", r"\_")


def pct(n, d):
    return f"{100 * n / d:.0f}\\%" if d else "--"


def table_aggregate(models_data, fam_map, out_dir):
    """T2: joint & per-axis pass rate by family + overall, per model."""
    tags = list(models_data.keys())
    # group problems by family
    by_fam = defaultdict(list)
    all_slugs = set()
    for tag in tags:
        all_slugs |= {k for k in models_data[tag] if not k.startswith('_')}
    for slug in all_slugs:
        by_fam[fam_map.get(slug, "elementwise")].append(slug)

    lines = [
        r"% T2 -- aggregate comparison by spec family (generated; do not edit)",
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{Joint (Lean~$\wedge$~VerCors) and per-axis pass rates within "
        r"five valid attempts, by specification family. Counts are passed/total "
        r"problems; percentages in parentheses.}",
        r"  \label{tab:aggregate}",
        r"  \small",
        r"  \begin{tabular}{l r " + " ".join(["r r r"] * len(tags)) + r"}",
        r"    \toprule",
        r"    & & " + " & ".join(
            rf"\multicolumn{{3}}{{c}}{{{models_data[t]['_name']}}}" for t in tags) + r" \\",
    ]
    # cmidrules
    cmids = []
    col = 3
    for _ in tags:
        cmids.append(rf"\cmidrule(lr){{{col}-{col+2}}}")
        col += 3
    lines.append("    " + " ".join(cmids))
    lines.append(r"    Family & $n$ & " +
                 " & ".join(["Joint & Lean & VerCors"] * len(tags)) + r" \\")
    lines.append(r"    \midrule")

    def row(label, slugs, bold=False):
        n = len(slugs)
        cells = []
        for t in tags:
            st = {s: models_data[t][s] for s in slugs if s in models_data[t]}
            joint = sum(1 for v in st.values() if v["joint"])
            lean = sum(1 for v in st.values() if v["lean_any"])
            verc = sum(1 for v in st.values() if v["vercors_any"])
            cells += [f"{joint} ({pct(joint,n)})", f"{lean} ({pct(lean,n)})",
                      f"{verc} ({pct(verc,n)})"]
        lab = rf"\textbf{{{label}}}" if bold else label
        return f"    {lab} & {n} & " + " & ".join(cells) + r" \\"

    for fk in FAMILY_ORDER:
        slugs = by_fam.get(fk, [])
        if slugs:
            lines.append(row(FAMILY_LABEL[fk], sorted(slugs)))
    lines.append(r"    \midrule")
    lines.append(row("Overall", sorted(all_slugs), bold=True))
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]

    (out_dir / "tab_aggregate.tex").write_text("\n".join(lines))
    print("wrote tab_aggregate.tex (T2)")


def table_taxonomy(raw_rounds, out_dir):
    """T3: round-level outcome taxonomy per model."""
    tags = list(raw_rounds.keys())
    lean_keys = ["PASS", "FAIL_ELAB", "FAIL_HELPERS", "FAIL_FROZEN", "FAIL_AXIOMS", "SKIPPED"]
    lean_lbl = {"PASS": "PASS", "FAIL_ELAB": "Elab error",
                "FAIL_HELPERS": "Helpers", "FAIL_FROZEN": "Frozen edit",
                "FAIL_AXIOMS": "Axioms", "SKIPPED": "Skipped (import fail)"}
    verc_keys = ["PASS", "FAIL", "CRASH", "TIMEOUT"]

    lean_ct = {t: Counter() for t in tags}
    verc_ct = {t: Counter() for t in tags}
    tot = {t: 0 for t in tags}
    for t in tags:
        for slug, rounds in raw_rounds[t].items():
            if slug.startswith('_'):
                continue
            for r in rounds:
                tot[t] += 1
                lean_ct[t][r.get("lean") or "SKIPPED"] += 1
                v = r.get("vercors")
                if v:
                    verc_ct[t][v] += 1

    lines = [
        r"% T3 -- round-level failure taxonomy (generated; do not edit)",
        r"\begin{table}[t]", r"  \centering",
        r"  \caption{Round-level outcome taxonomy across all attempted rounds. "
        r"The Lean axis separates genuine proof failure (Elab), unmet helper "
        r"obligations (Helpers), and protocol violations (Frozen edit) that are "
        r"\emph{not} semantic-incorrectness signals. VerCors negatives are almost "
        r"entirely tool-level (parse/crash/timeout) rather than safety verdicts.}",
        r"  \label{tab:taxonomy}", r"  \small",
        r"  \begin{tabular}{l l " + " ".join(["r"] * len(tags)) + r"}",
        r"    \toprule",
        r"    Axis & Outcome & " + " & ".join(raw_rounds[t]["_name"] for t in tags) + r" \\",
        r"    \midrule",
        rf"    \multicolumn{{{2+len(tags)}}}{{l}}{{\textit{{Lean semantic axis}}}} \\",
    ]
    for k in lean_keys:
        cells = " & ".join(str(lean_ct[t][k]) for t in tags)
        lines.append(rf"    & {lean_lbl[k]} & {cells} \\")
    lines.append(r"    \midrule")
    lines.append(rf"    \multicolumn{{{2+len(tags)}}}{{l}}{{\textit{{VerCors safety axis}}}} \\")
    for k in verc_keys:
        cells = " & ".join(str(verc_ct[t][k]) for t in tags)
        lines.append(rf"    & {k.title()} & {cells} \\")
    lines.append(r"    \midrule")
    lines.append(r"    & \textbf{Total rounds} & " +
                 " & ".join(rf"\textbf{{{tot[t]}}}" for t in tags) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    (out_dir / "tab_taxonomy.tex").write_text("\n".join(lines))
    print("wrote tab_taxonomy.tex (T3)")


def table_cost(cost_data, out_dir):
    """T4: cost per model -- total, per-problem mean, generator/prover split."""
    tags = list(cost_data.keys())
    lines = [
        r"% T4 -- cost summary (generated; do not edit)",
        r"\begin{table}[t]", r"  \centering",
        r"  \caption{Campaign cost per model. Opus-5-fast is metered API "
        r"(recorded per-message cost); GPT-5-fast ran on a subscription seat, so "
        r"its cost is \emph{estimated} from token counts at list rates. Split by "
        r"generator vs.\ prover agent.}",
        r"  \label{tab:cost}", r"  \small",
        r"  \begin{tabular}{l r r r r}",
        r"    \toprule",
        r"    Model & Total (\$) & Generator (\$) & Prover (\$) & Per problem (\$) \\",
        r"    \midrule",
    ]
    for t in tags:
        d = cost_data[t]
        g, p = d["generator"], d["prover"]
        total = g + p
        per = total / d["n_problems"] if d["n_problems"] else 0
        est = r"$^\dagger$" if d["estimated"] else ""
        lines.append(rf"    {d['_name']}{est} & {total:,.2f} & {g:,.2f} & {p:,.2f} "
                     rf"& {per:,.2f} \\")
    lines += [
        r"    \bottomrule", r"  \end{tabular}",
        r"  \\[2pt] {\footnotesize $^\dagger$ estimated from tokens (subscription seat).}",
        r"\end{table}", ""]
    (out_dir / "tab_cost.tex").write_text("\n".join(lines))
    print("wrote tab_cost.tex (T4)")


# ============================================================================
# Figures
# ============================================================================

def fig_conversion(models_data, out_dir):
    """F2: cumulative joint-pass fraction vs valid-attempt index (feedback loop)."""
    import matplotlib.pyplot as plt
    tags = list(models_data.keys())
    fig, ax = plt.subplots(figsize=(3.4, 2.7), constrained_layout=True)
    markers = {"gpt-5-fast": "o", "opus-5-fast": "s"}
    colours = {"gpt-5-fast": COL["blue"], "opus-5-fast": COL["red"]}
    xs = list(range(1, 6))
    for t in tags:
        st = {s: v for s, v in models_data[t].items() if not s.startswith("_")}
        n = len(st)
        cum = []
        for k in xs:
            passed = sum(1 for v in st.values() if v["pass_at"] is not None and v["pass_at"] <= k)
            cum.append(passed / n if n else 0)
        ax.plot(xs, cum, marker=markers.get(t, "o"), color=colours.get(t, COL["blue"]),
                markeredgecolor=EDGE, markeredgewidth=0.6, linewidth=1.6,
                markersize=6, label=models_data[t]["_name"])
    ax.set_xlabel("valid attempts")
    ax.set_ylabel("cumulative joint-pass fraction")
    ax.set_xticks(xs)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend(loc="lower right")
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_conversion.{ext}")
    plt.close(fig)
    print("wrote fig_conversion.{pdf,png} (F2)")


def fig_outcome_grid(raw_rounds, fam_map, out_dir):
    """F3: problem x round outcome grid, one panel per model."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    tags = list(raw_rounds.keys())
    # stable problem order: by family, then numeric prefix
    all_slugs = set()
    for t in tags:
        all_slugs |= {s for s in raw_rounds[t] if not s.startswith("_")}
    def sortkey(s):
        fk = fam_map.get(s, "elementwise")
        m = re.match(r"(\d+)", s)
        return (FAMILY_ORDER.index(fk), int(m.group(1)) if m else 999, s)
    slugs = sorted(all_slugs, key=sortkey)
    pnum = {s: i + 1 for i, s in enumerate(slugs)}   # 1..30 in plot order

    def cat(r):
        l, v = r.get("lean"), r.get("vercors")
        if r.get("outcome") == "PASS":
            return "joint"
        if l == "PASS":
            return "lean"
        if v == "PASS":
            return "vercors"
        if not r.get("valid_attempt"):
            return "invalid"
        return "both_fail"

    order = ["joint", "lean", "vercors", "both_fail", "invalid"]
    cidx = {c: i for i, c in enumerate(order)}
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([CAT_COL[c] for c in order])

    # per-model column count = last round in which anything was attempted
    def maxround(t):
        mr = 0
        for s in slugs:
            for r in raw_rounds[t].get(s, []):
                mr = max(mr, r.get("round", 0))
        return max(mr, 1)
    ncols = {t: maxround(t) for t in tags}

    import numpy as np
    fig, axes = plt.subplots(1, len(tags), figsize=(6.6, 5.4),
                             constrained_layout=True, sharey=True,
                             gridspec_kw={"width_ratios": [ncols[t] for t in tags]})
    if len(tags) == 1:
        axes = [axes]
    for ax, t in zip(axes, tags):
        nc = ncols[t]
        grid = np.full((len(slugs), nc), cidx["invalid"], dtype=int)
        for ri, s in enumerate(slugs):
            for r in raw_rounds[t].get(s, []):
                c = r.get("round", 0) - 1
                if 0 <= c < nc:
                    grid[ri, c] = cidx[cat(r)]
        ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=len(order) - 1,
                  interpolation="nearest")
        ax.set_xticks(range(nc))
        ax.set_xticklabels(range(1, nc + 1))
        ax.set_xlabel("round")
        ax.set_title(raw_rounds[t]["_name"])
        ax.set_yticks(range(len(slugs)))
        ax.tick_params(length=0)
        for x in range(1, nc):
            ax.axvline(x - 0.5, color="white", linewidth=0.6)
        for y in range(1, len(slugs)):
            ax.axhline(y - 0.5, color="white", linewidth=0.4)
    axes[0].set_yticklabels([pnum[s] for s in slugs], fontsize=7)
    axes[0].set_ylabel("problem")
    # family separators on the left panel
    prev = None
    for ri, s in enumerate(slugs):
        fk = fam_map.get(s, "elementwise")
        if prev is not None and fk != prev:
            for ax in axes:
                ax.axhline(ri - 0.5, color=EDGE, linewidth=1.2)
        prev = fk
    legend = [Patch(facecolor=CAT_COL[c], edgecolor=EDGE, label=lab) for c, lab in
              [("joint", "Joint pass"), ("lean", "Lean only"),
               ("vercors", "VerCors only"), ("both_fail", "Both fail"),
               ("invalid", "Import fail / none")]]
    # drop the legend below the "round" xlabels (savefig bbox='tight' keeps it)
    fig.legend(handles=legend, loc="upper center", ncol=5, fontsize=7,
               bbox_to_anchor=(0.5, -0.02))
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_outcome_grid.{ext}")
    plt.close(fig)
    print("wrote fig_outcome_grid.{pdf,png} (F3)")


def fig_cost_split(cost_per_problem, fam_map, out_dir):
    """F4: per-problem cost, two bars per problem (one per model), each stacked
    generator (lower) / prover (upper). Full-page-width."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import numpy as np
    tags = list(cost_per_problem.keys())
    all_slugs = set()
    for t in tags:
        all_slugs |= set(cost_per_problem[t].keys())
    def sortkey(s):
        fk = fam_map.get(s, "elementwise")
        m = re.match(r"(\d+)", s)
        return (FAMILY_ORDER.index(fk), int(m.group(1)) if m else 999, s)
    slugs = sorted(all_slugs, key=sortkey)
    x = np.arange(len(slugs))
    w = 0.4
    # colour: model identity by hue family, gen/prover by shade
    seg = {
        "gpt-5-fast":  {"generator": COL["blue"],   "prover": COL["green"]},
        "opus-5-fast": {"generator": COL["yellow"], "prover": COL["red"]},
    }
    fig, ax = plt.subplots(figsize=(7.0, 3.2), constrained_layout=True)
    for j, t in enumerate(tags):
        off = (j - (len(tags) - 1) / 2) * w
        gen = np.array([cost_per_problem[t].get(s, {}).get("generator", 0.0) for s in slugs])
        prv = np.array([cost_per_problem[t].get(s, {}).get("prover", 0.0) for s in slugs])
        sc = seg.get(t, {"generator": COL["blue"], "prover": COL["green"]})
        ax.bar(x + off, gen, w, color=sc["generator"], edgecolor="white",
               linewidth=0.4)
        ax.bar(x + off, prv, w, bottom=gen, color=sc["prover"], edgecolor="white",
               linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(range(1, len(slugs) + 1), fontsize=7)
    ax.set_xlabel("problem")
    ax.set_ylabel("cost (USD)")
    ax.set_title("Per-problem cost by model and agent "
                 "(left bar: GPT-5-fast, right bar: Opus-5-fast)")
    legend = [
        Patch(facecolor=COL["blue"], edgecolor=EDGE, label="GPT generator"),
        Patch(facecolor=COL["green"], edgecolor=EDGE, label="GPT prover"),
        Patch(facecolor=COL["yellow"], edgecolor=EDGE, label="Opus generator"),
        Patch(facecolor=COL["red"], edgecolor=EDGE, label="Opus prover"),
    ]
    ax.legend(handles=legend, ncol=4, loc="upper right", fontsize=7)
    # family separators
    prev = None
    for i, s in enumerate(slugs):
        fk = fam_map.get(s, "elementwise")
        if prev is not None and fk != prev:
            ax.axvline(i - 0.5, color=GRID, linewidth=0.8, linestyle="--")
        prev = fk
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_cost_split.{ext}")
    plt.close(fig)
    print("wrote fig_cost_split.{pdf,png} (F4)")


# ============================================================================
# Main
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=list(MODELS.keys()))
    ap.add_argument("--experiment", default="prod")
    ap.add_argument("--out", default="reports/campaign_paper")
    args = ap.parse_args()

    out_dir = REPO / args.out
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    fam_map = load_family_map()

    # per-model: raw rounds and per-problem status
    raw_rounds = {}
    models_data = {}
    cost_summary = {}
    cost_per_problem = {}
    for tag in args.models:
        name, model_id = MODELS[tag]
        rounds = load_rounds(tag, args.experiment)
        rounds.pop("_name", None)
        if not rounds:
            print(f"WARNING: no rounds found for {tag}/{args.experiment}; skipping")
            continue
        raw_rounds[tag] = dict(rounds); raw_rounds[tag]["_name"] = name
        status = {s: problem_status(rs) for s, rs in rounds.items()}
        status["_name"] = name
        models_data[tag] = status

        cpp = cost_by_problem_stage(tag, model_id)
        cost_per_problem[tag] = cpp
        g = sum(v["generator"] for v in cpp.values())
        p = sum(v["prover"] for v in cpp.values())
        cost_summary[tag] = {
            "_name": name, "generator": g, "prover": p,
            "n_problems": len([s for s in rounds if not s.startswith("_")]),
            "estimated": model_id in EST_RATES,
        }

    if not models_data:
        raise SystemExit("no campaign data found -- nothing to plot")

    set_style()
    # tables
    table_aggregate(models_data, fam_map, out_dir / "tables")
    table_taxonomy(raw_rounds, out_dir / "tables")
    table_cost(cost_summary, out_dir / "tables")
    # figures
    fig_conversion(models_data, out_dir / "figures")
    fig_outcome_grid(raw_rounds, fam_map, out_dir / "figures")
    fig_cost_split(cost_per_problem, fam_map, out_dir / "figures")

    # reconciliation note
    print("\ncost reconciliation (per model total generator+prover):")
    for tag, c in cost_summary.items():
        tot = c["generator"] + c["prover"]
        print(f"  {c['_name']:12s} ${tot:8.2f}  "
              f"(gen ${c['generator']:.2f} / prover ${c['prover']:.2f}; "
              f"{'estimated' if c['estimated'] else 'metered'})")
    print(f"\nall outputs under {out_dir.relative_to(REPO)}/")


if __name__ == "__main__":
    main()
