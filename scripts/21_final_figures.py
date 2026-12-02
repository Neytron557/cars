"""Figures of the final presentation, all from files in results/.

  python3 scripts/21_final_figures.py [--split dev|test] [--only anytime,contrasts,...]

Every figure is drawn for the development pool (cross-validated) and, once the
test split has been scored, for the test split (suffix _test). final_headline
and final_stopping_slide are the slide versions (one setting, larger panels).
Colours follow the policy in every chart:
  CARS blue, reads only orange, outlines only aqua, outline top 20 then read
  violet, outline everything then read magenta; the published reranker gold.
(validated on the slide surface with the dataviz palette validator: adjacent
CVD dE >= 9.2, normal-vision dE >= 25; aqua and gold are below 3:1 contrast,
so every series is also labelled directly or in a legend.)
"""
import argparse
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from cars import data, plots
from cars import eval as ev
from cars.plots import AXIS, C_CTX, GRID, INK, INK2, MUTED, SURFACE, end_dot, fmt_tokens, save

RES, FIG = data.ROOT / "results", data.ROOT / "figures"
BLUE, ORANGE, AQUA, VIOLET, MAGENTA, GOLD = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e0609a", "#d9a100"
POL = {  # policy -> (label, colour); this legend order is the one the palette was validated in (adjacent pairs)
    "cars": ("CARS (ours)", BLUE),
    "rank_read": ("Reads only (rank-order rerank)", ORANGE),
    "rank_skim": ("Outlines only", AQUA),
    "cascade": ("Outline top 20, then read", VIOLET),
    "cascade_all": ("Outline everything, then read", MAGENTA),
}
DASH = {"cascade": (0, (5, 2)), "cascade_all": (0, (2, 1.6))}      # the two fixed outline-then-read schedules are dashed
SETTINGS = [("fn", "lexical", "Functions, weak prior"), ("fn", "full", "Functions, strong prior"),
            ("file", "lexical", "Files, weak prior"), ("file", "full", "Files, strong prior")]
JUDGES = [("qwen1.5b", "Qwen 1.5B"), ("qwen3b", "Qwen 3B"), ("qwen7b", "Qwen 7B"), ("gpt41mini", "GPT-4.1-mini")]
FS = dict(title=10.4, label=9.0, tick=8.4, legend=8.6, note=7.9, value=8.6)      # charts are placed 8.9 in wide on a 10 in slide


def sfx(split):
    return "" if split == "dev" else "_test"


def curves(stem):
    p = RES / f"curves_{stem}.parquet"
    if not p.exists():
        return None
    rankers = None
    if stem.endswith("_test"):      # baselines keep the ranker chosen on the development pool
        rankers = json.loads((RES / f"summary_{stem[:-5]}.json").read_text())["baseline_ranker"]
    return ev.credit_best_ranker(pd.read_parquet(p), rankers=rankers)[0]


def summary(stem):
    p = RES / f"summary_{stem}.json"
    return json.loads(p.read_text()) if p.exists() else None


def token_axis(ax, lo=500, hi=64000, label="LLM tokens per issue"):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi * 1.08)
    ax.set_xticks([t for t in (500, 1000, 2000, 4000, 8000, 16000, 32000, 64000) if lo <= t <= hi])
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_tokens))
    ax.minorticks_off()
    ax.set_xlabel(label, fontsize=FS["label"], labelpad=3)


def style(ax):
    ax.tick_params(labelsize=FS["tick"], pad=2)


# -------------------------------------------------------------- 1. anytime
def _anytime_panel(ax, c, metric, title, ylabel=True):
    """MRR after at most B tokens for CARS and the fixed schedules; returns (prior, highest value drawn)."""
    style(ax)
    prior = c[c.policy == "prior"][metric].mean() * 100
    ax.axhline(prior, color=C_CTX, lw=1.0, zorder=1)
    ax.annotate(f"free prior, 0 tokens: {prior:.1f}", (64000, prior), xytext=(0, -10), textcoords="offset points",
                ha="right", fontsize=FS["note"], color=MUTED)
    top = prior
    for pol in list(POL)[::-1]:
        label, color = POL[pol]
        d = c[(c.policy == pol) & (c.budget > 0)].groupby("budget")[metric].mean() * 100
        ax.plot(d.index, d.to_numpy(), color=color, lw=2.3 if pol == "cars" else 1.5, zorder=5 if pol == "cars" else 3, label=label,
                ls=DASH.get(pol, "-"))
        end_dot(ax, d.index[-1], d.iloc[-1], color, 3.4)
        top = max(top, d.max())
    token_axis(ax)
    ax.set_title(title, fontsize=FS["title"], pad=5)
    if ylabel:
        ax.set_ylabel("MRR (%)", fontsize=FS["label"], labelpad=3)
    cars_end = c[(c.policy == "cars") & (c.budget == c.budget.max())][metric].mean() * 100
    ax.annotate(f"{cars_end:.1f}", (64000, cars_end), xytext=(5, 0), textcoords="offset points", va="center",
                fontsize=FS["value"], color=INK, fontweight="bold", annotation_clip=False)
    return prior, top


def _policy_legend(fig, ax):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="outside upper center", ncol=5, fontsize=FS["legend"], handlelength=2.2, columnspacing=1.2,
               handletextpad=0.5, frameon=False)


def fig_anytime(level, tag, split, metric="b_mrr"):
    """MRR after at most B tokens, weak and strong prior side by side."""
    cs = [curves(f"{level}_{tag}_{feats}{sfx(split)}") for feats in ("lexical", "full")]
    if any(c is None for c in cs):
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.05), layout="constrained")
    for ax, c, name in zip(axes, cs, ("Weak prior (lexical features)", "Strong prior (plus dense retriever)")):
        prior, top = _anytime_panel(ax, c, metric, name)
        ax.set_ylim(prior - (top - prior) * 0.18 - 0.6, top + (top - prior) * 0.10 + 0.4)
    _policy_legend(fig, axes[0])
    save(fig, str(FIG / f"final_anytime_{level}_{tag}{sfx(split)}.png"), tight=False)
    plt.close(fig)


def fig_headline(split, level="fn", feats="lexical", metric="b_mrr"):
    """The headline setting (function level, weak prior) with the two judges side by side on one scale."""
    panels = [(name, curves(f"{level}_{tag}_{feats}{sfx(split)}")) for tag, name in (("qwen7b", "Judge: Qwen2.5-Coder-7B (zero-shot)"),
                                                                                    ("gpt41mini", "Judge: GPT-4.1-mini (zero-shot)"))]
    panels = [(n, c) for n, c in panels if c is not None]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(9.2, 2.75), layout="constrained", sharey=True)
    axes = np.atleast_1d(axes)
    lims = [_anytime_panel(ax, c, metric, name, ylabel=k == 0) for k, (ax, (name, c)) in enumerate(zip(axes, panels))]
    lo, hi = min(p for p, _ in lims), max(t for _, t in lims)
    axes[0].set_ylim(lo - (hi - lo) * 0.14 - 0.6, hi + (hi - lo) * 0.08 + 0.4)
    _policy_legend(fig, axes[0])
    save(fig, str(FIG / f"final_headline{sfx(split)}.png"), tight=False)
    plt.close(fig)


# ------------------------------------------------------------ 2. contrasts
def fig_contrasts(tag="qwen7b"):
    """CARS minus each fixed schedule, anytime MRR with 95% intervals; development and (if scored) test."""
    rows = []
    for level, feats, name in SETTINGS:
        for split in ("dev", "test"):
            s = summary(f"{level}_{tag}_{feats}{sfx(split)}")
            if s is None:
                continue
            for pol in ("rank_read", "rank_skim", "cascade", "cascade_all"):
                d = s["paired_auc_vs_cars"].get(pol)
                if d:
                    rows.append(dict(setting=name, split=split, pol=pol, diff=d["diff"] * 100, lo=d["lo"] * 100, hi=d["hi"] * 100))
    if not rows:
        return
    df = pd.DataFrame(rows)
    has_test = (df["split"] == "test").any()
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.75), layout="constrained", sharey=True)
    pols = ["rank_read", "rank_skim", "cascade", "cascade_all"]
    df = df[df["pol"].isin(pols)]
    for ax, (_, _, name) in zip(axes, SETTINGS):
        style(ax)
        ax.axvline(0, color=AXIS, lw=1.0, zorder=1)
        for k, pol in enumerate(pols):
            for split, dy, fill in (("dev", 0.16 if has_test else 0.0, True), ("test", -0.16, False)):
                r = df[(df.setting == name) & (df.split == split) & (df.pol == pol)]
                if not len(r):
                    continue
                r, y, color = r.iloc[0], len(pols) - 1 - k + dy, POL[pol][1]
                ax.plot([r.lo, r.hi], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=3)
                ax.plot([r["diff"]], [y], marker="o", ms=5.5, color=color, mfc=color if fill else SURFACE, mew=1.5, zorder=4)
                ax.annotate(f"{r['diff']:+.1f}", (r.hi, y), xytext=(4, 0), textcoords="offset points", va="center",
                            fontsize=FS["note"], color=INK2)
        ax.set_title(name, fontsize=FS["title"] - 0.6, pad=5)
        ax.set_yticks(range(len(pols)))
        ax.set_yticklabels([POL[p][0].replace(" (rank-order rerank)", "") for p in pols[::-1]], fontsize=FS["tick"])
        ax.set_ylim(-0.6, len(pols) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        lo, hi = ax.get_xlim()
        ax.set_xlim(min(lo, -1.5), hi + (hi - lo) * 0.16)

    fig.supxlabel("CARS minus the fixed schedule: anytime MRR points, 95% interval over repositories", fontsize=FS["label"], color=INK2)
    if has_test:
        axes[0].plot([], [], marker="o", ms=5.5, color=INK2, lw=0, label="development (5-fold)")
        axes[0].plot([], [], marker="o", ms=5.5, color=INK2, mfc=SURFACE, mew=1.5, lw=0, label="test (held out)")
        fig.legend(loc="outside upper right", ncol=2, fontsize=FS["legend"], frameon=False, handletextpad=0.3, columnspacing=1.2)
    save(fig, str(FIG / f"final_contrasts_{tag}.png"), tight=False)
    plt.close(fig)


# ---------------------------------------------------------------- 3. judges
def fig_judges(split="dev", level="fn"):
    """MRR before and after reading, by judge strength, for both priors."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.9), layout="constrained", sharey=True)
    drawn = False
    for ax, feats, name in zip(axes, ("lexical", "full"), ("Weak prior", "Strong prior")):
        style(ax)
        xs, cars, rank, labels, prior = [], [], [], [], None
        for k, (tag, label) in enumerate(JUDGES):
            s = summary(f"{level}_{tag}_{feats}{sfx(split)}")
            if s is None or "cars" not in s["final_64k"]:
                continue
            prior = s["prior_zero_token"]["mrr"] * 100
            xs.append(k)
            labels.append(label)
            cars.append(s["final_64k"]["cars"] * 100)
            rank.append(s["final_64k"]["rank_read"] * 100)
        if not xs:
            continue
        drawn = True
        ax.axhline(prior, color=C_CTX, lw=1.0, zorder=1)
        ax.annotate(f"free prior, 0 tokens: {prior:.1f}", (xs[-1] + 0.42, prior), xytext=(0, -9), textcoords="offset points",
                    ha="right", fontsize=FS["note"], color=MUTED)
        w = 0.34
        ax.bar(np.array(xs) - w / 2 - 0.02, np.array(rank) - prior, w, bottom=prior, color=ORANGE, label=POL["rank_read"][0], zorder=3)
        ax.bar(np.array(xs) + w / 2 + 0.02, np.array(cars) - prior, w, bottom=prior, color=BLUE, label=POL["cars"][0], zorder=3)
        for x, c, r in zip(xs, cars, rank):
            ax.annotate(f"{c:.1f}", (x + w / 2 + 0.02, c), xytext=(0, 2.5), textcoords="offset points", ha="center",
                        fontsize=FS["value"], color=INK, fontweight="bold")
            ax.annotate(f"{r:.1f}", (x - w / 2 - 0.02, r), xytext=(0, 2.5), textcoords="offset points", ha="center",
                        fontsize=FS["note"], color=INK2)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=FS["tick"] + 0.4)
        ax.set_title(f"{name}: MRR after 64k judge tokens", fontsize=FS["title"], pad=5)
        ax.set_ylabel("MRR (%)", fontsize=FS["label"], labelpad=3)
        ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    if not drawn:
        plt.close(fig)
        return
    lo = min(a.get_ylim()[0] for a in axes)
    axes[0].set_ylim(lo - 4.2, axes[0].get_ylim()[1] + 2.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="outside upper center", ncol=2, fontsize=FS["legend"], frameon=False, handlelength=1.0, columnspacing=1.6)
    save(fig, str(FIG / f"final_judges_{level}{sfx(split)}.png"), tight=False)
    plt.close(fig)


# -------------------------------------------------------------- 4. stopping
STOP_ROWS = [  # (family key, label, colour, kind)
    ("conf", "Belief: top probability", BLUE, "belief"),
    ("allocate", "Belief: budget by fitted score", BLUE, "belief"),
    ("verdict=Yes", "LLM: stop at the judge's first Yes", ORANGE, "llm"),
    ("critic:qwen7b_a", "LLM critic (Qwen 7B), charged", ORANGE, "llm"),
    ("critic:gpt_a", "LLM critic (GPT-4.1-mini), charged", ORANGE, "llm"),
    ("critic:gpt_a:free", "the same critic, if it were free", C_CTX, "bound"),
]


def _stop_outs(split, tag, policy):
    outs = [(name, RES / f"stopping_{level}_{tag}_{feats}{sfx(split)}_{policy}.json") for level, feats, name in SETTINGS]
    return [(n, json.loads(p.read_text())) for n, p in outs if p.exists()]


def _stopping_panel(ax, name, o, xlabel=True):
    """Each stop rule against a fixed budget with the same mean spend (mean over the target budgets), with its 95% interval."""
    from matplotlib.patches import Rectangle

    style(ax)
    rows = [r for r in STOP_ROWS if r[0] in o["families"]]
    ax.plot([0, 0], [-0.5, len(rows) - 0.45], color=AXIS, lw=1.0, zorder=1)
    for k, (key, label, color, kind) in enumerate(rows):
        m, y = o["families"][key]["mean_delta"], len(rows) - 1 - k
        ax.barh(y, m["diff"] * 100, height=0.56, color=color, zorder=3, alpha=1.0 if kind != "bound" else 0.9)
        ax.plot([m["lo"] * 100, m["hi"] * 100], [y, y], color=INK2, lw=1.1, zorder=4)
        x_text = max(m["hi"], m["diff"], 0) * 100
        ax.annotate(f"{m['diff'] * 100:+.1f}", (x_text, y), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=FS["note"], color=INK2)
    hb = np.mean([v["delta"] for v in o["bounds"]["hindsight"].values()]) * 100
    tb = np.mean([v["delta"] for v in o["bounds"]["triage"].values()]) * 100
    ax.set_title(name, fontsize=FS["title"] - 0.6, pad=5)
    y0, y1 = -2.45, len(rows) - 0.4      # the band below the bars holds the two upper bounds
    ax.set_ylim(y0, y1)
    ax.add_patch(Rectangle((0, 0), 1, (-0.52 - y0) / (y1 - y0), transform=ax.transAxes, facecolor=SURFACE, edgecolor="none", zorder=6))
    ax.annotate(f"upper bounds:\nperfect skipping {tb:+.1f}\nbest prefix in hindsight {hb:+.1f}", (0.5, 0.02), xycoords="axes fraction",
                ha="center", va="bottom", fontsize=FS["note"], color=MUTED, zorder=7, linespacing=1.15)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows[::-1]], fontsize=FS["tick"])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    lo, hi = ax.get_xlim()
    ax.set_xlim(min(lo, -3.2), max(hi, 3.2) + 1.2)
    if xlabel:
        ax.set_xlabel("MRR points vs. a fixed budget\nof equal mean spend", fontsize=FS["label"] - 0.8, labelpad=3)


def fig_stopping(split="dev", tag="qwen7b", policy="cars"):
    """All four settings."""
    outs = _stop_outs(split, tag, policy)
    if not outs:
        return
    fig, axes = plt.subplots(1, len(outs), figsize=(9.2, 3.1), layout="constrained", sharey=True)
    for ax, (name, o) in zip(np.atleast_1d(axes), outs):
        _stopping_panel(ax, name, o)
    save(fig, str(FIG / f"final_stopping_{tag}{sfx(split)}.png"), tight=False)
    plt.close(fig)


SIGNALS = [("top belief", "Belief: top probability", BLUE), ("fitted score at 0 tokens", "Belief: fitted score", BLUE),
           ("critic qwen7b_a", "LLM critic, Qwen 7B", ORANGE), ("critic gpt_a", "LLM critic, GPT-4.1-mini", ORANGE)]


def _signals_panel(ax, outs, xlabel='AUROC for "reading will not improve the rank", before any inspection'):
    """How well each stop signal tells that more reading will not help (AUROC, before any inspection)."""
    style(ax)
    ax.plot([0.5, 0.5], [-0.5, len(outs) - 0.5], color=AXIS, lw=1.0, zorder=1)
    ax.annotate("chance", (0.5, -0.5), xytext=(3, -1), textcoords="offset points", fontsize=FS["note"], color=MUTED, va="top", ha="left")
    off = np.linspace(0.27, -0.27, len(SIGNALS))
    for i, (name, o) in enumerate(outs):
        y0 = len(outs) - 1 - i
        for (key, label, color), dy in zip(SIGNALS, off):
            v = o["signal_auroc"].get(key, {}).get("0")
            if v is None or v != v:
                continue
            ax.plot([0.5, v], [y0 + dy, y0 + dy], color=color, lw=3.2, solid_capstyle="round", zorder=3,
                    alpha=1.0 if "GPT" in label or "top" in label else 0.55)
            ax.annotate(f"{v:.2f}  {label}" if i == 0 else f"{v:.2f}", (v, y0 + dy), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=FS["note"], color=INK2)
    ax.set_yticks(range(len(outs)))
    ax.set_yticklabels([n for n, _ in outs][::-1], fontsize=FS["tick"])
    ax.set_xlim(0.45, 1.34)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_ylim(-0.85, len(outs) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel(xlabel, fontsize=FS["label"] - 0.6, labelpad=3)


def fig_signals(split="dev", tag="qwen7b", policy="cars"):
    outs = _stop_outs(split, tag, policy)
    if not outs:
        return
    fig, ax = plt.subplots(figsize=(4.9, 3.9), layout="constrained")
    _signals_panel(ax, outs)
    save(fig, str(FIG / f"final_signals_{tag}{sfx(split)}.png"), tight=False)
    plt.close(fig)


def fig_stopping_slide(split="dev", tag="qwen7b", policy="cars"):
    """Slide version: the two function-level settings and, beside them, how good each stop signal is."""
    outs = _stop_outs(split, tag, policy)
    fn = [x for x in outs if x[0].startswith("Functions")]
    if len(fn) < 2:
        return
    fig = plt.figure(figsize=(9.2, 2.85), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0])
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1], sharey=ax0)
    ax2 = fig.add_subplot(gs[2])
    for ax, (name, o) in zip((ax0, ax1), fn):
        _stopping_panel(ax, name, o)
    ax1.tick_params(labelleft=False)
    _signals_panel(ax2, fn, xlabel='AUROC for "reading will not help",\nbefore any inspection')
    ax2.set_title("How good is each stop signal?", fontsize=FS["title"] - 0.6, pad=5)
    save(fig, str(FIG / f"final_stopping_slide_{tag}{sfx(split)}.png"), tight=False)
    plt.close(fig)


# ---------------------------------------------------------------- 5. pareto
def fig_pareto(split="dev"):
    """Function-level MRR against tokens: CARS with two judges, the published reranker on the same first stage, and the hybrid."""
    p = RES / f"listwise_{split}.parquet"
    if not p.exists():
        return
    lw = pd.read_parquet(p)
    agg = lw.groupby(["source", "top"])[["tokens", "fn_mrr"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.15), layout="constrained")
    for ax, feats, name in zip(axes, ("lexical", "full"), ("Weak prior (lexical features)", "Strong prior (plus dense retriever)")):
        style(ax)
        ymin, ymax = 100.0, 0.0
        for tag, ls, label in (("qwen7b", "-", "CARS, zero-shot Qwen 7B judge"), ("gpt41mini", (0, (4, 2)), "CARS, zero-shot GPT-4.1-mini judge")):
            c = curves(f"fn_{tag}_{feats}{sfx(split)}")
            if c is None:
                continue
            d = c[(c.policy == "cars") & (c.budget > 0)].groupby("budget")["b_mrr"].mean() * 100
            ax.plot(d.index, d.to_numpy(), color=BLUE, lw=2.0, ls=ls, zorder=4, label=label)
            end_dot(ax, d.index[-1], d.iloc[-1], BLUE, 3.4)
            ymin, ymax = min(ymin, d.min()), max(ymax, d.max())
            prior = c[c.policy == "prior"]["b_mrr"].mean() * 100
        src = f"prior_{feats}"
        pts = [(agg.loc[(src, t), "tokens"], agg.loc[(src, t), "fn_mrr"] * 100, t) for t in (10, 20, 50, 100) if (src, t) in agg.index]
        if pts:
            ax.plot([q[0] for q in pts], [q[1] for q in pts], color=GOLD, lw=1.6, marker="s", ms=5, zorder=3,
                    label="SweRankLLM-Small (fine-tuned 7B), top 10 / 20 / 50 / 100")
            ymin, ymax = min(ymin, min(q[1] for q in pts)), max(ymax, max(q[1] for q in pts))
        hy = [(agg.loc[(f"cars_{feats}_{B}", 10), "tokens"], agg.loc[(f"cars_{feats}_{B}", 10), "fn_mrr"] * 100, B)
              for B in (4000, 8000) if (f"cars_{feats}_{B}", 10) in agg.index]
        if hy:
            ax.plot([q[0] for q in hy], [q[1] for q in hy], color=MAGENTA, lw=0, marker="*", ms=11, mec=SURFACE, mew=0.8, zorder=6,
                    label="Hybrid: CARS (4k / 8k tokens), then one SweRankLLM window")
            ymin, ymax = min(ymin, min(q[1] for q in hy)), max(ymax, max(q[1] for q in hy))
        ax.axhline(prior, color=C_CTX, lw=1.0, zorder=1)
        ax.annotate(f"free prior, 0 tokens: {prior:.1f}", (130000, prior), xytext=(0, 3), textcoords="offset points", ha="right",
                    fontsize=FS["note"], color=MUTED)
        token_axis(ax, 500, 128000)
        ax.set_xticks([500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000])
        ax.set_ylim(min(prior, ymin) - 2.0, ymax + 2.5)
        ax.set_title(name, fontsize=FS["title"], pad=5)
        ax.set_ylabel("Function-level MRR (%)", fontsize=FS["label"], labelpad=3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, fontsize=FS["legend"] - 0.2, frameon=False, handlelength=2.0, columnspacing=1.6)
    save(fig, str(FIG / f"final_pareto{sfx(split)}.png"), tight=False)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    data.require_freeze(args.split)
    plots.setup()
    FIG.mkdir(exist_ok=True)
    only = set(args.only.split(",")) - {""}
    todo = lambda k: not only or k in only
    if todo("anytime"):
        fig_headline(args.split)
        for level in ("fn", "file"):
            for tag in ("qwen7b", "gpt41mini"):
                fig_anytime(level, tag, args.split)
    if todo("contrasts"):
        fig_contrasts("qwen7b")
        fig_contrasts("gpt41mini")
    if todo("judges"):
        fig_judges(args.split, "fn")
        fig_judges(args.split, "file")
    if todo("stopping"):
        fig_stopping(args.split)
        fig_signals(args.split)
        fig_stopping_slide(args.split)
    if todo("pareto"):
        fig_pareto(args.split)
    print("figures:", sorted(p.name for p in FIG.glob("final_*.png")))


if __name__ == "__main__":
    main()
