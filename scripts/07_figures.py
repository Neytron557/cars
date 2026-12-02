"""Render every figure used in the slides from files in results/.

  python3 scripts/07_figures.py [--only motivation|results] [--stem qwen1.5b_yesno_full]
"""
import argparse
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from cars import data, plots
from cars.plots import (AXIS, BROWN, C_CASC, C_CTX, C_CTX2, C_GAR, C_OURS, C_RANK, GRID, INK, INK2, MUTED, SURFACE,
                        end_dot, fmt_tokens, save)

RES = data.ROOT / "results"
FIG = data.ROOT / "figures"
TAN = "#C99A7D"


# ------------------------------------------------------------------ slide 2
def fig_gold_depth():
    """Cumulative share of gold files found within the top-k of each retriever."""
    d = pd.read_parquet(RES / "motivation_depth.parquet")
    fig, ax = plt.subplots(figsize=(3.72, 1.55))
    ks = np.array([1, 2, 3, 5, 10, 20, 50, 100])
    for name, color, label in (("bm25", TAN, "BM25"), ("dense", INK2, "Dense retriever")):
        r = d.loc[d.retriever == name, "rank"].to_numpy()
        y = np.array([(r <= k).mean() for k in ks])
        ax.plot(ks, y, color=color, marker="o", ms=3.5, mfc=color, mec=SURFACE, mew=0.8)
        end_dot(ax, ks[-1], y[-1], color, 4.5)
        k20 = y[list(ks).index(20)]
        ax.annotate(label, (20, k20), xytext=(4, -10) if name == "bm25" else (0, 6), textcoords="offset points",
                    ha="left" if name == "bm25" else "center", fontsize=7.5, color=INK2)
        k5 = y[list(ks).index(5)]
        ax.annotate(f"{k5:.0%}", (5, k5), xytext=(-3, 5) if name == "dense" else (5, -10), textcoords="offset points",
                    ha="right" if name == "dense" else "left", fontsize=8, color=INK, fontweight="bold")
    ax.axvline(5, color=AXIS, lw=0.8, zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.minorticks_off()
    ax.set_ylim(0.25, 1.04)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.tick_params(labelsize=7.5)
    ax.set_xlabel("Files read in retrieval order (k)", fontsize=8)
    ax.set_title("Share of gold files inside the top k", fontsize=9)
    save(fig, str(FIG / "p2_gold_depth.png"))


def fig_structural():
    """Missed gold files are structural neighbours of top-ranked files."""
    s = json.loads((RES / "motivation_summary.json").read_text())["dense"]
    rows = [("Import-linked to\na top-5 file", s["missed_import_neighbour_of_top5"], s["chance_import_neighbour"]),
            ("Same directory as\na top-5 file", s["missed_same_dir_as_top5"], s["chance_same_dir"])]
    fig, ax = plt.subplots(figsize=(3.72, 1.45))
    h = 0.26
    for i, (label, obs, chance) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y + h / 2 + 0.02, obs, height=h, color=BROWN)
        ax.barh(y - h / 2 - 0.02, chance, height=h, color=C_CTX2)
        ax.text(obs + 0.015, y + h / 2 + 0.02, f"{obs:.0%}", va="center", fontsize=8, color=INK, fontweight="bold")
        ax.text(chance + 0.015, y - h / 2 - 0.02, f"{chance:.0%}", va="center", fontsize=8, color=INK2)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.5, color=INK2)
    ax.set_xlim(0, 1.3)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.tick_params(labelsize=7.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["bottom"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BROWN), plt.Rectangle((0, 0), 1, 1, color=C_CTX2)]
    ax.set_ylim(-0.5, 1.5)
    ax.legend(handles, ["gold files the\nretriever missed", "other files\nranked 6-100"], loc="center right",
              fontsize=7, handlelength=0.9, handleheight=0.8, borderaxespad=0.0, labelspacing=0.6)
    ax.set_title("Missed gold files are structural neighbours of top-5 files", fontsize=9)
    save(fig, str(FIG / "p2_structural.png"))


# ------------------------------------------------------------------ slide 4
# Six panels share one slide, so every figure is drawn at its final size
# (2.95 x 1.62 in) with type sized for that size.
from cars import eval as ev

PANEL = (2.95, 1.62)
FS = dict(title=7.8, label=6.8, tick=6.4, legend=6.3, note=6.0, value=6.8)
POL = {  # policy -> (label, colour); colour follows the policy in every chart
    "cars": ("CARS (ours)", C_OURS),
    "rank_read": ("Rank-order rerank (reads)", C_RANK),
    "gar": ("Graph-adaptive rerank (reads)", C_GAR),
    "cascade": ("Rank-order outlines, then reads", C_CASC),
}
SHORT = {"cars": "CARS", "cascade": "fixed outline-first", "rank_read": "rank-order reads", "gar": "graph-adaptive"}
LEGEND = {"cars": "CARS (ours)", "rank_read": "Rank-order reads", "gar": "Graph-adaptive reads",
          "cascade": "Outlines first, then reads"}
METRIC_LABEL = {"b_mrr": "MRR", "b_hit1": "Hit@1", "b_acc5": "Acc@5", "b_acc10": "Acc@10", "b_recall5": "Recall@5",
                "b_recall10": "Recall@10"}


def load(stem):
    """Result curves, with every baseline credited with the better of its two rankers."""
    return ev.credit_best_ranker(pd.read_parquet(RES / f"curves_{stem}.parquet"))[0]


def _panel(title):
    fig, ax = plt.subplots(figsize=PANEL, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03)
    # title at the figure's left edge, so long titles are not clipped when the axes start late
    fig.suptitle(title, x=0.012, ha="left", fontsize=FS["title"], fontweight="bold", color=INK)
    ax.tick_params(labelsize=FS["tick"], pad=2)
    ax.xaxis.label.set_size(FS["label"])
    ax.yaxis.label.set_size(FS["label"])
    return fig, ax


def _clusters(c):
    return c.drop_duplicates("instance_id").set_index("instance_id")["repo"]


def _mean_curve(c, policy, metric):
    d = c[(c.policy == policy) & (c.budget > 0)].groupby("budget")[metric].mean()
    return d.index.to_numpy(), d.to_numpy()


def _token_axis(ax, lo=500, hi=64000):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi * 1.06)
    ticks = [t for t in (500, 1000, 2000, 4000, 8000, 16000, 32000, 64000) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_tokens))
    ax.minorticks_off()
    ax.set_xlabel("LLM tokens spent per issue (B)", fontsize=FS["label"], labelpad=2)


def fig_anytime(c, metric, fname, policies=("cars", "rank_read", "gar", "cascade"), title=None, legend=True):
    """Quality after spending at most B tokens, every policy on identical judgments."""
    fig, ax = _panel(title or f"{METRIC_LABEL[metric]} after at most B tokens")
    prior = c[c.policy == "prior"][metric].mean()
    dense = c[c.policy == "dense"][metric].mean()
    ax.axhline(prior, color=C_CTX, lw=1.0, zorder=1)
    ax.annotate(f"free prior, 0 tokens: {prior:.1%}", (64000, prior), xytext=(0, -7.5), textcoords="offset points",
                ha="right", fontsize=FS["note"], color=MUTED)
    top = prior
    if dense > prior + 0.03:
        ax.axhline(dense, color=C_CTX2, lw=1.0, zorder=1)
        ax.annotate(f"fine-tuned dense retriever alone, 0 tokens: {dense:.1%}", (500, dense), xytext=(2, 2.5),
                    textcoords="offset points", fontsize=FS["note"], color=MUTED)
        top = dense
    for pol in policies[::-1]:
        label, color = POL[pol]
        xs, m = _mean_curve(c, pol, metric)
        ax.plot(xs, m, color=color, lw=1.9 if pol == "cars" else 1.4, zorder=4 if pol == "cars" else 3, label=LEGEND[pol])
        end_dot(ax, xs[-1], m[-1], color, 3.2)
        top = max(top, m.max())
    _token_axis(ax)
    lo = np.floor((prior - 0.02) * 100 / 5) * 5 / 100
    head = 0.085 if legend else 0.03          # room above the curves for a two-row legend
    ymin, ymax = prior - 0.035, top + head
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(np.arange(lo + 0.05, top + 0.02, 0.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel(METRIC_LABEL[metric], fontsize=FS["label"], labelpad=2)
    if legend:
        h, l = ax.get_legend_handles_labels()
        leg = ax.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=FS["legend"] - 0.2,
                        handlelength=1.0, borderaxespad=0.15, labelspacing=0.15, ncol=2, columnspacing=0.7,
                        handletextpad=0.4)
        leg.set_in_layout(False)
    else:  # small multiple: the neighbouring panel carries the legend
        ax.annotate("colours as in the left panel", (0.012, 0.975), xycoords="axes fraction", va="top",
                    fontsize=FS["note"], color=MUTED)
    save(fig, str(FIG / fname), tight=False)


def _paired_curve(c, metric, a, b, n_boot=2000):
    clusters = _clusters(c)
    xs = np.sort(c[(c.policy == a) & (c.budget > 0)].budget.unique())
    rows = []
    for bud in xs:
        va = c[(c.policy == a) & (c.budget == bud)].set_index("instance_id")[metric]
        vb = c[(c.policy == b) & (c.budget == bud)].set_index("instance_id")[metric]
        rows.append(ev.paired_bootstrap(va, vb, clusters, n_boot=n_boot)[:3])
    m, lo, hi = map(lambda z: np.array(z) * 100, zip(*rows))
    return xs, m, lo, hi


def tokens_to_reach(c, policy, metric, target):
    """Smallest budget on the grid at which a policy's mean metric reaches target (None if never)."""
    d = c[(c.policy == policy) & (c.budget > 0)].groupby("budget")[metric].mean()
    ok = d[d >= target - 1e-9]
    return int(ok.index[0]) if len(ok) else None


def _hbars(ax, n):
    ax.set_ylim(-0.6, n - 0.4)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["bottom"].set_visible(False)


def fig_subgroups(c, metric, fname, a="cars", b="rank_read"):
    """Paired anytime difference by subgroup (descriptive; small groups have wide intervals)."""
    clusters = _clusters(c)
    meta = c.drop_duplicates("instance_id").set_index("instance_id")
    da, db = ev.anytime_auc(c[c.policy == a], metric), ev.anytime_auc(c[c.policy == b], metric)
    groups = [("All issues", meta.index), ("Single-file", meta.index[meta.n_gold == 1]),
              ("Multi-file", meta.index[meta.n_gold > 1])]
    short = {"Bug Report": "Bug reports", "Feature Request": "Feature requests", "Performance Issue": "Performance issues",
             "Security Vulnerability": "Security issues"}
    groups += [(short[cat], meta.index[meta.category == cat]) for cat in short]
    rows = []
    for label, ids in groups:
        ids = [i for i in ids if i in da.index]
        if len(ids) >= 8:
            d = ev.paired_bootstrap(da.loc[ids], db.loc[ids], clusters, n_boot=5000)
            rows.append((f"{label} (n={len(ids)})", d[0] * 100, d[1] * 100, d[2] * 100))
    fig, ax = _panel("CARS gain over rank-order by subgroup (pts, 95% CI)")
    for i, (label, m, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y, y], color=C_OURS, lw=1.3, alpha=0.45, solid_capstyle="round")
        end_dot(ax, m, y, C_OURS, 3.4)
    ax.axvline(0, color=AXIS, lw=1.0, zorder=0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=FS["tick"], color=INK2)
    _hbars(ax, len(rows))
    save(fig, str(FIG / fname), tight=False)
    return rows


def fig_headroom(stems, fname, metric="b_mrr"):
    """Where reading helps: quality of the free prior vs. after the full budget,
    for each (candidate level, prior, judge) setting. Dumbbells."""
    rows = []
    for label, stem in stems:
        path = RES / f"curves_{stem}.parquet"
        if not path.exists():
            continue
        c = pd.read_parquet(path)
        pol = "cars"
        rows.append((label, float(c[c.policy == "prior"][metric].mean()),
                     float(c[(c.policy == pol) & (c.budget == c.budget.max())][metric].mean())))
    fig, ax = _panel(f"Where reading helps: {METRIC_LABEL[metric]} before and after reading")
    for i, (label, a, b) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([a, b], [y, y], color=C_CTX2, lw=1.8, solid_capstyle="round", zorder=1)
        end_dot(ax, a, y, C_CTX, 3.6)
        end_dot(ax, b, y, BROWN, 3.6)
        ax.text(max(a, b) + 0.012, y, f"{(b - a) * 100:+.1f}", va="center", fontsize=FS["value"], color=INK, fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=FS["tick"], color=INK2)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    lo = min(min(r[1], r[2]) for r in rows)
    hi = max(max(r[1], r[2]) for r in rows)
    ax.set_xlim(lo - 0.03, hi + 0.07)
    _hbars(ax, len(rows))
    # direct labels on the first row instead of a legend box
    n = len(rows)
    a0, b0 = rows[0][1], rows[0][2]
    ax.annotate("free prior", (a0, n - 1), xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
                fontsize=FS["note"], color=MUTED)
    ax.annotate("after 64k tokens", (b0, n - 1), xytext=(0, 5), textcoords="offset points", ha="center",
                fontsize=FS["note"], color=MUTED)
    ax.set_ylim(-0.6, n - 0.15)
    save(fig, str(FIG / fname), tight=False)
    return rows


C_FILE, C_FN = C_OURS, "#86b6ef"       # CARS at the two candidate levels: files (dark), functions (light)
B_FILE, B_FN = BROWN, TAN              # the same two levels on single-hue bar charts
LEVELS = (("file", "Files"), ("fn", "Functions"))


def fig_paired_levels(weak: dict, strong: dict, metric, fname, a="cars", b="rank_read"):
    """CARS minus rank-order at every budget, paired, for both candidate
    levels. Weak prior: lines with 95% bands. Strong prior: thin grey lines."""
    fig, ax = _panel("CARS minus rank-order rerank, paired (MRR points)")
    ax.axhline(0, color=AXIS, lw=1.0, zorder=1)
    for (lv, name), col in zip(LEVELS, (C_CTX, C_CTX2)):
        if lv in strong:
            xs, m, lo, hi = _paired_curve(strong[lv], metric, a, b, n_boot=300)
            ax.plot(xs, m, color=col, lw=1.1, zorder=2, label=f"{name}, strong prior")
    for (lv, name), col in zip(LEVELS, (C_FILE, C_FN)):
        xs, m, lo, hi = _paired_curve(weak[lv], metric, a, b)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.16, lw=0, zorder=1)
        ax.plot(xs, m, color=col, lw=1.8, zorder=4, label=f"{name}, weak prior")
        end_dot(ax, xs[-1], m[-1], col, 3.2)
    _token_axis(ax)
    h, l = ax.get_legend_handles_labels()
    order = [2, 3, 0, 1] if len(h) == 4 else range(len(h))
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", fontsize=FS["legend"], handlelength=1.2,
              borderaxespad=0.2, labelspacing=0.2, ncol=2, columnspacing=0.9)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.22)
    ax.annotate("bands: 95% interval, repositories resampled", (0.99, 0.03), xycoords="axes fraction", ha="right",
                fontsize=FS["note"], color=MUTED)
    save(fig, str(FIG / fname), tight=False)


def fig_tokens_levels(weak: dict, metric, fname, ref_budget=64000):
    """Tokens needed to reach the quality rank-order has after its full budget."""
    fig, ax = _panel("Tokens to reach rank-order's final MRR (weak prior)")
    rows, out = [], {}
    for lv, name in LEVELS:
        c = weak[lv]
        target = c[(c.policy == "rank_read") & (c.budget == ref_budget)][metric].mean()
        out[lv] = dict(target=float(target))
        for pol in ("cars", "cascade", "rank_read"):
            v = tokens_to_reach(c, pol, metric, target)
            out[lv][pol] = v
            rows.append((f"{name}: {SHORT[pol]}", pol, v))
    n = len(rows)
    for i, (label, pol, v) in enumerate(rows):
        y = n - 1 - i - (0.35 if i >= 3 else 0.0)
        if v is None:
            ax.text(ref_budget * 0.02, y, "not reached", va="center", fontsize=FS["value"], color=MUTED)
            continue
        ax.barh(y, v, height=0.52, color=POL[pol][1])
        txt = fmt_tokens(round(v, -2)) + (f"   {ref_budget / v:.0f}x fewer" if pol != "rank_read" and v < ref_budget else "")
        inside = v > ref_budget * 0.6
        ax.text(v - ref_budget * 0.02 if inside else v + ref_budget * 0.02, y, txt, va="center",
                ha="right" if inside else "left", fontsize=FS["value"], color="white" if inside else INK,
                fontweight="bold" if pol == "cars" else "normal")
    ax.set_yticks([n - 1 - i - (0.35 if i >= 3 else 0.0) for i in range(n)])
    ax.set_yticklabels([r[0] for r in rows], fontsize=FS["tick"], color=INK2)
    ax.set_xlim(0, ref_budget * 1.04)
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_tokens))
    ax.set_ylim(-1.0, n - 0.4)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("LLM tokens per issue", fontsize=FS["label"], labelpad=2)
    save(fig, str(FIG / fname), tight=False)
    return out


def fig_ablation_levels(weak: dict, metric, fname):
    """Change in anytime quality when one component of CARS is removed or
    swapped, at both candidate levels."""
    items = [("cars_no_rel", "CARS without relative evidence"), ("cars_read_only", "CARS without outlines"),
             ("cars_no_cost", "CARS without cost term"), ("cars_no_struct", "CARS without structure"),
             ("cars_voi", "CARS with top-k VOI gain"), ("cascade", "Fixed outline-first schedule"),
             ("rank_read", "Rank-order rerank (reads)")]
    fig, ax = _panel("Anytime MRR change vs. full CARS (points, 95% CI)")
    out, h = {}, 0.36
    for k, ((lv, name), col) in enumerate(zip(LEVELS, (B_FILE, B_FN))):
        c = weak[lv]
        clusters = _clusters(c)
        base = ev.anytime_auc(c[c.policy == "cars"], metric)
        out[lv] = []
        for i, (pol, label) in enumerate(items):
            d = ev.paired_bootstrap(ev.anytime_auc(c[c.policy == pol], metric), base, clusters, n_boot=5000)
            m, lo, hi = d[0] * 100, d[1] * 100, d[2] * 100
            y = len(items) - 1 - i + (h / 2 if k == 0 else -h / 2)
            ax.barh(y, m, height=h - 0.04, color=col, label=name if i == 0 else None)
            ax.plot([lo, hi], [y, y], color=INK, lw=0.7, solid_capstyle="butt")
            out[lv].append((label, m, lo, hi))
    ax.axvline(0, color=AXIS, lw=1.0)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([lab for _, lab in items][::-1], fontsize=FS["tick"], color=INK2)
    _hbars(ax, len(items))
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.36), fontsize=FS["legend"], handlelength=0.9, handleheight=0.7,
              borderaxespad=0.2, labelspacing=0.2)
    save(fig, str(FIG / fname), tight=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--tag", default="qwen7b")
    ap.add_argument("--metric", default="b_mrr")
    args = ap.parse_args()
    plots.setup()
    FIG.mkdir(exist_ok=True)
    if args.only in ("", "motivation"):
        fig_gold_depth()
        fig_structural()
    if args.only in ("", "results"):
        m = args.metric
        weak = {lv: load(f"{lv}_{args.tag}_lexical") for lv, _ in LEVELS if (RES / f"curves_{lv}_{args.tag}_lexical.parquet").exists()}
        strong = {lv: load(f"{lv}_{args.tag}_full") for lv, _ in LEVELS if (RES / f"curves_{lv}_{args.tag}_full.parquet").exists()}
        summary = {}
        fig_anytime(weak["file"], m, "p4_1_anytime_file.png", title="Files, weak prior: MRR after at most B tokens")
        fig_anytime(weak["fn"], m, "p4_2_anytime_fn.png", title="Functions, weak prior: MRR after at most B tokens",
                    legend=False)
        fig_paired_levels(weak, strong, m, "p4_3_paired.png")
        summary["tokens"] = fig_tokens_levels(weak, m, "p4_4_tokens.png")
        summary["ablation"] = fig_ablation_levels(weak, m, "p4_5_ablation.png")
        summary["headroom"] = fig_headroom([("Files, weak prior, 7B judge", "file_qwen7b_lexical"),
                                            ("Files, weak prior, 3B judge", "file_qwen3b_lexical"),
                                            ("Files, weak prior, 1.5B judge", "file_qwen1.5b_lexical"),
                                            ("Files, strong prior, 7B judge", "file_qwen7b_full"),
                                            ("Functions, weak prior, 7B judge", "fn_qwen7b_lexical"),
                                            ("Functions, strong prior, 7B judge", "fn_qwen7b_full")], "p4_6_headroom.png")
        summary["subgroups_file"] = fig_subgroups(weak["file"], m, "extra_subgroups_file.png")
        (RES / "figure_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("figures:", sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()
