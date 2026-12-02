"""Figure style shared by every plot, matched to the slide template
(off-white card surface, Mulish text, recessive hairline grid).

Series colours are a validated categorical set (dataviz palette validator, light
mode, surface #FAFAFA): blue, orange, aqua, violet. Context series are greys.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

SURFACE = "#FAFAFA"
INK = "#3F3F42"        # primary text
INK2 = "#5C5C5F"       # secondary text (template dk1)
MUTED = "#8C8782"      # axis labels, ticks
GRID = "#ECE7E3"       # hairline grid, one step off the surface
AXIS = "#D8CEC9"       # baseline (template lt1)
BROWN = "#927C71"      # template dk2, used for single-series marks

C_OURS = "#2a78d6"     # CARS
C_RANK = "#eb6834"     # rank-order rerank
C_GAR = "#1baf7a"      # graph-adaptive rerank
C_CASC = "#6250d6"     # skim-then-read cascade
C_CTX = "#A39C96"      # context (prior, retrievers)
C_CTX2 = "#C9C2BC"     # lighter context (oracle)

_fonts_ready = False


def setup():
    """Register the template fonts and set matplotlib defaults."""
    global _fonts_ready
    if not _fonts_ready:
        # the template font ships with the project (release/fonts, SIL Open Font License), so the charts look the
        # same on Colab as on the slides; a copy in ~/.fonts is used as well
        shipped = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "release", "fonts")
        for d in (shipped, os.path.join(os.environ.get("HOME", ""), ".fonts")):
            if os.path.isdir(d):
                for f in sorted(os.listdir(d)):
                    if f.endswith(".ttf"):
                        font_manager.fontManager.addfont(os.path.join(d, f))
        _fonts_ready = True
    have = {f.name for f in font_manager.fontManager.ttflist}
    body = "Mulish" if "Mulish" in have else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": body, "font.size": 9, "text.color": INK,
        "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.labelsize": 9,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.titlepad": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 4,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK2,
        "figure.dpi": 100, "savefig.dpi": 300, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    return body


def end_dot(ax, x, y, color, size=5.5):
    """End marker with a surface-coloured ring so it stays legible over lines."""
    ax.plot([x], [y], marker="o", ms=size + 2.5, color=SURFACE, zorder=5, clip_on=False)
    ax.plot([x], [y], marker="o", ms=size, color=color, zorder=6, clip_on=False)


def fmt_tokens(v, _=None):
    if v >= 1000:
        return f"{v / 1000:g}k"
    return f"{v:g}"


def save(fig, path, tight=True, **kw):
    """tight=False keeps the exact figure size, so panels that share a slide
    come out identical in size and type scale."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if tight:
        fig.savefig(path, bbox_inches="tight", pad_inches=0.06, **kw)
    else:
        fig.savefig(path, **kw)
    plt.close(fig)
