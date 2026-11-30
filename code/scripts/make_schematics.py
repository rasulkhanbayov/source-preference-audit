"""Schematic figures for the paper (original designs; layout ideas inspired by the teaser and design schematics of
Dai et al. KDD'24 Fig. 1, Chen et al. ACL'24 Fig. 1 and Zhou et al. SIGIR'25 Figs. 1-2; no content copied).

fig_teaser.pdf   (a) before: human-written corpus -> synthetic-data pipeline; (b) now: corpus with LLM-written pages,
                 same pipeline, two retrievers move in opposite directions while nDCG stays flat. A dashed loop marks
                 the feedback cycle we do not simulate.
fig_design.pdf   audit design: nested pools over LLM share p (same documents, only version changes), pipeline strip,
                 and the three exposure groups of test pairs at p = .5.

All drawing uses inch coordinates with equal aspect, so icons keep their shape.
Colours follow one key for the whole paper. Hue marks a retriever only, with the exact colours of the charts
(make_figures.COLOR: Contriever blue, E5 orange). Human vs LLM text is neutral, white (H) vs dark grey (L), and every
document icon also carries its letter. Unseen documents are light grey without a letter.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from make_figures import COLOR  # noqa: E402  (retriever colours shared with the charts)

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "paper", "figures")
INK, INK2, GREY, LIGHT = "#0b0b0b", "#52514e", "#8a8984", "#f1f0ec"
HUM, LLM, UNSEEN = "white", "#3d3c39", "#c3c2b7"  # document fills: human, LLM, unseen
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"], "font.size": 6.5,
                     "pdf.fonttype": 42})


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def doc(ax, x, y, w=0.13, h=0.17, kind="H", ring=None):
    """Document icon (lower-left at x, y) with folded corner; kind H (human), L (LLM) or None (unseen)."""
    col = {"H": HUM, "L": LLM}.get(kind, UNSEEN)
    f = w * 0.32
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - f), (x + w - f, y + h), (x, y + h)], closed=True,
                         facecolor=col, edgecolor=ring or INK, lw=1.2 if ring else 0.5, zorder=3))
    ax.add_patch(Polygon([(x + w - f, y + h), (x + w - f, y + h - f), (x + w, y + h - f)], closed=True,
                         facecolor="white", edgecolor=INK, lw=0.4, zorder=4))
    if kind in ("H", "L"):
        ax.text(x + w / 2, y + h * 0.42, kind, ha="center", va="center", fontsize=4.8,
                color=INK if kind == "H" else "white",
                fontweight="bold", zorder=5)


def person(ax, x, y, s=0.12, col=GREY):
    """Person icon centred at x, standing on y; s = height."""
    ax.add_patch(Circle((x, y + s * 0.78), s * 0.2, color=col, zorder=3))
    ax.add_patch(FancyBboxPatch((x - s * 0.3, y), s * 0.6, s * 0.5, boxstyle="round,pad=0,rounding_size=0.03",
                                color=col, zorder=3))


def robot(ax, x, y, s=0.13, col=LLM):
    """Robot icon centred at x, standing on y; s = height."""
    ax.add_patch(FancyBboxPatch((x - s * 0.38, y), s * 0.76, s * 0.62, boxstyle="round,pad=0,rounding_size=0.025",
                                facecolor=col, edgecolor=INK, lw=0.4, zorder=3))
    for dx in (-0.16, 0.16):
        ax.add_patch(Circle((x + dx * s, y + s * 0.36), s * 0.08, color="white", zorder=4))
    ax.plot([x, x], [y + s * 0.62, y + s * 0.85], color=INK, lw=0.5, zorder=3)
    ax.add_patch(Circle((x, y + s * 0.9), s * 0.06, color=INK, zorder=4))


def tint(col, a=0.22):
    return tuple(a * c + (1 - a) for c in to_rgb(col))


def box(ax, x, y, w, h, text, fs=6.0, col=None):
    """Rounded box; col = a retriever colour gives a light tint with a full-colour edge, as in the charts."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor=tint(col) if col else LIGHT, edgecolor=col or INK2,
                                lw=1.1 if col else 0.7, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, zorder=5,
            linespacing=1.15)


def arrow(ax, a, b, col=INK2, lw=0.9, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_length=0.28,head_width=0.16", mutation_scale=10,
                                 color=col, lw=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=1,
                                 shrinkA=0, shrinkB=0))


def grid(ax, x, y, kinds, cols, w=0.13, h=0.17, gx=0.035, gy=0.04):
    """Documents in a grid; (x, y) is the lower-left of the bottom row."""
    rows = (len(kinds) + cols - 1) // cols
    for i, k in enumerate(kinds):
        r, c = divmod(i, cols)
        doc(ax, x + c * (w + gx), y + (rows - 1 - r) * (h + gy), w, h, k)
    return cols * (w + gx) - gx, rows * (h + gy) - gy


def teaser():
    W, H = 3.33, 2.45
    fig, ax = canvas(W, H)
    # ---- (a) before ----
    top = 1.36
    ax.text(0.02, H - 0.04, "(a) Before: a human-written corpus", fontsize=6.8, fontweight="bold", va="top")
    yb = top + 0.25  # baseline of icons
    for i in range(2):
        person(ax, 0.13 + i * 0.16, yb, s=0.2)
    ax.text(0.21, yb - 0.06, "human\nauthors", ha="center", va="top", fontsize=6.0, color=INK2)
    arrow(ax, (0.37, yb + 0.1), (0.5, yb + 0.1))
    gw, gh = grid(ax, 0.53, yb - 0.08, ["H"] * 6, cols=3)
    ax.text(0.53 + gw / 2, yb - 0.08 + gh + 0.05, "web corpus", ha="center", fontsize=6.0)
    arrow(ax, (1.13, yb + 0.1), (1.27, yb + 0.1))
    robot(ax, 1.42, yb, s=0.26)
    ax.text(1.42, yb - 0.06, "LLM writes\nqueries", ha="center", va="top", fontsize=6.0, color=INK2)
    arrow(ax, (1.58, yb + 0.1), (1.72, yb + 0.1))
    box(ax, 1.75, yb - 0.1, 0.62, 0.4, "train\nretriever")
    arrow(ax, (2.4, yb + 0.1), (2.5, yb + 0.1))
    for j in range(3):
        doc(ax, 2.54, yb + 0.33 - j * 0.23, 0.13, 0.17, "H")
    ax.text(2.71, yb + 0.1, "ranking of\nhuman pages", fontsize=6.0, color=INK2, va="center")
    ax.plot([0.02, W - 0.02], [top + 0.02, top + 0.02], color="#d8d7d2", lw=0.6)
    # ---- (b) now ----
    ax.text(0.02, top - 0.04, "(b) Now: LLM-written pages enter the corpus", fontsize=6.8, fontweight="bold", va="top")
    yb = 0.7
    person(ax, 0.1, yb, s=0.2)
    robot(ax, 0.3, yb, s=0.22)
    ax.text(0.23, yb - 0.06, "humans\nand LLMs", ha="center", va="top", fontsize=6.0, color=INK2)
    arrow(ax, (0.43, yb + 0.1), (0.5, yb + 0.1))
    gw, gh = grid(ax, 0.53, yb - 0.08, ["H", "L", "H", "L", "H", "L"], cols=3)
    ax.text(0.53 + gw / 2, yb - 0.08 + gh + 0.05, "share p LLM-written", ha="center", fontsize=6.0)
    arrow(ax, (1.13, yb + 0.1), (1.27, yb + 0.1))
    robot(ax, 1.42, yb, s=0.26)
    ax.text(1.42, yb - 0.06, "same\npipeline", ha="center", va="top", fontsize=6.0, color=INK2)
    # fork to two retrievers
    ax.plot([1.58, 1.66], [yb + 0.1, yb + 0.1], color=INK2, lw=0.9)
    ax.plot([1.66, 1.66], [yb - 0.2, yb + 0.4], color=INK2, lw=0.9)
    arrow(ax, (1.66, yb + 0.4), (1.75, yb + 0.4))
    arrow(ax, (1.66, yb - 0.2), (1.75, yb - 0.2))
    box(ax, 1.75, yb + 0.28, 0.66, 0.24, "Contriever", fs=6.2, col=COLOR["contriever"])
    box(ax, 1.75, yb - 0.32, 0.66, 0.24, "E5-unsup", fs=6.2, col=COLOR["e5unsup"])
    arrow(ax, (2.44, yb + 0.4), (2.56, yb + 0.4))
    arrow(ax, (2.44, yb - 0.2), (2.56, yb - 0.2))
    doc(ax, 2.6, yb + 0.315, 0.13, 0.17, "L")
    doc(ax, 2.6, yb - 0.285, 0.13, 0.17, "H")
    ax.text(2.78, yb + 0.4, "LLM text\nmoves up", fontsize=6.0, va="center")
    ax.text(2.78, yb - 0.2, "human text\nmoves up", fontsize=6.0, va="center")
    ax.text(2.1, yb + 0.1, "nDCG nearly\nunchanged", fontsize=6.0, ha="center", va="center", fontstyle="italic")
    # feedback loop we do not simulate
    arrow(ax, (2.66, yb - 0.34), (0.2, yb - 0.3), col=GREY, lw=0.7, ls=(0, (3, 2)), rad=-0.12)
    ax.text(W / 2, 0.02, "visibility shapes what gets written next (not simulated here)", fontsize=6.0, color=GREY,
            ha="center", va="bottom")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_teaser.{ext}"), dpi=300)
    plt.close(fig)


def design():
    W, H = 3.33, 2.12
    fig, ax = canvas(W, H)
    # 1. nested pools across p
    ax.text(0.02, H - 0.03, "1. Same documents at every LLM share p. Only versions change.", fontsize=6.1,
            fontweight="bold", va="top")
    order = [3, 0, 5, 1, 4, 2]  # flip order of the six documents (nested across shares)
    shares = [0, 0.25, 0.5, 0.75, 1.0]
    y0 = 1.47
    for k, p in enumerate(shares):
        x0 = 0.06 + k * 0.66
        n_l = round(p * 6)
        kinds = ["L" if order.index(i) < n_l else "H" for i in range(6)]
        gw, _ = grid(ax, x0, y0, kinds, cols=3, w=0.11, h=0.14, gx=0.03, gy=0.03)
        ax.text(x0 + gw / 2, y0 - 0.05, "p = " + ("0", ".25", ".5", ".75", "1")[k], ha="center", va="top",
                fontsize=6.0)
        if k < 4:
            arrow(ax, (x0 + gw + 0.04, y0 + 0.155), (x0 + 0.62, y0 + 0.155), col=GREY, lw=0.7)
    # 2. pipeline
    ax.text(0.02, 1.23, "2. Pipeline, run for each share p and each seed", fontsize=6.1, fontweight="bold",
            va="top")
    steps = ["LLM writes one\nquery per doc", "optional filter,\nequal size", "train the\nretriever",
             "score both\nversions"]
    bw, gap = 0.68, 0.15
    for i, t in enumerate(steps):
        x = 0.03 + i * (bw + gap)
        box(ax, x, 0.76, bw, 0.32, t, fs=6.0)
        if i < 3:
            arrow(ax, (x + bw + 0.01, 0.92), (x + bw + gap - 0.01, 0.92))
    # 3. exposure groups
    ax.text(0.02, 0.6, "3. Test pairs by training exposure, for the model trained at p = .5", fontsize=6.1,
            fontweight="bold", va="top")
    groups = [("H", HUM, "seen as\nhuman"), ("L", LLM, "seen as\nLLM"), (None, UNSEEN, "unseen")]
    for i, (kd, col, lab) in enumerate(groups):
        x0 = 0.06 + i * 0.62
        doc(ax, x0, 0.12, 0.15, 0.2, kd)
        ax.text(x0 + 0.2, 0.22, lab, fontsize=6.0, va="center")
    ax.text(1.9, 0.35, "exposure $C^*$ = seen as H minus\nseen as L, minus a placebo", fontsize=6.0, va="center")
    ax.text(1.9, 0.09, "shift $\\Delta$ = unseen pairs,\np = 1 minus p = 0", fontsize=6.0, va="center")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_design.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    teaser()
    design()
    print("wrote fig_teaser, fig_design")
