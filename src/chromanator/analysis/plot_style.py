"""One visual system for every research figure.

Every chart module calls apply() once instead of setting its own seaborn
theme and rcParams. Figures are sized for print: COL1 is a single journal
column and COL2 a full page width, both in inches. Text is set at final
print size, so a figure placed at its native width needs no rescaling.

Rules:
  * Group identity uses colour and marker shape. A greyscale print or a
    colour-blind reader can still tell the groups apart.
  * Group colours are the first two slots of a palette validated for
    colour-vision deficiency: blue #257de0 and orange #f47230 (adjacent
    CVD dE 11.8).
  * Text is always ink or grey, never the series colour.
  * Grids are recessive (light, y only), top and right spines are removed,
    and there are no gradients or 3-D effects.
  * Publication figures carry no in-figure title. The caption lives in
    figures.csv and the drafted Results, so the two never disagree.
  * SVG keeps text as text (svg.fonttype = none) and PDF embeds TrueType
    (Type 42), so figures stay editable in Illustrator or Inkscape and pass
    journal font checks.
"""
from __future__ import annotations

import os

import matplotlib as mpl
import matplotlib.pyplot as plt

# Figure styles. Every style keeps the same rules (colour + marker for
# groups, recessive grids, no in-figure titles); they differ in palette,
# type size and surface. Choose with use(name) or the environment variable
# CHROMANATOR_FIG_STYLE. Categorical pairs were checked for colour-vision
# deficiency separation; "mono" is greyscale on purpose and relies on
# marker shape and fill.
STYLES = {
    "default": dict(
        label="Standard", seq="Blues", group=("#257de0", "#f47230"),
        ink="#191919", ink2="#5f5f5f", rule="#d4d4d4", grid="#ececec",
        surface="#ffffff", band="#f3f3f3",
        font=["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
        size=8.5, tick=7.5, lw=0.7),
    "okabe_ito": dict(
        label="Okabe-Ito", seq="Blues", group=("#0072B2", "#E69F00"),
        ink="#000000", ink2="#555555", rule="#cccccc", grid="#ebebeb",
        surface="#ffffff", band="#f2f2f2",
        font=["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
        size=8.5, tick=7.5, lw=0.7),
    "journal": dict(
        label="Journal (compact)", seq="Blues", group=("#2f5fb3", "#e64b35"),
        ink="#000000", ink2="#4d4d4d", rule="#bfbfbf", grid="#e6e6e6",
        surface="#ffffff", band="#f0f0f0",
        font=["Helvetica", "Arial", "DejaVu Sans", "Liberation Sans"],
        size=7.0, tick=6.5, lw=0.5),
    "mono": dict(
        label="Mono print", seq="Greys", group=("#1a1a1a", "#8a8a8a"),
        ink="#000000", ink2="#4d4d4d", rule="#bfbfbf", grid="#e6e6e6",
        surface="#ffffff", band="#efefef",
        font=["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
        size=8.5, tick=7.5, lw=0.7),
    "slides_dark": dict(
        label="Slides (dark)", seq="Blues_r", group=("#5f97f2", "#e5803a"),
        ink="#e8e6e1", ink2="#9b9ea5", rule="#3b4048", grid="#2a2e34",
        surface="#131417", band="#1f2227",
        font=["Segoe UI", "Arial", "DejaVu Sans", "Liberation Sans"],
        size=11.0, tick=9.5, lw=0.9),
}
DEFAULT_STYLE = "journal"
STYLE = os.environ.get("CHROMANATOR_FIG_STYLE", DEFAULT_STYLE)
if STYLE not in STYLES:
    STYLE = DEFAULT_STYLE


def _set_globals(name):
    global INK, INK_2, RULE, GRID, SURFACE, BAND, GROUP_COLORS, STYLE
    st = STYLES[name]
    STYLE = name
    INK, INK_2, RULE, GRID = st["ink"], st["ink2"], st["rule"], st["grid"]
    SURFACE, BAND = st["surface"], st["band"]
    GROUP_COLORS = tuple(st["group"])


_set_globals(STYLE)
GROUP_MARKERS = ("o", "s")

COL1 = 3.5
COL2 = 7.2

# Metric families. Figures are ordered and grouped by family, so readers
# find "the temporal results" in one place rather than scattered.
FAMILIES = [
    ("Colour", ["avg_L", "avg_C", "chromatic_diversity", "chroma_entropy",
                "achromatic_share"]),
    ("Attention", ["saliency_mean", "figure_ground_dE00", "roi_surround_dE00"]),
    ("Temporal", ["mean_delta_e", "mean_color_velocity", "scenes_per_minute",
                  "mean_scene_duration", "cv_scene_duration",
                  "luminance_autocorr", "chroma_autocorr"]),
    ("Stability", ["avg_L_sd_within", "avg_C_sd_within"]),
]


def family_of(metric: str) -> str:
    for fam, members in FAMILIES:
        if metric in members:
            return fam
    return "Other"


def order_metrics(metrics):
    """Sort metrics into family order, keeping unknown ones at the end."""
    rank = {}
    for fi, (_, members) in enumerate(FAMILIES):
        for mi, m in enumerate(members):
            rank[m] = (fi, mi)
    return sorted(metrics, key=lambda m: rank.get(m, (len(FAMILIES), 0)))


_APPLIED = False


def use(name: str) -> None:
    """Switch figure style for this process (call before plotting)."""
    if name not in STYLES:
        raise ValueError(f"Unknown figure style {name!r}; choose from {list(STYLES)}")
    _set_globals(name)
    apply(force=True)


def apply(force: bool = False) -> None:
    """Install the house style into matplotlib's global rcParams."""
    global _APPLIED
    if _APPLIED and not force:
        return
    st = STYLES[STYLE]
    sz, tk, lw = st["size"], st["tick"], st["lw"]
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": st["font"],
        "font.size": sz,
        "axes.titlesize": sz + 0.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 6,
        "axes.labelsize": sz,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.edgecolor": INK_2,
        "axes.linewidth": lw,
        "axes.facecolor": SURFACE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=list(GROUP_COLORS)),
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.labelsize": tk,
        "ytick.labelsize": tk,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": lw,
        "ytick.major.width": lw,
        "legend.frameon": False,
        "legend.fontsize": tk,
        "legend.handlelength": 1.4,
        "lines.linewidth": 1.4,
        "lines.markersize": 5,
        "patch.linewidth": 0.6,
        "figure.facecolor": SURFACE,
        "figure.dpi": 100,
        "figure.figsize": (COL2, 3.2),
        "figure.constrained_layout.use": True,
        "savefig.dpi": 300,
        "savefig.facecolor": SURFACE,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    _APPLIED = True


def group_style(groups):
    """Map group names to (colour, marker) in fixed order. Colour follows the
    group, not its rank, so a filtered run never repaints the survivors."""
    out = {}
    for i, g in enumerate(groups):
        out[g] = (GROUP_COLORS[i % len(GROUP_COLORS)],
                  GROUP_MARKERS[i % len(GROUP_MARKERS)])
    return out


def sequential():
    """Single-hue sequential colormap for magnitude (heatmaps): light to dark
    on white styles, dark to light on the dark slide style."""
    return STYLES[STYLE].get("seq", "Blues")


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.xaxis.grid(False)


def save(fig, base_path, formats=("png", "svg", "pdf")):
    """Write the figure in each format and close it. PNG is for previews and
    slides, SVG for editing, and PDF for LaTeX \\includegraphics."""
    os.makedirs(os.path.dirname(os.path.abspath(base_path)), exist_ok=True)
    for ext in formats:
        fig.savefig(f"{base_path}.{ext}")
    plt.close(fig)
    return base_path + ".png"
