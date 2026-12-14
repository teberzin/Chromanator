"""Render the README validation figure (light and dark variants).

Reads docs/validation/mit1003/saliency_validation_summary.csv, so the figure
always shows the numbers in docs/validation.md.

    python scripts/make_readme_figures.py
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY = os.path.join(ROOT, "docs", "validation", "mit1003", "saliency_validation_summary.csv")
OUT = os.path.join(ROOT, "docs", "images")

# map key in the summary -> label; one order in both panels
MAPS = [("unisal", "UNISAL (default)"), ("baseline_center_prior", "Centre prior"),
        ("u2net", "U²Net"), ("spectral_residual", "Spectral residual"),
        ("baseline_uniform", "No weighting")]
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", axis="#c2c2c2",
                  grid="#e7e7e7", accent="#257de0", other="#949494"),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", axis="#474747",
                 grid="#303030", accent="#338ced", other="#6b6b6b"),
}


def _value(summary, key, metric):
    row = summary[summary["map"] == key].iloc[0]
    if key == "baseline_uniform" and metric == "AUC_Judd":
        return 0.5, 0.5, 0.5
    return row[metric], row[f"{metric}_ci_lo"], row[f"{metric}_ci_hi"]


def _bar(ax, y, value, height, color, px_per_unit_x, px_per_unit_y):
    """Bar with a square baseline and a 4 px rounded data end."""
    r_x = 4 / px_per_unit_x
    ax.add_patch(FancyBboxPatch((0, y - height / 2), value, height, linewidth=0,
                                boxstyle=f"round,pad=0,rounding_size={r_x}",
                                mutation_aspect=px_per_unit_x / px_per_unit_y,
                                facecolor=color))
    ax.add_patch(Rectangle((0, y - height / 2), min(value, 2 * r_x), height,
                           linewidth=0, facecolor=color))


def render(theme):
    t = THEMES[theme]
    summary = pd.read_csv(SUMMARY, encoding="utf-8-sig")
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10})
    dpi = 200
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.9), dpi=dpi, facecolor=t["surface"])
    panels = [
        ("AUC_Judd", "Predicts where people look", "AUC-Judd, higher is better (chance 0.50)", (0, 1.0), "{:.3f}"),
        ("dE00_mean_colour", "Recovers the colour they looked at",
         "ΔE00 from gaze-weighted colour, lower is better", (0, 13.5), "{:.1f}"),
    ]
    n = len(MAPS)
    for ax, (metric, title, sub, xlim, fmt) in zip(axes, panels):
        ax.set_facecolor(t["surface"])
        ax.set_xlim(*xlim)
        ax.set_ylim(n - 0.4, -0.6)
        fig.canvas.draw()
        bbox = ax.get_window_extent()
        ppx = bbox.width / (xlim[1] - xlim[0])
        ppy = bbox.height / n
        height = min(0.62, 22 / ppy)                     # <= 24 px thick, with air
        for i, (key, _label) in enumerate(MAPS):
            v, lo, hi = _value(summary, key, metric)
            color = t["accent"] if key == "unisal" else t["other"]
            _bar(ax, i, v, height, color, ppx, ppy)
            if hi > lo:                                  # 95% CI
                ax.plot([lo, hi], [i, i], color=t["ink"], linewidth=1, alpha=0.55,
                        solid_capstyle="butt")
            weight = "bold" if key == "unisal" else "normal"
            ax.text(max(v, hi) + (xlim[1] - xlim[0]) * 0.015, i, fmt.format(v),
                    va="center", ha="left", color=t["ink"], fontsize=9.5, fontweight=weight)
        ax.set_yticks(range(n))
        ax.set_yticklabels([label for _, label in MAPS], color=t["ink"])
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.tick_params(axis="y", length=0, pad=6)
        ax.tick_params(axis="x", colors=t["ink2"], labelsize=8.5, length=0)
        ax.grid(axis="x", color=t["grid"], linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(t["axis"])
        ax.set_title(title, loc="left", color=t["ink"], fontsize=11.5, fontweight="bold", pad=18)
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=t["ink2"], fontsize=8.5, va="bottom")
    fig.text(0.01, 0.015, "MIT1003 eye-tracking benchmark, 1003 images; lines show 95% bootstrap CIs. "
             "Details: docs/validation.md", color=t["ink2"], fontsize=8)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.78, bottom=0.17, wspace=0.62)
    path = os.path.join(OUT, f"validation_{theme}.png")
    fig.savefig(path, dpi=dpi, facecolor=t["surface"])
    plt.close(fig)
    return path


if __name__ == "__main__":
    for theme in THEMES:
        print("written:", render(theme))
