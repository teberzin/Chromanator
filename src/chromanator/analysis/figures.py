import os


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import matplotlib.colors as mcolors

from chromanator.analysis.stats import (
    compare_groups, holm_bonferroni, interpret_g, power_note, apa_sentence,
    title_means, DEFAULT_TITLE_WEIGHTING,
)
from chromanator.core.color_metrics import (
    hue_family_lab, is_warm_lab, palette_lab_columns, ACHROMATIC_CHROMA, lab_to_rgb,
)
from chromanator.analysis.aggregate import load_master, measurement_mismatches

# Shared house style (analysis/plot_style.py): print-sized, colour-blind-safe
# group colours, recessive grid, editable SVG/PDF text.
from chromanator.analysis import plot_style as ps
ps.apply()
CINEMATIC_PALETTE = list(ps.GROUP_COLORS)

# --- HELPER: Dual Save (PNG + SVG) ---
def save_figure(fig, base_path):
    fig.savefig(base_path + ".png", dpi=300, bbox_inches='tight')
    fig.savefig(base_path + ".svg", bbox_inches='tight')
    plt.close(fig)

# Hue families and warm/cool use the CIELAB hue angle and an explicit
# "Achromatic" class, so grey, black and white palette colours are not
# counted as "Red" or "warm" (as HSV hue = 0 would).
FAMILIES = ["Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Purple", "Magenta",
            "Achromatic"]
def _family_colors():
    """Each family is drawn in the CIELAB colour at the centre of its own hue
    arc (C*=55, with a typical lightness per family), so a bar's colour is the hue it counts, not an
    arbitrary named swatch."""
    from chromanator.core.color_metrics import _FAMILY_EDGES
    from matplotlib.colors import to_hex
    out, prev = {}, _FAMILY_EDGES[-2][0] - 360.0  # Red wraps through 0 deg
    for edge, name in _FAMILY_EDGES[:-1]:
        mid = np.radians((prev + edge) / 2.0)
        L = {"Yellow": 84.0, "Orange": 70.0, "Green": 62.0}.get(name, 58.0)
        lab = np.array([[L, 55 * np.cos(mid), 55 * np.sin(mid)]], np.float32)
        out[name] = to_hex(lab_to_rgb(lab)[0] / 255.0)
        prev = edge
    out["Achromatic"] = "#9a9a9a"
    return out


FAMILY_COLORS = _family_colors()


def palette_families(pal_df):
    L, a, b = palette_lab_columns(pal_df)
    return [hue_family_lab(l_, a_, b_) for l_, a_, b_ in zip(L, a, b)]


def palette_hue_chroma(pal_df):
    """(h_ab degrees, C*) per palette colour, for hue-chroma scatter plots."""
    L, a, b = palette_lab_columns(pal_df)
    return np.degrees(np.arctan2(b, a)) % 360.0, np.hypot(a, b)

# --- CORPUS FIGURES ---

def create_color_signature_map(pal_df, output_path, title="Global Color Signature Map"):
    """Hue-chroma bubble map (CIELAB h_ab vs C*)."""
    # Sort by weight so largest circles are in background
    pal_df = pal_df.sort_values(by="weight", ascending=False)

    rgb = pal_df[["R", "G", "B"]].values / 255.0
    h, s = palette_hue_chroma(pal_df)
    weights = pal_df["weight"].values
    
    fig, ax = plt.subplots(figsize=(7.2, 5.04))
    ax.set_facecolor("#ffffff")
    
    sizes = weights * 2500 
    ax.scatter(h, s, s=sizes, c=rgb, alpha=0.6, edgecolors='white', linewidths=0.3, zorder=2)
    
    ax.axhspan(0, ACHROMATIC_CHROMA, color="#95A5A6", alpha=0.12, zorder=0)
    ax.text(3, ACHROMATIC_CHROMA * 0.5, "achromatic (hue undefined)", fontsize=8,
            va="center", color="#555555")
    ax.set_xlim(0, 360)
    ax.set_ylim(0, max(60.0, float(np.nanmax(s)) * 1.05 if len(s) else 60.0))
    ax.set_xlabel("CIELAB hue angle $h_{ab}$ (0-360°)", fontsize=8.5)
    ax.set_ylabel("Chroma $C^*$", fontsize=8.5)
    ax.set_title(title, pad=6)
    ax.grid(True, linestyle='--', alpha=0.4, zorder=1)
    
    save_figure(fig, output_path)

def create_dominant_palette_strip(pal_df, output_path, title="Dominant Palette Summary"):
    """Annotated proportional strip with Hex codes."""
    df = pal_df.copy()
    df["R_round"] = (df["R"] // 8) * 8 # Slightly finer rounding
    df["G_round"] = (df["G"] // 8) * 8
    df["B_round"] = (df["B"] // 8) * 8
    
    agg = df.groupby(["R_round", "G_round", "B_round"]).agg({
        "weight": "sum", "R": "mean", "G": "mean", "B": "mean"
    }).reset_index()
    
    agg = agg.sort_values("weight", ascending=False).head(12)
    total_w = agg["weight"].sum()
    agg["norm_w"] = agg["weight"] / total_w
    
    fig, ax = plt.subplots(figsize=(7.2, 1.8))
    curr_x = 0
    for i, row in agg.iterrows():
        color = (row["R"]/255, row["G"]/255, row["B"]/255)
        width = row["norm_w"]
        hex_c = mcolors.to_hex(color).upper()
        
        ax.add_patch(plt.Rectangle((curr_x, 0), width, 1, color=color))
        # Add Hex label if block is wide enough
        if width > 0.05:
            # Contrast color for text
            lum = 0.2126*row["R"] + 0.7152*row["G"] + 0.0722*row["B"]
            t_color = "white" if lum < 128 else "black"
            ax.text(curr_x + width/2, 0.5, hex_c, color=t_color, 
                    ha='center', va='center', rotation=90, fontsize=9, fontweight='bold')
        curr_x += width
        
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title(title, pad=6)
    save_figure(fig, output_path)

def create_saliency_comparison_chart(pal_df, output_path, title="Saliency vs Spatial Dominance"):
    """Grouped bar chart for hue families comparing weights."""
    pal_df["family"] = palette_families(pal_df)
    families = FAMILIES
    
    # We use 'weight' (saliency) and 'pixel_weight' (spatial)
    # If pixel_weight doesn't exist (old data), we'll use uniform as fallback
    if "pixel_weight" not in pal_df.columns:
        pal_df["pixel_weight"] = 1.0 / len(pal_df)
        
    agg_sal = pal_df.groupby("family")["weight"].sum().reindex(families).fillna(0)
    agg_pix = pal_df.groupby("family")["pixel_weight"].sum().reindex(families).fillna(0)
    
    # Normalize for comparison
    agg_sal /= agg_sal.sum()
    agg_pix /= agg_pix.sum()
    
    fig, ax = plt.subplots(figsize=(7.2, 4.32))
    x = np.arange(len(families))
    width = 0.35
    
    ax.bar(x - width/2, agg_pix, width, label='Spatial Frequency (Pixels)', color="#CCCCCC", alpha=0.8)
    
    # Saliency bars use family colors
    sal_colors = [mcolors.to_rgba(FAMILY_COLORS[f], 0.9) for f in families]
    ax.bar(x + width/2, agg_sal, width, label='Visual Importance (Saliency)', color=sal_colors, edgecolor="#555555")
    
    ax.set_xticks(x)
    ax.set_xticklabels(families)
    ax.set_title(title, pad=6)
    ax.set_ylabel("Normalized Aggregate Weight")
    ax.legend(frameon=False)
    
    save_figure(fig, output_path)

def create_warm_cool_chart(pal_df, output_path, title="Warm vs Cool Distribution"):
    L, a, b = palette_lab_columns(pal_df)
    warm = [is_warm_lab(a_, b_) for a_, b_ in zip(a, b)]
    pal_df["is_neutral"] = [w is None for w in warm]
    pal_df["is_warm"] = [bool(w) for w in warm]
    
    warm_w = pal_df[pal_df["is_warm"] & ~pal_df["is_neutral"]]["weight"].sum()
    cool_w = pal_df[~pal_df["is_warm"] & ~pal_df["is_neutral"]]["weight"].sum()
    neut_w = pal_df[pal_df["is_neutral"]]["weight"].sum()
    
    total = warm_w + cool_w + neut_w + 1e-6
    
    fig, ax = plt.subplots(figsize=(7.2, 2.16))
    ax.barh([0], [warm_w/total], color="#E74C3C", label="Warm Highlights")
    ax.barh([0], [cool_w/total], left=[warm_w/total], color="#3498DB", label="Cool Ambience")
    ax.barh([0], [neut_w/total], left=[(warm_w+cool_w)/total], color="#BDC3C7", label="Neutral Tones")
    
    # Add percentage labels
    for x_pos, val, lab in zip([warm_w/(2*total), (warm_w+cool_w/2)/total, (warm_w+cool_w+neut_w/2)/total], 
                               [warm_w/total, cool_w/total, neut_w/total], ["Warm", "Cool", "Neut"]):
        if val > 0.05:
            ax.text(x_pos, 0, f"{val:.0%}", ha='center', va='center', color='white', fontweight='bold')

    ax.set_yticks([])
    ax.set_xlim(0, 1)
    ax.set_title(title, pad=6)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.4), ncol=3, frameon=False)
    save_figure(fig, output_path)

def create_scene_heatmap(pal_df, output_path, title="Scene Chromatic Identity Matrix"):
    pal_df["family"] = palette_families(pal_df)

    pivot = pal_df.pivot_table(index="scene", columns="family", values="weight", aggfunc="sum").fillna(0)
    families = FAMILIES
    for f in families:
        if f not in pivot.columns:
            pivot[f] = 0
    pivot = pivot[families]
    
    if len(pivot) > 60:
        pivot = pivot.iloc[np.linspace(0, len(pivot)-1, 60, dtype=int)]
        
    fig, ax = plt.subplots(figsize=(7.2, 8.64))
    sns.heatmap(pivot, cmap=ps.sequential(), ax=ax, cbar_kws={'label': 'Saliency Weighted Presence'})
    ax.set_title(title, pad=6)
    ax.set_ylabel("Scene Timeline (Sampled)")
    ax.set_xlabel("Hue Category")
    save_figure(fig, output_path)

def create_regime_map(scenes_df, output_path, title="Luminance and Chroma Visual Regimes"):
    """Enhanced scatter with quadrant backgrounds.

    Chroma midline is 30 (matching the narrative bins: <10 desaturated,
    <30 muted, <50 moderate, >=50 vivid); typical filmic C* lives in 0-60.
    """
    C_MID, C_MAX = 30, 80
    fig, ax = plt.subplots(figsize=(7.2, 7.2))

    # Quadrant Backgrounds
    ax.add_patch(plt.Rectangle((0, C_MID), 50, C_MAX - C_MID, color="#E74C3C", alpha=0.05)) # Dark/Vivid
    ax.add_patch(plt.Rectangle((50, C_MID), 50, C_MAX - C_MID, color="#F1C40F", alpha=0.05)) # Bright/Vivid
    ax.add_patch(plt.Rectangle((0, 0), 50, C_MID, color="#2C3E50", alpha=0.05))   # Dark/Muted
    ax.add_patch(plt.Rectangle((50, 0), 50, C_MID, color="#ECF0F1", alpha=0.05))  # Bright/Muted

    ax.scatter(scenes_df["avg_L"], scenes_df["avg_C"], alpha=0.6, color="#2C3E50", edgecolors='white', linewidth=0.5)

    ax.axhline(C_MID, color='black', alpha=0.2, linestyle='--')
    ax.axvline(50, color='black', alpha=0.2, linestyle='--')

    ax.text(2, C_MAX - 2, "Low-Key / Vivid", alpha=0.6, fontweight='bold', va='top')
    ax.text(98, C_MAX - 2, "High-Key / Vivid", alpha=0.6, fontweight='bold', ha='right', va='top')
    ax.text(2, 2, "Low-Key / Muted", alpha=0.6, fontweight='bold', va='bottom')
    ax.text(98, 2, "High-Key / Muted", alpha=0.6, fontweight='bold', ha='right', va='bottom')

    ax.set_xlim(0, 100)
    ax.set_ylim(0, C_MAX)
    ax.set_xlabel("Average Luminance ($L^*$ CIE)", fontsize=8.5)
    ax.set_ylabel("Average Chroma ($C^*$ CIE)", fontsize=8.5)
    ax.set_title(title, pad=6)
    save_figure(fig, output_path)

def create_cross_media_comparison(pal_a, pal_b, output_path, title="Cross-Media Color Space Comparison"):
    """High-quality comparison overlay."""
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.set_facecolor("#ffffff")
    
    # Sort datasets to draw largest points in the back
    pal_a = pal_a.sort_values(by="weight", ascending=False)
    pal_b = pal_b.sort_values(by="weight", ascending=False)
    
    # Dataset A (Game - Circles)
    rgb_a = pal_a[["R", "G", "B"]].values / 255.0
    h_a, c_a = palette_hue_chroma(pal_a)
    ax.scatter(h_a, c_a, s=pal_a["weight"].values*3000,
               c=rgb_a, alpha=0.35, edgecolors='white', linewidths=0.2, marker='o', label="Game Dataset")

    # Dataset B (Film - Hollow Circles)
    rgb_b = pal_b[["R", "G", "B"]].values / 255.0
    h_b, c_b = palette_hue_chroma(pal_b)
    ax.scatter(h_b, c_b, s=pal_b["weight"].values*3000,
               facecolors='none', edgecolors=rgb_b, alpha=0.5, marker='o', linewidths=0.8, label="Film Dataset")

    ax.axhspan(0, ACHROMATIC_CHROMA, color="#95A5A6", alpha=0.12, zorder=0)
    ax.set_xlim(0, 360)
    ax.set_ylim(0, max(60.0, float(np.nanmax(np.concatenate([c_a, c_b]))) * 1.05))
    ax.set_xlabel("CIELAB hue angle $h_{ab}$ (0-360°)")
    ax.set_ylabel("Chroma $C^*$")
    ax.set_title(title, pad=6)
    
    # Create legend and explicitly set standard sizes for the markers inside
    leg = ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True, facecolor='white', framealpha=0.9, edgecolor='#cccccc')
    try:
        # For newer matplotlib versions
        for handle in leg.legend_handles:
            handle.set_sizes([80])
    except AttributeError:
        # Fallback for older versions
        for handle in leg.legendHandles:
            handle.set_sizes([80])
            
    save_figure(fig, output_path)

def generate_corpus_figures(analysis_dir, second_dir=None):
    """Main entry point for generating all figures of one analysed dataset."""
    data_dir = os.path.join(analysis_dir, "Data")
    # Find CSVs in Data/ or Data/tables/
    pal_path = os.path.join(data_dir, "palettes.csv")
    if not os.path.exists(pal_path):
        pal_path = os.path.join(data_dir, "tables", "palettes.csv")
        
    scenes_path = os.path.join(data_dir, "scenes.csv")
    if not os.path.exists(scenes_path):
        scenes_path = os.path.join(data_dir, "tables", "scenes.csv")
    
    vis_dir = os.path.join(analysis_dir, "Corpus_Visuals")
    if not os.path.exists(vis_dir):
        os.makedirs(vis_dir)
    
    v_name = os.path.basename(analysis_dir)
    clean_n = v_name.replace("_", " ").replace(".", " ")
    
    pal_df = None
    if os.path.exists(pal_path):
        print(f"Loading palettes from: {pal_path}")
        with open(pal_path, 'r', encoding='utf-8-sig') as f:
            first_l = f.readline()
        
        # Header detection
        cols = ["video", "scene", "idx", "R", "G", "B", "L", "a", "b", "weight"]
        # If we just updated engine, it has 11 columns
        if "pixel_weight" in first_l:
            pal_df = pd.read_csv(pal_path)
        else:
            temp_df = pd.read_csv(pal_path, header=None if "weight" not in first_l else 0)
            if temp_df.shape[1] == 10:
                temp_df.columns = cols
            elif temp_df.shape[1] == 11:
                temp_df.columns = cols + ["pixel_weight"]
            pal_df = temp_df

        create_color_signature_map(pal_df, os.path.join(vis_dir, "Color_Signature_Map"), f"{clean_n}: Chromatic Signature")
        create_dominant_palette_strip(pal_df, os.path.join(vis_dir, "Dominant_Palette_Strip"), f"Dominant Palette Summary: {clean_n}")
        create_saliency_comparison_chart(pal_df, os.path.join(vis_dir, "Saliency_Comparison"), f"Visual vs Spatial Dominance: {clean_n}")
        create_warm_cool_chart(pal_df, os.path.join(vis_dir, "Warm_Cool_Distribution"), f"Thermal Color Balance: {clean_n}")
        create_scene_heatmap(pal_df, os.path.join(vis_dir, "Scene_Hue_Heatmap"), f"Temporal Chromatic Evolution: {clean_n}")
        
    if os.path.exists(scenes_path):
        scenes_df = pd.read_csv(scenes_path)
        create_regime_map(scenes_df, os.path.join(vis_dir, "Luma_Chroma_Regime"), f"Luminance-Chroma Identity: {clean_n}")

    if second_dir and pal_df is not None:
        pal_path_b = os.path.join(second_dir, "Data", "palettes.csv")
        if not os.path.exists(pal_path_b):
            pal_path_b = os.path.join(second_dir, "Data", "tables", "palettes.csv")
            
        if os.path.exists(pal_path_b):
            with open(pal_path_b, 'r', encoding='utf-8-sig') as f:
                first_lb = f.readline()
            pal_df_b = pd.read_csv(pal_path_b, header=0 if "weight" in first_lb else None)
            if pal_df_b.shape[1] >= 10:
                 pal_df_b.columns = (cols + ["pixel_weight"])[:pal_df_b.shape[1]]
            
            clean_nb = os.path.basename(second_dir).replace("_", " ").replace(".", " ")
            create_cross_media_comparison(pal_df, pal_df_b, os.path.join(vis_dir, "Cross_Media_Comparison"), f"Cross-Media Signature Overlay: {clean_n} vs {clean_nb}")

    return f"Generated {len(os.listdir(vis_dir))} visualizations in {vis_dir}"

# --- LEGACY COMPARISON MODULE (Keeping for compatibility) ---
def plot_scene_distributions(df, group_col, base_path,
                             metrics=("avg_L", "avg_C", "achromatic_share",
                                      "figure_ground_dE00")):
    """Scene-level distributions, shown descriptively as box plus points.

    Scenes are not independent (they are nested in titles), so this figure
    carries no test statistics. It shows the raw spread behind the
    title-level comparison. Boxes are drawn as ink outlines so the group
    points stay readable; the n under each group is the number of scenes.
    """
    from chromanator.analysis.article import METRIC_LABELS
    metrics = [m for m in metrics if m in df.columns and df[m].notna().any()]
    if not metrics:
        return None
    groups = list(dict.fromkeys(df[group_col].dropna()))
    style = ps.group_style(groups)
    fig, axes = plt.subplots(1, len(metrics), figsize=(ps.COL2, 2.5), squeeze=False)
    rng = np.random.default_rng(1)
    for ax, m in zip(axes[0], metrics):
        ps.ygrid(ax)
        data = [df.loc[df[group_col] == g, m].dropna().values for g in groups]
        for gi, (g, vals) in enumerate(zip(groups, data)):
            color, marker = style[g]
            x = gi + rng.uniform(-0.18, 0.18, len(vals))
            ax.scatter(x, vals, s=7, marker=marker, color=color, alpha=0.45,
                       linewidths=0, zorder=2)
        ax.boxplot(data, positions=range(len(groups)), widths=0.5,
                   showfliers=False, patch_artist=False, zorder=3,
                   medianprops=dict(color=ps.INK, linewidth=1.4),
                   boxprops=dict(color=ps.INK, linewidth=0.8),
                   whiskerprops=dict(color=ps.INK, linewidth=0.8),
                   capprops=dict(color=ps.INK, linewidth=0.8))
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{g}\nn={len(v)}" for g, v in zip(groups, data)],
                           fontsize=6.5)
        ax.tick_params(axis="x", length=0)
        name, unit = METRIC_LABELS.get(m, (m, ""))
        ax.set_title(name, fontsize=7.5)
        if unit:
            ax.set_ylabel(unit, fontsize=7, color=ps.INK_2)
    fig.text(0.0, -0.02, "Scene level, descriptive only: scenes are nested in "
             "titles, so inference uses per-title means (see effect-size figure).",
             fontsize=6.5, color=ps.INK_2, ha="left", va="top")
    return ps.save(fig, base_path)


def load_from_folder(folder_path, label, study=None, corpus_path=None):
    """
    One group of a two-folder comparison. Goes through the same loading path
    as the master CSV (chromanator.analysis.aggregate.load_master), so the folder's
    corpus.csv metadata and the study filter apply.
    """
    df, note = load_master(folder_path, corpus_path=corpus_path, study=study,
                           group_label=label)
    print(f"Group '{label}': {df['video_name'].nunique() if not df.empty else 0} "
          f"title(s); {note}")
    return df

def compute_group_results(df, group_col, metric_cols, title_col="video_name",
                          weighting=DEFAULT_TITLE_WEIGHTING):
    """
    Per-title comparison for every metric, with Holm correction applied across
    the whole metric family. Returns (results_dict, g1, g2) or (None, ..) when
    the design cannot support a two-group comparison.
    """
    groups = list(df[group_col].dropna().unique())
    if len(groups) != 2 or title_col not in df.columns:
        return None, None, None
    g1, g2 = groups[0], groups[1]

    results = {}
    for metric in metric_cols:
        if metric not in df.columns:
            continue
        agg = title_means(df.dropna(subset=[metric]), [metric], title_col,
                          by=[group_col], weighting=weighting)
        d1 = agg[agg[group_col] == g1][metric].values
        d2 = agg[agg[group_col] == g2][metric].values
        results[metric] = compare_groups(d1, d2)

    testable = [m for m in results if results[m]["sufficient"]]
    if testable:
        adj = holm_bonferroni([results[m]["p_raw"] for m in testable])
        for m, a in zip(testable, adj):
            results[m].update(a)
    return results, g1, g2


def generate_narrative_analysis(df, group_col, metric_cols, output_path,
                                title_col="video_name"):
    """
    Two-level statistical report:

    1. SCENE LEVEL (descriptive only). Scenes within one title share art
       direction and are NOT independent observations; using them as such
       (pseudo-replication) makes p-values wildly overconfident, so no
       inferential test is run at this level.
    2. TITLE LEVEL (inferential). Each title is collapsed to its mean, giving
       independent observations. Shapiro-Wilk decides between Welch's t-test
       and Mann-Whitney U; effect size is Hedges' g with a 95% CI (bootstrap for n >= 10 titles,
       otherwise Hedges-Olkin), and
       p-values are Holm-corrected across the metric family.
    """
    results, g1, g2 = compute_group_results(df, group_col, metric_cols, title_col)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("CHROMANATOR NARRATIVE ANALYSIS\n==============================\n")
        f.write("Unit of analysis: scene (descriptive), title (inferential).\n")
        f.write("Scenes within a title are correlated, so significance tests\n")
        f.write("are computed on per-title means only.\n\n")

        if results:
            n1 = max((r["n_x"] for r in results.values()), default=0)
            n2 = max((r["n_y"] for r in results.values()), default=0)
            f.write(power_note(n1, n2) + "\n")
            n_test = sum(1 for r in results.values() if r["sufficient"])
            if n_test:
                f.write(f"Multiplicity: {n_test} metrics tested; p-values Holm-adjusted.\n")
            f.write("\n")

        for metric in metric_cols:
            if metric not in df.columns:
                continue
            f.write(f"ANALYSIS METRIC: {metric}\n" + "-"*30 + "\n")
            f.write("[Scene-level descriptives]\n")
            f.write(df.groupby(group_col)[metric].describe().round(2).to_string() + "\n\n")

            if not results or metric not in results:
                f.write("(Cannot aggregate per title — skipping inferential test "
                        "to avoid pseudo-replication.)\n\n")
                continue

            r = results[metric]
            f.write(f"[Title-level test] n({g1})={r['n_x']} titles, n({g2})={r['n_y']} titles\n")
            if not r["sufficient"]:
                f.write(r["note"] + "\n")
                if np.isfinite(r["g"]):
                    f.write(f"Effect size (Hedges' g, descriptive): {r['g']:.2f} "
                            f"({interpret_g(r['g'])})\n")
                f.write("\n")
                continue

            lo, hi = r["g_ci"]
            f.write(f"Test used: {r['test']} "
                    f"(Shapiro p: {r['shapiro_x']:.3f} / {r['shapiro_y']:.3f})\n")
            f.write(f"Statistic: {r['statistic']:.3f}   p_raw = {r['p_raw']:.5f}   "
                    f"p_Holm = {r['p_adjusted']:.5f} "
                    f"{'(significant)' if r['reject'] else '(n.s.)'}\n")
            f.write(f"Effect Size (Hedges' g): {r['g']:.2f} [95% CI {lo:.2f}, {hi:.2f}] "
                    f"({interpret_g(r['g'])})\n")
            f.write(f"Group means: {g1}={r['mean_x']:.2f}, {g2}={r['mean_y']:.2f}\n")
            f.write("APA: " + apa_sentence(metric, str(g1), str(g2), r) + "\n\n")

def visualize_corpus(csv_path, output_dir, folder_a=None, folder_b=None,
                          study=None, corpus_a=None, corpus_b=None):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    df = pd.DataFrame()
    if folder_a and folder_b:
        name_a, name_b = os.path.basename(os.path.normpath(folder_a)), os.path.basename(os.path.normpath(folder_b))
        df = pd.concat([load_from_folder(folder_a, name_a, study=study, corpus_path=corpus_a),
                        load_from_folder(folder_b, name_b, study=study, corpus_path=corpus_b)],
                       ignore_index=True)
    elif csv_path:
        df = pd.read_csv(csv_path)

    if df.empty:
        print("No data to analyze" + (f" for study '{study}'." if study else "."))
        return
    # Title column (needed for per-title inferential stats)
    title_col = next((c for c in ("video_name", "video", "image") if c in df.columns), None)
    if 'medium' not in df.columns:
        src = df[title_col] if title_col else pd.Series([""] * len(df))
        df['medium'] = src.apply(lambda x: 'Game' if 'game' in str(x).lower() else 'Movie')

    # Exclude flagged near-black scenes: a fade to black is not art direction,
    # and averaging it into a title drags its lightness toward zero.
    if 'low_signal' in df.columns:
        flagged = df['low_signal'].fillna(False).astype(bool)
        if flagged.any():
            print(f"Excluding {int(flagged.sum())} near-black/low-signal scene(s) "
                  f"from analysis ({100.0*flagged.mean():.1f}% of scenes).")
            df = df[~flagged]
        if df.empty:
            print("All scenes were flagged as low-signal — nothing to analyze.")
            return

    # Drop rows whose grouping is undeclared (corpus.csv is the source of truth);
    # analyzing them as a phantom group would corrupt the comparison.
    df['medium'] = df['medium'].fillna('Unknown').astype(str).str.strip()
    unknown = df[df['medium'].isin(['', 'Unknown', 'nan'])]
    if not unknown.empty:
        n_titles = unknown[title_col].nunique() if title_col else len(unknown)
        print(f"WARNING: {n_titles} title(s) have no declared 'medium' and are "
              f"excluded from the comparison. Fix with: chromanator corpus init")
        df = df[~df['medium'].isin(['', 'Unknown', 'nan'])]
    if df.empty:
        print("No rows with a declared medium — nothing to compare.")
        return

    # Comparability: groups measured with different settings cannot be
    # compared, because the difference could come from the instrument.
    comparability = measurement_mismatches(df, group_col="medium",
                                           title_col=title_col or "video_name")
    comp_path = os.path.join(output_dir, "comparability_check.txt")
    with open(comp_path, "w", encoding="utf-8") as f:
        f.write("MEASUREMENT COMPARABILITY CHECK\n"
                "===============================\n")
        if comparability:
            f.write("The titles below were NOT all measured with the same settings.\n"
                    "Re-analyze with identical measurement settings before\n"
                    "interpreting group differences (see chromanator/core/config.py,\n"
                    "MEASUREMENT_KEYS).\n\n")
            for w in comparability:
                f.write(f"- {w}\n")
        else:
            f.write("All titles share identical measurement settings.\n")
    for w in comparability:
        print(f"COMPARABILITY WARNING: {w}")

    numeric_cols = ["avg_L", "avg_C", "chromatic_diversity", "chroma_entropy",
                    "achromatic_share", "saliency_mean",
                    "figure_ground_dE00", "roi_surround_dE00",
                    # Temporal / pacing (how colour MOVES, not just what it is)
                    "mean_delta_e", "mean_color_velocity", "scenes_per_minute",
                    "cv_scene_duration", "luminance_autocorr", "chroma_autocorr",
                    # Scene stability (only meaningful when frames_per_scene > 1)
                    "avg_L_sd_within", "avg_C_sd_within"]
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    plot_scene_distributions(df, "medium",
                             os.path.join(output_dir, "Scene_Distributions"))

    generate_narrative_analysis(df, "medium", numeric_cols,
                                os.path.join(output_dir, "narrative_analysis.txt"),
                                title_col=title_col or "video_name")

    # Publication artifacts: LaTeX/Markdown tables, drafted Results prose,
    # effect-size forest plot, per-title small multiples, figure manifest.
    try:
        from chromanator.analysis.article import generate_article_outputs
        results, g1, g2 = compute_group_results(df, "medium", numeric_cols,
                                                title_col or "video_name")
        if results:
            generate_article_outputs(df, results, g1, g2, output_dir,
                                            group_col="medium",
                                            title_col=title_col or "video_name",
                                            comparability=comparability)
            print(f"Publication outputs written to {output_dir}: "
                  f"results_table.tex/.md/.csv/.html, results_draft.md, "
                  f"Effect_Size_Forest, Title_Small_Multiples, figures.csv")
    except Exception as e:
        print(f"WARNING: could not generate publication outputs: {e}")

if __name__ == "__main__":
    from chromanator.core.utils import enable_utf8_console
    enable_utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i")
    parser.add_argument("--folder_a", "-A")
    parser.add_argument("--folder_b", "-B")
    parser.add_argument("--output", "-o", default="Results")
    parser.add_argument("--study", "-s", default=None,
                        help="Two-folder mode: keep only titles tagged with this study "
                             "in each folder's corpus.csv")
    parser.add_argument("--corpus_a", default=None, help="corpus.csv for folder A "
                        "(default: <A>/corpus.csv)")
    parser.add_argument("--corpus_b", default=None, help="corpus.csv for folder B "
                        "(default: <B>/corpus.csv)")
    args = parser.parse_args()
    visualize_corpus(args.input, args.output, args.folder_a, args.folder_b,
                          study=args.study, corpus_a=args.corpus_a, corpus_b=args.corpus_b)
