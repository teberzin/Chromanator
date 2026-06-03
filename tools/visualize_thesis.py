import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import glob
from scipy import stats
import matplotlib.colors as mcolors

# --- 1. AESTHETIC & TYPOGRAPHIC OVERHAUL ---
# Custom Cinematic Palette (Dark Slate Blue & Pumpkin Orange)
CINEMATIC_PALETTE = ["#2C3E50", "#E67E22"]

# Apply a clean, modern Seaborn theme globally
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

# Typographic Hierarchy & Layout Enhancements
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica Neue', 'Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.constrained_layout.use'] = True
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.titlepad'] = 20
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['axes.labelcolor'] = '#333333'
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.4
plt.rcParams['grid.color'] = '#e0e0e0'
plt.rcParams['grid.linestyle'] = '--'

# --- HELPER: Dual Save (PNG + SVG) ---
def save_figure(fig, base_path):
    fig.savefig(base_path + ".png", dpi=300, bbox_inches='tight')
    fig.savefig(base_path + ".svg", bbox_inches='tight')
    plt.close(fig)

def get_hue_family(h_deg):
    if h_deg < 15 or h_deg >= 345: return "Red"
    if h_deg < 45: return "Orange"
    if h_deg < 75: return "Yellow"
    if h_deg < 165: return "Green"
    if h_deg < 195: return "Cyan"
    if h_deg < 255: return "Blue"
    if h_deg < 315: return "Purple"
    return "Magenta"

def is_warm(h_deg):
    return (h_deg < 90 or h_deg > 270)

# --- THESIS VISUALIZATIONS ---

def create_color_signature_map(pal_df, output_path, title="Global Color Signature Map"):
    """HSV Bubble Map."""
    # Sort by weight so largest circles are in background
    pal_df = pal_df.sort_values(by="weight", ascending=False)
    
    rgb = pal_df[["R", "G", "B"]].values / 255.0
    hsv = mcolors.rgb_to_hsv(rgb)
    h = hsv[:, 0] * 360
    s = hsv[:, 1]
    weights = pal_df["weight"].values
    
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_facecolor("#ffffff")
    
    sizes = weights * 2500 
    ax.scatter(h, s, s=sizes, c=rgb, alpha=0.6, edgecolors='white', linewidths=0.3, zorder=2)
    
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Hue (0-360°)", fontsize=11)
    ax.set_ylabel("Saturation (0-1.0)", fontsize=11)
    ax.set_title(title, pad=20)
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
    
    fig, ax = plt.subplots(figsize=(12, 3))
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
        
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title(title, pad=15)
    save_figure(fig, output_path)

def create_saliency_comparison_chart(pal_df, output_path, title="Saliency vs Spatial Dominance"):
    """Grouped bar chart for hue families comparing weights."""
    rgb = pal_df[["R", "G", "B"]].values / 255.0
    hsv = mcolors.rgb_to_hsv(rgb)
    h_deg = hsv[:, 0] * 360
    pal_df["family"] = [get_hue_family(hd) for hd in h_deg]
    
    families = ["Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Purple", "Magenta"]
    
    # We use 'weight' (saliency) and 'pixel_weight' (spatial)
    # If pixel_weight doesn't exist (old data), we'll use uniform as fallback
    if "pixel_weight" not in pal_df.columns:
        pal_df["pixel_weight"] = 1.0 / len(pal_df)
        
    agg_sal = pal_df.groupby("family")["weight"].sum().reindex(families).fillna(0)
    agg_pix = pal_df.groupby("family")["pixel_weight"].sum().reindex(families).fillna(0)
    
    # Normalize for comparison
    agg_sal /= agg_sal.sum()
    agg_pix /= agg_pix.sum()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(families))
    width = 0.35
    
    ax.bar(x - width/2, agg_pix, width, label='Spatial Frequency (Pixels)', color="#CCCCCC", alpha=0.8)
    
    # Saliency bars use family colors
    sal_colors = [mcolors.to_rgba(f.lower() if f != "Magenta" else "magenta", 0.9) for f in families]
    ax.bar(x + width/2, agg_sal, width, label='Visual Importance (Saliency)', color=sal_colors, edgecolor="#555555")
    
    ax.set_xticks(x); ax.set_xticklabels(families)
    ax.set_title(title, pad=20)
    ax.set_ylabel("Normalized Aggregate Weight")
    ax.legend(frameon=False)
    
    save_figure(fig, output_path)

def create_warm_cool_chart(pal_df, output_path, title="Warm vs Cool Distribution"):
    rgb = pal_df[["R", "G", "B"]].values / 255.0
    hsv = mcolors.rgb_to_hsv(rgb)
    h_deg = hsv[:, 0] * 360
    s_val = hsv[:, 1]
    
    pal_df["is_warm"] = [is_warm(hd) for hd in h_deg]
    pal_df["is_neutral"] = s_val < 0.1
    
    warm_w = pal_df[pal_df["is_warm"] & ~pal_df["is_neutral"]]["weight"].sum()
    cool_w = pal_df[~pal_df["is_warm"] & ~pal_df["is_neutral"]]["weight"].sum()
    neut_w = pal_df[pal_df["is_neutral"]]["weight"].sum()
    
    total = warm_w + cool_w + neut_w + 1e-6
    
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.barh([0], [warm_w/total], color="#E74C3C", label="Warm Highlights")
    ax.barh([0], [cool_w/total], left=[warm_w/total], color="#3498DB", label="Cool Ambience")
    ax.barh([0], [neut_w/total], left=[(warm_w+cool_w)/total], color="#BDC3C7", label="Neutral Tones")
    
    # Add percentage labels
    for x_pos, val, lab in zip([warm_w/(2*total), (warm_w+cool_w/2)/total, (warm_w+cool_w+neut_w/2)/total], 
                               [warm_w/total, cool_w/total, neut_w/total], ["Warm", "Cool", "Neut"]):
        if val > 0.05:
            ax.text(x_pos, 0, f"{val:.0%}", ha='center', va='center', color='white', fontweight='bold')

    ax.set_yticks([]); ax.set_xlim(0, 1)
    ax.set_title(title, pad=20)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.4), ncol=3, frameon=False)
    save_figure(fig, output_path)

def create_scene_heatmap(pal_df, output_path, title="Scene Chromatic Identity Matrix"):
    rgb = pal_df[["R", "G", "B"]].values / 255.0
    hsv = mcolors.rgb_to_hsv(rgb)
    h_deg = hsv[:, 0] * 360
    pal_df["family"] = [get_hue_family(hd) for hd in h_deg]
    
    pivot = pal_df.pivot_table(index="scene", columns="family", values="weight", aggfunc="sum").fillna(0)
    families = ["Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Purple", "Magenta"]
    for f in families:
        if f not in pivot.columns: pivot[f] = 0
    pivot = pivot[families]
    
    if len(pivot) > 60:
        pivot = pivot.iloc[np.linspace(0, len(pivot)-1, 60, dtype=int)]
        
    fig, ax = plt.subplots(figsize=(10, 12))
    sns.heatmap(pivot, cmap="Purples", ax=ax, cbar_kws={'label': 'Saliency Weighted Presence'})
    ax.set_title(title, pad=20)
    ax.set_ylabel("Scene Timeline (Sampled)")
    ax.set_xlabel("Hue Category")
    save_figure(fig, output_path)

def create_regime_map(scenes_df, output_path, title="Luminance and Chroma Visual Regimes"):
    """Enhanced scatter with quadrant backgrounds."""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Quadrant Backgrounds
    ax.add_patch(plt.Rectangle((0, 50), 50, 50, color="#E74C3C", alpha=0.05)) # Dark/Vivid
    ax.add_patch(plt.Rectangle((50, 50), 50, 50, color="#F1C40F", alpha=0.05)) # Bright/Vivid
    ax.add_patch(plt.Rectangle((0, 0), 50, 50, color="#2C3E50", alpha=0.05))   # Dark/Muted
    ax.add_patch(plt.Rectangle((50, 0), 50, 50, color="#ECF0F1", alpha=0.05))  # Bright/Muted
    
    ax.scatter(scenes_df["avg_L"], scenes_df["avg_C"], alpha=0.6, color="#2C3E50", edgecolors='white', linewidth=0.5)
    
    ax.axhline(50, color='black', alpha=0.2, linestyle='--')
    ax.axvline(50, color='black', alpha=0.2, linestyle='--')
    
    ax.text(2, 97, "Low-Key / Vivid", alpha=0.6, fontweight='bold', va='top')
    ax.text(98, 97, "High-Key / Vivid", alpha=0.6, fontweight='bold', ha='right', va='top')
    ax.text(2, 2, "Low-Key / Muted", alpha=0.6, fontweight='bold', va='bottom')
    ax.text(98, 2, "High-Key / Muted", alpha=0.6, fontweight='bold', ha='right', va='bottom')
    
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("Average Luminance ($L^*$ CIE)", fontsize=11)
    ax.set_ylabel("Average Chroma ($C^*$ CIE)", fontsize=11)
    ax.set_title(title, pad=20)
    save_figure(fig, output_path)

def create_cross_media_comparison(pal_a, pal_b, output_path, title="Cross-Media Color Space Comparison"):
    """High-quality comparison overlay."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_facecolor("#ffffff")
    
    # Sort datasets to draw largest points in the back
    pal_a = pal_a.sort_values(by="weight", ascending=False)
    pal_b = pal_b.sort_values(by="weight", ascending=False)
    
    # Dataset A (Game - Circles)
    rgb_a = pal_a[["R", "G", "B"]].values / 255.0
    hsv_a = mcolors.rgb_to_hsv(rgb_a)
    ax.scatter(hsv_a[:, 0]*360, hsv_a[:, 1], s=pal_a["weight"].values*3000, 
               c=rgb_a, alpha=0.35, edgecolors='white', linewidths=0.2, marker='o', label="Game Dataset")
    
    # Dataset B (Film - Hollow Circles)
    rgb_b = pal_b[["R", "G", "B"]].values / 255.0
    hsv_b = mcolors.rgb_to_hsv(rgb_b)
    ax.scatter(hsv_b[:, 0]*360, hsv_b[:, 1], s=pal_b["weight"].values*3000, 
               facecolors='none', edgecolors=rgb_b, alpha=0.5, marker='o', linewidths=0.8, label="Film Dataset")
    
    ax.set_xlim(0, 360); ax.set_ylim(0, 1)
    ax.set_xlabel("Hue (0-360°)"); ax.set_ylabel("Saturation (0-1.0)")
    ax.set_title(title, pad=20)
    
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

def generate_thesis_visualizations(analysis_dir, second_dir=None):
    """Main entry point for generating all thesis visuals."""
    data_dir = os.path.join(analysis_dir, "Data")
    # Robustly find CSVs in Data/ or Data/tables/
    pal_path = os.path.join(data_dir, "palettes.csv")
    if not os.path.exists(pal_path):
        pal_path = os.path.join(data_dir, "tables", "palettes.csv")
        
    scenes_path = os.path.join(data_dir, "scenes.csv")
    if not os.path.exists(scenes_path):
        scenes_path = os.path.join(data_dir, "tables", "scenes.csv")
    
    vis_dir = os.path.join(analysis_dir, "Thesis_Visuals")
    if not os.path.exists(vis_dir): os.makedirs(vis_dir)
    
    v_name = os.path.basename(analysis_dir)
    clean_n = v_name.replace("_", " ").replace(".", " ")
    
    pal_df = None
    if os.path.exists(pal_path):
        print(f"Loading palettes from: {pal_path}")
        with open(pal_path, 'r', encoding='utf-8-sig') as f:
            first_l = f.readline()
        
        # Robust Header Detection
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
            with open(pal_path_b, 'r', encoding='utf-8-sig') as f: first_lb = f.readline()
            pal_df_b = pd.read_csv(pal_path_b, header=0 if "weight" in first_lb else None)
            if pal_df_b.shape[1] >= 10:
                 pal_df_b.columns = (cols + ["pixel_weight"])[:pal_df_b.shape[1]]
            
            clean_nb = os.path.basename(second_dir).replace("_", " ").replace(".", " ")
            create_cross_media_comparison(pal_df, pal_df_b, os.path.join(vis_dir, "Cross_Media_Comparison"), f"Cross-Media Signature Overlay: {clean_n} vs {clean_nb}")

    return f"Generated {len(os.listdir(vis_dir))} visualizations in {vis_dir}"

# --- LEGACY COMPARISON MODULE (Keeping for compatibility) ---
def load_from_folder(folder_path, label):
    csv_files = glob.glob(os.path.join(folder_path, "**", "scenes.csv"), recursive=True)
    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            df['medium'] = label
            parts = os.path.normpath(f).split(os.sep)
            vid = parts[-4] if "tables" in parts else parts[-3]
            df['video_name'] = vid
            dfs.append(df)
        except: pass
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

def calculate_cohens_d(x, y):
    nx, ny = len(x), len(y)
    dof = nx + ny - 2
    return (np.mean(x) - np.mean(y)) / np.sqrt(((nx-1)*np.std(x, ddof=1)**2 + (ny-1)*np.std(y, ddof=1)**2) / dof)

def generate_narrative_analysis(df, group_col, metric_cols, output_path):
    groups = df[group_col].unique()
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("CHROMANATOR NARRATIVE ANALYSIS\n==============================\n")
        for metric in metric_cols:
            f.write(f"ANALYSIS METRIC: {metric}\n" + "-"*30 + "\n")
            stats_df = df.groupby(group_col)[metric].describe().round(2)
            f.write(stats_df.to_string() + "\n\n")
            if len(groups) == 2:
                g1, g2 = groups[0], groups[1]
                d1, d2 = df[df[group_col]==g1][metric].dropna(), df[df[group_col]==g2][metric].dropna()
                s1, s2 = stats.shapiro(d1[:5000]), stats.shapiro(d2[:5000])
                is_normal = (s1.pvalue > 0.05 and s2.pvalue > 0.05)
                stat, p_val = stats.ttest_ind(d1, d2, equal_var=False) if is_normal else stats.mannwhitneyu(d1, d2)
                f.write(f"RESULTS ({g1} vs {g2}):\nP-Value: {p_val:.5f} {'(*SIGNIFICANT*)' if p_val < 0.05 else ''}\nEffect Size (d): {calculate_cohens_d(d1, d2):.2f}\n\n")

def visualize_thesis_data(csv_path, output_dir, folder_a=None, folder_b=None):
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    df = pd.DataFrame()
    if folder_a and folder_b:
        name_a, name_b = os.path.basename(os.path.normpath(folder_a)), os.path.basename(os.path.normpath(folder_b))
        df = pd.concat([load_from_folder(folder_a, name_a), load_from_folder(folder_b, name_b)], ignore_index=True)
    elif csv_path: df = pd.read_csv(csv_path)
    
    if df.empty: return
    df['medium'] = df['medium'] if 'medium' in df.columns else df['video_name'].apply(lambda x: 'Game' if 'game' in str(x).lower() else 'Movie')
    
    numeric_cols = ["avg_L", "avg_C", "chromatic_diversity", "saliency_mean", "saliency_guidance_delta"]
    
    # Simple versions for legacy
    fig, ax = plt.subplots(); sns.violinplot(data=df, x="medium", y="avg_L", palette=CINEMATIC_PALETTE, ax=ax)
    save_figure(fig, os.path.join(output_dir, "Compare_1_Luminance"))
    
    fig, ax = plt.subplots(); sns.kdeplot(data=df, x="avg_C", hue="medium", fill=True, palette=CINEMATIC_PALETTE, ax=ax)
    save_figure(fig, os.path.join(output_dir, "Compare_2_Chroma"))
    
    generate_narrative_analysis(df, "medium", numeric_cols, os.path.join(output_dir, "narrative_analysis.txt"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i")
    parser.add_argument("--folder_a", "-A")
    parser.add_argument("--folder_b", "-B")
    parser.add_argument("--output", "-o", default="Thesis_Charts")
    args = parser.parse_args()
    visualize_thesis_data(args.input, args.output, args.folder_a, args.folder_b)
