import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from scipy import stats
import matplotlib.colors as mcolors

# --- AESTHETIC & TYPOGRAPHIC OVERHAUL ---
# Custom Comparison Palette (Blue vs Orange/Red for maximum distinct contrast)
COMPARE_PALETTE = ["#3498DB", "#E67E22"]

# Apply a clean, modern Seaborn theme globally
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

# Typographic Hierarchy & Layout Enhancements
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica Neue', 'Arial', 'DejaVu Sans', 'Liberation Sans']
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

def save_figure(fig, base_path):
    """Saves a figure in both PNG and SVG formats."""
    fig.savefig(base_path + ".png", dpi=300, bbox_inches='tight')
    fig.savefig(base_path + ".svg", bbox_inches='tight')
    plt.close(fig)

def is_warm(h_deg):
    return (h_deg < 90 or h_deg > 270)

# --- DATA LOADING ---
def load_chromanator_data(folder_path):
    """Robustly loads palettes and scenes from a Chromanator output folder."""
    base = folder_path
    if not base.endswith("Data") and not "tables" in base:
        base = os.path.join(base, "Data")
        
    pal_path = os.path.join(base, "palettes.csv")
    if not os.path.exists(pal_path):
        pal_path = os.path.join(base, "tables", "palettes.csv")
        
    scenes_path = os.path.join(base, "scenes.csv")
    if not os.path.exists(scenes_path):
        scenes_path = os.path.join(base, "tables", "scenes.csv")
        
    pal_df = None
    scenes_df = None
    
    # Load Palettes
    if os.path.exists(pal_path):
        with open(pal_path, 'r', encoding='utf-8-sig') as f:
            first_l = f.readline()
        
        cols = ["video", "scene", "idx", "R", "G", "B", "L", "a", "b", "weight"]
        if "pixel_weight" in first_l:
            pal_df = pd.read_csv(pal_path)
        else:
            header_row = 0 if "weight" in first_l else None
            temp_df = pd.read_csv(pal_path, header=header_row)
            if temp_df.shape[1] == 10:
                temp_df.columns = cols
            elif temp_df.shape[1] == 11:
                temp_df.columns = cols + ["pixel_weight"]
            pal_df = temp_df

    # Load Scenes
    if os.path.exists(scenes_path):
        scenes_df = pd.read_csv(scenes_path)
        
    return pal_df, scenes_df


# --- COMPARISON VISUALIZATIONS ---

def compare_distributions(scenes_a, scenes_b, name_a, name_b, output_dir):
    """Plots overlapping KDE distributions for Luminance and Chroma."""
    df_a = scenes_a.copy()
    df_a["Dataset"] = name_a
    df_b = scenes_b.copy()
    df_b["Dataset"] = name_b
    
    combined = pd.concat([df_a, df_b], ignore_index=True)
    
    # Luminance Distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.kdeplot(data=combined, x="avg_L", hue="Dataset", fill=True, palette=COMPARE_PALETTE, alpha=0.5, ax=ax)
    ax.set_title("Luminance Distribution Comparison", pad=20)
    ax.set_xlabel("Average Luminance ($L^*$ CIE)")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 100)
    save_figure(fig, os.path.join(output_dir, "Compare_Luminance_KDE"))
    



def juxtapose_palettes(pal_a, pal_b, name_a, name_b, output_dir):
    """Creates stacked Dominant Palette Strips for direct visual vibe comparison."""
    def get_top_colors(df):
        df_copy = df.copy()
        df_copy["R_round"] = (df_copy["R"] // 8) * 8
        df_copy["G_round"] = (df_copy["G"] // 8) * 8
        df_copy["B_round"] = (df_copy["B"] // 8) * 8
        agg = df_copy.groupby(["R_round", "G_round", "B_round"]).agg({
            "weight": "sum", "R": "mean", "G": "mean", "B": "mean"
        }).reset_index()
        agg = agg.sort_values("weight", ascending=False).head(12)
        total_w = agg["weight"].sum()
        agg["norm_w"] = agg["weight"] / total_w
        return agg

    top_a = get_top_colors(pal_a)
    top_b = get_top_colors(pal_b)
    
    # Increase height to accommodate both strips comfortably
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.1})
    
    for ax, top_df, title in zip(axes, [top_a, top_b], [name_a, name_b]):
        curr_x = 0
        for _, row in top_df.iterrows():
            color = (row["R"]/255, row["G"]/255, row["B"]/255)
            width = row["norm_w"]
            hex_c = mcolors.to_hex(color).upper()
            
            ax.add_patch(plt.Rectangle((curr_x, 0), width, 1, color=color))
            if width > 0.05:
                # Text contrast
                lum = 0.2126*row["R"] + 0.7152*row["G"] + 0.0722*row["B"]
                t_color = "white" if lum < 128 else "black"
                ax.text(curr_x + width/2, 0.5, hex_c, color=t_color, ha='center', va='center', rotation=90, fontsize=9, fontweight='bold')
            curr_x += width
            
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        ax.set_title(title, pad=10, loc='left', fontweight='bold', fontsize=12)

    fig.suptitle("Dominant Palette Juxtaposition", fontsize=18, fontweight='bold', y=1.05)
    save_figure(fig, os.path.join(output_dir, "Compare_Dominant_Palettes"))


def compare_saliency_barcodes(pal_a, pal_b, name_a, name_b, output_dir):
    """Generates a timeline barcode comparing the most salient color of each scene."""
    def get_timeline_colors(df):
        # Sort by scene, then by weight descending
        df_sorted = df.sort_values(by=["scene", "weight"], ascending=[True, False])
        dominant_colors = df_sorted.drop_duplicates(subset=["scene"], keep="first")
        return dominant_colors[["R", "G", "B"]].values / 255.0

    timeline_a = get_timeline_colors(pal_a)
    timeline_b = get_timeline_colors(pal_b)
    
    fig, axes = plt.subplots(2, 1, figsize=(15, 3), gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.4})
    
    img_a = np.expand_dims(timeline_a, axis=0)
    img_b = np.expand_dims(timeline_b, axis=0)
    
    axes[0].imshow(img_a, aspect='auto')
    axes[0].set_title(name_a, loc='left', fontweight='bold', fontsize=12)
    axes[0].axis('off')
    
    axes[1].imshow(img_b, aspect='auto')
    axes[1].set_title(name_b, loc='left', fontweight='bold', fontsize=12)
    axes[1].axis('off')
    
    fig.suptitle("Saliency Barcode Timeline Comparison", fontsize=16, fontweight='bold', y=1.1)
    save_figure(fig, os.path.join(output_dir, "Compare_Saliency_Barcodes"))

def compare_thermal(pal_a, pal_b, name_a, name_b, output_dir):
    """Compares the proportion of Warm vs Cool tones in both datasets."""
    def get_thermal_breakdown(df):
        rgb = df[["R", "G", "B"]].values / 255.0
        hsv = mcolors.rgb_to_hsv(rgb)
        h_deg = hsv[:, 0] * 360
        s_val = hsv[:, 1]
        
        w_mask = np.array([is_warm(hd) for hd in h_deg])
        n_mask = s_val < 0.1
        
        warm_w = df[w_mask & ~n_mask]["weight"].sum()
        cool_w = df[~w_mask & ~n_mask]["weight"].sum()
        neut_w = df[n_mask]["weight"].sum()
        
        total = warm_w + cool_w + neut_w + 1e-6
        return warm_w/total, cool_w/total, neut_w/total

    wa, ca, na = get_thermal_breakdown(pal_a)
    wb, cb, nb = get_thermal_breakdown(pal_b)
    
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Dataset B on top, Dataset A on bottom
    y_pos = [1, 0]
    names = [name_b, name_a]
    warms = [wb, wa]
    cools = [cb, ca]
    neuts = [nb, na]
    
    ax.barh(y_pos, warms, color="#E74C3C", label="Warm Tones (Red/Yellow/Orange)")
    ax.barh(y_pos, cools, left=warms, color="#3498DB", label="Cool Tones (Blue/Green/Cyan)")
    ax.barh(y_pos, neuts, left=np.array(warms)+np.array(cools), color="#BDC3C7", label="Neutral Tones")
    
    # Add percentage labels
    for y, w, c, n in zip(y_pos, warms, cools, neuts):
        if w > 0.05: ax.text(w/2, y, f"{w:.0%}", ha='center', va='center', color='white', fontweight='bold')
        if c > 0.05: ax.text(w + c/2, y, f"{c:.0%}", ha='center', va='center', color='white', fontweight='bold')
        if n > 0.05: ax.text(w + c + n/2, y, f"{n:.0%}", ha='center', va='center', color='#333333', fontweight='bold')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.set_title("Thermal Identity Summary", pad=20)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.35), ncol=3, frameon=False)
    
    save_figure(fig, os.path.join(output_dir, "Compare_Thermal_Balance"))


def overlay_color_space(pal_a, pal_b, name_a, name_b, output_dir):
    """Maps both palettes into the Hue-Saturation space (Solid vs Outlines)."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_facecolor("#ffffff")
    
    # Sort datasets to draw largest points in the back
    df_a = pal_a.sort_values(by="weight", ascending=False)
    df_b = pal_b.sort_values(by="weight", ascending=False)
    
    # Dataset A (Solid Circles)
    rgb_a = df_a[["R", "G", "B"]].values / 255.0
    hsv_a = mcolors.rgb_to_hsv(rgb_a)
    ax.scatter(hsv_a[:, 0]*360, hsv_a[:, 1], s=df_a["weight"].values*3000, 
               c=rgb_a, alpha=0.35, edgecolors='white', linewidths=0.2, marker='o', label=name_a)
    
    # Dataset B (Hollow Circles)
    rgb_b = df_b[["R", "G", "B"]].values / 255.0
    hsv_b = mcolors.rgb_to_hsv(rgb_b)
    ax.scatter(hsv_b[:, 0]*360, hsv_b[:, 1], s=df_b["weight"].values*3000, 
               facecolors='none', edgecolors=rgb_b, alpha=0.5, marker='o', linewidths=1.2, label=name_b)
    
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Hue (0-360°)")
    ax.set_ylabel("Saturation (0-1.0)")
    ax.set_title(f"Color Space Footprint Overlay: {name_a} vs {name_b}", pad=20)
    
    leg = ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True, facecolor='white', framealpha=0.9, edgecolor='#cccccc')
    try:
        for handle in leg.legend_handles: handle.set_sizes([80])
    except AttributeError:
        for handle in leg.legendHandles: handle.set_sizes([80])
            
    save_figure(fig, os.path.join(output_dir, "Compare_Color_Space_Overlay"))


def compare_temporal(scenes_a, scenes_b, name_a, name_b, output_dir):
    """Plots Chromatic Diversity natively mapped across 0-100% timeline."""
    if "chromatic_diversity" not in scenes_a.columns or "chromatic_diversity" not in scenes_b.columns:
        return # Skip if data is too old

    df_a = scenes_a.copy()
    df_b = scenes_b.copy()
    
    # Normalize timelines to 0.0 - 1.0 length
    df_a["Time"] = np.linspace(0, 1, len(df_a))
    df_b["Time"] = np.linspace(0, 1, len(df_b))
    
    window_a = max(3, len(df_a) // 40)
    window_b = max(3, len(df_b) // 40)
    
    df_a["Smoothed_Diversity"] = df_a["chromatic_diversity"].rolling(window=window_a, center=True, min_periods=1).mean()
    df_b["Smoothed_Diversity"] = df_b["chromatic_diversity"].rolling(window=window_b, center=True, min_periods=1).mean()
    
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df_a["Time"], df_a["Smoothed_Diversity"], color=COMPARE_PALETTE[0], label=name_a, linewidth=2, alpha=0.8)
    ax.plot(df_b["Time"], df_b["Smoothed_Diversity"], color=COMPARE_PALETTE[1], label=name_b, linewidth=2, alpha=0.8)
    
    ax.set_title("Chromatic Rhythm & Pacing (Smoothed Diversity over Time)", pad=20)
    ax.set_xlabel("Normalized Timeline (0% to 100%)")
    ax.set_ylabel("Chromatic Diversity Index")
    ax.set_xlim(0, 1)
    # Format x-axis as percentage
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
    
    ax.legend(frameon=False)
    save_figure(fig, os.path.join(output_dir, "Compare_Temporal_Pacing"))

def calculate_cohens_d(x, y):
    nx, ny = len(x), len(y)
    dof = nx + ny - 2
    return (np.mean(x) - np.mean(y)) / np.sqrt(((nx-1)*np.std(x, ddof=1)**2 + (ny-1)*np.std(y, ddof=1)**2) / dof)

def generate_statistical_report(scenes_a, scenes_b, name_a, name_b, output_dir):
    """Generates a text report proving significant visual differences."""
    df_a = scenes_a.copy()
    df_a["Dataset"] = name_a
    df_b = scenes_b.copy()
    df_b["Dataset"] = name_b
    combined = pd.concat([df_a, df_b], ignore_index=True)
    
    metrics = ["avg_L", "chromatic_diversity"]
    
    out_path = os.path.join(output_dir, "Statistical_Narrative_Report.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("CHROMATIC COMPARED NARRATIVE ANALYSIS\n")
        f.write("=====================================\n")
        f.write(f"Comparing Dataset A: [{name_a}] VS Dataset B: [{name_b}]\n\n")
        
        for metric in metrics:
            if metric not in combined.columns: continue
            
            f.write(f"--- METRIC: {metric.upper()} ---\n")
            stats_df = combined.groupby("Dataset")[metric].describe().round(2)
            f.write(stats_df.to_string() + "\n\n")
            
            d1 = df_a[metric].dropna()
            d2 = df_b[metric].dropna()
            
            # Subsample for Shapiro-Wilk if too large (it maxes at 5000 accurately)
            s1 = stats.shapiro(d1[:5000]) if len(d1) > 3 else type('obj', (object,), {'pvalue': 1.0})()
            s2 = stats.shapiro(d2[:5000]) if len(d2) > 3 else type('obj', (object,), {'pvalue': 1.0})()
            
            is_normal = (s1.pvalue > 0.05 and s2.pvalue > 0.05)
            
            if is_normal:
                stat, p_val = stats.ttest_ind(d1, d2, equal_var=False)
                test_name = "Welch's T-Test"
            else:
                stat, p_val = stats.mannwhitneyu(d1, d2)
                test_name = "Mann-Whitney U Test"
                
            cohens_d = calculate_cohens_d(d1, d2)
            
            f.write(f"RESULTS ({name_a} vs {name_b}):\n")
            f.write(f"Test Used: {test_name} (Normality assumes p>0.05)\n")
            f.write(f"P-Value: {p_val:.5e} {'(*STATISTICALLY SIGNIFICANT DIFFERENCE*)' if p_val < 0.05 else '(No Significant Difference)'}\n")
            f.write(f"Effect Size (Cohen's d): {cohens_d:.3f}\n")
            
            # Narrative string builder
            narrative = ""
            if abs(cohens_d) > 0.8: mag = "a massive, highly noticeable difference"
            elif abs(cohens_d) > 0.5: mag = "a medium, distinct difference"
            elif abs(cohens_d) > 0.2: mag = "a small but statistically measurable difference"
            else: mag = "an essentially negligible difference"
                
            if p_val < 0.05:
                if metric == "avg_L":
                    direction = name_a if np.mean(d1) > np.mean(d2) else name_b
                    narrative = f"Conclusion: {direction} is significantly physically brighter on average, exhibiting {mag}."
                elif metric == "chromatic_diversity":
                    direction = name_a if np.mean(d1) > np.mean(d2) else name_b
                    narrative = f"Conclusion: {direction} has significantly more chaotic/varied colors per scene, exhibiting {mag}."
            else:
                narrative = f"Conclusion: There is no meaningful statistical difference in {metric} between the two."
                
            f.write(f"{narrative}\n")
            f.write("-" * 50 + "\n\n")


# --- MAIN ORCHESTRATOR ---

def generate_comparison(folder_a, folder_b, name_a=None, name_b=None, output_dir=None):
    """Main orchestrator for comparison module."""
    print(f"Loading Dataset A: {folder_a}")
    pal_a, scenes_a = load_chromanator_data(folder_a)
    print(f"Loading Dataset B: {folder_b}")
    pal_b, scenes_b = load_chromanator_data(folder_b)
    
    if pal_a is None or pal_b is None:
        print("Error: Could not load palettes for one or both datasets.")
        return False
        
    if scenes_a is None or scenes_b is None:
        print("Error: Could not load scenes for one or both datasets.")
        return False
        
    if not name_a: name_a = os.path.basename(os.path.normpath(folder_a)).replace("_", " ")[:20]
    if not name_b: name_b = os.path.basename(os.path.normpath(folder_b)).replace("_", " ")[:20]
    
    if not output_dir:
        output_dir = os.path.join(os.path.dirname(os.path.normpath(folder_a)), f"Comparison_{name_a}_vs_{name_b}".replace(" ", "_"))
        
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"Generating Comparison Visualizations into: {output_dir}")
    
    # 1. Chromatic Atmosphere (Luma/Chroma Density Overlay)
    compare_distributions(scenes_a, scenes_b, name_a, name_b, output_dir)
    print("✓ KDE Distributions Generated")
    
    # 2. Dominant Palette Juxtaposition
    juxtapose_palettes(pal_a, pal_b, name_a, name_b, output_dir)
    print("✓ Juxtaposed Strip Generated")
    
    # 2.5 Saliency Barcodes
    compare_saliency_barcodes(pal_a, pal_b, name_a, name_b, output_dir)
    print("✓ Saliency Barcodes Generated")
    
    # 3. Thermal Identity
    compare_thermal(pal_a, pal_b, name_a, name_b, output_dir)
    print("✓ Thermal Chart Generated")
    
    # 4. Color Space Footprint
    overlay_color_space(pal_a, pal_b, name_a, name_b, output_dir)
    print("✓ HSV Footprint Generated")
    
    # 5. Temporal Pacing
    compare_temporal(scenes_a, scenes_b, name_a, name_b, output_dir)
    print("✓ Temporal Pacing Generated")
    
    # 6. Statistical Report
    generate_statistical_report(scenes_a, scenes_b, name_a, name_b, output_dir)
    print("✓ Statistical Narrative Book Generated")
    
    return output_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chromanator Module: Compare two visual workspaces")
    parser.add_argument("--folder_a", "-A", required=True, help="Path to Chromanator output folder A")
    parser.add_argument("--folder_b", "-B", required=True, help="Path to Chromanator output folder B")
    parser.add_argument("--name_a", help="Friendly name for Dataset A")
    parser.add_argument("--name_b", help="Friendly name for Dataset B")
    parser.add_argument("--output", "-o", help="Output directory for comparison charts")
    
    args = parser.parse_args()
    res = generate_comparison(args.folder_a, args.folder_b, args.name_a, args.name_b, args.output)
    if res:
        print(f"\nSUCCESS: Comparison completed. Find results in: {res}")
    else:
        print("\nFAILED: Missing data.")
