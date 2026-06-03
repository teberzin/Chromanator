# Chromanator.md: The Project Bible

**Version:** 2.0 (Thesis Build)
**Status:** Feature Complete

## 1. Overview
Chromanator is a computational aesthetic analysis tool designed to quantify and compare the visual language of different media formats (primarily **Movies vs. Video Games**). Unlike traditional color analysis tools that simply average pixels, Chromanator uses **Saliency Detection (AI)** to simulate human visual attention, ensuring that the data reflects what viewers actually *look at*, not just the background noise.

## 2. Getting Started

### 2.1 Installation
1. Ensure Python 3.10+ is installed.
2. Run `requirements-core.txt` to install dependencies:
   ```bash
   pip install -r requirements-core.txt
   ```

### 2.2 Running the Application
- **GUI Mode:** Double-click `run_chromanator.bat` or run `python chromanator_gui.py`. This is the recommended way to use the tool for single videos or images.
- **Batch Mode:** For large-scale PhD data collection, use the CLI tools in the `tools/` folder.

---

## 3. Core Features

### 3.1 Saliency-Weighted Color Analysis
- **What it does:** Uses a neural network (U2Net) to generate a "heatmap" of importance for every frame.
- **Why it matters:** In a game, the UI or a gray floor might take up 50% of the screen, but the player looks at the bright red enemy. Chromanator weights the red enemy higher than the gray floor.
- **Metrics:**
    - **Luminance (avg_L):** Perceived brightness (weighted).
    - **Chroma (avg_C):** Color intensity/saturation (weighted).
    - **Hue Histogram:** A 36-bin distribution of colors.
    - **Hue Rose Plot:** A polar visualization of the dominant hues, making complementary color schemes instantly visible.
    - **Diversity Index:** Count of distinct color clusters.
    - **Chroma Entropy:** Measurement of color complexity/randomness.

### 3.2 Scene Detection
- **Dual-Stage Algorithm:**
    1.  **Adaptive:** Detects cuts based on sudden changes in HSV Histogram correlation or Luminance spikes.
    2.  **Fallback:** Uses basic RGB pixel differences if the adaptive method is too strict.
- **Smart Merging:** Automatically merges segments shorter than the `min_scene_duration`.

### 3.3 HUD/Overlay Removal (Gameplay Mode)
- **Algorithm:** Calculates per-pixel variance over time across the video. Pixels with zero or near-zero variance (health bars, mini-maps) are identified as "Static HUD" and masked out of the analysis.

### 3.4 Image Analysis
- Select any `.jpg`, `.png`, or `.jpeg` in the GUI. The tool will treat it as a single-scene "video" and generate the same high-quality metrics and saliency maps.

---

## 4. Profiles

### 🎥 Cinematic
- **Target:** Movies, TV Shows, Music Videos.
- **Outputs:** Full methodology grids, text reports, and detailed CSVs.
- **Settings:** High-quality saliency (U2Net), 25% ROI.

### 🎮 Gameplay
- **Target:** Video Game footage.
- **Outputs:** Same as Cinematic.
- **Key Features:** **HUD Removal** enabled; **Motion Weighting** enabled.

### 🐞 Debug
- **Target:** Quick verification.
- **Behavior:** Processes **only the first 5 scenes** at 360p resolution. Use this to check if a video is "clean" before a 5-hour full run.

### ⚙️ Custom
- Full manual control over every parameter in the GUI (Resolution, Sensitivity, Weights, Saliency Backend).

---

## 5. PhD & Research Tools (`tools/`)

### 5.1 Batch Processing (`batch_runner.py`)
Processes an entire directory of videos automatically.
```bash
python tools/batch_runner.py -i "C:\Videos" -o "C:\Outputs" -p Cinematic
```
*Note: automatically saves a `batch_report_TIMESTAMP.txt` listing success/failure stats.*

### 5.2 Data Aggregation (`aggregate_results.py`)
Merges individual `scenes.csv` files into one master dataset for statistical software (SPSS, R, Pandas).
```bash
python tools/aggregate_results.py -d "outputs/"
```

### 5.3 Thesis Visualization (`visualize_thesis.py`)
**"Life Saver" Tool.** Automatically generates comparative boxplots (Game vs. Movie) for Luminance, Chroma, and Diversity.
*   **Mode 1: Master CSV:** `python tools/visualize_thesis.py -i "outputs/master_thesis_data.csv"`
*   **Mode 2: Direct Compare:** Compare two specific folders (e.g., Horror vs Action).
    ```bash
    python tools/visualize_thesis.py -A "outputs/Horror_Games" -B "outputs/Action_Movies"
    ```

### 5.4 YouTube Analysis (`youtube_runner.py`)
Downloads, analyzes, and then deletes a YouTube video automatically. Perfect for analyzing trailers without clogging your hard drive.
```bash
python tools/youtube_runner.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ" -o "outputs/"
```

### 5.5 Social Media Cards (`social_card.py`)
Creates 9:16 vertical images for Instagram/TikTok with the best keyframe + palette strip.
```bash
python tools/social_card.py -d "outputs/" -v "VideoName"
```

---

## 6. Output Structure
```
outputs/VideoName/
├── Data/
│   ├── tables/             # All CSVs (scenes, palettes)
│   └── Visuals/            # Analysis Charts (Histogram, Timeline)
├── Visuals_Aesthetic/      # Original frames, Palettes, Barcodes
├── Reports/                # Textual narratives (PhD Thesis material)
└── manifest.json           # Metadata for the entire run
```

## 7. Troubleshooting
- **"mmco: unref short failure":** This is a decoder warning. If the analysis finishes, ignore it. If it crashes, re-encode the video to a standard H.264 format.
- **Memory Issues:** If running out of VRAM, switch the Saliency Backend to `spectral_residual` in the **Custom** profile.
