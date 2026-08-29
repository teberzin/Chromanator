# Chromanator.md: The Project Bible

**Version:** 2.2 (Validated Thesis Build)
**Status:** Feature Complete + Validated

> **Upgrading from 2.0:** v2.1 fixed measurement bugs (chroma, hue histogram,
> CIEDE2000) and the silently-failing U2Net loader. Regenerate any data
> produced with 2.0. Run `python tests/test_validation.py` to verify your
> install; run `python tools/get_u2net.py` once (or use the GUI sidebar
> button) to enable the neural saliency backend.

## 1. Overview
Chromanator is a computational aesthetic analysis tool designed to quantify and compare the visual language of different media formats (primarily **Movies vs. Video Games**). Unlike traditional color analysis tools that simply average pixels, Chromanator uses **Saliency Detection (AI)** to simulate human visual attention, ensuring that the data reflects what viewers actually *look at*, not just the background noise.

## 2. Getting Started

### 2.1 Installation
1. Ensure Python 3.10+ is installed.
2. Run `requirements-core.txt` to install dependencies:
   ```bash
   pip install -r requirements-core.txt
   ```
3. **Enable the AI saliency model (one-time, ~176 MB):**
   ```bash
   python tools/get_u2net.py
   ```
   Without this step, analyses transparently fall back to the fast
   spectral-residual algorithm — the GUI sidebar, log, and every
   `manifest.json` state which backend actually ran.
4. Verify the install:
   ```bash
   python tests/test_validation.py
   ```

### 2.2 Running the Application
- **GUI Mode:** Double-click `run_chromanator.bat` or run `python chromanator_gui.py`. This is the recommended way to use the tool for single videos or images.
- **Everything is in the GUI.** The CLI tools in `tools/` exist for unattended overnight runs; you never need them.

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
- **Algorithm:** Combines three signals — temporal stillness (per-pixel variance), edge persistence (HUD chrome keeps hard edges at fixed screen positions), and widget completion (bounding-box fill inside a border band, so animated contents inside static chrome are masked with their container).
- **Diagnostic:** every run with HUD detection writes `Data/Visuals/HUD_Mask_Diagnostic.png` showing exactly what was excluded, in red, with the masked percentage. **Check it** — masking is a transformation of your data and should be audited, not assumed.
- **Known limits:** a bar that sweeps its entire track, or bare text with no container, varies too much for temporal statistics to find. Measured on a dynamic test HUD: minimap 100% masked, ammo counter ~29%, health bar ~19%.
- **Escape hatch:** declare exact regions in the Custom profile via `hud_regions` as normalized `(x0, y0, x1, y1)` tuples, e.g. `[(0.78, 0.02, 1.0, 0.16)]`. Exact and reproducible when a game's HUD layout is known — recommended for corpus work.

### 3.3b Letterbox Removal (all profiles, automatic)
Black matte bars are detected and cropped before any measurement. This is not cosmetic: pilot trailers were 24% black bars, which understated the unweighted "dominant" L\* by 6–10 points and inflated the saliency-guidance delta. Because films are letterboxed far more often than gameplay capture, leaving it in would look like a real games-vs-films difference. The crop is recorded in `manifest.json`.

### 3.3c Scene Quality
Near-black scenes (fades, title cards) are flagged `low_signal` and **excluded from statistics** rather than averaged in as if they were art direction. With `Frames per Scene > 1`, the spread across sampled frames is recorded (`avg_L_sd_within`) as a scene-stability measure — high values mean a single keyframe would have misrepresented the shot.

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

## 4b. The GUI Is the Full Tool (no terminal required)

Every capability below is reachable from `run_chromanator.bat`. The CLI exists
for unattended/overnight runs; you never need it.

There are **five tabs**: three ways to get data in, one to make sense of it, one to make art.

| Tab | What it does |
| :--- | :--- |
| **Analyze One** | One video or image |
| **Analyze Folder** | A whole folder. Tick *Keep watching* to stay running and auto-analyze new recordings as they land (OBS workflow); tick *Resume* to skip already-finished videos |
| **Analyze YouTube** | Paste many URLs, one per line, optional `\| 5:00-25:00` clip range; playlists expand automatically |
| **Research** | The six numbered steps from raw outputs to publishable material |
| **Artworks** | Gallery pieces generated from an analyzed dataset |

The sidebar shows whether the **U2Net AI model is active**, with a one-click
download if not — so you always know which saliency backend produced your data.

### The Research tab, step by step
Set **Dataset Folder** (your analyzed group, e.g. `outputs/Games`) and
optionally **Compare With** (e.g. `outputs/Movies`) at the top, then:

| Step | Purpose |
| :--- | :--- |
| **0 — Study** | Which article are you building? One corpus can feed several papers, each with its own question, footage rule and title set. *New Study* writes a `protocol.md` you fill in **before** analyzing; *Check Study* refuses to pass while placeholders remain. Leave blank to use every title. |
| **1 — Corpus Metadata** | Declare what each title is. Create `corpus.csv`, open it in Excel, fill `medium` (Game/Movie) plus genre/year, then Check. Titles without a medium are excluded from statistics. |
| **2 — Results** | The main event: master CSV, Holm-corrected statistics, LaTeX/Markdown tables, drafted Results section, effect-size forest plot, per-title small multiples. |
| **3 — Visual Comparison** | Side-by-side A-vs-B figures (KDE overlays, juxtaposed palettes, thermal balance, temporal pacing). |
| **4 — Dataset Figures** | Presentation visuals for *one* dataset: colour-signature map, dominant palette strip, hue heatmap. |
| **5 — Validation** | Evidence for the methods chapter: backend robustness, and saliency scored against human eye-tracking (click *Download Eye-Tracking Set* once first). |
| **6 — Report Calibration** | Optional: describe scenes relative to your own corpus instead of generic adjectives. |

All output streams live into the log panel, and every step can be stopped.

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

### 5.3a Studies (`study.py`) — one corpus, many articles
A sampling protocol belongs to a *research question*, not to the tool. Declare
one study per article; titles join a study via a `study` column in `corpus.csv`
(semicolon-separated, so a title can serve several papers):

```bash
python tools/study.py new -d outputs/Games -n pacing -q "Do games cut colour faster than films?"
python tools/study.py list -d outputs/Games
python tools/study.py check -d outputs/Games -n pacing
```

Each study gets `studies/<name>/protocol.md` (research question, inclusion and
exclusion criteria, sampling rule, analysis plan, and a **deviations** section)
plus its own `Results/` folder, so articles never overwrite each other. Build
one article's results with:

```bash
python analyze.py -o outputs/Games --skip-analysis --study pacing --compare outputs/Movies
```

### 5.3b Corpus Metadata (`corpus.py`) — declare your dataset
Statistics group titles by a **declared** `medium`, not by guessing from folder
names. Create the sheet once, fill it in Excel, and every later run uses it:
```bash
python tools/corpus.py init  -d outputs      # creates outputs/corpus.csv
python tools/corpus.py check -d outputs      # validates before you run stats
```
Columns: `folder, title, medium, genre, year, developer_studio, source, url, notes`.
Titles without a `medium` are **excluded** from comparisons (with a warning)
rather than silently lumped into a group. `check` also warns when a group has
fewer than 3 titles — the point at which inferential tests stop being meaningful.

### 5.3c Watch Folder (`watch_folder.py`) — drop-and-forget intake
Monitors a folder and analyzes each recording as soon as it finishes writing,
then moves the source into `_done/` (or `_failed/`) and logs everything:
```bash
python tools/watch_folder.py -w "D:/Incoming" -o outputs -p Gameplay
python tools/watch_folder.py -w "D:/Incoming" -o outputs --once   # drain and exit
```
A file is only picked up once its size has been stable for `--settle` seconds,
so a still-recording OBS capture is never analyzed half-written.

### 5.4 One-Command Pipeline (`analyze.py`)
Runs batch → aggregation → charts/statistics in one go:
```bash
python analyze.py -i "D:/Corpus/Games" -o outputs/Games -p Gameplay --compare outputs/Movies
```

### 5.4b Article Outputs (`article_outputs.py`) — paste straight into the paper
Generated automatically with the thesis charts, or on demand:
```bash
python tools/article_outputs.py -i "outputs/master_thesis_data.csv" -o Thesis_Charts
```
Produces `results_table.tex` (LaTeX booktabs), `results_table.md/.csv`,
`results_draft.md` (a Results section drafted with your real numbers),
`Effect_Size_Forest.png/svg`, `Title_Small_Multiples.png/svg`, and
`figures.csv` (figure numbering + captions).

### 5.4c Saliency Validation (`validate_saliency.py`) — defend the premise
Scores the attention model against human eye-tracking data (MIT1003):
```bash
python tools/validate_saliency.py --download -d data/mit1003
python tools/validate_saliency.py -d data/mit1003 -n 120 -o saliency_validation
```
Reports AUC-Judd, NSS, CC and SIM per backend. Measured here: U2Net
AUC-Judd 0.749 vs spectral residual 0.678 (chance = 0.50).

### 5.5 Backend Robustness Check (`tools/robustness_check.py`)
Quantifies how much your metrics depend on the saliency model (great for the
methodology defense):
```bash
python tools/robustness_check.py -i "outputs/MyGame/Visuals_Aesthetic" -n 50
```

### 5.6 YouTube Analysis (`youtube_runner.py`)
Downloads, analyzes, and then deletes each video automatically — ideal for
trailers without clogging your hard drive. Supports **queues, playlists and
clip ranges**, so a night's worth of intake is one command (or one paste into
the GUI's YouTube tab, one URL per line):
```bash
python tools/youtube_runner.py "https://www.youtube.com/watch?v=XXXX" -o outputs
python tools/youtube_runner.py --queue urls.txt -o outputs -p Gameplay
```
Queue file format (`#` comments allowed):
```
https://www.youtube.com/watch?v=XXXX
https://www.youtube.com/watch?v=YYYY | 5:00-25:00     # analyze only 5m-25m
https://www.youtube.com/playlist?list=ZZZZ            # expands to all entries
```
Clip ranges skip menus/intros and cut both download and analysis time
dramatically on long playthroughs.

### 5.7 Social Media Cards (`social_card.py`)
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
- **"SALIENCY FALLBACK" warning in log:** U2Net weights are missing or failed to load — install them via the GUI sidebar button or `python tools/get_u2net.py`. The analysis still completes (spectral residual), and `manifest.json` records what was used.
- **Resuming an interrupted run:** just re-run the same video/profile with *Resume Run* enabled — completed scenes are kept (checkpoints merge; they no longer overwrite earlier results).
