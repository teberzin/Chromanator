# Chromanator user guide

This guide covers every feature. For installation and a quick start see the
[README](../README.md); for the measurement definitions see
[methods.md](methods.md); for the evidence behind the attention model see
[validation.md](validation.md).

## 1. Overview
Chromanator is a computational colour-analysis instrument for comparing the
visual language of media, primarily **films and video games**. Instead of
averaging every pixel equally, it weights colour by a model of human visual
attention, so the numbers describe what viewers are predicted to *look at*,
not background, letterbox bars or interface chrome. The default attention
model, UNISAL, is an eye-fixation model validated against human eye-tracking
data (see [validation.md](validation.md)).

## 2. Getting started

### 2.1 Installation
```bash
pip install "chromanator[gui] @ git+https://github.com/teberzin/Chromanator.git@v1.0.0"
                                    # or, from a clone:  pip install -e ".[gui]"
chromanator weights download        # attention models: UNISAL 15 MB, U2Net 176 MB
```
Python 3.10 or newer. Without downloaded weights, analyses fall back to the
model-free spectral-residual algorithm, and the GUI, the log and every
`manifest.json` state which backend actually ran. `ffprobe` (part of FFmpeg)
is optional; when it is on the PATH, each run records the source's colour
encoding (range, transfer, primaries) and flags HDR footage.

### 2.2 Running
- **Desktop app:** `chromanator gui` (or the `chromanator-gui` launcher).
  Recommended for single videos, images and interactive research steps.
- **Command line:** `chromanator --help` lists every command; each step of
  the GUI has a command for unattended or scripted runs (see section 5).

---

## 3. Core Features

### 3.1 Attention-weighted colour analysis
- **What it does:** An eye-fixation model (UNISAL, trained on human gaze over images and video) predicts, for every sampled frame, where viewers look. Colour statistics are weighted by that map.
- **Why it matters:** In a game, the interface or a grey floor might fill half the screen while the player looks at a red enemy. Weighting by predicted gaze measures the enemy, not the floor. On eye-tracking data its weighted mean colour lies about 2.5 times closer to the colour people actually looked at than an unweighted average does (ΔE00 4.6 vs 11.5; see [validation.md](validation.md)).
- **Other attention models:** `u2net` (salient-object segmentation), `spectral_residual` and `fine_grained` (model-free) can be selected in the Custom preset, for robustness checks.
- **Metrics:**
    - **Luminance (avg_L):** Perceived brightness (weighted).
    - **Chroma (avg_C):** Color intensity/saturation (weighted).
    - **Hue Histogram:** A 36-bin distribution of CIELAB hue angles ($h_{ab}$), over chromatic pixels only.
    - **Achromatic Share (`achromatic_share`):** The share of pixels with chroma C\* < 6 (greys, blacks, whites). These have no hue, so they are kept out of the hue statistics and reported here instead.
    - **Hue Rose Plot:** A polar visualization of the dominant hues, making complementary color schemes instantly visible.
    - **Figure-Ground Contrast (`figure_ground_dE00`, `roi_surround_dE00`):** How different the attended region's colour is from the rest of the image, measured in CIEDE2000 with the HUD excluded.
    - **Diversity Index:** Count of distinct color clusters.
    - **Chroma Entropy:** Measurement of color complexity/randomness.

### 3.2 Scene Detection
- **Dual-Stage Algorithm:**
    1.  **Adaptive:** Detects segment boundaries (cuts in film; lighting, area or UI changes in gameplay) based on sudden changes in HSV Histogram correlation or Luminance spikes.
    2.  **Fallback:** Uses basic RGB pixel differences if the adaptive method is too strict.
- **Smart Merging:** Automatically merges segments shorter than the `min_scene_duration` (fractions such as 1.5 s are respected).
- **Naming:** The resulting rate is reported as *colour-segment rate*, not *cut rate*. In gameplay, a segment is not a shot.

### 3.3 HUD/Overlay Removal (Game preset)
- **Algorithm:** Combines three signals — temporal stillness (per-pixel variance), edge persistence (HUD chrome keeps hard edges at fixed screen positions), and widget completion (bounding-box fill inside a border band, so animated contents inside static chrome are masked with their container).
- **Diagnostic:** every run with HUD detection writes `Data/Visuals/HUD_Mask_Diagnostic.png` showing exactly what was excluded, in red, with the masked percentage. **Check it** — masking is a transformation of your data and should be audited, not assumed.
- **Known limits:** a bar that sweeps its entire track, or bare text with no container, varies too much for temporal statistics to find. Measured on a dynamic test HUD: minimap 100% masked, ammo counter ~29%, health bar ~19%.
- **Escape hatch:** declare exact regions in the Custom profile via `hud_regions` as normalized `(x0, y0, x1, y1)` tuples, e.g. `[(0.78, 0.02, 1.0, 0.16)]`. Exact and reproducible when a game's HUD layout is known — recommended for corpus work.

### 3.3b Letterbox Removal (all profiles, automatic)
Black matte bars are detected and cropped before any measurement. This is not cosmetic: pilot trailers were 24% black bars, which understated the unweighted "dominant" L\* by 6–10 points and inflated the figure-ground contrast. Because films are letterboxed far more often than gameplay capture, leaving it in would look like a real games-vs-films difference. The crop is recorded in `manifest.json`.

### 3.3c Scene Quality
Near-black scenes (fades, title cards) are flagged `low_signal` and **excluded from statistics** rather than averaged in as if they were art direction. With `Frames per Scene > 1`, the spread across sampled frames is recorded (`avg_L_sd_within`) as a scene-stability measure — high values mean a single keyframe would have misrepresented the shot.

### 3.4 Image Analysis and Image Sets
- **One image:** open any `.jpg`, `.png`, `.tif`, `.webp` or `.bmp`. It is measured
  exactly like a video keyframe.
- **An image set** (key art, posters, store screenshots, a press kit): choose the
  **Stills** preset and open a folder, or drop the folder on the window. The
  whole folder becomes one title. Each image is one row of `Data/scenes.csv`,
  with the same columns as a video segment and a nominal 1 s duration, so every
  image counts equally. No temporal measures are computed, because image order
  carries no time. Image sets aggregate and compare like any other title.
- In a batch with the Stills preset, every folder that directly holds images
  becomes one title.

---

## 4. Presets

Film, Game, Trailer and Stills share **one measurement instrument**: every
setting in `MEASUREMENT_KEYS` is identical (720 px, UNISAL attention model,
ROI 25%, no extra modulators, cut sensitivity 30, minimum segment 2.0 s,
3 frames per segment, k = 10, achromatic C* < 6). Their results can be pooled
and compared directly. They differ only in content handling and outputs.

| Preset | For | Differs by |
| :--- | :--- | :--- |
| **Film** | Films, series, music videos | - |
| **Game** | Gameplay capture | Static HUD is detected and excluded from every measurement |
| **Trailer** | Trailers, teasers, promo cuts | Tagged `trailer`; title cards and black frames are flagged low-signal as usual |
| **Stills** | Image sets | A folder of images is one title; standard outputs |
| **Preview** | A quick look before a long run | 360p, fast saliency, 12 segments spread across the title. **Not comparable** |
| **Custom** | Methods experiments | Every parameter by hand. Comparable only with titles measured identically |

The preset's content type (`film`, `game`, `trailer`, `stills`) is written to
`manifest.json` and used as the group label when neither `corpus.csv` nor the
folder name gives one. The older preset names `Cinematic`, `Gameplay` and `Debug`
still work everywhere (they map to Film, Game and Preview).

**Outputs** are chosen separately and never change a number:

| Level | Writes |
| :--- | :--- |
| `data` | `scenes.csv`, palettes, `manifest.json`. Fastest; use it for big batches |
| `standard` | + keyframes, palette strips, barcodes, colour script, hue charts |
| `full` | + saliency overlays, methodology grids, narrative report (Film/Game/Trailer default) |

GUI: the *outputs* box under the preset. CLI: `--outputs data|standard|full`.

### Speed

The analysis runs as a pipeline: frames are decoded and scored for saliency
in order (the GPU stage), while colour measurement and palette clustering run
in parallel worker threads, and image files are written in the background.
Results are identical to a one-thread run: the scene table matches exactly,
and palette centres agree to float32 precision (about 1e-5 in Lab). On a
6-core CPU with an RTX-class GPU a 60 s clip takes about 8 s with the Film
preset, against 15 s for the same run before the pipeline was parallelised. `scene_workers` in the profile overrides the
automatic worker count.

---

## 4b. The desktop app

Every capability below is reachable from the desktop app (`chromanator gui`).
The command line exists for unattended and scripted runs.

There are **five pages**: three ways to get data in, one to make sense of it, one to make art.

| Tab | What it does |
| :--- | :--- |
| **Analyze One** | One video, one image, or (Stills) one folder of images |
| **Analyze Folder** | A whole folder. Tick *Keep watching* to stay running and auto-analyze new recordings as they land (OBS workflow); tick *Resume* to skip already-finished videos |
| **Analyze YouTube** | Paste many URLs, one per line, optional `\| 5:00-25:00` clip range; playlists expand automatically |
| **Research** | The six numbered steps from raw outputs to publishable material |
| **Artworks** | Gallery pieces generated from an analyzed dataset |

The sidebar shows the active profile, a read-only **MEASUREMENT** panel
listing every setting that changes the numbers (these must match across all
titles in a comparison), and whether the **attention-model weights are installed**,
with a one-click download if not. The top bar repeats the profile and the active
saliency backend, so you always know which instrument produced your data.

**Working fast.** Drop a video, image or folder anywhere on the window to load
it (a folder of videos goes to *Analyze Folder*, a folder of images switches to
Stills). *RECENT* lists earlier inputs. *Copy methods text* puts a Methods
paragraph describing the current preset's exact settings on the clipboard.
When a run finishes while the window is in the background, the taskbar
flashes and a notification shows the result. Hover any setting, button or
section title marked `[?]` for an explanation.

| Key | Action |
| :--- | :--- |
| Ctrl+O / Ctrl+Shift+O | Open media / image folder |
| Ctrl+R or F5 | Run the current page |
| Esc | Stop the current page |
| Ctrl+E | Open the last results folder |
| Ctrl+Shift+C | Copy methods text |
| Ctrl+1 ... Ctrl+5 | Switch pages |

**Themes.** Graphite (default, dark), Phosphor (amber terminal), Midnight
(blue-slate) and Paper (light). Switch from *THEME* in the top bar; the choice
is remembered. Themes are token sets in `src/chromanator/gui/theme.py`.

**Interface conventions.** One solid **RUN** button per page
starts the main action; **STOP** is outlined in red. Everything else is a
plain outlined button. Paths, settings and the log are monospace, so they can
be copied into notes unchanged. The log uses text tags (`OK`, `WARN`,
`ERROR`) instead of emoji, and you can resize it by dragging the dashed
divider above it. The Research steps are numbered `00`–`06` in the order you
run them.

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

## 5. Command-line tools

### 5.1 Batch processing (`chromanator batch`)
Processes an entire directory of videos automatically.
```bash
chromanator batch -i "C:\Videos" -o "C:\Outputs" -p Film
```
*Note: automatically saves a `batch_report_TIMESTAMP.txt` listing success/failure stats.*

### 5.2 Aggregation (`chromanator aggregate`)
Merges individual `scenes.csv` files into one master dataset for statistical software (SPSS, R, Pandas).
```bash
chromanator aggregate -d "outputs/"
```

### 5.3 Figures and statistics (`chromanator figures`)
Group comparisons from a master table (Holm-corrected tests on title-level,
duration-weighted means, Hedges' g with 95% CIs) plus the article outputs
of section 5.4b.
*   **From a master table:** `chromanator figures -i "outputs/master_data.csv"`
*   **Two analysed folders:** `chromanator figures -A "outputs/Horror_Games" -B "outputs/Action_Films"`

### 5.3a Studies (`chromanator study`) — one corpus, many articles
A sampling protocol belongs to a *research question*, not to the tool. Declare
one study per article; titles join a study via a `study` column in `corpus.csv`
(semicolon-separated, so a title can serve several papers):

```bash
chromanator study new -d outputs/Games -n pacing -q "Do games cut colour faster than films?"
chromanator study list -d outputs/Games
chromanator study check -d outputs/Games -n pacing
```

Each study gets `studies/<name>/protocol.md` (research question, inclusion and
exclusion criteria, sampling rule, analysis plan, and a **deviations** section)
plus its own `Results/` folder, so articles never overwrite each other. Build
one article's results with:

```bash
chromanator run -o outputs/Games --skip-analysis --study pacing --compare outputs/Movies
```

A study run writes its own master file, `master_data__<study>.csv`, so
the full `master_data.csv` is never overwritten. In two-group mode both
folders are filtered by study, and both get their `corpus.csv` metadata joined.
Use `--corpus_a` / `--corpus_b` with `chromanator figures` if the sheets live
elsewhere.

### 5.3b Corpus metadata (`chromanator corpus`) — declare your dataset
Statistics group titles by a **declared** `medium`, not by guessing from folder
names. Create the sheet once, fill it in Excel, and every later run uses it:
```bash
chromanator corpus init  -d outputs      # creates outputs/corpus.csv
chromanator corpus check -d outputs      # validates before you run stats
```
Columns: `folder, title, medium, genre, year, developer_studio, source, url, notes`.
Titles without a `medium` are **excluded** from comparisons (with a warning)
rather than silently lumped into a group. `check` also warns when a group has
fewer than 3 titles — the point at which inferential tests stop being meaningful.

### 5.3c Watch folder (`chromanator watch`) — drop-and-forget intake
Monitors a folder and analyzes each recording as soon as it finishes writing,
then moves the source into `_done/` (or `_failed/`) and logs everything:
```bash
chromanator watch -w "D:/Incoming" -o outputs -p Game
chromanator watch -w "D:/Incoming" -o outputs --once   # drain and exit
```
A file is only picked up once its size has been stable for `--settle` seconds,
so a still-recording OBS capture is never analyzed half-written.

### 5.4 One-command pipeline (`chromanator run`)
Runs batch → aggregation → charts/statistics in one go:
```bash
chromanator run -i "D:/Corpus/Games" -o outputs/Games -p Game --compare outputs/Movies
```

### 5.4b Article outputs (`chromanator article`) — paste straight into the paper
Generated automatically with the figures, or on demand:
```bash
chromanator article -i "outputs/master_data.csv" -o Results
```
Produces `results_table.tex` (LaTeX booktabs), `results_table.md/.csv`,
`results_table.html` (pastes into Word or Google Docs with its rules intact),
`results_draft.md` (a Results section drafted with your real numbers),
`figures.csv` (figure numbering and captions), and these figures as
PNG, SVG and PDF:

| Figure | Reads as |
| :--- | :--- |
| `Effect_Size_Forest` | Every metric's Hedges' g with 95% CI, grouped by family (Colour / Attention / Temporal / Stability). Filled marker = significant after Holm; grey band = negligible (abs(g) < 0.2). The exact g, CI and p are printed in a right-hand column. |
| `Title_Small_Multiples` | One panel per metric; one marker per title (circle / square per group), with a black bar for the group mean. The panel header carries g and p. |
| `Hue_Profile` | Chromatic hue distribution on the CIELAB hue circle per group. Thin lines are titles, thick lines are group means, and a hue-colour strip sits under the axis. The core figure for colour-identity papers. |
| `Scene_Distributions` | Scene-level box and points for L\*, C\*, achromatic share and figure-ground contrast. Descriptive only. |

All figures share one style (`src/chromanator/analysis/plot_style.py`). They are sized for a
journal column (3.5 in) or page width (7.2 in) with text at final print
size. Groups are told apart by colour-blind-safe colours plus marker shape,
the figures carry no in-figure titles (captions live in `figures.csv`), and
SVG/PDF text stays editable.

**Figure and table styles** (Research tab, step 02, or environment variables
`CHROMANATOR_FIG_STYLE` / `CHROMANATOR_TABLE_STYLE`):

| Figure style | Use |
| :--- | :--- |
| `journal` | **Default.** 7 pt, thin lines, for compact two-column journals |
| `default` | "Standard": blue/orange, 8.5 pt. General use |
| `okabe_ito` | The Okabe-Ito colour-blind-safe pair |
| `mono` | Greyscale for black-and-white print; groups by marker shape and fill |
| `slides_dark` | Dark ground, 11 pt, for talks |

| Table style | Layout of `results_table.html` |
| :--- | :--- |
| `apa` | **Default.** APA 7: M (SD) per group, g [95% CI], p, three rules |
| `booktabs` | Every column, as the LaTeX table |
| `annotated` | APA layout with family rows and inline effect bars |

**How to read the figures.** Every run also writes `reading_guide.md`
next to the figures: a plain-language walk-through of each figure, using
your largest effect as the worked example. In short:

- **Forest plot.** Each row is one measure. The dot is Hedges' g (how far
  apart the two groups' means are, in standard deviations); the line is its
  95% CI. Right of zero means the second group is higher. A line that
  crosses zero, or a dot inside the grey band (|g| < 0.2), means no
  meaningful difference. Size words: 0.2 small, 0.5 medium, 0.8 large.
- **Small multiples.** One panel per measure, one marker per title, black
  bar = group mean. If the two clouds overlap heavily the effect is small,
  whatever p says. The header gives g, its size word and a star if it
  survives Holm correction.
- **Hue profile.** Which colours each group uses, ignoring greys. The x
  axis is named by colour family; a peak means that hue occupies more of
  the attended image. Thin lines show single titles, so you can see whether
  a group mean is driven by one outlier.

### 5.4c Attention-model validation (`chromanator validate-saliency`)
Scores every attention model against human eye-tracking data (MIT1003), on
two kinds of criteria: fixation prediction (AUC-Judd, NSS, CC, SIM) and
**colour recovery**, i.e. how close the attention-weighted colour statistics
are to those weighted by where people actually looked. Each model is
reported next to a centre-prior and a uniform (no weighting) baseline.
```bash
chromanator validate-saliency --download -d data/mit1003
chromanator validate-saliency -d data/mit1003 -o saliency_validation
```
The results shipped with 1.0 are in [validation.md](validation.md).

### 5.5 Robustness to the weighting (`chromanator robustness`)
Quantifies how much each metric depends on the attention weighting, by
recomputing it under several weightings (default: UNISAL, U2Net, centre
prior and uniform) and reporting agreement with the first:
```bash
chromanator robustness -i "outputs/MyGame/Visuals_Aesthetic" -n 50 -b unisal,u2net,centre,uniform
```
If a group difference holds under `uniform` as well as `unisal`, it does not
depend on the attention model at all.

### 5.6 YouTube analysis (`chromanator youtube`, optional extra)
Requires the `extras` dependencies (yt-dlp): install with `[gui,extras]` instead of
`[gui]`. Downloads, analyzes, and then deletes each
video automatically. Check that downloading is permitted by the platform's terms
and your institution's rules for the material you study. Supports **queues, playlists and
clip ranges**, so a night's worth of intake is one command (or one paste into
the GUI's YouTube tab, one URL per line):
```bash
chromanator youtube "https://www.youtube.com/watch?v=XXXX" -o outputs
chromanator youtube --queue urls.txt -o outputs -p Game
```
Queue file format (`#` comments allowed):
```
https://www.youtube.com/watch?v=XXXX
https://www.youtube.com/watch?v=YYYY | 5:00-25:00     # analyze only 5m-25m
https://www.youtube.com/playlist?list=ZZZZ            # expands to all entries
```
Clip ranges skip menus/intros and cut both download and analysis time
dramatically on long playthroughs.

### 5.7 Social media cards (optional extra)
Creates 9:16 vertical images for Instagram/TikTok with the best keyframe + palette strip.
```bash
python -m chromanator.extras.social_card -d "outputs/" -v "VideoName"
```

---

## 6. Output Structure
```
outputs/VideoName/
├── Data/
│   ├── tables/             # All CSVs (scenes, palettes)
│   └── Visuals/            # Analysis Charts (Histogram, Timeline)
├── Visuals_Aesthetic/      # Original frames, Palettes, Barcodes
├── Reports/                # Textual narratives per segment
└── manifest.json           # Metadata for the entire run
```

## 7. Troubleshooting
- **"mmco: unref short failure":** This is a decoder warning. If the analysis finishes, ignore it. If it crashes, re-encode the video to a standard H.264 format.
- **Memory Issues:** If running out of VRAM, switch the Saliency Backend to `spectral_residual` in the **Custom** profile.
- **"SALIENCY FALLBACK" warning in log:** the model weights are missing or failed to load. Install them with the GUI sidebar button or `chromanator weights download`. The analysis still completes (spectral residual), and `manifest.json` records what was used.
- **HDR warning:** the source uses a PQ or HLG transfer (HDR10, Dolby Vision, HLG). OpenCV decodes it without tone mapping, so colours would be measured washed out. Use an SDR version of the footage.
- **Resuming an interrupted run:** just re-run the same video/profile with *Resume Run* enabled — completed scenes are kept (checkpoints merge; they no longer overwrite earlier results).
