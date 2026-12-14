# Changelog

All measurement-relevant changes are listed here. A change marked
**[re-analyse]** alters per-scene values: data produced by an earlier build
cannot be pooled with data from this build. You must run the full analysis
again, not just `--skip-analysis`.

## 1.0.1 — December 2026

Maintenance release. Numbers produced by Chromanator are identical to 1.0.0.
The comparability check still lists the version difference when 1.0.0 and
1.0.1 titles are pooled; it is safe to ignore for these two versions, or
re-run the 1.0.0 titles for a clean check.

### Fixes

- Hue histograms stored as text lists under numpy 2 (`[np.float64(0.1), ...]`)
  are now read correctly. Before, such rows parsed as empty and the hue-profile
  figure was skipped. Histograms written by Chromanator itself were not
  affected.
- Desktop app: the RECENT and THEME menu arrows no longer cover their labels.
- Install instructions pointed at PyPI, where Chromanator is not published;
  they now install from GitHub.
- CI uses actions/checkout and actions/setup-python v7 (Node 24), runs one
  macOS job instead of two, and stops a job after 30 minutes.

## 1.0.0 — December 2026 (first public release)

1.0.0 is the first public release. Versions 2.1–2.3 below were internal
development builds; their numbering is kept here so older `manifest.json`
files can be traced. **[re-analyse]**: data produced with 2.3 or earlier
differs in attention weighting and title aggregation and must be re-analysed
before it is pooled with 1.0 data.

### Attention model [re-analyse]

- **New default attention model: UNISAL**, an eye-fixation model (Droste,
  Jiao & Noble, ECCV 2020) trained on human gaze over images and video. U²Net,
  the previous default, is a salient-object segmenter and did not beat a
  content-free centre prior on eye-tracking data. On all 1003 MIT1003 images
  (none used in UNISAL's training), UNISAL reaches AUC-Judd 0.894 and CC 0.665
  against 0.816 and 0.412 for the centre prior (U²Net: 0.751 and 0.292), and
  its weighted mean colour lies ΔE00 4.6 from the gaze-weighted colour,
  against 8.7 for the centre prior and 11.5 without weighting. Full results:
  `docs/validation.md`.
- **Weight modulators are off by default.** Centre, contrast and chroma
  modulators did not improve agreement with human gaze on held-out images,
  and the chroma modulator biased measured chroma upward by about 1.2 C*.
- `chromanator validate-saliency` now also measures **colour recovery**
  (ΔE00 of the weighted mean colour, hue-histogram distance and chroma bias
  against gaze-weighted colour), adds a uniform-weighting baseline, uses
  every image by default, and reports bootstrap 95% CIs and the paired
  difference from the centre prior.
- `chromanator robustness` compares any set of weightings (default: UNISAL,
  U²Net, centre prior, uniform) instead of only two backends.

### Statistics [re-analyse]

- **Title means are duration-weighted.** A title's value is the mean of its
  segments weighted by their length, so a 2 s segment no longer counts as
  much as a 2 min one. Image sets weight every image equally. The drafted
  Methods text says so. (`chromanator.analysis.stats.title_means`)

### Provenance

- `manifest.json` records the source's **colour encoding** (range, transfer,
  primaries, bit depth) read with ffprobe, and flags HDR (PQ/HLG) footage,
  which OpenCV decodes without tone mapping. The run log warns about HDR
  sources.

### Packaging and structure

- Chromanator is an installable package: `pip install chromanator`, with
  extras `[gui]`, `[extras]` and `[dev]`. One `chromanator` command replaces
  the scripts in `tools/` and `analyze.py` (`chromanator --help`).
- Source layout `src/chromanator/` with layers `core` (measurement),
  `saliency`, `analysis` (corpus and statistics), `validation`, `pipeline`,
  `gui` and `extras` (YouTube intake, social cards, art generators: optional,
  outside the research instrument).
- Model weights live in a per-user folder (`~/.chromanator/models`, override
  with `CHROMANATOR_HOME`) and are fetched with `chromanator weights download`;
  a source checkout's `models/` folder still works.
- Output names are neutral: `master_data.csv` (the old
  `master_thesis_data.csv` is still read) and `Results/`.
- Removed the legacy Streamlit app (`app.py`) and `utils_ui.py`.
- MIT licence, contributing guide, code of conduct, citation file, issue
  templates, and continuous integration on Linux, Windows and macOS.

### Fixes

- `Exporter.save_barcode_image` called an undefined function. It was never
  used and is removed.
- NumPy 2 compatibility (`np.trapz` renamed).

## 2.3 — December 2026 (internal)

### Measurement fixes [re-analyse]

- **Hue is now measured in CIELAB LCh, and achromatic pixels are excluded.**
  The hue histogram, hue families, warm/cool split and hue rose all use
  `h_ab = atan2(b*, a*)`. Pixels with `C* < 6` (`achromatic_chroma`) are
  excluded from hue statistics and reported separately as the new column
  `achromatic_share`.
  - Before this release, greys, blacks and whites fell into the 0° bin, so they
    were counted as **red** and as **warm**. Dark and desaturated footage looked
    redder and warmer than it was.
  - Hue-family boundaries are now defined on the h_ab circle
    (`core/color_metrics.py`, `HUE_FAMILIES`), and "Achromatic" is a family of
    its own.
  - Per-title and global hue histograms are weighted by chromatic mass, which
    is duration × (1 − achromatic_share).
- **`saliency_guidance_delta` has been removed** and replaced by two
  metrics with clear definitions:
  - `figure_ground_dE00` is the CIEDE2000 difference between the W-weighted
    mean colour and the unweighted mean colour of the content pixels (HUD
    excluded).
  - `roi_surround_dE00` is the CIEDE2000 difference between the mean colour of
    the attention ROI (top X % of W) and the mean colour of the remaining
    content.

  The old metric was a Euclidean Lab distance whose reference frame included
  HUD pixels. Its name also suggested a "guidance" effect that it did not
  measure.
- **Minimum scene duration accepts fractions of a second.** Before this
  release, a value such as `1.5` s was truncated to an integer number of
  seconds.
- **The motion modulator now applies to every sampled frame.** Before this
  release, it applied only to the keyframe and was missing from the extra
  frames (`frames_per_scene > 1`).
- **The centre-bias modulator now uses `core.saliency.center_bias_map`**, the
  same map that the saliency validation scores as a baseline.

### Comparability

- **The Gameplay profile now uses the same measurement settings as
  Cinematic:** `weight_motion=False`, `cut_sensitivity=30`,
  `min_scene_duration=2.0` and `detect_hud=True`. Only non-measurement options
  (such as HUD detection) are allowed to differ between profiles. Any games
  analysed with the old Gameplay profile used different settings from the films
  they were compared with, so re-analyse them.
- `core/config.py` defines `MEASUREMENT_KEYS`. Aggregation reads each title's
  `manifest.json` into `cfg_*` columns. Two-group comparisons then write
  `comparability_check.txt` and print a warning whenever titles were measured
  with different settings. The warning is also added to `results_draft.md`.
- `manifest.json` now records `chromanator_version` and `git_commit` (with
  `-dirty` added when the working tree has uncommitted changes).

### Aggregation and studies

- There is now one aggregation path: `tools.aggregate_results.load_master`.
  Single-folder and two-folder modes both join `corpus.csv` and apply the
  `--study` filter in the same way. Before this release, two-folder mode
  ignored both.
- Running with `--study X` writes `master_thesis_data__X.csv`. It no longer
  overwrites the full `master_thesis_data.csv`.
- New `visualize_thesis.py` options: `--study`, `--corpus_a` and
  `--corpus_b`.

### Naming

- "Cut rate" is now **colour-segment rate** (segments/min), and "shot length"
  is now **segment duration**. The column names (`scenes_per_minute`, ...) are
  unchanged. In film, segments mostly coincide with cuts. In continuous
  gameplay they mark changes in lighting, area or interface, so this measure
  is not a shot-cutting rate. Reports and drafts now say this.

### Validation

- `tools/validate_saliency.py` now also scores:
  - a **centre-prior baseline** (`baseline_center_prior`)
  - the **final weight map W** (`weightmap_<profile>`) of the selected
    profiles

  Each map is compared with the centre prior. On MIT1003, W scores clearly
  above chance, but its overall score is roughly level with the centre prior.
  The claim that is supported is "attention-approximating, at about the level
  of a centre prior". (Superseded by the 1.0 validation, `docs/validation.md`.)

### Fixes

- `core/motif.py` used a second, unvalidated CIEDE2000 implementation. It now
  calls the validated one, processing pixels in chunks to limit memory use.
- `tools/visualize_thesis.py` crashed with a SyntaxError in its comparability
  block. This is fixed.
- `tools/compare_visuals.py` crashed on Windows consoles with a non-UTF-8 code
  page because it printed `✓`. It now prints `[ok]`.

### Statistics

- **95% CIs for Hedges' g are reliable with small groups.** With fewer than
  10 titles per group, the percentile bootstrap produced meaningless
  intervals (one synthetic run gave [-1208, 0.65]). Those cases now use the
  Hedges–Olkin normal approximation. The bootstrap is kept for groups of 10
  or more. Each result stores which method it used (`ci_method`), and the
  drafted Methods paragraph states it. **Re-generate results tables; the
  measurements themselves are unchanged.**
- A spread that is numerically zero now gives an undefined g instead of an
  astronomically large one.

### Figures

- There is now one shared style, `core/plot_style.py`, used by every
  research figure:
  - sized for print: a 3.5 in column or a 7.2 in page
  - group colours that are safe for colour-blind readers, plus marker shape
  - recessive grids and no in-figure titles (captions live in `figures.csv`)
  - PNG, SVG and **PDF** output, with text that stays editable in the SVG
    and PDF files
- **Forest plot redesigned:**
  - rows grouped by metric family
  - filled vs hollow markers for Holm significance
  - a band marking negligible effects
  - a printed column of g, CI and p
  - an axis capped at ±3, with arrows and triangles for anything beyond it
- **Small multiples:**
  - g and p printed under each panel title
  - n under each group
  - empty metrics dropped
  - family ordering
- **New `Hue_Profile` figure:** the chromatic hue distribution on the CIELAB
  circle, with individual titles as thin lines and group means as thick
  lines over a hue-colour strip. It is the core figure for colour-identity
  work.
- **New `Scene_Distributions` figure:** a descriptive box-and-points chart
  that replaces the scene-level violin, KDE and single-metric title charts.
- Hue-family colours are computed from the CIELAB hue they represent instead
  of arbitrary named swatches.

### GUI

- A utilitarian "paper and ink" theme replaces the dark, gradient "studio"
  theme:
  - square corners and 1px rules
  - one solid black RUN action per page and a red-outlined STOP
  - monospace paths, settings and log
  - no emoji: the log uses `OK` / `WARN` / `ERROR` tags
- The marketing header is replaced by a one-line top bar showing the
  version, the active profile and the saliency backend.
- A new read-only **MEASUREMENT** panel lists every setting that must match
  across a comparison.
- The log is resizable through a splitter.
- Research steps are numbered `00`–`06`.
- `qdarktheme` is no longer needed.

### Speed (numbers unchanged)

- The scene loop is now a pipeline. Frames are decoded and scored for
  saliency in order on the GPU, while colour metrics and the three palette
  fits run in worker threads (`scene_workers`, 0 = automatic). Image files are
  written in the background, and each frame is converted to Lab once instead
  of twice.
- Result: the same 60 s clip went from 15.4 s to 8.1 s with the Film preset.
  The scene table matched the sequential run exactly in a numerical
  comparison, and palette centres agreed to float32 precision (largest
  difference 1.5e-5 in Lab).

### Presets

- Presets are renamed and extended: **Film**, **Game**, **Trailer**,
  **Stills**, **Preview** and **Custom**. Film, Game, Trailer and Stills
  share one measurement instrument (`standard_processing()` in
  `core/config.py`); a test enforces it. The old names `Cinematic`,
  `Gameplay` and `Debug` still resolve.
- **Stills** analyses a folder of images as one title, with one
  `scenes.csv` row per image and no temporal measures. Batch runs with Stills
  treat every folder that holds images as a title.
- **Preview** samples 12 segments spread across the whole title instead of
  the first 5 (usually logos). It is flagged `comparable: false`.
- **Output levels** (`data`, `standard`, `full`) are chosen per run in the
  GUI or with `--outputs`. They never change a number.
- `manifest.json` records `content_type`, `comparable` and `output_level`.
  Aggregation adds `cfg_content_type` and `cfg_source_type`, and uses the
  content type as the group when no other label exists.

### Research outputs

- `results_table.html` in three layouts (`apa`, `booktabs`, `annotated`).
  It pastes into Word or Google Docs with its rules intact.
- Five figure styles: `journal` (default), `default` (Standard),
  `okabe_ito`, `mono` and `slides_dark`. Choose them in the Research tab or with
  `CHROMANATOR_FIG_STYLE`.
- Small-multiple and forest legends no longer overlap the axis labels.
- **Copy methods text** writes a Methods paragraph stating the active
  preset's exact settings (`core.reporting.methods_paragraph`).

### GUI, second pass

- Dark themes: Graphite (default), Phosphor and Midnight, plus the light
  Paper theme. Switch from the top bar; the choice is remembered.
- Drag and drop for files and folders, a RECENT inputs menu, and keyboard
  shortcuts (Ctrl+O, Ctrl+R/F5, Esc, Ctrl+E, Ctrl+Shift+C, Ctrl+1-5).
- When a run finishes in the background, the taskbar flashes and a tray
  notification appears.
- Explanations moved to hover. Long help paragraphs are now the tooltips of
  their `[?]` sections. Every setting has a tooltip that says whether it
  changes the numbers.
- New app icon (`assets/chromanator.ico`, generated by
  `tools/make_logo.py`). The SALIENCY panel only appears when the model is
  missing.

### Defaults and readability

- Defaults are now the **Graphite** GUI theme, the **Journal (compact)**
  figure style and the **APA 7** table layout.
- Figures carry their own reading aids (no number changes):
  - forest x-axis states the size thresholds (0.2 / 0.5 / 0.8)
  - small-multiple headers add a size word ("g = +0.84 large*")
  - legends say "one Film title" instead of a bare group name
  - the hue axis is labelled with colour names (red ... magenta) instead
    of degrees
- New `reading_guide.md` beside the figures: a plain-language guide to
  each figure, using the run's own largest effect as the example.
- Heatmaps take a single-hue sequential map from the figure style
  (`plot_style.sequential()`).
- App icon: the "Ink" mark, a soft OKLab colour mesh on an ink ground with
  a light glass finish (`tools/make_logo.py`).
- Libraries: no new dependencies. Theming stays in Qt style sheets, figures
  in matplotlib, tables in pandas Styler. Altair (already installed) is
  kept for a possible interactive corpus explorer later.

### Tests

- `tests/test_validation.py` has 37 tests and `tests/test_engine.py` has 24.
  New tests cover:
  - achromatic hue handling
  - figure-ground contrast, including HUD exclusion
  - the motif ΔE path
  - the centre-bias map
  - consistent measurement settings across profiles
  - fractional minimum scene duration
  - mismatch detection
  - corpus and study filtering in two-folder loading
  - the v2.3 columns
  - that every research module imports
  - stable effect-size CIs for small groups, and undefined g for zero spread
  - that the article figures render as PNG, SVG and PDF
  - an end-to-end check that a grey video has an achromatic hue
  - parallel and sequential runs give the same scene table
  - image sets, Preview spreading, and data-only outputs
  - one instrument across comparable presets, and the old preset names
  - the methods paragraph, HTML table styles and figure styles

## 2.2 — July 2026 (internal)

Internal build. See `docs/methods.md`.

## 2.1 (internal)

Fixed the Lab offset, hue scaling, CIEDE2000 G-term and silent U²Net fallback.
Data from builds before 2.1 must be regenerated.
