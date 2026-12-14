# Chromanator: methods

**Version:** 1.0.0. This document defines what Chromanator measures and how.
Every definition here is enforced by a test in `tests/`. Changes that alter
measured values are listed in [CHANGELOG.md](../CHANGELOG.md) and marked
**[re-analyse]**.

---

## 1. Rationale

**Chromanator** is a specialized computational engine designed to bridge the analytical gap between linear media (Film/TV) and interactive media (Video Games). 

### 1.1 The Problem
Traditional aesthetic analysis tools typically rely on "Global Average" statistics—calculating the mean RGB values of an entire frame. This approach fails in two key areas relevant to Game Studies:
1.  **Focal Irrelevance:** It treats background noise (e.g., a gray floor taking up 50% of the screen) as equal in importance to the subject (e.g., a bright red character).
2.  **Interface Contamination:** It includes Heads-Up Display (HUD) elements (health bars, mini-maps) in the color data, skewing results towards UI design rather than the game's art direction.

### 1.2 The Solution
Chromanator addresses these issues with **attention-weighted colorimetry**. An eye-fixation model predicts, for every sampled frame, the density of viewer gaze; colour statistics are weighted by that density, and interface elements and letterbox bars are removed before any measurement. The metrics therefore describe the colours viewers are predicted to look at. How closely this holds is measured, not assumed: see [validation.md](validation.md).

---

## 2. System Architecture

The system is built on a modular Python architecture, utilizing `OpenCV` for image processing, `PyTorch` for deep learning inference, and `Scikit-learn` for clustering.

### 2.1 Package layout
| Layer | Package | Role |
| :--- | :--- | :--- |
| Measurement | `chromanator.core` | `AnalysisEngine` (orchestration), `SceneExtractor` (decoding, segmentation, HUD and letterbox detection), `color_metrics` (CIELAB, CIEDE2000, weighted palettes, hue statistics), `temporal` (pacing), `config` (presets and `MEASUREMENT_KEYS`) |
| Attention | `chromanator.saliency` | `SaliencyEngine` with the UNISAL, U²Net, spectral-residual and fine-grained backends; weight management |
| Corpus and statistics | `chromanator.analysis` | `corpus.csv`, study protocols, aggregation, title-level tests and effect sizes, figures, article outputs |
| Validation | `chromanator.validation` | eye-tracking benchmark, robustness to the weighting |
| Workflows | `chromanator.pipeline` | batch, watch folder, one-command pipeline |
| Interface | `chromanator.gui`, `chromanator.cli` | desktop app and the `chromanator` command |

The interface layers only call the others; every number is produced by `core`, `saliency` and `analysis`.

---

## 3. Methodological Implementation (The "How")

### 3.1 Temporal Segmentation (Scene Detection)
To analyze long-form content, the video is broken into semantic units (Scenes). Chromanator employs a **Dual-Stage Adaptive Algorithm**:

1.  **Stage 1: Adaptive High-Level Detection**
    *   **Logic:** Computes HSV Histogram Correlation and Luminance Delta ($\Delta L$) between frames $t$ and $t+stride$.
    *   **Why:** Captures significant lighting changes or complete palette shifts typical of hard cuts.
    *   **Sensitivity:** User-defined sensitivity (1-100) scales the thresholds dynamically (e.g., correlation threshold drops from 0.98 to 0.73 as sensitivity increases).

2.  **Stage 2: Basic RGB Fallback**
    *   **Logic:** If Stage 1 detects insufficient cuts (implying a false negative), a fallback runs using raw RGB Histogram Chi-Square distance.
    *   **Why:** Ensures safety for content with subtle transitions that might be missed by the adaptive filter.

*   **Post-Processing:** Scenes shorter than `min_scene_duration` (default 2s) are merged into neighbors to prevent micro-segmentation noise.

### 3.2a Letterbox / Pillarbox Removal (all profiles)
Black matte bars are detected from sampled frames and cropped **before any measurement**. A row or column is treated as a bar only if it is dark in *every* sampled frame (maximum across samples), so genuinely dark scenes are never cropped; implausible crops (>35% of a dimension) are rejected.

This is a methodological necessity, not cosmetics. Cinematic material is routinely letterboxed (2.39:1 inside 16:9 ≈ 24% of the frame is pure black) whereas gameplay capture usually is not. Measured on pilot trailers, the bars understated the unweighted "dominant" $L^*$ by **5.9–9.6 points** (up to 16.1) and depressed $C^*$, while also inflating the figure-ground contrast (whose reference is the unweighted content mean). Because the bias is systematically stronger for film-like sources, leaving it uncorrected would manifest as a spurious games-vs-films difference. The applied crop is recorded per run in `manifest.json` (`letterbox_crop`).

### 3.2 Artifact Removal (HUD Detection)
For Gameplay analysis, interface elements are excluded by combining three signals over $N=40$ evenly sampled frames:

1.  **Temporal stillness:** per-pixel variance of the luminance (Y) channel; near-zero variance indicates static chrome.
2.  **Edge persistence:** interface widgets retain hard edges at fixed screen positions even while their contents animate, whereas world edges move with the camera. Pixels whose Canny edge response is present in $\geq 80\%$ of samples are treated as interface structure.
3.  **Widget completion:** morphological closing followed by bounding-box filling of connected components inside a border band (the outer 28% of each dimension), so an animated element enclosed by static chrome — a bar inside its frame, blips inside a minimap — is masked together with its container. Oversized components (>22% of frame area) are rejected so the play area cannot be swallowed.

The result is discarded if it would mask more than 35% of the frame, falling back to the stillness-only mask.

**Validation and known limits.** Measured on a synthetic gameplay sequence with a draining health bar, animated minimap blips and a changing ammo counter, pure variance analysis masked **0%** of the ammo counter and 16% of the health bar. The combined method masks **100%** of the minimap and ~29% of the ammo counter. A bar that sweeps its entire track remains only partially detected (~19%), because such pixels vary as much as gameplay does — no temporal statistic can separate them. Two mitigations are therefore provided: every run exports `Data/Visuals/HUD_Mask_Diagnostic.png` showing exactly which regions were excluded, and exact regions may be declared per title via `hud_regions` (normalized coordinates), which is the recommended approach for corpus work where HUD layout is known and constant.

### 3.3 Visual attention model
For each sampled frame the system computes an attention map $S(x,y) \in [0, 1]$, which becomes the weight map $W$.

*   **Default backend, UNISAL** (Droste, Jiao & Noble, 2020, ECCV). A fixation-prediction network trained on human eye-tracking over images (SALICON) and video (DHF1K, Hollywood-2, UCF Sports); it predicts the *density of gaze*, which is the quantity colour should be weighted by. It runs in static (per-frame) mode with its image-domain normalisation. The model code is vendored (`chromanator/saliency/unisal`, Apache-2.0) and the official `weights_best.pth` (15 MB) is downloaded by `chromanator weights download unisal`. The weights fine-tuned on MIT1003 are deliberately not used, so MIT1003 remains held-out validation data.
*   **U²Net** (Qin et al., 2020, *Pattern Recognition* 106). A salient-*object* segmentation network: it outlines the main object rather than predicting gaze. Kept as an alternative for robustness analyses.
*   **Spectral residual** (Hou & Zhang, 2007) and **fine-grained** local contrast: model-free fallbacks needing no weights.
*   **No silent fallback.** The requested and the actually used backend are recorded in every `manifest.json`, the GUI and the log.
*   **Modulators (off by default).** $W$ can optionally be multiplied by centre-bias, local-contrast, chroma and motion factors (each scaled to $0.6 + 0.4 \cdot f$). On held-out eye-tracking data they did not improve agreement with human gaze, and the chroma modulator biased measured chroma upward by about 1.2 $C^*$ units, i.e. it partly measures itself; they are therefore disabled in every comparable preset ([validation.md](validation.md), section 3).
*   HUD and letterbox pixels are set to zero in $W$ before the ROI percentile is computed.

### 3.4 Colorimetry & Metric Extraction
All analysis is performed in the **CIELAB ($L^*a^*b^*$)** color space to ensure perceptual uniformity (Euclidean distance in Lab $\approx$ human perceived color difference). Conversions use OpenCV's float path (sRGB, D65), which yields true CIE Lab values ($L^* \in [0,100]$, $a^*/b^*$ centered at 0). Color differences use CIEDE2000 via scikit-image's reference implementation, validated against the Sharma et al. (2005) published test pairs.

#### A. Weighted Palette Extraction (Dominant Colors)
Dominant colors are extracted using **Weighted K-Means Clustering**:
*   **Input:** Pixels from the ROI.
*   **Weights:** Each pixel $p_i$ is weighted by its saliency value $S(p_i)$.
*   **Algorithm:**
    $$ C = \arg\min_{C} \sum_{i=1}^{N} S(p_i) || x_i - \mu_{c_i} ||^2 $$
    This pulls the cluster centers ($\mu$) towards the *salient* parts of the image, ignoring background dominant colors.

#### B. Figure-Ground Contrast ($\Delta E_{fg}$) and ROI-Surround Contrast
Two metrics quantify how far the attended region departs in colour from the rest of the image. Both are computed over **content pixels only** (HUD and letterbox excluded) and use CIEDE2000:
$$ \Delta E_{fg} = \Delta E_{00}\left(\mu_{W},\ \mu_{content}\right) \qquad \Delta E_{rs} = \Delta E_{00}\left(\mu_{ROI},\ \mu_{content \setminus ROI}\right) $$
*   **$\mu_{W}$:** mean Lab colour weighted by the final weight map $W$ (the attention map, times any enabled modulators).
*   **$\mu_{content}$:** unweighted mean Lab colour of the content pixels.
*   **$\mu_{ROI}$ / $\mu_{content \setminus ROI}$:** mean colour of the attention ROI (top X % of $W$) and of the remaining content.
*   **Columns:** `figure_ground_dE00`, `roi_surround_dE00`.
*   **Interpretation:** high values mean the attended region is chromatically distinct from its surroundings (e.g. a lit character against a dark set); low values mean it blends in (camouflage, flat lighting). These are descriptive contrast measures: they do **not** by themselves show that colour *guides* attention. That would need eye-tracking or behavioural data.

#### B1. Hue Statistics (LCh)
Hue is the CIELAB hue angle $h_{ab} = \operatorname{atan2}(b^*, a^*)$ in degrees (0° ≈ magenta-red, ≈ 90° yellow, ≈ 180° green-cyan, ≈ 270° blue). Pixels with $C^* < 6$ (`achromatic_chroma`) have no defined hue: they are excluded from the 36-bin hue histogram, hue families and the warm/cool split, and their weighted share is reported as `achromatic_share`. The histogram is normalised over chromatic mass only, and title/global histograms weight each scene by duration × (1 − `achromatic_share`). Hue families (`HUE_FAMILIES`) are fixed arcs of $h_{ab}$ plus an *Achromatic* class. *Warm* means $h_{ab} < 115°$ or $h_{ab} \ge 345°$.

#### B2. Temporal Dynamics (Pacing)
Scene-level colorimetry describes *what* a work looks like; these metrics describe *how it moves*, which is where linear and interactive media are expected to diverge most sharply (film grading is composed in arcs; gameplay colour is reactive).

Per transition (scene $n$ relative to $n-1$):
*   $\Delta E_{00}$ between consecutive saliency-weighted mean colours — perceptual magnitude of the segment boundary.
*   $\Delta L^*$, circular hue shift (0–180°), and **palette novelty** = $1 - \sum_i \min(h^{(n)}_i, h^{(n-1)}_i)$ over the normalized hue histograms.
*   **Colour velocity** = $\Delta E_{00}$ divided by the preceding shot's duration (ΔE·s⁻¹).

Per work: **colour-segment rate** (segments/min; column `scenes_per_minute`), mean segment duration, segment-duration coefficient of variation (rhythm regularity), mean transition magnitude, mean colour velocity, and **lag-1 autocorrelation** of $L^*$ and $C^*$ — high values indicate a smoothly graded arc, values near zero indicate scene-to-scene independence, negative values indicate alternation. Work-level values are broadcast to every scene row so per-title aggregation carries them into the statistics unchanged.

*Terminology.* A *segment* is a stretch between abrupt colour/luminance changes (§3.1). In film these mostly coincide with editorial cuts; in continuous gameplay they mark lighting, area or interface changes. Segment rate is therefore a colour-change rate, not a shot-cutting rate, and should not be reported as editing pace for games.

#### C. Chromatic Diversity (Complexity)
*   **Definition:** The number of unique color clusters ($k$) that represent at least 1% of the weighted pixel mass.
*   **Why:** Distinguishes between "simple" aesthetics (duotone, monochromatic) and "complex" aesthetics (high-fantasy rainbows) regardless of saturation.

---

## 4. Statistical framework (`chromanator figures`)

The statistics module reports at **two levels of analysis**, respecting the nested structure of the data (scenes within titles):

1.  **Scene level — descriptive only.** Scenes within one title share art direction and are not independent observations; running inferential tests on them would constitute pseudo-replication and grossly overstate significance. The module therefore reports scene-level distributions descriptively (violin/KDE plots, summary tables) without p-values.
2.  **Title level — inferential.** Each title is collapsed to the **duration-weighted** mean of its segments (a 2-second segment does not count as much as a 2-minute one; image sets weight every image equally), yielding independent observations (one per game/film). Near-black low-signal segments are excluded first. On these:
    *   **Normality Check:** Shapiro-Wilk per group.
    *   **Hypothesis Testing:** Welch's t-test if both groups are normal, otherwise Mann-Whitney U. The test actually used, its statistic, and both Shapiro p-values are reported.
    *   **Effect Size:** **Hedges' $g$** (Cohen's $d$ with small-sample bias correction), appropriate because the number of titles per group is typically modest.
    *   **Confidence interval for $g$:** percentile bootstrap (5000 resamples of titles within group) when both groups have ≥ 10 titles. Below that, the Hedges–Olkin normal approximation, $SE = \sqrt{(n_1+n_2)/(n_1 n_2) + g^2/(2(n_1+n_2))}$, is used, because with 3–9 titles many bootstrap resamples repeat a single title, the pooled SD collapses toward zero and the percentile interval becomes meaningless (e.g. $[-1208, 0.6]$). The method used is stored per metric (`ci_method`) and stated in the drafted Methods text. A spread that is numerically zero ($\le 10^{-9}$ of the mean's scale) gives an undefined $g$, not an effect of $10^{15}$ standard deviations.
    *   A minimum of 3 titles per group is enforced before any test is run.

---

## 5. Validation and reproducibility

*   **Automated tests** (`pytest`, run on Linux, Windows and macOS by continuous integration): colour-science ground truth (neutral grey → $C^* \approx 0$; greys, black and white are achromatic rather than red; primary hues land in the correct $h_{ab}$ bins; CIEDE2000 matches the Sharma et al. (2005) reference pairs to < 0.01; Lab round trips; one Lab convention across all modules), measurement design (identical settings across comparable presets; mismatch detection; duration-weighted title means; Holm correction; refusal to test underpowered designs; stable effect-size CIs) and the pipeline on synthetic videos with known properties (**determinism**, scene-detection counts, HUD exclusion, letterbox removal, multi-frame sampling, resume correctness, parallel-equals-sequential results, manifest provenance including source colour encoding).
*   **Attention-model validation** against human eye-tracking: [validation.md](validation.md), reproducible with `chromanator validate-saliency`.
*   **Robustness to the weighting:** `chromanator robustness` recomputes the core metrics under several weightings (UNISAL, U²Net, centre prior, uniform) and reports their agreement, so a finding can be shown not to depend on the attention model.
*   **Per-run manifest** (`Data/manifest.json`): Chromanator version and git commit, timestamp, full processing configuration, requested vs. active attention backend, random seed (42), library versions, letterbox crop, and the source's resolution, frame rate, codec and colour encoding (range, transfer, primaries; HDR sources are flagged because OpenCV decodes them without tone mapping).
*   **Declared corpus** (`chromanator corpus`): the grouping variable (`medium`) and metadata (genre, year, studio, source, URL) are declared per title in `corpus.csv` and joined at aggregation time rather than inferred from folder names. Titles without a declared medium are excluded with a warning; groups below 3 titles are refused for inferential testing.
*   **One-command regeneration** (`chromanator run`): batch analysis → aggregation → statistics and figures, so a dataset can be rebuilt deterministically after any change.
*   **Descriptive language is declared heuristic.** Adjectives in narrative reports ("muted", "high-key") come from documented bands, are labelled non-authoritative, and can be replaced with corpus quartiles via `chromanator calibrate`.

### 5.1 Performance Characteristics

Scene detection reads sequentially with frame-skipping (`grab()`) rather than seeking per stride, which avoids repeated keyframe re-decoding: measured **2.1× faster** detection on a 3-minute 30 fps test file with identical cut output (11/11 cuts matching within one stride). Per-scene colorimetry runs three K-Means fits (saliency-weighted, unweighted-ROI, global-dominant) reused across CSV and palette rendering, and the weighted chroma-entropy histogram is fully vectorized.

## 6. Technology Stack


| Component | Technology | Rationale |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Scientific computing ecosystem standard. |
| **Computer Vision** | OpenCV (`cv2`) | Industry standard for image manipulation and histogram calculation. |
| **Deep Learning** | PyTorch (`torch`) | Runs the UNISAL and U²Net attention models. |
| **Clustering** | Scikit-learn | Efficient K-Means implementation with sample weight support. |
| **Visualization** | Matplotlib / Seaborn | Generates publication-ready vector graphics (SVG/PDF). |

## 7. Known limitations

State these in a methods or limitations section when they apply.

*   **Attention is predicted, not measured.** The default model was validated on free viewing of photographs (MIT1003). Game footage, and playing rather than watching, may direct gaze differently; validation on game gaze data is planned ([ROADMAP.md](../ROADMAP.md)). `chromanator robustness` shows whether a finding depends on the attention model at all.
*   **Per-frame attention.** UNISAL runs in its image mode on each sampled frame; motion only enters through the optional motion modulator.
*   **Segments are not shots.** Segmentation finds abrupt colour or luminance changes. In film these are mostly cuts; in continuous gameplay they are lighting, area or interface changes (§3.4-B2).
*   **HUD masking is statistical.** Static chrome and containered widgets are found reliably; a bar sweeping its full track or bare text may be missed. Check `HUD_Mask_Diagnostic.png`, or declare `hud_regions`.
*   **Encoding.** HDR (PQ/HLG) sources are decoded without tone mapping and flagged in the manifest; compression and streaming re-encodes also shift colour. Record the source of each title in `corpus.csv`.
*   **One capture is one path.** A longplay reflects one player's route through a game; analyse several captures where the claim is about the game rather than the playthrough.
