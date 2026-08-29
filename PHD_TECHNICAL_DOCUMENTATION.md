# Chromanator: Technical Documentation for PhD Thesis

**Version:** 2.2 (Validated Thesis Build)
**Date:** July 2026 (v2.2)
**System Type:** Computational Aesthetic Analysis Engine

> **v2.1 correctness note.** Version 2.1 fixed four measurement defects present
> in all earlier builds: (1) a −128 offset erroneously applied to float-path
> CIE Lab a\*/b\* values, which inflated every chroma statistic (a neutral gray
> reported C\* ≈ 181 instead of 0); (2) a ×2 hue scaling that corrupted hue
> histograms above 180°; (3) an incorrect G-term in the CIEDE2000
> implementation; and (4) a silently failing U²Net loader that substituted
> spectral-residual saliency without notice. **Data generated with builds
> < 2.1 must be regenerated before publication.** A ground-truth validation
> suite (`tests/test_validation.py`) now guards all four classes of defect.

---

## 1. Introduction & Rationale

**Chromanator** is a specialized computational engine designed to bridge the analytical gap between linear media (Film/TV) and interactive media (Video Games). 

### 1.1 The Problem
Traditional aesthetic analysis tools typically rely on "Global Average" statistics—calculating the mean RGB values of an entire frame. This approach fails in two key areas relevant to Game Studies:
1.  **Focal Irrelevance:** It treats background noise (e.g., a gray floor taking up 50% of the screen) as equal in importance to the subject (e.g., a bright red character).
2.  **Interface Contamination:** It includes Heads-Up Display (HUD) elements (health bars, mini-maps) in the color data, skewing results towards UI design rather than the game's art direction.

### 1.2 The Solution
Chromanator addresses these issues through **Saliency-Weighted Colorimetry**. By integrating a visual attention model (Saliency Detection), the system creates a "weight map" for every frame, simulating human foveal vision. This ensures that the extracted metrics reflect **what the viewer is actually looking at**, effectively filtering out background noise and non-diegetic elements.

---

## 2. System Architecture

The system is built on a modular Python architecture, utilizing `OpenCV` for image processing, `PyTorch` for deep learning inference, and `Scikit-learn` for clustering.

### 2.1 Core Modules
*   **`AnalysisEngine` (`core/engine.py`):** The central orchestrator. It manages the pipeline: Video $\to$ Scenes $\to$ Frames $\to$ Saliency $\to$ Metrics $\to$ Reports.
*   **`SceneExtractor` (`core/video.py`):** Responsible for temporal segmentation. It parses video streams, detects narrative cuts, and handles artifact removal (HUDs).
*   **`SaliencyEngine` (`core/saliency.py`):** The "Visual Cortex" of the system. It processes frames to generate attention heatmaps.
*   **`AcademicReporter` (`core/reporting.py`):** Synthesizes raw data into natural language narratives and comparative visualization grids.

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

This is a methodological necessity, not cosmetics. Cinematic material is routinely letterboxed (2.39:1 inside 16:9 ≈ 24% of the frame is pure black) whereas gameplay capture usually is not. Measured on pilot trailers, the bars understated the unweighted "dominant" $L^*$ by **5.9–9.6 points** (up to 16.1) and depressed $C^*$, while also inflating $\Delta E_{guidance}$ (whose reference is the unweighted frame mean). Because the bias is systematically stronger for film-like sources, leaving it uncorrected would manifest as a spurious games-vs-films difference. The applied crop is recorded per run in `manifest.json` (`letterbox_crop`).

### 3.2 Artifact Removal (HUD Detection)
For Gameplay analysis, interface elements are excluded by combining three signals over $N=40$ evenly sampled frames:

1.  **Temporal stillness:** per-pixel variance of the luminance (Y) channel; near-zero variance indicates static chrome.
2.  **Edge persistence:** interface widgets retain hard edges at fixed screen positions even while their contents animate, whereas world edges move with the camera. Pixels whose Canny edge response is present in $\geq 80\%$ of samples are treated as interface structure.
3.  **Widget completion:** morphological closing followed by bounding-box filling of connected components inside a border band (the outer 28% of each dimension), so an animated element enclosed by static chrome — a bar inside its frame, blips inside a minimap — is masked together with its container. Oversized components (>22% of frame area) are rejected so the play area cannot be swallowed.

The result is discarded if it would mask more than 35% of the frame, falling back to the stillness-only mask.

**Validation and known limits.** Measured on a synthetic gameplay sequence with a draining health bar, animated minimap blips and a changing ammo counter, pure variance analysis (the pre-2.2 method) masked **0%** of the ammo counter and 16% of the health bar. The combined method masks **100%** of the minimap and ~29% of the ammo counter. A bar that sweeps its entire track remains only partially detected (~19%), because such pixels vary as much as gameplay does — no temporal statistic can separate them. Two mitigations are therefore provided: every run exports `Data/Visuals/HUD_Mask_Diagnostic.png` showing exactly which regions were excluded, and exact regions may be declared per title via `hud_regions` (normalized coordinates), which is the recommended approach for corpus work where HUD layout is known and constant.

### 3.3 Visual Attention Modeling (Saliency)
The system calculates a Saliency Map $S(x,y) \in [0, 1]$ for each keyframe.

*   **Primary Backend (U2Net):** A deep nested U-structure network for salient object detection (Qin et al., 2020, *Pattern Recognition* 106). The architecture is vendored (`core/u2net_arch.py`, Apache-2.0) and the official pre-trained weights (176 MB) load from `models/u2net.pth`. Preprocessing follows the reference implementation: RGB input, 320×320 resize, per-image max scaling, ImageNet mean/std normalization.
*   **Secondary Backend (Spectral Residual):** A frequency-domain algorithm (Hou & Zhang, 2007) used as a lightweight fallback or for purely contrast-based attention.
*   **Backend transparency:** The engine records the *requested* and *actually used* backend per run in `manifest.json` and in the GUI log. A fallback (e.g., missing weights) is reported loudly rather than silently substituted, so the methods section can always state exactly which attention model produced the data.
*   **Fusion:** Optional fusion modes allow blending ($S_{final} = \sqrt{S_{u2net} \cdot S_{spectral}}$) to cover both semantic objects and high-frequency details.
*   **Weight modulators:** The final weight map optionally multiplies saliency by center bias, local contrast, chroma, and inter-frame motion factors (each scaled to $0.6 + 0.4 \cdot f$ so they refine rather than override the attention model). HUD regions are excluded *before* the ROI percentile is computed.

### 3.4 Colorimetry & Metric Extraction
All analysis is performed in the **CIELAB ($L^*a^*b^*$)** color space to ensure perceptual uniformity (Euclidean distance in Lab $\approx$ human perceived color difference). Conversions use OpenCV's float path (sRGB, D65), which yields true CIE Lab values ($L^* \in [0,100]$, $a^*/b^*$ centered at 0). Color differences use CIEDE2000 via scikit-image's reference implementation, validated against the Sharma et al. (2005) published test pairs.

#### A. Weighted Palette Extraction (Dominant Colors)
Dominant colors are extracted using **Weighted K-Means Clustering**:
*   **Input:** Pixels from the ROI.
*   **Weights:** Each pixel $p_i$ is weighted by its saliency value $S(p_i)$.
*   **Algorithm:**
    $$ C = \arg\min_{C} \sum_{i=1}^{N} S(p_i) || x_i - \mu_{c_i} ||^2 $$
    This pulls the cluster centers ($\mu$) towards the *salient* parts of the image, ignoring background dominant colors.

#### B. Saliency Guidance Delta ($\Delta E_{guidance}$)
A novel metric defined for this thesis to quantify "Visual Direction":
$$ \Delta E_{guidance} = || \mu_{weighted} - \mu_{global} || $$
*   **$\\mu_{weighted}$:** The saliency-weighted mean color of the frame.
*   **$\\mu_{global}$:** The unweighted arithmetic mean color of the frame.
*   **Interpretation:** A high $\Delta E$ indicates that the subject (e.g., a hero in a spotlight) is visually distinct from the environment. A low $\Delta E$ implies the subject blends in (camouflage or flat lighting).

#### B2. Temporal Dynamics (Pacing)
Scene-level colorimetry describes *what* a work looks like; these metrics describe *how it moves*, which is where linear and interactive media are expected to diverge most sharply (film grading is composed in arcs; gameplay colour is reactive).

Per transition (scene $n$ relative to $n-1$):
*   $\Delta E_{00}$ between consecutive saliency-weighted mean colours — perceptual magnitude of the cut.
*   $\Delta L^*$, circular hue shift (0–180°), and **palette novelty** = $1 - \sum_i \min(h^{(n)}_i, h^{(n-1)}_i)$ over the normalized hue histograms.
*   **Colour velocity** = $\Delta E_{00}$ divided by the preceding shot's duration (ΔE·s⁻¹).

Per work: cut rate (scenes/min), mean shot length, shot-length coefficient of variation (rhythm regularity), mean transition magnitude, mean colour velocity, and **lag-1 autocorrelation** of $L^*$ and $C^*$ — high values indicate a smoothly graded arc, values near zero indicate scene-to-scene independence, negative values indicate alternation. Work-level values are broadcast to every scene row so per-title aggregation carries them into the statistics unchanged.

#### C. Chromatic Diversity (Complexity)
*   **Definition:** The number of unique color clusters ($k$) that represent at least 1% of the weighted pixel mass.
*   **Why:** Distinguishes between "simple" aesthetics (duotone, monochromatic) and "complex" aesthetics (high-fantasy rainbows) regardless of saturation.

---

## 4. Statistical Framework (`visualize_thesis.py`)

The thesis visualization module reports at **two levels of analysis**, respecting the nested structure of the data (scenes within titles):

1.  **Scene level — descriptive only.** Scenes within one title share art direction and are not independent observations; running inferential tests on them would constitute pseudo-replication and grossly overstate significance. The module therefore reports scene-level distributions descriptively (violin/KDE plots, summary tables) without p-values.
2.  **Title level — inferential.** Each title is collapsed to its mean, yielding independent observations (one per game/film). On these:
    *   **Normality Check:** Shapiro-Wilk per group.
    *   **Hypothesis Testing:** Welch's t-test if both groups are normal, otherwise Mann-Whitney U. The test actually used, its statistic, and both Shapiro p-values are reported.
    *   **Effect Size:** **Hedges' $g$** (Cohen's $d$ with small-sample bias correction), appropriate because the number of titles per group is typically modest.
    *   A minimum of 3 titles per group is enforced before any test is run.

---

## 5. Validation & Reproducibility

*   **Ground-truth test suite** (`tests/test_validation.py`, 18 tests): neutral gray → $C^* \approx 0$; primary hues land in correct histogram bins; CIEDE2000 matches the Sharma et al. (2005) reference pairs to <0.01; Lab round-trips; saliency weighting demonstrably shifts palettes toward salient regions; entropy ordering; Lab-convention consistency across *all* modules; Holm correction properties; refusal to test underpowered designs.
*   **Pipeline test suite** (`tests/test_engine.py`, 11 tests): covers the orchestrator and scene detector against synthetic videos with known properties — **determinism** (identical numbers on re-run, a prerequisite for any reproducibility claim), golden-value range checks, an end-to-end greyscale→$C^*\approx0$ guard, scene-detection counts, keyframe bounds, multi-frame sampling, HUD exclusion from the ROI, temporal-column consistency, manifest provenance, and **resume correctness** (no scene loss, transitions rebuilt across the seam).
*   Run both with `python -m pytest tests/ -v`, or individually with `python tests/test_validation.py` / `python tests/test_engine.py`.
*   **Descriptive language is declared heuristic.** The adjectives in narrative reports ("muted", "high-key") come from documented conventional bands, are labelled as non-authoritative in every generated report, and can be replaced with corpus-derived quartiles via `python tools/calibrate_reporting.py -i <master.csv>`, after which scenes are described relative to the actual distribution of the study corpus.
*   **Per-run manifest** (`Data/manifest.json`): records Chromanator version, timestamp, full processing configuration, requested vs. active saliency backend, random seed (42), and exact library versions (Python, NumPy, OpenCV, pandas, scikit-learn, PyTorch, CUDA availability) — sufficient to reproduce or audit any run.
*   **Backend robustness analysis** (`tools/robustness_check.py`): computes all core metrics under both saliency backends on a frame sample and reports Pearson/Spearman agreement, quantifying how sensitive conclusions are to the choice of attention model.
*   **One-command pipeline** (`analyze.py`): batch analysis → master-CSV aggregation → charts + statistics, so the entire dataset can be regenerated deterministically after any change.
*   **Declared corpus** (`tools/corpus.py`): the grouping variable (`medium`) and descriptive metadata (genre, year, studio, source, URL) are declared per title in `corpus.csv` and joined at aggregation time, rather than inferred from folder names. Titles with no declared medium are excluded from comparisons with an explicit warning, and group sizes below 3 titles are flagged as inadequate for inferential testing. This makes the corpus itself a citable, auditable artifact of the study.
*   **Automated intake**: `tools/youtube_runner.py` processes URL queues, playlists and per-URL clip ranges (`URL | 5:00-25:00`); `tools/watch_folder.py` analyzes recordings dropped into a folder once their size stabilizes. Both reuse a single loaded saliency model across items.

### 5.0b Validation of the Attention Model (`tools/validate_saliency.py`)

The premise that computational saliency approximates viewer attention is tested
directly against human eye-tracking data (MIT1003; Judd et al., 2009) using the
standard benchmark metrics (AUC-Judd, NSS, CC, SIM). Measured on 120 images:

| Backend | AUC-Judd | NSS | CC | SIM |
| :--- | ---: | ---: | ---: | ---: |
| U²Net | 0.749 | 0.99 | 0.278 | 0.292 |
| Spectral residual | 0.678 | 0.57 | 0.151 | 0.249 |
| *Chance* | *0.500* | *0.00* | *0.000* | — |

Both backends predict human fixations above chance, and U²Net outperforms the
frequency-domain baseline on every metric — which justifies its use as the
primary backend. These values are below dedicated gaze-prediction models and
below the human inter-observer ceiling (AUC ≈ .92), as expected: U²Net is a
salient-*object* segmentation network, not a fixation model. The honest claim
the data supports is therefore *"attention-approximating"*, not *"gaze-equivalent"*,
and the benchmark domain (natural photographs) differs from rendered game
footage — both points belong in the limitations section.

### 5.1 Performance Characteristics

Scene detection reads sequentially with frame-skipping (`grab()`) rather than seeking per stride, which avoids repeated keyframe re-decoding: measured **2.1× faster** detection on a 3-minute 30 fps test file with identical cut output (11/11 cuts matching within one stride). Per-scene colorimetry runs three K-Means fits (saliency-weighted, unweighted-ROI, global-dominant) reused across CSV and palette rendering, and the weighted chroma-entropy histogram is fully vectorized.

## 6. Technology Stack


| Component | Technology | Rationale |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Scientific computing ecosystem standard. |
| **Computer Vision** | OpenCV (`cv2`) | Industry standard for image manipulation and histogram calculation. |
| **Deep Learning** | PyTorch (`torch`) | Required for the U2Net neural network backend. |
| **Clustering** | Scikit-learn | Efficient K-Means implementation with sample weight support. |
| **Visualization** | Matplotlib / Seaborn | Generates publication-ready vector graphics (SVG/PDF). |
