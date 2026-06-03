# Chromanator: Technical Documentation for PhD Thesis

**Version:** 2.0 (Thesis Build)
**Date:** January 2026
**System Type:** Computational Aesthetic Analysis Engine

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

### 3.2 Artifact Removal (HUD Detection)
For Gameplay analysis, static UI elements are removed via **Temporal Variance Analysis**:
1.  **Sampling:** The engine samples $N=40$ frames evenly distributed across the video duration.
2.  **Variance Calculation:** Computes the per-pixel variance of the Luminance (Y) channel across these samples.
3.  **Masking:** Pixels with variance $\sigma^2 \approx 0$ are identified as static. A binary "Keep Mask" is generated, effectively "green-screening" out the HUD.

### 3.3 Visual Attention Modeling (Saliency)
The system calculates a Saliency Map $S(x,y) \in [0, 1]$ for each keyframe.

*   **Primary Backend (U2Net):** A deep U-Net architecture trained on salient object detection. It is robust to texture and semantic context.
*   **Secondary Backend (Spectral Residual):** A frequency-domain algorithm (Hou & Zhang, 2007) used as a lightweight fallback or for purely contrast-based attention.
*   **Fusion:** Optional fusion modes allow blending ($S_{final} = \sqrt{S_{u2net} \cdot S_{spectral}}$) to cover both semantic objects and high-frequency details.

### 3.4 Colorimetry & Metric Extraction
All analysis is performed in the **CIELAB ($L^*a^*b^*$)** color space to ensure perceptual uniformity (Euclidean distance in Lab $\approx$ human perceived color difference).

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

#### C. Chromatic Diversity (Complexity)
*   **Definition:** The number of unique color clusters ($k$) that represent at least 1% of the weighted pixel mass.
*   **Why:** Distinguishes between "simple" aesthetics (duotone, monochromatic) and "complex" aesthetics (high-fantasy rainbows) regardless of saturation.

---

## 4. Statistical Framework (`visualize_thesis.py`)

The thesis visualization module performs automated statistical verification between groups (e.g., "Games" vs "Movies"):

1.  **Normality Check:** Shapiro-Wilk test on sample distributions.
2.  **Hypothesis Testing:**
    *   If Normal: **Independent T-Test**.
    *   If Non-Normal: **Mann-Whitney U Test**.
3.  **Effect Size:** **Cohen's $d$** is calculated to quantify the *magnitude* of the difference, not just the statistical significance.
    $$ d = \frac{\\bar{x}_1 - \\bar{x}_2}{s_{pooled}} $$

---

## 5. Technology Stack

| Component | Technology | Rationale |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Scientific computing ecosystem standard. |
| **Computer Vision** | OpenCV (`cv2`) | Industry standard for image manipulation and histogram calculation. |
| **Deep Learning** | PyTorch (`torch`) | Required for the U2Net neural network backend. |
| **Clustering** | Scikit-learn | Efficient K-Means implementation with sample weight support. |
| **Visualization** | Matplotlib / Seaborn | Generates publication-ready vector graphics (SVG/PDF). |
