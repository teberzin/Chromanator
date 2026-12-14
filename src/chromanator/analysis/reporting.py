import os
import json
import numpy as np
import cv2
import pandas as pd
from typing import Dict, Any, Optional

# ==============================================================================
# Descriptive thresholds
#
# These convert numbers into words ("muted", "high-key") for the human-readable
# report. They are HEURISTIC LABELS, not measurements, and carry no empirical
# authority — every generated report says so explicitly.
#
# Provenance of the defaults:
#   L*  bands follow the conventional CIE lightness reading (0 = black,
#       50 = mid, 100 = white), split into fifths.
#   C*  bands are pragmatic: sRGB surface colours in normal footage rarely
#       exceed C* ~ 60; the fully saturated primaries sit near 100-135.
#   Diversity/guidance bands are arbitrary and should not be cited.
#
# For anything quantitative, prefer CORPUS-CALIBRATED mode: run
#   chromanator calibrate -i outputs/master_data.csv
# which writes reporting_calibration.json with the quartiles of YOUR corpus, so
# a scene is described relative to the distribution it actually belongs to.
# ==============================================================================
DEFAULT_THRESHOLDS = {
    "luma": [(20, "very dark (low-key)"), (40, "shadow-dominated"),
             (60, "balanced exposure"), (80, "bright (high-key)"),
             (float("inf"), "near-white/overexposed")],
    "chroma": [(10, "monochromatic/desaturated"), (30, "muted colors"),
               (50, "moderate saturation"), (float("inf"), "vivid, highly saturated")],
    "diversity": [(4, "simple, unified palette"), (8, "moderately varied palette"),
                  (float("inf"), "complex, chaotic color scheme")],
}

CALIBRATION_FILENAME = "reporting_calibration.json"

_HEURISTIC_NOTE = (
    "NOTE: Descriptive labels below (e.g. 'muted', 'high-key') are heuristic "
    "conventions for readability, not validated categories. Cite the numeric "
    "values, not the adjectives."
)


def load_calibration(path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Load corpus-derived quartiles if a calibration file is available."""
    if path is None:
        path = os.path.join(os.getcwd(), CALIBRATION_FILENAME)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _describe(value: float, bands) -> str:
    if value is None or not np.isfinite(value):
        return "undetermined"
    for edge, label in bands:
        if value < edge:
            return label
    return bands[-1][1]


def _describe_calibrated(value: float, quartiles) -> str:
    """
    Corpus-relative position: where this value sits in YOUR dataset.
    Returns a short phrase intended to follow a noun, e.g. "chroma <phrase>".
    """
    if value is None or not np.isfinite(value) or not quartiles:
        return "undetermined"
    q1, q2, q3 = quartiles
    if value < q1:
        return "in the lowest quartile for this corpus"
    if value < q2:
        return "below the corpus median"
    if value < q3:
        return "above the corpus median"
    return "in the highest quartile for this corpus"


class AcademicReporter:
    def __init__(self, calibration: Optional[Dict[str, Any]] = None):
        # If a corpus calibration exists, descriptions become distribution-
        # relative instead of relying on hard-coded cutoffs.
        self.calibration = calibration if calibration is not None else load_calibration()

    def generate_narrative(self, scene_idx: int, timestamp: str, metrics: Dict[str, Any]) -> str:
        """
        Generates a natural language description of the scene's colour dynamics.
        """
        # Extract metrics
        luma = metrics.get('avg_L', 0)
        chroma = metrics.get('avg_C', 0)
        diversity = metrics.get('chromatic_diversity', 0)
        entropy = metrics.get('chroma_entropy', 0)
        roi_pct = metrics.get('roi_effective_percent', 0)
        
        cal = self.calibration or {}
        calibrated = bool(cal.get("avg_L") and cal.get("avg_C"))

        # 4. Saliency/Attention
        if roi_pct < 10:
            s_desc = "highly focused (small ROI)"
        elif roi_pct < 30:
            s_desc = "subject-oriented"
        else:
            s_desc = "broad/environmental focus"

        if calibrated:
            # Distribution-relative wording (needs a different sentence shape
            # than the adjective form, or it reads as broken English).
            l_desc = _describe_calibrated(luma, cal["avg_L"])
            c_desc = _describe_calibrated(chroma, cal["avg_C"])
            d_desc = _describe_calibrated(diversity, cal.get("chromatic_diversity"))
            text = (
                f"Scene {scene_idx} ({timestamp}): "
                f"Lightness {l_desc} (L*={luma:.1f}); chroma {c_desc} (C*={chroma:.1f}). "
                f"Palette complexity {d_desc} "
                f"(Diversity Index: {diversity}, Entropy: {entropy:.2f}). "
                f"The attention model indicates a {s_desc}, covering {roi_pct:.1f}% of the frame."
            )
        else:
            l_desc = _describe(luma, DEFAULT_THRESHOLDS["luma"])
            c_desc = _describe(chroma, DEFAULT_THRESHOLDS["chroma"])
            d_desc = _describe(diversity, DEFAULT_THRESHOLDS["diversity"])
            text = (
                f"Scene {scene_idx} ({timestamp}): "
                f"Visually {l_desc} with {c_desc}. "
                f"The composition exhibits a {d_desc} "
                f"(Diversity Index: {diversity}, Entropy: {entropy:.2f}). "
                f"The attention model indicates a {s_desc}, covering {roi_pct:.1f}% of the frame."
            )
        return text

    def generate_global_narrative(self, df_results) -> str:
        """
        Summarizes the entire video's aesthetic profile.
        """
        if df_results.empty:
            return "No data available for global analysis."

        # Aggregates
        mean_l = df_results['avg_L'].mean()
        mean_c = df_results['avg_C'].mean()
        mean_div = df_results['chromatic_diversity'].mean()
        mean_guidance = df_results.get('figure_ground_dE00', pd.Series([np.nan])).mean()
        mean_achrom = df_results.get('achromatic_share', pd.Series([np.nan])).mean()

        # Descriptions
        l_desc = "High-Key" if mean_l > 60 else "Low-Key" if mean_l < 40 else "Balanced"
        c_desc = "Vibrant" if mean_c > 35 else "Muted" if mean_c < 20 else "Natural"


        # Temporal / pacing summary (constant per work when present)
        pacing = ""
        if 'mean_delta_e' in df_results.columns and df_results['mean_delta_e'].notna().any():
            spm = df_results.get('scenes_per_minute', pd.Series([np.nan])).iloc[0]
            mde = df_results['mean_delta_e'].iloc[0]
            vel = df_results.get('mean_color_velocity', pd.Series([np.nan])).iloc[0]
            acl = df_results.get('luminance_autocorr', pd.Series([np.nan])).iloc[0]
            cvd = df_results.get('cv_scene_duration', pd.Series([np.nan])).iloc[0]
            continuity = ("continuous (successive scenes resemble one another)"
                          if np.isfinite(acl) and acl > 0.3 else
                          "discontinuous (successive scenes differ sharply)"
                          if np.isfinite(acl) and acl < -0.1 else
                          "largely independent between scenes")
            pacing = (
                "\nTemporal Dynamics (colour segments = stretches between abrupt\n"
                "colour/luminance changes; in gameplay these are not camera cuts):\n"
                f"- Segment Rate:       {spm:.2f} segments/minute\n"
                f"- Segment-Length CV:  {cvd:.2f} (0 = metronomic, higher = varied)\n"
                f"- Transition Size:    {mde:.2f} mean CIEDE2000 between scenes\n"
                f"- Colour Velocity:    {vel:.2f} ΔE per second\n"
                f"- Luminance Continuity (lag-1): {acl:+.2f} — {continuity}\n"
            )

        report = (
            "GLOBAL AESTHETIC ANALYSIS\n"
            "=========================\n"
            f"{_HEURISTIC_NOTE}\n\n"
            f"Overview: The content presents a {l_desc} visual style ({mean_l:.1f} avg L*) "
            f"with {c_desc} color saturation ({mean_c:.1f} avg C*).\n\n"
            "Metrics Summary:\n"
            f"- Average Luminance: {mean_l:.2f} (SD: {df_results['avg_L'].std():.2f})\n"
            f"- Average Chroma:    {mean_c:.2f} (SD: {df_results['avg_C'].std():.2f})\n"
            f"- Color Complexity:  {mean_div:.1f} average distinct clusters\n"
            f"- Achromatic Share:  {mean_achrom:.2f} (share of attended area with C* < 6)\n"
            f"- Figure-Ground dE00: {mean_guidance:.2f} (attended colour vs whole-frame colour)\n"
            f"{pacing}\n"
            "Interpretation:\n"
            f"The visual identity is characterized by {l_desc.lower()} lighting and {c_desc.lower()} tones. "
            f"The figure-ground contrast of {mean_guidance:.2f} (CIEDE2000) is the perceptual "
            f"distance between the attention-weighted mean colour and the mean colour of the "
            f"whole picture area."
        )
        return report

    def create_methodology_grid(self, 
                                frame_rgb: np.ndarray, 
                                saliency_map: np.ndarray, 
                                weight_map: np.ndarray, 
                                palette_img: np.ndarray) -> np.ndarray:
        """
        Creates a 2x2 grid for academic explanation:
        [ Original Frame ] [ Raw Saliency Map ]
        [ Weighted Mask  ] [ Palette Strip    ]
        """
        h, w = frame_rgb.shape[:2]
        
        # Resize inputs to match frame_rgb if needed
        def _resize(img, target_h, target_w):
            if img.shape[:2] != (target_h, target_w):
                return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
            return img

        # 1. Top Left: Original
        tl = frame_rgb

        # 2. Top Right: Saliency Map (False Color)
        # Normalize saliency to 0-255 uint8
        sal_norm = saliency_map.astype(np.float32)
        if sal_norm.max() <= 1.0:
            sal_norm *= 255.0
        sal_u8 = np.clip(sal_norm, 0, 255).astype(np.uint8)
        tr = cv2.applyColorMap(sal_u8, cv2.COLORMAP_INFERNO)
        tr = cv2.cvtColor(tr, cv2.COLOR_BGR2RGB) # OpenCV gives BGR
        tr = _resize(tr, h, w)

        # 3. Bottom Left: Final Weight Map (Grayscale/Viridis)
        w_norm = weight_map.astype(np.float32)
        if w_norm.max() <= 1.0:
            w_norm *= 255.0
        w_u8 = np.clip(w_norm, 0, 255).astype(np.uint8)
        bl = cv2.applyColorMap(w_u8, cv2.COLORMAP_VIRIDIS)
        bl = cv2.cvtColor(bl, cv2.COLOR_BGR2RGB)
        bl = _resize(bl, h, w)

        # 4. Bottom Right: Palette (Placed on black or white background)
        # We stretch the palette image to fill the quadrant
        br = _resize(palette_img, h, w)
        
        # Combine
        top = np.hstack([tl, tr])
        bot = np.hstack([bl, br])
        grid = np.vstack([top, bot])
        
        return grid

    def create_aesthetic_overlay(self,
                                 frame_rgb: np.ndarray,
                                 roi_mask: np.ndarray,
                                 contour_color: tuple = (255, 165, 0),  # Orange
                                 alpha_smooth: float = 1.5) -> np.ndarray:
        """
        Creates a "Pleasantville" style overlay:
        - Background: Grayscale
        - Foreground: Color (masked by Top-X% ROI)
        - Contour: Thin line around the ROI for precision
        
        This replaces the noisy rainbow heatmap.
        """
        h, w = frame_rgb.shape[:2]
        
        # 1. Resize Mask to Match Frame (Nearest Neighbor for crispness before smoothing)
        mask_full = cv2.resize(roi_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        
        # 2. Create Grayscale Background
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        # Dim the background slightly to make color pop
        gray_rgb = (gray_rgb * 0.7).astype(np.uint8)

        # 3. Create Smooth Alpha Mask
        mask_f = mask_full.astype(np.float32)
        if alpha_smooth > 0:
            # Soften edges slightly
            mask_f = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=alpha_smooth, sigmaY=alpha_smooth)
        
        mask_3c = mask_f[..., None]
        
        # 4. Composite: Color * Mask + Gray * (1-Mask)
        # We work in float for blending
        fg = frame_rgb.astype(np.float32)
        bg = gray_rgb.astype(np.float32)
        
        out = (fg * mask_3c + bg * (1.0 - mask_3c))
        out = np.clip(out, 0, 255).astype(np.uint8)
        
        # 5. Add Contours (for "Contour-only" precision)
        # Find contours on the binary mask
        contours, _ = cv2.findContours(mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, contour_color, 2) # Thickness 2
        
        return out




def methods_paragraph(profile) -> str:
    """Methods text for a preset's measurement settings, ready to paste into
    a paper and edit. States only what the instrument does."""
    from chromanator._version import __version__
    pc = profile.processing
    sal = {"unisal": "the UNISAL eye-fixation model (Droste et al., 2020)",
           "u2net": "a U\u00b2-Net salient-object model",
           "spectral_residual": "spectral-residual saliency"}.get(
        pc.saliency_backend, pc.saliency_backend)
    mods = [n for n, on in (("centre bias", pc.weight_center),
                            ("local contrast", pc.weight_contrast),
                            ("chroma", pc.weight_chroma),
                            ("motion", pc.weight_motion)) if on]
    if len(mods) > 1:
        mods = [", ".join(mods[:-1]) + " and " + mods[-1]]
    mod_txt = (", modulated by " + mods[0]) if mods else ""
    still = getattr(profile, "content_type", "") == "stills"
    if still:
        unit = ("Each image was analysed as one unit; image order carries no time, "
                "so no temporal measures were computed. ")
    else:
        unit = (f"Videos were divided into colour segments with a cut threshold of "
                f"{pc.cut_sensitivity} and a minimum segment length of "
                f"{pc.min_scene_duration:g} s. Each segment was represented by "
                f"{pc.frames_per_scene} frame{'s' if pc.frames_per_scene != 1 else ''} "
                f"spread across its duration, and frame measures were averaged. ")
    hud = (" Static interface elements (HUD) were detected over time and excluded "
           "from every measurement." if pc.detect_hud else "")
    return (
        f"Colour was measured with Chromanator {__version__}. "
        f"Frames were scaled to {pc.max_resolution} px on the short side after "
        f"letterbox bars were removed. {unit}"
        f"Pixels were converted to CIELAB (D65) and described in L*, C*ab and "
        f"h_ab; pixels with C*ab < {pc.achromatic_chroma:g} were treated as "
        f"achromatic and excluded from hue statistics. Attention weights were "
        f"computed with {sal}{mod_txt}; the region of interest was the top "
        f"{pc.saliency_roi_percent}% of the weight map. Palettes were extracted "
        f"with weighted k-means (k = {pc.palette_k}) in CIELAB, and colour "
        f"differences are CIEDE2000. Segments with mean L* below "
        f"{pc.low_signal_L:g} were flagged as low-signal (fades, black frames) "
        f"and excluded from statistics. Each title's value is the "
        f"duration-weighted mean over its segments, and titles are the unit of "
        f"inference.{hud}"
    )
