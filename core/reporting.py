import os
import numpy as np
import cv2
import pandas as pd
from typing import Dict, Any, List, Optional
from .utils import ensure_dir

class AcademicReporter:
    def __init__(self):
        pass

    def generate_narrative(self, scene_idx: int, timestamp: str, metrics: Dict[str, Any]) -> str:
        """
        Generates a natural language description of the scene's color dynamics for the thesis.
        """
        # Extract metrics
        luma = metrics.get('avg_L', 0)
        chroma = metrics.get('avg_C', 0)
        diversity = metrics.get('chromatic_diversity', 0)
        entropy = metrics.get('chroma_entropy', 0)
        roi_pct = metrics.get('roi_effective_percent', 0)
        
        # 1. Luminance Description
        if luma < 20: l_desc = "very dark (low-key)"
        elif luma < 40: l_desc = "shadow-dominated"
        elif luma < 60: l_desc = "balanced exposure"
        elif luma < 80: l_desc = "bright (high-key)"
        else: l_desc = "near-white/overexposed"
        
        # 2. Chroma Description
        if chroma < 10: c_desc = "monochromatic/desaturated"
        elif chroma < 30: c_desc = "muted colors"
        elif chroma < 50: c_desc = "moderate saturation"
        else: c_desc = "vivid, highly saturated"
        
        # 3. Complexity/Diversity
        if diversity < 4: d_desc = "simple, unified palette"
        elif diversity < 8: d_desc = "moderately varied palette"
        else: d_desc = "complex, chaotic color scheme"
        
        # 4. Saliency/Attention
        if roi_pct < 10: s_desc = "highly focused (small ROI)"
        elif roi_pct < 30: s_desc = "subject-oriented"
        else: s_desc = "broad/environmental focus"

        text = (
            f"Scene {scene_idx} ({timestamp}): "
            f"Visually {l_desc} with {c_desc}. "
            f"The composition exhibits a {d_desc} (Diversity Index: {diversity}, Entropy: {entropy:.2f}). "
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
        mean_guidance = df_results.get('saliency_guidance_delta', pd.Series([0])).mean()

        # Descriptions
        l_desc = "High-Key" if mean_l > 60 else "Low-Key" if mean_l < 40 else "Balanced"
        c_desc = "Vibrant" if mean_c > 35 else "Muted" if mean_c < 20 else "Natural"
        
        # Hue Dominance (if available)
        hue_desc = ""
        if 'hue_hist' in df_results.columns:
            # Reconstruct global histogram (assuming hue_hist was stored as list/array in DF, which is tricky in CSV)
            # Actually, hue_hist in CSV is usually flattened or lost. 
            # We'll skip specific Hue analysis for text unless we re-parse.
            pass

        report = (
            "GLOBAL AESTHETIC ANALYSIS\n"
            "=========================\n"
            f"Overview: The content presents a {l_desc} visual style ({mean_l:.1f} avg L*) "
            f"with {c_desc} color saturation ({mean_c:.1f} avg C*).\n\n"
            "Metrics Summary:\n"
            f"- Average Luminance: {mean_l:.2f} (SD: {df_results['avg_L'].std():.2f})\n"
            f"- Average Chroma:    {mean_c:.2f} (SD: {df_results['avg_C'].std():.2f})\n"
            f"- Color Complexity:  {mean_div:.1f} average distinct clusters\n"
            f"- Visual Guidance:   {mean_guidance:.2f} (Strength of focal color contrast)\n\n"
            "Interpretation:\n"
            f"The visual identity is characterized by {l_desc.lower()} lighting and {c_desc.lower()} tones. "
            f"The visual guidance score of {mean_guidance:.2f} suggests "
            f"{'strong' if mean_guidance > 15 else 'subtle'} direction of viewer attention through color."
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
        
        # Resize inputs to match frame_rgb if needed (simple robust check)
        def _resize(img, target_h, target_w):
            if img.shape[:2] != (target_h, target_w):
                return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
            return img

        # 1. Top Left: Original
        tl = frame_rgb

        # 2. Top Right: Saliency Map (False Color)
        # Normalize saliency to 0-255 uint8
        sal_norm = saliency_map.astype(np.float32)
        if sal_norm.max() <= 1.0: sal_norm *= 255.0
        sal_u8 = np.clip(sal_norm, 0, 255).astype(np.uint8)
        tr = cv2.applyColorMap(sal_u8, cv2.COLORMAP_INFERNO)
        tr = cv2.cvtColor(tr, cv2.COLOR_BGR2RGB) # OpenCV gives BGR
        tr = _resize(tr, h, w)

        # 3. Bottom Left: Final Weight Map (Grayscale/Viridis)
        w_norm = weight_map.astype(np.float32)
        if w_norm.max() <= 1.0: w_norm *= 255.0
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


