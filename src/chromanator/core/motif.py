"""Colour-motif coverage: how much of a frame matches named reference colours.

A motif is a named CIELAB colour with a CIEDE2000 tolerance, for example a
franchise's signature colour taken from a style guide or logo. For a frame,
`analyze_motifs_on_mask` reports the share of pixels within tolerance, in the
attended region (optionally attention-weighted) and over the full frame;
`render_motif_overlay` shows where the matches are.

    lib = MotifLibrary.from_text("SignalRed; 50 70 50; 12\nAcidGreen; 75 -60 60; 15")
    coverage = analyze_motifs_on_mask(rgb, roi_mask, lib, saliency_map=w)

This is a library API; the franchise features on the roadmap build on it.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Optional
import numpy as np
import cv2


# ---------------------------
# ΔE2000
# ---------------------------
# Uses the validated CIEDE2000 implementation from chromanator.core.color_metrics,
# chunked so that full frames (H*W x M) do not exhaust memory.
from chromanator.core.color_metrics import _delta_e_ciede2000 as _de00_pairwise


def _delta_e_ciede2000(lab1: np.ndarray, lab2: np.ndarray,
                       chunk: int = 200_000) -> np.ndarray:
    """CIEDE2000 between lab1 [N,3] and lab2 [M,3] -> [N,M] float32."""
    lab1 = np.asarray(lab1, dtype=np.float64).reshape(-1, 3)
    lab2 = np.asarray(lab2, dtype=np.float64).reshape(-1, 3)
    out = np.empty((lab1.shape[0], lab2.shape[0]), dtype=np.float32)
    for i in range(0, lab1.shape[0], chunk):
        out[i:i + chunk] = _de00_pairwise(lab1[i:i + chunk], lab2)
    return out


# ---------------------------
# Motif data and library
# ---------------------------
@dataclass
class Motif:
    name: str
    L: float
    a: float
    b: float
    tol: float

    @property
    def lab(self) -> np.ndarray:
        return np.array([self.L, self.a, self.b], dtype=np.float32)


class MotifLibrary:
    def __init__(self, motifs: Optional[List[Motif]] = None):
        self.motifs: List[Motif] = motifs or []

    def __len__(self) -> int:
        return len(self.motifs)

    def __iter__(self):
        return iter(self.motifs)

    def add(self, name: str, L: float, a: float, b: float, tol: float):
        self.motifs.append(Motif(name=name, L=float(L), a=float(a), b=float(b), tol=float(tol)))

    @staticmethod
    def from_text(text: str) -> "MotifLibrary":
        """
        Parse motifs from multiline text: "Name; L a b; tol"
        Example:
            MindFlayerPurple; 40 60 -40; 12
            AcidGreen; 75 -60 60; 15
        """
        motifs: List[Motif] = []
        for line in (text or "").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):  # skip empty/comments
                continue
            try:
                parts = [p.strip() for p in line.split(";")]
                assert 2 <= len(parts) <= 3
                name = parts[0]
                lab = [float(x) for x in parts[1].split()]
                assert len(lab) == 3
                if len(parts) == 3:
                    tol = float(parts[2])
                else:
                    tol = 12.0  # sensible default
                motifs.append(Motif(name=name, L=lab[0], a=lab[1], b=lab[2], tol=tol))
            except Exception as e:
                raise ValueError(f"Failed to parse motif line: '{line}' ({e})") from e
        return MotifLibrary(motifs)


# ---------------------------
# Helpers
# ---------------------------
def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    # Float-path cvtColor already returns true CIE Lab (L* 0..100, a*/b*
    # centered at 0). The +128 offset applies only to uint8 input, so
    # subtracting it here shifted every colour by -128 and inflated chroma.
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)


def _masked_flat_lab(lab: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = (mask > 0)
    if m.ndim == 3:
        m = m[..., 0] > 0
    return lab[m].reshape(-1, 3).astype(np.float32)


def _weights_from_map(mask: np.ndarray, saliency_map: Optional[np.ndarray]) -> np.ndarray:
    m = (mask > 0)
    if m.ndim == 3:
        m = m[..., 0] > 0
    if saliency_map is None:
        w = np.ones(m.sum(), dtype=np.float32)
    else:
        w = saliency_map.astype(np.float32)[m]
        w = np.maximum(0.0, w)
    s = float(w.sum())
    if s <= 0:
        w[:] = 1.0
        s = float(w.size)
    return (w / s).astype(np.float32)


# ---------------------------
# Public: motif analysis
# ---------------------------
def analyze_motifs_on_mask(rgb: np.ndarray,
                           mask: np.ndarray,
                           motifs: MotifLibrary,
                           saliency_map: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Compute ROI and full-frame motif coverage:
      For each motif 'X':
        - X_roi_percent                : 100 * (#ROI pixels within ΔE<=tol) / #ROI pixels
        - X_roi_weighted_percent       : 100 * Σ(W over ROI hits) / Σ(W over ROI)         (if saliency_map provided)
        - X_full_percent               : 100 * (#frame pixels within ΔE<=tol) / #frame pixels
    Returns a flat dict with metrics for all motifs. (Keys stable for CSV.)
    """
    H, W = rgb.shape[:2]
    total_px = float(H * W + 1e-8)

    lab = _rgb_to_lab(rgb)

    # Full-frame arrays (unmasked)
    lab_flat = lab.reshape(-1, 3).astype(np.float32)

    # ROI arrays
    roi_lab = _masked_flat_lab(lab, mask)
    roi_px = max(1.0, float(roi_lab.shape[0]))

    # Weights for ROI
    roi_w = _weights_from_map(mask, saliency_map) if roi_lab.shape[0] > 0 else np.zeros((0,), dtype=np.float32)

    out: Dict[str, float] = {}

    if len(motifs) == 0:
        return out

    # Prepare motif matrix [M,3]
    motif_labs = np.stack([m.lab for m in motifs], axis=0).astype(np.float32)  # Mx3
    motif_tols = np.array([m.tol for m in motifs], dtype=np.float32)           # M

    # ΔE for ROI
    if roi_lab.shape[0] > 0:
        dE_roi = _delta_e_ciede2000(roi_lab, motif_labs)  # [N_roi, M]
        # Bool hits per motif
        hits_roi = (dE_roi <= motif_tols[None, :])        # [N_roi, M]
        # Unweighted coverage (% of ROI pixels)
        cov_roi = hits_roi.sum(axis=0).astype(np.float32) / roi_px * 100.0     # [M]
        # Weighted coverage (saliency-weighted)
        if roi_w.size > 0:
            w_cov = (hits_roi * roi_w[:, None]).sum(axis=0) / max(1e-8, roi_w.sum())
            cov_roi_w = (w_cov * 100.0).astype(np.float32)                     # [M]
        else:
            cov_roi_w = np.zeros_like(cov_roi, dtype=np.float32)
    else:
        cov_roi = np.zeros((len(motifs),), dtype=np.float32)
        cov_roi_w = np.zeros_like(cov_roi)

    # ΔE for full frame (for context)
    dE_full = _delta_e_ciede2000(lab_flat, motif_labs)      # [H*W, M]
    hits_full = (dE_full <= motif_tols[None, :])
    cov_full = hits_full.sum(axis=0).astype(np.float32) / total_px * 100.0     # [M]

    # Write named keys
    for j, m in enumerate(motifs):
        out[f"{m.name}_roi_percent"] = float(cov_roi[j])
        out[f"{m.name}_roi_weighted_percent"] = float(cov_roi_w[j])
        out[f"{m.name}_full_percent"] = float(cov_full[j])

    return out


# ---------------------------
# Optional: overlay rendering
# ---------------------------
def render_motif_overlay(rgb: np.ndarray,
                         motifs: MotifLibrary,
                         mask: Optional[np.ndarray],
                         saliency_map: Optional[np.ndarray] = None,
                         alpha: float = 0.55) -> np.ndarray:
    """
    Create a qualitative overlay: for the strongest-matching motif at each pixel,
    tint the pixel with the motif's hue (stronger when ΔE is small). Mask optional.
    Not used by default anywhere—safe helper for research QA.
    """
    H, W = rgb.shape[:2]
    lab = _rgb_to_lab(rgb)
    lab_flat = lab.reshape(-1, 3).astype(np.float32)

    if len(motifs) == 0:
        return rgb.copy()

    motif_labs = np.stack([m.lab for m in motifs], axis=0).astype(np.float32)  # Mx3
    dE = _delta_e_ciede2000(lab_flat, motif_labs)  # [N, M]
    best_idx = np.argmin(dE, axis=1)
    best_de = dE[np.arange(dE.shape[0]), best_idx]  # [N]

    # Confidence 0..1 (1 when ΔE is 0; fades at ~tol)
    tols = np.array([m.tol for m in motifs], dtype=np.float32)
    tol_per_px = tols[best_idx]
    conf = np.clip(1.0 - (best_de / (tol_per_px + 1e-6)), 0.0, 1.0).astype(np.float32)

    # Colorize by motif hue (approximate from lab → hsv)
    # Build per-pixel motif color:
    motif_rgb = np.zeros_like(rgb.reshape(-1, 3), dtype=np.float32)
    for j, m in enumerate(motifs):
        sel = (best_idx == j)
        if not np.any(sel):
            continue
        # Convert motif Lab→RGB (approximate, using OpenCV inverse)
        mot_lab_full = np.zeros((sel.sum(), 1, 3), dtype=np.float32)
        mot_lab_full[..., 0] = m.L
        mot_lab_full[..., 1] = m.a + 128.0
        mot_lab_full[..., 2] = m.b + 128.0
        mot_rgb = cv2.cvtColor(mot_lab_full, cv2.COLOR_Lab2RGB).reshape(-1, 3)
        motif_rgb[sel] = mot_rgb

    motif_rgb = np.clip(motif_rgb * 255.0, 0, 255).astype(np.uint8)
    motif_rgb = motif_rgb.reshape(H, W, 3)

    # Apply mask & optional saliency weighting
    conf_img = conf.reshape(H, W)
    if mask is not None:
        m = (mask > 0)
        conf_img = conf_img * m.astype(np.float32)
    if saliency_map is not None:
        conf_img = conf_img * (saliency_map.astype(np.float32) / (saliency_map.max() + 1e-6))

    conf_img = np.clip(conf_img, 0, 1)
    # Blend
    out = (alpha * motif_rgb.astype(np.float32) + (1 - alpha) * rgb.astype(np.float32)).astype(np.uint8)
    # Fade by confidence
    conf3 = conf_img[..., None]
    out = np.clip(out * conf3 + rgb * (1 - conf3), 0, 255).astype(np.uint8)
    return out
