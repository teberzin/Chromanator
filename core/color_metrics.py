# core/color_metrics.py — Thesis build (keep full API, add normalized saliency + ROI helpers + robust sampling)
from __future__ import annotations
from typing import Tuple, Optional, Sequence, Dict, Any
import numpy as np
import cv2

# ---- Optional scikit-learn for weighted KMeans --------------------------------
try:
    from sklearn.cluster import KMeans
    _SK_HAS_SAMPLE_WEIGHT = True
except Exception:
    KMeans = None  # type: ignore
    _SK_HAS_SAMPLE_WEIGHT = False


# ==============================================================================
# Safe reshape helpers for cvtColor
# ==============================================================================
def _reshape_for_cvt(img: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Ensure input to cv2.cvtColor has shape (H,W,3) or (N,1,3); return (reshaped, restore_shape)."""
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[2] == 3:
        return a, ()
    if a.ndim == 2 and a.shape[1] == 3:
        return a.reshape(-1, 1, 3), (a.shape[0], 3)
    raise ValueError(f"_reshape_for_cvt expects (H,W,3) or (N,3); got {a.shape}")

def _restore_from_cvt(arr: np.ndarray, restore_shape: Tuple[int, ...]) -> np.ndarray:
    if restore_shape == ():
        return arr
    n, c = restore_shape
    return arr.reshape(n, c)


# ==============================================================================
# Color conversions (RGB <-> Lab)
# ==============================================================================
def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """
    Convert RGB uint8/float image (HxWx3) or pixels (Nx3) to Lab float32 (OpenCV Lab).
    """
    arr = rgb.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    resh, restore = _reshape_for_cvt(arr)
    lab = cv2.cvtColor(resh, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = _restore_from_cvt(lab, restore)
    return lab

def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """
    Convert Lab float32 image/pixels back to uint8 RGB.
    """
    resh, restore = _reshape_for_cvt(lab.astype(np.float32))
    rgbf = cv2.cvtColor(resh, cv2.COLOR_Lab2RGB)
    rgbf = _restore_from_cvt(rgbf, restore)
    rgb = np.clip(np.round(rgbf * 255.0), 0, 255).astype(np.uint8)
    return rgb


# ==============================================================================
# ΔE (CIEDE2000) and palette matching
#
# NOTE ON LAB CONVENTIONS (important):
#   All Lab values in this module come from cv2.cvtColor on *float32* input,
#   which yields TRUE CIE Lab: L* in [0,100], a*/b* centered at 0.
#   (The +128 / L*255/100 offsets only apply to OpenCV's *uint8* path,
#   which this module never uses.)
# ==============================================================================
try:
    from skimage.color import deltaE_ciede2000 as _sk_deltaE2000
except Exception:
    _sk_deltaE2000 = None

def _delta_e_ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """
    ΔE2000 between lab1 [N,3] and lab2 [M,3] -> [N,M].
    Inputs are true CIE Lab (a*/b* centered at 0).
    Uses scikit-image's validated implementation when available, with a
    correct vectorized fallback otherwise.
    """
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    if _sk_deltaE2000 is not None:
        d = _sk_deltaE2000(lab1[:, None, :], lab2[None, :, :])
        return d.astype(np.float32)

    # Fallback: standard CIEDE2000 (Sharma et al. 2005), fully pairwise.
    L1, a1, b1 = lab1[:, 0][:, None], lab1[:, 1][:, None], lab1[:, 2][:, None]
    L2, a2, b2 = lab2[:, 0][None, :], lab2[:, 1][None, :], lab2[:, 2][None, :]

    C1 = np.sqrt(a1*a1 + b1*b1)
    C2 = np.sqrt(a2*a2 + b2*b2)
    Cm = (C1 + C2) * 0.5

    G = 0.5 * (1 - np.sqrt((Cm**7) / (Cm**7 + 25.0**7 + 1e-30)))
    a1p = a1 * (1 + G)
    a2p = a2 * (1 + G)

    C1p = np.sqrt(a1p*a1p + b1*b1)
    C2p = np.sqrt(a2p*a2p + b2*b2)

    h1p = np.degrees(np.arctan2(np.broadcast_to(b1, a1p.shape), a1p)) % 360
    h2p = np.degrees(np.arctan2(np.broadcast_to(b2, a2p.shape), a2p)) % 360

    dLp = L2 - L1
    dCp = C2p - C1p

    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, dh)
    dh = np.where(dh < -180, dh + 360, dh)
    dh = np.where((C1p * C2p) == 0, 0.0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))

    Lpm = (L1 + L2) / 2
    Cpm = (C1p + C2p) / 2

    hp_sum = h1p + h2p
    hd = np.abs(h1p - h2p)
    hpm = np.where(hd > 180,
                   np.where(hp_sum < 360, (hp_sum + 360) / 2, (hp_sum - 360) / 2),
                   hp_sum / 2)
    hpm = np.where((C1p * C2p) == 0, hp_sum, hpm)

    T = (1
         - 0.17*np.cos(np.radians(hpm - 30))
         + 0.24*np.cos(np.radians(2*hpm))
         + 0.32*np.cos(np.radians(3*hpm + 6))
         - 0.20*np.cos(np.radians(4*hpm - 63)))

    Sl = 1 + (0.015*(Lpm - 50)**2)/np.sqrt(20 + (Lpm - 50)**2)
    Sc = 1 + 0.045*Cpm
    Sh = 1 + 0.015*Cpm*T

    Rt = -2*np.sqrt((Cpm**7) / (Cpm**7 + 25.0**7 + 1e-30)) * np.sin(np.radians(60*np.exp(-(((hpm - 275)/25)**2))))

    dE = np.sqrt((dLp/Sl)**2 + (dCp/Sc)**2 + (dHp/Sh)**2 + Rt*(dCp/Sc)*(dHp/Sh))
    return dE.astype(np.float32)

def nearest_palette_index(target_lab: np.ndarray, centers_lab: np.ndarray) -> int:
    """Return index in centers_lab[K,3] with minimum ΔE2000 to target_lab[3].
    Inputs are float-path OpenCV Lab = true CIE Lab (L* 0..100, a*/b* centered at 0),
    i.e. exactly what rgb_to_lab() in this module returns."""
    t = target_lab.reshape(1, 3) if target_lab.ndim == 1 else target_lab[:1, :]
    d = _delta_e_ciede2000(t.astype(np.float32), centers_lab.astype(np.float32))
    return int(np.argmin(d[0]))

# ==============================================================================
# Sampling helpers and weighted k-means (robust)
# ==============================================================================
def _masked_pixels(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return Nx3 RGB float in [0..1] for mask==1."""
    m = (mask > 0)
    if m.ndim == 3:
        m = m[..., 0] > 0
    pts = rgb[m].astype(np.float32)
    if pts.size == 0:
        return pts.reshape(0, 3)
    if pts.max() > 1.5:  # uint8
        pts = pts / 255.0
    return pts

def _weights_for_mask(mask: np.ndarray, saliency_map: Optional[np.ndarray]) -> np.ndarray:
    """
    One weight per masked pixel (aligned with _masked_pixels order).
    If saliency_map is None -> uniform weights.
    """
    m = (mask > 0)
    if m.ndim == 3:
        m = m[..., 0] > 0
    if saliency_map is None:
        w = np.ones(m.sum(), dtype=np.float32)
    else:
        w_full = saliency_map.astype(np.float32)
        w = w_full[m].astype(np.float32)
    w = np.maximum(0.0, w)
    s = float(w.sum())
    if s <= 0:
        w[:] = 1.0
        s = float(w.size)
    w /= s
    return w

def _kmeans_naive_init(pts: np.ndarray, k: int, rng) -> np.ndarray:
    sel = rng.choice(pts.shape[0], size=min(k, pts.shape[0]), replace=False)
    return pts[sel].copy().astype(np.float32)

def _assign_labels(pts: np.ndarray, centers: np.ndarray) -> np.ndarray:
    d2 = ((pts[:, None, :] - centers[None, :, :])**2).sum(axis=-1)
    return np.argmin(d2, axis=1).astype(np.int32)

def _update_centers_weighted(pts: np.ndarray, labels: np.ndarray, k: int, wts: Optional[np.ndarray]) -> np.ndarray:
    centers = np.zeros((k, 3), dtype=np.float32)
    for ci in range(k):
        m = (labels == ci)
        if not np.any(m):
            continue
        if wts is None:
            centers[ci] = pts[m].mean(axis=0)
        else:
            ww = wts[m][:, None]
            centers[ci] = (pts[m] * ww).sum(axis=0) / (ww.sum() + 1e-8)
    return centers

def _fit_weighted_kmeans_lab(lab_pts: np.ndarray,
                             weights: Optional[np.ndarray],
                             k: int,
                             max_pts: int = 50000,
                             random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Weighted k-means on Lab points (Nx3). Robust to zero/near-zero weights.
    Returns: centers_lab [k,3], proportions [k], labels [N'].
    """
    N = int(lab_pts.shape[0])
    if N == 0:
        centers = np.zeros((k, 3), dtype=np.float32)
        props = np.zeros((k,), dtype=np.float32)
        labels = np.zeros((0,), dtype=np.int32)
        return centers, props, labels

    k = int(max(1, min(k, N)))
    rng = np.random.default_rng(random_state)

    # Downsample if needed (honor weight support)
    if N > max_pts:
        if weights is None:
            sel = rng.choice(N, size=max_pts, replace=False)
            pts = lab_pts[sel]
            wts = None
        else:
            w = np.asarray(weights, dtype=np.float32)
            w = np.maximum(0.0, w)
            nz = np.flatnonzero(w > 0)
            if nz.size == 0:
                sel = rng.choice(N, size=max_pts, replace=False)
                pts = lab_pts[sel]
                wts = None
            else:
                size = int(min(max_pts, nz.size))
                p = w[nz] / float(w[nz].sum())
                sel = nz[rng.choice(nz.size, size=size, replace=False, p=p)]
                pts = lab_pts[sel]
                s = float(w[sel].sum())
                wts = (w[sel] / s).astype(np.float32) if s > 0 else None
    else:
        pts = lab_pts
        wts = None if weights is None else np.asarray(weights, dtype=np.float32)

    # KMeans (scikit if available, else lightweight loop)
    if KMeans is None:
        centers = _kmeans_naive_init(pts, k, rng)
        labels = _assign_labels(pts, centers)
        for _ in range(20):
            centers = _update_centers_weighted(pts, labels, k, wts)
            labels  = _assign_labels(pts, centers)
    else:
        km = KMeans(n_clusters=int(k), random_state=random_state, n_init="auto")
        if _SK_HAS_SAMPLE_WEIGHT and (wts is not None):
            km.fit(pts, sample_weight=wts)
        else:
            km.fit(pts)
        centers = km.cluster_centers_.astype(np.float32)
        labels  = km.labels_.astype(np.int32)

    # Proportions
    if wts is None:
        counts = np.bincount(labels, minlength=k).astype(np.float32)
        props  = counts / max(1.0, counts.sum())
    else:
        props = np.zeros((k,), dtype=np.float32)
        for ci in range(k):
            props[ci] = float(wts[labels == ci].sum())
        s = props.sum()
        if s > 0:
            props /= s

    return centers, props, labels


# ==============================================================================
# Public palette APIs (ROI)
# ==============================================================================
def roi_palette_kmeans(rgb: np.ndarray, mask: np.ndarray, k: int = 8,
                       saliency_map: Optional[np.ndarray] = None,
                       random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Palette from ROI; if saliency_map provided, used as sample_weight.
    Returns (centers_rgb[k,3] uint8, centers_lab[k,3] f32, proportions[k], labels[N']).
    """
    if k <= 0:
        k = 1
    pts_rgb = _masked_pixels(rgb, mask)  # Nx3 in [0..1]
    if pts_rgb.size == 0:
        zeros_rgb = np.zeros((k, 3), dtype=np.uint8)
        zeros_lab = np.zeros((k, 3), dtype=np.float32)
        props = np.zeros((k,), dtype=np.float32)
        labels = np.zeros((0,), dtype=np.int32)
        return zeros_rgb, zeros_lab, props, labels

    pts_u8  = np.clip(np.round(pts_rgb * 255.0), 0, 255).astype(np.uint8)
    pts_lab = rgb_to_lab(pts_u8)   # Nx3

    w = _weights_for_mask(mask, saliency_map) if saliency_map is not None else None
    k_eff = int(max(1, min(k, pts_lab.shape[0])))

    centers_lab, props, labels = _fit_weighted_kmeans_lab(pts_lab, w, k=k_eff, random_state=random_state)
    # Sort by weight desc
    order = np.argsort(-props)
    centers_lab = centers_lab[order]
    props       = props[order]
    centers_rgb = lab_to_rgb(centers_lab)
    return centers_rgb, centers_lab, props.astype(np.float32), labels

def roi_palette_image(rgb: np.ndarray, mask: np.ndarray, k: int = 8,
                      width: int = 640, height: int = 60,
                      saliency_map: Optional[np.ndarray] = None,
                      visualize_weights: bool = False) -> np.ndarray:
    """Render strip of k palette colors. If visualize_weights=True, widths reflect proportions."""
    centers_rgb, centers_lab, props, _ = roi_palette_kmeans(rgb, mask, k=k, saliency_map=saliency_map)
    
    if visualize_weights:
        return palette_strip_weighted(centers_lab, props, width, height)

    sw = max(1, width // max(1, k))
    img = np.zeros((height, width, 3), dtype=np.uint8)
    x = 0
    for i in range(k):
        img[:, x:x+sw, :] = centers_rgb[i][None, None, :]
        x += sw
        if x >= width:
            break
    if x < width:
        img[:, x:, :] = centers_rgb[-1][None, None, :]
    return img

def palette_strip_weighted(centers_lab: np.ndarray,
                           proportions: np.ndarray,
                           width: int = 640,
                           height: int = 60) -> np.ndarray:
    """Render a weighted palette strip using cluster proportions."""
    cols_rgb = lab_to_rgb(centers_lab)  # k,3
    k = int(cols_rgb.shape[0])
    if k == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    p = np.maximum(0.0, proportions.astype(np.float64))
    p /= (p.sum() + 1e-12)
    px = np.maximum(1, np.round(p * width).astype(int))
    diff = width - int(px.sum())
    if diff != 0:
        px[0] = max(1, px[0] + diff)
    strip = np.zeros((height, width, 3), dtype=np.uint8)
    x = 0
    for i in range(k):
        w_i = int(px[i])
        strip[:, x:x+w_i, :] = cols_rgb[i][None, None, :]
        x += w_i
        if x >= width:
            break
    return strip


# ==============================================================================
# Saliency utilities (normalized map + ROI binary)
# ==============================================================================
def normalize_saliency_map(saliency_map: np.ndarray) -> np.ndarray:
    """Return 0..1 float32 saliency map (robust to uint8/float inputs)."""
    s = saliency_map.astype(np.float32)
    if s.dtype == np.uint8 or s.max() > 1.01:
        s = s / 255.0
    else:
        # generic normalize if values not in [0,1]
        s_min, s_max = float(s.min()), float(s.max())
        rng = s_max - s_min
        if rng > 1e-6:
            s = (s - s_min) / rng
        else:
            s = np.zeros_like(s, dtype=np.float32)
    return np.clip(s, 0.0, 1.0).astype(np.float32)

def saliency_roi_maps(saliency_map: np.ndarray,
                      keep_mask: Optional[np.ndarray] = None,
                      roi_percentile: float = 0.85) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Build normalized saliency and a binary ROI (top percentile inside keep_mask).
    Returns (s_norm[H,W], roi_binary[H,W]{0,1}, threshold).
    """
    s_norm = normalize_saliency_map(saliency_map)
    if keep_mask is not None:
        km = (keep_mask.astype(np.uint8) > 0).astype(np.float32)
        s_eff = s_norm * km
    else:
        s_eff = s_norm
    thr = float(np.quantile(s_eff, np.clip(roi_percentile, 0.0, 1.0)))
    roi_bin = (s_eff >= thr).astype(np.uint8)
    return s_norm, roi_bin, thr


# ==============================================================================
# Frame/scene metrics over ROI (kept API; added saliency stats)
# ==============================================================================
def saliency_weighted_mean_rgb(rgb: np.ndarray, saliency_map: Optional[np.ndarray], mask: np.ndarray) -> np.ndarray:
    """Weighted mean color (uint8 RGB) inside mask; saliency weights if provided."""
    m = (mask > 0)
    if m.ndim == 3:
        m = m[..., 0] > 0
    if not np.any(m):
        return np.array([0, 0, 0], dtype=np.uint8)
    pts = rgb[m].astype(np.float32)
    if saliency_map is None:
        w = np.ones((pts.shape[0], 1), dtype=np.float32)
    else:
        w_full = saliency_map.astype(np.float32)
        w = np.maximum(0.0, w_full[m][..., None])
    s = float(w.sum())
    if s <= 0:
        w[:] = 1.0
        s = float(w.size)
    mean_rgb = (pts * w).sum(axis=0) / s
    return np.clip(np.round(mean_rgb), 0, 255).astype(np.uint8)

def analyze_frame_metrics(rgb: np.ndarray,
                          mask: np.ndarray,
                          diversity_k: int = 12,
                          min_cluster_fraction: float = 0.01,
                          saliency_map: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Compute per-scene metrics over ROI (saliency-weighted if provided), preserving original keys
    and adding saliency diagnostics (mean/std/threshold/fraction).
      Returns dict with:
        - avg_L, avg_C
        - roi_effective_percent   (legacy %)
        - roi_fraction            (0..1, new)
        - chromatic_diversity
        - chroma_entropy
        - hue_hist (36,)
        - saliency_mean, saliency_std (masked)
        - saliency_thr (if saliency_map provided)
    """
    H, W = rgb.shape[:2]
    m = (mask > 0)
    if m.ndim == 3:
        m = m[..., 0] > 0
    area = float(m.sum()) / float(H * W + 1e-8)

    if not np.any(m):
        return dict(
            avg_L=np.nan, avg_C=np.nan,
            avg_a=np.nan, avg_b=np.nan,
            roi_effective_percent=0.0,
            roi_fraction=0.0,
            chromatic_diversity=0,
            chroma_entropy=np.nan,
            hue_hist=np.zeros(36, dtype=np.float32),
            saliency_mean=np.nan,
            saliency_std=np.nan,
            saliency_thr=np.nan
        )

    # saliency stats (masked)
    sal_mean = np.nan
    sal_std  = np.nan
    sal_thr  = np.nan
    w_norm   = None

    if saliency_map is None:
        w = np.ones(m.sum(), dtype=np.float32)
    else:
        s_norm = normalize_saliency_map(saliency_map)
        sal_masked = s_norm[m]
        sal_mean = float(np.mean(sal_masked))
        sal_std  = float(np.std(sal_masked))
        # use 85th percentile as internal diagnostic threshold
        sal_thr = float(np.quantile(sal_masked, 0.85)) if sal_masked.size else np.nan
        w = np.maximum(0.0, sal_masked.astype(np.float32))

    s = float(w.sum())
    if s <= 0:
        w[:] = 1.0
        s = float(w.size)
    w_norm = w / s

    # ROI RGB as Nx3 uint8
    roi_rgb = rgb[m].astype(np.uint8)

    # --- Lab stats
    # Float-path cv2 Lab is true CIE Lab: L* in [0,100], a*/b* already centered
    # at 0 (the +128 offset applies only to uint8 inputs, never used here).
    roi_rgbf = roi_rgb.astype(np.float32) / 255.0
    resh, restore = _reshape_for_cvt(roi_rgbf)
    roi_lab_full = cv2.cvtColor(resh, cv2.COLOR_RGB2LAB).astype(np.float32)
    roi_lab = _restore_from_cvt(roi_lab_full, restore)  # Nx3
    L = roi_lab[:, 0]
    a = roi_lab[:, 1]
    b = roi_lab[:, 2]
    C = np.sqrt(a*a + b*b)

    avg_L = float((L * w_norm).sum())
    avg_C = float((C * w_norm).sum())

    # --- Saliency Guidance Metric (Thesis Feature) ---
    # Calculate difference between Saliency-Weighted Mean and Simple Mean (Dominant)
    # This quantifies how much the "Visual Attention" pulls away from the "Average"
    mean_lab_weighted = np.array([avg_L, (a * w_norm).sum(), (b * w_norm).sum()])
    mean_lab_flat = np.array([L.mean(), a.mean(), b.mean()])
    
    # Simple Euclidean in Lab is sufficient for this magnitude metric, 
    # but let's use CIEDE2000 for consistency if possible, or just Euclidean for speed/robustness here.
    # We'll use Euclidean on Lab for the scalar metric to avoid overhead of full delta_e func on single pixels
    guidance_delta = float(np.linalg.norm(mean_lab_weighted - mean_lab_flat))

    # Hue histogram (36 bins over 0..360)
    # Float-path cv2 HSV already returns H in degrees [0,360)
    # (the /2 compression to [0,180] applies only to uint8 inputs).
    hsv = cv2.cvtColor(resh, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv = _restore_from_cvt(hsv, restore)  # Nx3
    Hdeg = hsv[:, 0] % 360.0
    hist = np.zeros(36, dtype=np.float32)
    idx = np.clip((Hdeg / 10.0).astype(np.int32), 0, 35)
    np.add.at(hist, idx, w_norm.astype(np.float32))

    # Weighted chromatic diversity via k-means over Lab
    k = max(2, int(diversity_k))
    k = min(k, roi_lab.shape[0])
    centers_lab, props, _labels = _fit_weighted_kmeans_lab(roi_lab, w_norm, k=k, random_state=42)
    chromatic_diversity = int((props >= float(min_cluster_fraction)).sum())

    # Weighted chroma entropy on 2D (a,b) grid — vectorized
    grid = 32
    cell = 256.0 / grid  # a,b span [-128,128]
    ai = np.clip(((a + 128.0) / cell).astype(np.int32), 0, grid - 1)
    bi = np.clip(((b + 128.0) / cell).astype(np.int32), 0, grid - 1)
    hist2d = np.zeros(grid * grid, dtype=np.float64)
    np.add.at(hist2d, ai * grid + bi, w_norm.astype(np.float64))
    p = hist2d[hist2d > 0]
    chroma_entropy = float(-(p * np.log(p)).sum())

    return dict(
        avg_L=avg_L,
        avg_C=avg_C,
        # Weighted mean a*/b* — needed for perceptual (ΔE2000) comparison
        # between scenes, i.e. the temporal colour-velocity metrics.
        avg_a=float((a * w_norm).sum()),
        avg_b=float((b * w_norm).sum()),
        roi_effective_percent=float(100.0 * area),
        roi_fraction=float(area),
        chromatic_diversity=int(chromatic_diversity),
        chroma_entropy=chroma_entropy,
        hue_hist=hist,
        saliency_mean=sal_mean,
        saliency_std=sal_std,
        saliency_thr=sal_thr,
        saliency_guidance_delta=guidance_delta
    )


# ==============================================================================
# Diagnostics: heatmap overlay + luminance "height map"
# ==============================================================================
def make_weight_heatmap_overlay(rgb: np.ndarray, weights: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """
    Create RGB overlay visualizing weights/saliency over an RGB frame.
    """
    img = rgb.astype(np.uint8)
    w = weights.astype(np.float32)
    w -= w.min()
    w /= (w.max() + 1e-8)
    w8 = np.clip(np.round(w * 255.0), 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(w8, cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    out = np.clip(alpha * heat.astype(np.float32) + (1 - alpha) * img.astype(np.float32), 0, 255).astype(np.uint8)
    return out

def compute_luminance_heightmap(rgb: np.ndarray) -> np.ndarray:
    """
    Return a single-channel luminance height map (Y from RGB) in float32 0..1 for macro ‘topography’.
    """
    rgbf = rgb.astype(np.float32) / 255.0
    y = 0.2126 * rgbf[..., 0] + 0.7152 * rgbf[..., 1] + 0.0722 * rgbf[..., 2]
    return np.clip(y.astype(np.float32), 0.0, 1.0)
