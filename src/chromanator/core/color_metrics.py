# chromanator.core.color_metrics
from __future__ import annotations
from typing import Tuple, Optional, Dict, Any
import os
import numpy as np
import cv2

# sklearn asks joblib/loky for the number of PHYSICAL cores before every
# KMeans fit. On Windows loky answers by spawning a WMIC/PowerShell
# subprocess (about 1.4 s, once per process). psutil gives the same answer
# instantly, and stating it up front keeps KMeans' thread count, and so its
# results, exactly as before.
if "LOKY_MAX_CPU_COUNT" not in os.environ:
    try:
        import psutil as _ps
        _phys = _ps.cpu_count(logical=False)
        if _phys:
            os.environ["LOKY_MAX_CPU_COUNT"] = str(int(_phys))
    except Exception:
        pass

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

# ==============================================================================
# Hue in CIE LCh
#
# Hue is the CIELAB hue angle h_ab = atan2(b*, a*), consistent with every other
# colour quantity in Chromanator (and with the temporal hue-shift metric).
#
# Hue is undefined for achromatic colours. (HSV hue, which OpenCV reports as
# 0 deg for every grey, black and white pixel, would put a 90%-grey frame's hue
# mass in the red bin.) Pixels with C* below ACHROMATIC_CHROMA are excluded from the hue
# distribution and reported separately as `achromatic_share`.
# ==============================================================================
ACHROMATIC_CHROMA = 6.0   # C* below this has no meaningful hue
HUE_BINS = 36             # 10-degree bins of h_ab


def lab_hue_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """CIELAB hue angle h_ab in degrees [0, 360)."""
    return np.degrees(np.arctan2(b, a)) % 360.0


def lch_hue_histogram(a: np.ndarray, b: np.ndarray,
                      weights: Optional[np.ndarray] = None,
                      achromatic_chroma: float = ACHROMATIC_CHROMA,
                      bins: int = HUE_BINS) -> Tuple[np.ndarray, float]:
    """
    Weighted hue histogram over CHROMATIC pixels only.

    Returns (hist[bins], achromatic_share):
      hist             - sums to 1 over chromatic mass; all zeros if the
                         region has no chromatic pixels
      achromatic_share - fraction of the (weighted) mass with C* below
                         `achromatic_chroma` (greys, blacks, whites)
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if weights is None:
        w = np.ones_like(a)
    else:
        w = np.maximum(0.0, np.asarray(weights, dtype=np.float64).ravel())
    total = float(w.sum())
    hist = np.zeros(bins, dtype=np.float32)
    if a.size == 0 or total <= 0:
        return hist, float("nan")
    C = np.sqrt(a * a + b * b)
    chromatic = C >= float(achromatic_chroma)
    chrom_mass = float(w[chromatic].sum())
    achromatic_share = 1.0 - chrom_mass / total
    if chrom_mass > 0:
        h = lab_hue_deg(a[chromatic], b[chromatic])
        idx = np.clip((h / (360.0 / bins)).astype(np.int64), 0, bins - 1)
        np.add.at(hist, idx, (w[chromatic] / chrom_mass).astype(np.float32))
    return hist, float(achromatic_share)


def hue_bin_colors(bins: int = HUE_BINS, L: float = 65.0, C: float = 45.0) -> np.ndarray:
    """
    Display colours (RGB 0..1) for LCh hue bins, for plotting hue roses and
    histograms. Uses each bin's centre angle at fixed L*/C*, so the bar colours
    match what the bins actually measure (HSV colour maps would not).
    """
    centers = (np.arange(bins) + 0.5) * (360.0 / bins)
    rad = np.radians(centers)
    lab = np.stack([np.full(bins, L), C * np.cos(rad), C * np.sin(rad)], axis=1)
    return lab_to_rgb(lab.astype(np.float32)).astype(np.float32) / 255.0


# Colour-name families on the CIELAB hue circle. Boundaries sit between the
# h_ab of sRGB anchor colours: red 40 (crimson 25), orange 60 (brown 57),
# yellow 103 (gold 91), green 136, cyan/teal 196 (sky blue 235), azure 285,
# blue 306, violet 312, magenta 328, pink 351. Note that in CIELAB a dark
# purple (128,0,128) shares magenta's hue angle; they differ in L*, not h_ab.
HUE_FAMILIES = ["Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Purple", "Magenta"]
_FAMILY_EDGES = [(50, "Red"), (80, "Orange"), (115, "Yellow"), (170, "Green"),
                 (250, "Cyan"), (309, "Blue"), (322, "Purple"), (352, "Magenta"),
                 (360.01, "Red")]


def hue_family_lab(L: float, a: float, b: float,
                   achromatic_chroma: float = ACHROMATIC_CHROMA) -> str:
    """
    Colour-name family for one Lab colour, or 'Achromatic' when C* is too low
    for hue to be meaningful (greys, blacks, whites — previously labelled 'Red').
    """
    C = float(np.hypot(a, b))
    if not np.isfinite(C) or C < achromatic_chroma:
        return "Achromatic"
    h = float(lab_hue_deg(np.array(a), np.array(b)))
    for edge, name in _FAMILY_EDGES:
        if h < edge:
            return name
    return "Red"


def is_warm_lab(a: float, b: float,
                achromatic_chroma: float = ACHROMATIC_CHROMA) -> Optional[bool]:
    """
    Warm/cool classification on the CIELAB hue circle; None for achromatic.
    Warm = pinks/reds through yellows (h_ab < 115 or >= 345); cool otherwise.
    """
    C = float(np.hypot(a, b))
    if not np.isfinite(C) or C < achromatic_chroma:
        return None
    h = float(lab_hue_deg(np.array(a), np.array(b)))
    return bool(h < 115.0 or h >= 345.0)


def palette_lab_columns(pal_df) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (L, a, b) arrays for a palette DataFrame. Uses stored Lab columns
    when present (dominant_palettes.csv has L/a/b), otherwise converts R/G/B.
    """
    cols = {c.lower(): c for c in pal_df.columns}
    if all(k in pal_df.columns for k in ("L", "a", "b")):
        return (pal_df["L"].to_numpy(float), pal_df["a"].to_numpy(float),
                pal_df["b"].to_numpy(float))
    rgb = pal_df[[cols.get("r", "R"), cols.get("g", "G"), cols.get("b", "B")]].to_numpy()
    lab = rgb_to_lab(np.clip(rgb, 0, 255).astype(np.uint8))
    return lab[:, 0].astype(float), lab[:, 1].astype(float), lab[:, 2].astype(float)


def _mean_lab(lab: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    if lab.shape[0] == 0:
        return np.full(3, np.nan)
    if w is None:
        return lab.mean(axis=0).astype(np.float64)
    s = float(w.sum())
    if s <= 0:
        return lab.mean(axis=0).astype(np.float64)
    # BLAS dot product: same weighted mean (to ~1e-12), ~3x faster than
    # broadcasting a full-frame N x 3 temporary.
    return (np.asarray(w, dtype=np.float64) @ lab / s).astype(np.float64)


def _de00(m1: np.ndarray, m2: np.ndarray) -> float:
    if not (np.all(np.isfinite(m1)) and np.all(np.isfinite(m2))):
        return float("nan")
    return float(_delta_e_ciede2000(m1[None, :], m2[None, :])[0, 0])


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

def _figure_ground(rgb: np.ndarray, roi: np.ndarray,
                   saliency_map: Optional[np.ndarray],
                   content_mask: Optional[np.ndarray],
                   lab_full: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """
    Figure-ground colour contrast over the CONTENT area of the frame
    (letterbox already cropped; HUD excluded via content_mask).

      figure_ground_dE00   CIEDE2000 between the attention-weighted mean colour
                           (weights = saliency/weight map W) and the unweighted
                           mean colour of all content pixels. High = what draws
                           attention differs in colour from the frame as a whole.
      roi_surround_dE00    CIEDE2000 between the unweighted mean of the ROI and
                           the unweighted mean of the content OUTSIDE the ROI
                           (NaN when the ROI covers all content).
    """
    H, W = rgb.shape[:2]
    if content_mask is None:
        content = np.ones((H, W), dtype=bool)
    else:
        cm = content_mask
        if cm.shape[:2] != (H, W):
            cm = cv2.resize(cm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        content = cm > 0
    if not np.any(content):
        return float("nan"), float("nan")
    whole = bool(content.all())
    if lab_full is not None and lab_full.shape[:2] == (H, W) and whole:
        lab = lab_full.reshape(-1, 3).astype(np.float64)
    elif lab_full is not None and lab_full.shape[:2] == (H, W):
        # Reuse the frame's Lab conversion (same per-pixel values; saves a
        # full-frame cvtColor per sampled frame).
        lab = lab_full[content].astype(np.float64)
    else:
        lab = rgb_to_lab(rgb[content].astype(np.uint8)).astype(np.float64)
    mean_all = _mean_lab(lab)

    fg = float("nan")
    if saliency_map is not None:
        s_n = normalize_saliency_map(saliency_map)
        s_n = s_n.reshape(-1) if whole else s_n[content]
        w = np.maximum(0.0, s_n.astype(np.float64))
        if float(w.sum()) > 0:
            fg = _de00(_mean_lab(lab, w), mean_all)

    r = (roi > 0)
    if r.ndim == 3:
        r = r[..., 0] > 0
    r_in = r.reshape(-1) if whole else r[content]
    rs = float("nan")
    if np.any(r_in) and np.any(~r_in):
        rs = _de00(_mean_lab(lab[r_in]), _mean_lab(lab[~r_in]))
    return fg, rs


def analyze_frame_metrics(rgb: np.ndarray,
                          mask: np.ndarray,
                          diversity_k: int = 12,
                          min_cluster_fraction: float = 0.01,
                          saliency_map: Optional[np.ndarray] = None,
                          content_mask: Optional[np.ndarray] = None,
                          achromatic_chroma: float = ACHROMATIC_CHROMA) -> Dict[str, Any]:
    """
    Compute per-scene metrics over ROI (saliency-weighted if provided), preserving original keys
    and adding saliency diagnostics (mean/std/threshold/fraction).
      Returns dict with:
        - avg_L, avg_C, avg_a, avg_b
        - roi_effective_percent   (legacy %)
        - roi_fraction            (0..1, new)
        - chromatic_diversity
        - chroma_entropy
        - hue_hist (36,)          CIELAB h_ab, chromatic pixels only
        - achromatic_share        weighted share of ROI with C* < achromatic_chroma
        - saliency_mean, saliency_std (masked)
        - saliency_thr (if saliency_map provided)
        - figure_ground_dE00, roi_surround_dE00  (see _figure_ground)
    content_mask: 1 = picture content, 0 = excluded (HUD). Defaults to the
    whole frame. Used only by the figure-ground metrics.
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
            hue_hist=np.zeros(HUE_BINS, dtype=np.float32),
            achromatic_share=np.nan,
            saliency_mean=np.nan,
            saliency_std=np.nan,
            saliency_thr=np.nan,
            figure_ground_dE00=np.nan,
            roi_surround_dE00=np.nan,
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

    # --- Lab stats
    # Float-path cv2 Lab is true CIE Lab: L* in [0,100], a*/b* already centered
    # at 0 (the +128 offset applies only to uint8 inputs, never used here).
    # Converted ONCE for the whole frame; the ROI and the figure-ground
    # metrics both index into it (cvtColor is per-pixel, so the values are
    # identical to converting each subset separately).
    frame_f = rgb.astype(np.uint8).astype(np.float32) / 255.0
    lab_frame = cv2.cvtColor(frame_f, cv2.COLOR_RGB2LAB).astype(np.float32)
    roi_lab = lab_frame[m]  # Nx3
    L = roi_lab[:, 0]
    a = roi_lab[:, 1]
    b = roi_lab[:, 2]
    C = np.sqrt(a*a + b*b)

    avg_L = float((L * w_norm).sum())
    avg_C = float((C * w_norm).sum())

    # --- Figure-ground colour contrast: attended region vs its surround.
    figure_ground, roi_surround = _figure_ground(rgb, m, saliency_map, content_mask,
                                                 lab_full=lab_frame)

    # --- Hue histogram: CIELAB h_ab over chromatic pixels only
    hist, achromatic_share = lch_hue_histogram(a, b, w_norm,
                                               achromatic_chroma=achromatic_chroma)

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
        achromatic_share=achromatic_share,
        saliency_mean=sal_mean,
        saliency_std=sal_std,
        saliency_thr=sal_thr,
        figure_ground_dE00=figure_ground,
        roi_surround_dE00=roi_surround,
    )


# ==============================================================================
# Diagnostics: heatmap overlay + luminance "height map"
# ==============================================================================

