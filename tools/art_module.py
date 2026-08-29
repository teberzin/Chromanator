# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if _os.path.basename(_os.path.dirname(_os.path.abspath(__file__))) == 'tools' else _os.path.dirname(_os.path.abspath(__file__)))
import core._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import os
import sys
import json
import math
import colorsys
import argparse
import glob
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.utils import ensure_dir, safe_name
from core.color_metrics import roi_palette_kmeans, rgb_to_lab


DARK_BG = np.array([14, 14, 16], dtype=np.uint8)
MATTE_BG = np.array([24, 22, 24], dtype=np.uint8)


def _find_data_file(analysis_dir: str, filename: str) -> str:
    candidates = [
        os.path.join(analysis_dir, "Data", filename),
        os.path.join(analysis_dir, "Data", "tables", filename),
        os.path.join(analysis_dir, filename),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return ""


def _infer_palette_size(analysis_dir: str, default_k: int = 10) -> int:
    legacy_path = _find_data_file(analysis_dir, "palettes.csv")
    if not legacy_path:
        return default_k
    try:
        legacy_df = pd.read_csv(legacy_path)
        if "scene_index" in legacy_df.columns and "idx" in legacy_df.columns and not legacy_df.empty:
            counts = legacy_df.groupby("scene_index")["idx"].count()
            if not counts.empty:
                return max(2, int(round(float(counts.median()))))
    except Exception:
        pass
    return default_k


def _find_scene_original(analysis_dir: str, scene_index: int) -> str:
    prefix = f"scene{scene_index:03d}__"
    candidates = [
        os.path.join(analysis_dir, "Visuals_Aesthetic", f"{prefix}*__original.png"),
        os.path.join(analysis_dir, "Visuals_Aesthetic", f"{prefix}*__original.jpg"),
        os.path.join(analysis_dir, "Data", "Visuals", f"{prefix}*__original.png"),
        os.path.join(analysis_dir, "Data", "Visuals", f"{prefix}*__original.jpg"),
    ]
    for pattern in candidates:
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return ""


def _find_scene_dominant_strip(analysis_dir: str, scene_index: int) -> str:
    prefix = f"scene{scene_index:03d}__"
    candidates = [
        os.path.join(analysis_dir, "Visuals_Aesthetic", f"{prefix}*__palette_dominant.png"),
        os.path.join(analysis_dir, "Visuals_Aesthetic", f"{prefix}*__palette_dominant.jpg"),
    ]
    for pattern in candidates:
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return ""


def _extract_palette_from_strip(strip_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if strip_rgb.ndim != 3 or strip_rgb.shape[2] != 3:
        raise ValueError("Palette strip must be an RGB image.")

    column_colors = np.rint(strip_rgb.astype(np.float32).mean(axis=0)).astype(np.uint8)
    groups: List[Tuple[np.ndarray, int]] = []
    start = 0
    threshold = 4.0

    for idx in range(1, len(column_colors)):
        if float(np.linalg.norm(column_colors[idx].astype(np.float32) - column_colors[idx - 1].astype(np.float32))) > threshold:
            segment = column_colors[start:idx]
            groups.append((np.rint(segment.mean(axis=0)).astype(np.uint8), idx - start))
            start = idx

    segment = column_colors[start:]
    groups.append((np.rint(segment.mean(axis=0)).astype(np.uint8), len(column_colors) - start))

    colors_rgb = np.asarray([g[0] for g in groups], dtype=np.uint8)
    weights = np.asarray([g[1] for g in groups], dtype=np.float32)
    weights = weights / max(float(weights.sum()), 1e-6)
    # Use the project's canonical converter: uint8 cv2.cvtColor would return the
    # uint8 Lab convention (L*255/100, a*/b* +128), while the rest of the
    # pipeline (and the other branch of _backfill_dominant_palettes) writes true
    # CIE Lab. Mixing both in one CSV column silently corrupts the data.
    colors_lab = rgb_to_lab(colors_rgb).astype(np.float32)
    return colors_rgb, colors_lab, weights


def _backfill_dominant_palettes(analysis_dir: str, scenes_df: pd.DataFrame) -> str:
    palette_k = _infer_palette_size(analysis_dir, default_k=10)
    rows: List[Dict[str, object]] = []
    video_name = safe_name(os.path.basename(os.path.normpath(analysis_dir)))

    for scene_id in scenes_df["scene_index"].astype(int).tolist():
        strip_path = _find_scene_dominant_strip(analysis_dir, scene_id)
        if strip_path:
            strip_bgr = cv2.imread(strip_path, cv2.IMREAD_COLOR)
            if strip_bgr is None:
                raise ValueError(f"Could not read dominant palette strip for scene {scene_id}: {strip_path}")
            c_rgb, c_lab, props = _extract_palette_from_strip(cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2RGB))
        else:
            original_path = _find_scene_original(analysis_dir, scene_id)
            if not original_path:
                raise FileNotFoundError(
                    f"Could not reconstruct dominant palette data because scene {scene_id} exports are missing."
                )

            frame_bgr = cv2.imread(original_path, cv2.IMREAD_COLOR)
            if frame_bgr is None:
                raise ValueError(f"Could not read scene original image for dominant palette backfill: {original_path}")

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            full_mask = np.ones(frame_rgb.shape[:2], dtype=np.uint8)
            c_rgb, c_lab, props, _ = roi_palette_kmeans(frame_rgb, full_mask, k=palette_k, saliency_map=None)

        for idx, (rgb_val, lab_val, prop) in enumerate(zip(c_rgb, c_lab, props)):
            rows.append({
                "video": video_name,
                "scene_index": int(scene_id),
                "idx": int(idx),
                "R": int(rgb_val[0]),
                "G": int(rgb_val[1]),
                "B": int(rgb_val[2]),
                "L": float(lab_val[0]),
                "a": float(lab_val[1]),
                "b": float(lab_val[2]),
                "weight": float(prop),
            })

    out_path = os.path.join(analysis_dir, "Data", "dominant_palettes.csv")
    ensure_dir(os.path.dirname(out_path))
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


def _load_art_data(analysis_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    scenes_path = _find_data_file(analysis_dir, "scenes.csv")
    palettes_path = _find_data_file(analysis_dir, "dominant_palettes.csv")

    if not scenes_path:
        raise FileNotFoundError("Missing scenes.csv in the selected analysis folder.")

    scenes_df = pd.read_csv(scenes_path)

    if not palettes_path:
        palettes_path = _backfill_dominant_palettes(analysis_dir, scenes_df)

    with open(palettes_path, "r", encoding="utf-8-sig") as handle:
        first_line = handle.readline()

    if "weight" in first_line or "pixel_weight" in first_line:
        palettes_df = pd.read_csv(palettes_path)
    else:
        palettes_df = pd.read_csv(palettes_path, header=None)
        if palettes_df.shape[1] == 10:
            palettes_df.columns = ["video", "scene_index", "idx", "R", "G", "B", "L", "a", "b", "weight"]
        elif palettes_df.shape[1] == 11:
            palettes_df.columns = ["video", "scene_index", "idx", "R", "G", "B", "L", "a", "b", "weight", "pixel_weight"]
        else:
            raise ValueError("Unsupported dominant_palettes.csv format.")

    if "scene" in palettes_df.columns and "scene_index" not in palettes_df.columns:
        palettes_df = palettes_df.rename(columns={"scene": "scene_index"})

    if "pixel_weight" not in palettes_df.columns:
        palettes_df["pixel_weight"] = palettes_df["weight"]

    required_scene_cols = {"scene_index", "start_time", "end_time", "avg_L", "avg_C"}
    required_palette_cols = {"scene_index", "R", "G", "B", "L", "a", "b", "weight"}

    if not required_scene_cols.issubset(scenes_df.columns):
        raise ValueError("scenes.csv is missing required columns for art generation.")
    if not required_palette_cols.issubset(palettes_df.columns):
        raise ValueError("dominant_palettes.csv is missing required columns for art generation.")

    scenes_df = scenes_df.sort_values("scene_index").reset_index(drop=True)
    palettes_df = palettes_df[palettes_df["scene_index"].isin(scenes_df["scene_index"])].copy()
    palettes_df = palettes_df.reset_index(drop=True)

    return scenes_df, palettes_df


def _gaussian_kernel1d(sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.array([1.0], dtype=np.float32)
    radius = max(1, int(math.ceil(sigma * 3)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(x ** 2) / (2 * sigma * sigma))
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


def _smooth_axis(data: np.ndarray, sigma: float, axis: int) -> np.ndarray:
    if sigma <= 0:
        return data.astype(np.float32, copy=True)

    kernel = _gaussian_kernel1d(sigma)
    moved = np.moveaxis(data, axis, 0)
    out = np.empty_like(moved, dtype=np.float32)
    flat_shape = (moved.shape[0], int(np.prod(moved.shape[1:])))
    flat_in = moved.reshape(flat_shape)
    flat_out = out.reshape(flat_shape)

    for idx in range(flat_shape[1]):
        flat_out[:, idx] = np.convolve(flat_in[:, idx], kernel, mode="same")

    return np.moveaxis(out, 0, axis)


def _allocate_scene_widths(durations: np.ndarray, target_width: int) -> np.ndarray:
    scene_count = len(durations)
    if scene_count == 0:
        return np.array([], dtype=np.int32)

    target_width = max(target_width, scene_count)
    base = np.ones(scene_count, dtype=np.int32)
    remaining = target_width - scene_count

    if remaining <= 0:
        return base

    duration_sum = float(np.sum(durations))
    if duration_sum <= 1e-6:
        durations = np.ones_like(durations, dtype=np.float32)
        duration_sum = float(np.sum(durations))

    raw = (durations / duration_sum) * remaining
    extra = np.floor(raw).astype(np.int32)
    widths = base + extra

    leftover = remaining - int(extra.sum())
    if leftover > 0:
        order = np.argsort(raw - extra)[::-1]
        widths[order[:leftover]] += 1

    return widths


def _repeat_by_scene(values: np.ndarray, widths: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.repeat(values, widths, axis=axis)


def _add_grain(img: np.ndarray, strength: float = 7.0) -> np.ndarray:
    noise = np.random.normal(0.0, strength, img.shape).astype(np.float32)
    out = img.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def _add_vignette(img: np.ndarray, strength: float = 0.22) -> np.ndarray:
    h, w = img.shape[:2]
    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    xv, yv = np.meshgrid(x, y)
    radial = np.sqrt(xv * xv + yv * yv)
    mask = 1.0 - np.clip((radial - 0.15) / 1.15, 0.0, 1.0) * strength
    out = img.astype(np.float32) * mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _mount_on_matte(img: np.ndarray, margin: int = 80, border: int = 2) -> np.ndarray:
    h, w = img.shape[:2]
    canvas = np.full((h + margin * 2, w + margin * 2, 3), MATTE_BG, dtype=np.uint8)
    y0 = margin
    x0 = margin
    canvas[y0:y0 + h, x0:x0 + w] = img

    shadow = np.zeros_like(canvas, dtype=np.uint8)
    shadow[y0 + 10:y0 + h + 10, x0 + 10:x0 + w + 10] = 32
    shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=16, sigmaY=16)
    canvas = np.clip(canvas.astype(np.float32) + shadow.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
    canvas[y0:y0 + h, x0:x0 + w] = img
    cv2.rectangle(canvas, (x0 - border, y0 - border), (x0 + w + border - 1, y0 + h + border - 1), (92, 88, 92), border)
    return canvas


def _save_rgb(path: str, img: np.ndarray) -> None:
    ensure_dir(os.path.dirname(path))
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def _boost_rgb(rgb: np.ndarray, sat_scale: float = 1.32, val_scale: float = 1.04) -> np.ndarray:
    boosted = []
    for color in np.asarray(rgb):
        h, s, v = colorsys.rgb_to_hsv(color[0] / 255.0, color[1] / 255.0, color[2] / 255.0)
        s = float(np.clip(s * sat_scale, 0.0, 1.0))
        v = float(np.clip(v * val_scale, 0.0, 1.0))
        rr, gg, bb = colorsys.hsv_to_rgb(h, s, v)
        boosted.append([int(round(rr * 255)), int(round(gg * 255)), int(round(bb * 255))])
    return np.asarray(boosted, dtype=np.uint8)


def _aggregate_palette_identity(palettes_df: pd.DataFrame, bin_size: int = 16, max_colors: int = 220) -> pd.DataFrame:
    work = palettes_df.copy()
    work["R_bin"] = (work["R"] // bin_size) * bin_size
    work["G_bin"] = (work["G"] // bin_size) * bin_size
    work["B_bin"] = (work["B"] // bin_size) * bin_size

    rows = []
    for _, group in work.groupby(["R_bin", "G_bin", "B_bin"], sort=False):
        weights = group["weight"].to_numpy(dtype=np.float32)
        rgb = np.average(group[["R", "G", "B"]].to_numpy(dtype=np.float32), axis=0, weights=weights)
        lum = float(np.average(group["L"].to_numpy(dtype=np.float32), weights=weights))
        h, s, v = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
        rows.append({
            "weight": float(np.sum(weights)),
            "R": rgb[0],
            "G": rgb[1],
            "B": rgb[2],
            "L": lum,
            "h": h,
            "s": s,
            "v": v,
        })

    agg = pd.DataFrame(rows)
    agg = agg.sort_values("weight", ascending=False).head(max_colors).reset_index(drop=True)
    total = float(agg["weight"].sum()) if not agg.empty else 1.0
    agg["weight_norm"] = agg["weight"] / max(total, 1e-6)
    return agg


def _identity_background(width: int, height: int, tone: Tuple[float, float, float] = (0.03, 0.03, 0.04)) -> np.ndarray:
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    xv, yv = np.meshgrid(x, y)
    radial = np.sqrt(xv * xv + yv * yv)
    bg = np.zeros((height, width, 3), dtype=np.float32)
    bg[..., 0] = tone[0] + (1.0 - np.clip(radial, 0.0, 1.0)) * 0.02
    bg[..., 1] = tone[1] + (1.0 - np.clip(radial, 0.0, 1.0)) * 0.018
    bg[..., 2] = tone[2] + (1.0 - np.clip(radial, 0.0, 1.0)) * 0.025
    return np.clip(bg * 255.0, 0, 255).astype(np.uint8)


def _screen_blend(base: np.ndarray, layer: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    opacity = float(np.clip(opacity, 0.0, 1.0))
    layer = np.clip(layer, 0.0, 1.0) * opacity
    return 1.0 - (1.0 - np.clip(base, 0.0, 1.0)) * (1.0 - layer)


def _unsharp_mask(img: np.ndarray, sigma: float = 2.4, amount: float = 0.32) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    sharpened = cv2.addWeighted(img.astype(np.float32), 1.0 + amount, blurred.astype(np.float32), -amount, 0.0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _render_color_constellation(agg_df: pd.DataFrame) -> np.ndarray:
    size = 4300
    bg = _identity_background(size, size, tone=(0.024, 0.025, 0.032))
    glow = np.zeros((size, size, 3), dtype=np.float32)
    core = bg.copy()
    colors = _boost_rgb(agg_df[["R", "G", "B"]].to_numpy(dtype=np.uint8), sat_scale=1.55, val_scale=1.12)
    center = np.array([size / 2.0, size / 2.0], dtype=np.float32)

    for idx, row in enumerate(agg_df.itertuples(index=False)):
        angle = row.h * 2.0 * math.pi
        radius = (0.16 + 0.70 * row.s + 0.08 * math.sin(idx * 0.55)) * (size * 0.40)
        x = int(round(center[0] + math.cos(angle) * radius))
        y = int(round(center[1] + math.sin(angle) * radius))
        color = colors[idx].astype(np.float32)
        glow_r = max(20, int(210 * math.sqrt(row.weight_norm + 0.002)))
        core_r = max(3, int(20 * math.sqrt(row.weight_norm + 0.001)))
        cv2.circle(glow, (x, y), glow_r, tuple(float(v) for v in color), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(core, (x, y), core_r, tuple(int(v) for v in colors[idx].tolist()), thickness=-1, lineType=cv2.LINE_AA)

    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=36.0, sigmaY=36.0)
    img = np.clip(bg.astype(np.float32) + glow * 0.30 + core.astype(np.float32) * 0.42, 0, 255).astype(np.uint8)
    img = _add_vignette(img, strength=0.18)
    img = _add_grain(img, strength=4.2)
    return _mount_on_matte(img, margin=74)


def _render_chromatic_resonance_field(agg_df: pd.DataFrame) -> np.ndarray:
    """Chromatic Resonance Field — a fine-art abstract that radiates the film's single dominant
    colour outward through organically warped concentric strata, like geological rings seen from
    above or a colour-field painting suffused with light.  The dominant colour is unmistakably
    the luminous core; each successive ring blends through the weighted palette, fading to deep
    dark at the perimeter.  Reads as a gallery artwork at a glance.
    """
    width, height = 5000, 5000

    # ── 1. Derive weighted dominant colour and ring palette ──────────────────
    weights = agg_df["weight_norm"].to_numpy(dtype=np.float32)
    rgb_raw = agg_df[["R", "G", "B"]].to_numpy(dtype=np.float32)
    # Single most-dominant colour is the glowing core
    top_idx = int(np.argmax(weights))
    dominant_rgb = _boost_rgb(
        np.array([rgb_raw[top_idx]], dtype=np.uint8), sat_scale=1.72, val_scale=1.14
    )[0].astype(np.float32) / 255.0

    # Ring colours sorted by weight (most dominant → outermost rings fade to dark)
    order = np.argsort(weights)[::-1]  # descending weight
    ring_colors_raw = _boost_rgb(
        rgb_raw[order].astype(np.uint8), sat_scale=1.48, val_scale=1.10
    ).astype(np.float32) / 255.0
    ring_weights = weights[order]
    ring_weights = ring_weights / max(float(ring_weights.sum()), 1e-6)

    # ── 2. Coordinate grids (normalised –1 … +1) ────────────────────────────
    yc = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    xc = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    xv, yv = np.meshgrid(xc, yc)  # (H, W)

    # ── 3. Domain warp — multi-frequency sine harmonics give organic geology ─
    # Each frequency band adds a different scale of deformation
    def _sine_warp(xv: np.ndarray, yv: np.ndarray, amp: float, freq: float, phase: float) -> Tuple[np.ndarray, np.ndarray]:
        dx = amp * np.sin(freq * yv + phase) + amp * 0.62 * np.cos(freq * 0.73 * xv + phase * 1.31)
        dy = amp * np.cos(freq * xv - phase * 0.87) + amp * 0.55 * np.sin(freq * 0.61 * yv + phase * 0.77)
        return xv + dx, yv + dy

    xw, yw = _sine_warp(xv, yv, amp=0.038, freq=3.7, phase=0.82)
    xw, yw = _sine_warp(xw, yw, amp=0.022, freq=7.1, phase=2.14)
    xw, yw = _sine_warp(xw, yw, amp=0.011, freq=13.9, phase=0.57)
    xw, yw = _sine_warp(xw, yw, amp=0.006, freq=27.3, phase=3.33)

    # Warped radial distance (ellipse: slightly taller than wide for elegance)
    dist = np.sqrt(xw * xw + (yw * 1.06) ** 2)  # 0 … ~1.6 across canvas

    # ── 4. Build ring colour field ───────────────────────────────────────────
    # We map dist → colour using a piecewise blend:
    #   [0.00 … 0.08]  pure white/dominant core (overexposed heart)
    #   [0.08 … 0.20]  dominant colour, fully saturated
    #   [0.20 … 0.90]  blend through ring_colors weighted by cumulative weight
    #   [0.90 … 1.40]  fade exponentially to near-black
    n_rings = min(len(ring_colors_raw), 18)  # cap for performance
    ring_colors_f = ring_colors_raw[:n_rings]
    ring_cum_w = np.cumsum(ring_weights[:n_rings])
    ring_cum_w = ring_cum_w / max(float(ring_cum_w[-1]), 1e-6)  # 0 … 1

    dist_inner = 0.08
    dist_outer_start = 0.20
    dist_outer_end = 0.90

    # Map each pixel's dist to a ring colour (vectorised interpolation)
    # t = 0 → dominant colour, t = 1 → last ring colour
    t = np.clip((dist - dist_outer_start) / (dist_outer_end - dist_outer_start), 0.0, 1.0)

    # For each pixel find which ring pair it falls between via ring_cum_w
    img_f = np.zeros((height, width, 3), dtype=np.float32)
    for ring_idx in range(n_rings):
        t_lo = ring_cum_w[ring_idx - 1] if ring_idx > 0 else 0.0
        t_hi = ring_cum_w[ring_idx]
        if t_hi - t_lo < 1e-4:
            continue
        local_t = np.clip((t - t_lo) / (t_hi - t_lo), 0.0, 1.0)  # 0…1 within ring
        prev_color = dominant_rgb if ring_idx == 0 else ring_colors_f[ring_idx - 1]
        curr_color = ring_colors_f[ring_idx]
        # Smooth cosine blend inside this ring band
        alpha = 0.5 * (1.0 - np.cos(local_t * math.pi))  # smooth-step
        ring_color = prev_color * (1.0 - alpha[..., None]) + curr_color * alpha[..., None]
        # Pixels that fall in this ring's t-range
        mask = (t >= t_lo) & (t < t_hi)
        img_f[mask] = ring_color[mask]

    # Pixels beyond t=1 (outer dark zone)
    outer_mask = t >= 1.0
    last_color = ring_colors_f[-1] if len(ring_colors_f) > 0 else np.zeros(3, dtype=np.float32)
    fade = np.exp(-4.0 * (dist - dist_outer_end))
    img_f[outer_mask] = (last_color * fade[..., None])[outer_mask]

    # ── 5. Core glow — overexposed luminous heart ────────────────────────────
    core_glow = np.exp(-((dist / dist_inner) ** 2.2)) ** 1.4  # tight bright disc
    core_halo = np.exp(-((dist / (dist_inner * 3.5)) ** 1.6))  # softer halo
    white_core = np.ones(3, dtype=np.float32)
    img_f += core_glow[..., None] * (white_core * 0.82 + dominant_rgb * 0.18)
    img_f = _screen_blend(img_f, dominant_rgb * core_halo[..., None] * 0.55)

    # ── 6. Subtle radial light gradient (brighter towards centre) ────────────
    radial_light = 1.0 + 0.25 * np.exp(-(dist / 0.55) ** 2)
    img_f = np.clip(img_f * radial_light[..., None], 0.0, 1.0)

    # ── 7. Tone-map, grain, vignette, mount ─────────────────────────────────
    # Soft gamma lift (not pure gamma — preserves mid-tone richness)
    img_f = np.power(np.clip(img_f, 0.0, 1.0), 0.88)

    # Deep background: very dark desaturated canvas so the colours *glow*
    bg = np.full((height, width, 3), 0.018, dtype=np.float32)
    fade_to_bg = np.clip((dist - 0.12) / 1.2, 0.0, 1.0)[..., None]
    img_f = img_f * (1.0 - fade_to_bg * 0.92) + bg * fade_to_bg * 0.92
    img_f = np.clip(img_f, 0.0, 1.0)

    img = np.clip(img_f * 255.0, 0, 255).astype(np.uint8)
    img = _unsharp_mask(img, sigma=2.6, amount=0.28)
    img = _add_vignette(img, strength=0.30)
    img = _add_grain(img, strength=4.8)
    return _mount_on_matte(img, margin=74)


# ── Legacy alias (kept for any external callers that reference the old name) ──
_render_pigment_cloud = _render_chromatic_resonance_field


def _build_canonical_palette(palettes_df: pd.DataFrame, palette_size: int = 9) -> pd.DataFrame:
    work = palettes_df.copy()
    work["R_bin"] = (work["R"] // 24) * 24
    work["G_bin"] = (work["G"] // 24) * 24
    work["B_bin"] = (work["B"] // 24) * 24

    def weighted_mean(group: pd.DataFrame, column: str) -> float:
        return float(np.average(group[column], weights=group["weight"]))

    grouped = []
    for _, group in work.groupby(["R_bin", "G_bin", "B_bin"], sort=False):
        grouped.append({
            "weight": float(group["weight"].sum()),
            "R": weighted_mean(group, "R"),
            "G": weighted_mean(group, "G"),
            "B": weighted_mean(group, "B"),
            "L": weighted_mean(group, "L"),
            "a": weighted_mean(group, "a"),
            "b": weighted_mean(group, "b"),
        })

    canonical = pd.DataFrame(grouped)

    if canonical.empty:
        raise ValueError("Palette data could not be converted into an art palette.")

    hue_vals = []
    sat_vals = []
    val_vals = []
    order_keys = []
    for row in canonical.itertuples(index=False):
        h, s, v = colorsys.rgb_to_hsv(row.R / 255.0, row.G / 255.0, row.B / 255.0)
        hue_vals.append(h)
        sat_vals.append(s)
        val_vals.append(v)
        order_keys.append((v, -s, h))

    canonical["hue"] = hue_vals
    canonical["sat"] = sat_vals
    canonical["val"] = val_vals
    canonical["selection_score"] = canonical["weight"] * (0.9 + canonical["sat"] * 2.1)

    weighted_pick = canonical.sort_values("weight", ascending=False).head(max(4, palette_size // 2))
    accent_pick = canonical.sort_values(["selection_score", "sat"], ascending=False).head(max(4, palette_size))
    canonical = pd.concat([weighted_pick, accent_pick], ignore_index=True).drop_duplicates(subset=["R", "G", "B"])
    canonical = canonical.sort_values(["selection_score", "weight"], ascending=False).head(palette_size).reset_index(drop=True)

    reduced_order_keys = []
    for row in canonical.itertuples(index=False):
        h, s, v = colorsys.rgb_to_hsv(row.R / 255.0, row.G / 255.0, row.B / 255.0)
        reduced_order_keys.append((v, -s, h))

    canonical["sort_key"] = reduced_order_keys
    canonical = canonical.sort_values("sort_key").drop(columns=["sort_key", "selection_score", "hue", "sat", "val"]).reset_index(drop=True)
    return canonical


def _build_overall_dominant_palette(palettes_df: pd.DataFrame, palette_size: int = 9) -> pd.DataFrame:
    work = palettes_df.copy()
    work["R_bin"] = (work["R"] // 24) * 24
    work["G_bin"] = (work["G"] // 24) * 24
    work["B_bin"] = (work["B"] // 24) * 24

    rows = []
    for _, group in work.groupby(["R_bin", "G_bin", "B_bin"], sort=False):
        weights = group["weight"].to_numpy(dtype=np.float32)
        rgb = np.average(group[["R", "G", "B"]].to_numpy(dtype=np.float32), axis=0, weights=weights)
        lab = np.average(group[["L", "a", "b"]].to_numpy(dtype=np.float32), axis=0, weights=weights)
        h, s, v = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
        rows.append({
            "weight": float(np.sum(weights)),
            "R": float(rgb[0]),
            "G": float(rgb[1]),
            "B": float(rgb[2]),
            "L": float(lab[0]),
            "a": float(lab[1]),
            "b": float(lab[2]),
            "hue": float(h),
            "sat": float(s),
            "val": float(v),
        })

    dominant = pd.DataFrame(rows)
    if dominant.empty:
        raise ValueError("Palette data could not be converted into an overall dominant palette.")

    dominant = dominant.sort_values("weight", ascending=False).head(palette_size).reset_index(drop=True)
    weight_total = float(dominant["weight"].sum())
    dominant["weight_norm"] = dominant["weight"] / max(weight_total, 1e-6)
    dominant = dominant.sort_values(["hue", "val"], ascending=[True, False]).reset_index(drop=True)
    return dominant


def _assign_to_canonical(palettes_df: pd.DataFrame, canonical_df: pd.DataFrame) -> np.ndarray:
    points = palettes_df[["L", "a", "b"]].to_numpy(dtype=np.float32)
    canonical = canonical_df[["L", "a", "b"]].to_numpy(dtype=np.float32)
    distances = np.sum((points[:, None, :] - canonical[None, :, :]) ** 2, axis=2)
    return np.argmin(distances, axis=1)


def _scene_palette_matrix(scenes_df: pd.DataFrame, palettes_df: pd.DataFrame, canonical_df: pd.DataFrame) -> np.ndarray:
    scene_ids = scenes_df["scene_index"].astype(int).tolist()
    scene_to_idx = {scene_id: i for i, scene_id in enumerate(scene_ids)}
    mat = np.zeros((len(scene_ids), len(canonical_df)), dtype=np.float32)

    assigned = _assign_to_canonical(palettes_df, canonical_df)
    for palette_row, canonical_idx in zip(palettes_df.itertuples(index=False), assigned):
        if palette_row.scene_index not in scene_to_idx:
            continue
        mat[scene_to_idx[palette_row.scene_index], canonical_idx] += float(palette_row.weight)

    row_sums = mat.sum(axis=1, keepdims=True)
    nonzero = row_sums[:, 0] > 1e-6
    mat[nonzero] /= row_sums[nonzero]

    return mat


def _scene_rank_colors(scenes_df: pd.DataFrame, palettes_df: pd.DataFrame, bands: int = 4) -> np.ndarray:
    scene_ids = scenes_df["scene_index"].astype(int).tolist()
    palette_by_scene = {
        int(scene_id): group.sort_values("weight", ascending=False).head(bands).copy()
        for scene_id, group in palettes_df.groupby("scene_index")
    }

    colors = np.zeros((len(scene_ids), bands, 3), dtype=np.uint8)
    default_dark = np.array([18, 18, 20], dtype=np.uint8)

    for row_idx, scene_id in enumerate(scene_ids):
        group = palette_by_scene.get(scene_id)
        if group is None or group.empty:
            colors[row_idx, :] = default_dark
            continue

        group = group.sort_values("L")
        rows = list(group.itertuples(index=False))
        while len(rows) < bands:
            rows.append(rows[-1])

        for band_idx, row in enumerate(rows[:bands]):
            boosted = _boost_rgb(np.array([[row.R, row.G, row.B]], dtype=np.uint8), sat_scale=1.26, val_scale=1.05)[0]
            colors[row_idx, band_idx] = boosted

    return colors


def _scene_weighted_columns(scenes_df: pd.DataFrame, palettes_df: pd.DataFrame, column_height: int = 240, top_k: int = 8) -> np.ndarray:
    scene_ids = scenes_df["scene_index"].astype(int).tolist()
    palette_by_scene = {
        int(scene_id): group.sort_values("weight", ascending=False).head(top_k).copy()
        for scene_id, group in palettes_df.groupby("scene_index")
    }

    columns = np.zeros((column_height, len(scene_ids), 3), dtype=np.uint8)
    fallback = np.array([20, 20, 22], dtype=np.uint8)
    y = np.linspace(0.0, 1.0, column_height, dtype=np.float32)

    for scene_col, scene_id in enumerate(scene_ids):
        group = palette_by_scene.get(scene_id)
        if group is None or group.empty:
            columns[:, scene_col] = fallback
            continue

        group = group.sort_values("weight", ascending=False)
        weights = group["weight"].to_numpy(dtype=np.float32)
        weights_sum = float(np.sum(weights))
        if weights_sum <= 1e-6:
            weights = np.full(len(group), 1.0 / max(len(group), 1), dtype=np.float32)
        else:
            weights = weights / weights_sum

        accum = np.zeros((column_height, 3), dtype=np.float32)
        accum_w = np.zeros(column_height, dtype=np.float32)

        for rank, (row, w_norm) in enumerate(zip(group.itertuples(index=False), weights.tolist())):
            color = _boost_rgb(np.array([[row.R, row.G, row.B]], dtype=np.uint8), sat_scale=1.28, val_scale=1.05)[0].astype(np.float32)

            # Deterministic vertical placement so the full strip has structure, but without hard aligned bands.
            phase = (scene_col * 0.173 + rank * 0.619) % 1.0
            center = ((rank + 0.7) / (len(weights) + 0.9) + (phase - 0.5) * 0.18) % 1.0
            sigma = max(0.06, 0.18 - rank * 0.012)
            profile = np.exp(-0.5 * ((y - center) / sigma) ** 2).astype(np.float32)

            if rank < 3:
                center2 = (center + 0.36 + 0.07 * math.sin((scene_col + 1) * (rank + 1))) % 1.0
                profile += 0.55 * np.exp(-0.5 * ((y - center2) / (sigma * 1.12)) ** 2).astype(np.float32)

            profile *= float(w_norm)
            accum += profile[:, None] * color[None, :]
            accum_w += profile

        accum_w = np.maximum(accum_w, 1e-6)
        column = np.clip(accum / accum_w[:, None], 0, 255).astype(np.uint8)
        columns[:, scene_col] = column

    return columns


def _dominant_scene_colors(scenes_df: pd.DataFrame, palettes_df: pd.DataFrame) -> np.ndarray:
    scene_ids = scenes_df["scene_index"].astype(int).tolist()
    palette_by_scene = {
        int(scene_id): group.sort_values("weight", ascending=False)
        for scene_id, group in palettes_df.groupby("scene_index")
    }

    colors = np.zeros((len(scene_ids), 3), dtype=np.uint8)
    for row_idx, scene_id in enumerate(scene_ids):
        group = palette_by_scene.get(scene_id)
        if group is None or group.empty:
            colors[row_idx] = (24, 24, 26)
            continue
        top = group.iloc[0]
        colors[row_idx] = _boost_rgb(np.array([[top["R"], top["G"], top["B"]]], dtype=np.uint8), sat_scale=1.4, val_scale=1.08)[0]

    return colors


def _render_long_color_strip(scenes_df: pd.DataFrame, palettes_df: pd.DataFrame) -> np.ndarray:
    durations = (scenes_df["end_time"] - scenes_df["start_time"]).clip(lower=0.1).to_numpy(dtype=np.float32)
    target_width = int(np.clip(len(scenes_df) * 3, 12000, 18000))
    target_height = 2800
    widths = _allocate_scene_widths(durations, target_width)
    base_columns = _scene_weighted_columns(scenes_df, palettes_df, column_height=240, top_k=8)
    repeated = np.repeat(base_columns, widths, axis=1).astype(np.float32)
    repeated = cv2.GaussianBlur(repeated, (0, 0), sigmaX=max(0.75, target_width / 12000.0), sigmaY=0.45)
    img = cv2.resize(repeated, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    img = np.clip(img, 0, 255).astype(np.uint8)

    light = np.linspace(0.95, 1.02, target_height, dtype=np.float32)[:, None, None]
    img = np.clip(img.astype(np.float32) * light, 0, 255).astype(np.uint8)
    img = _add_grain(img, strength=4.2)

    return _mount_on_matte(img, margin=72)


def _draw_palette_medallion(canvas: np.ndarray, center: Tuple[int, int], radius_outer: int, radius_inner: int, dominant_df: pd.DataFrame) -> None:
    colors = _boost_rgb(dominant_df[["R", "G", "B"]].to_numpy(dtype=np.uint8), sat_scale=1.18, val_scale=1.03)
    segment_count = len(colors)
    if segment_count == 0:
        return

    weights = dominant_df["weight_norm"].to_numpy(dtype=np.float32) if "weight_norm" in dominant_df.columns else np.full(segment_count, 1.0 / segment_count, dtype=np.float32)
    weights = weights / max(float(np.sum(weights)), 1e-6)
    start_angle = 0.0

    for color, weight in zip(colors, weights.tolist()):
        sweep = 360.0 * float(weight)
        end_angle = start_angle + sweep
        cv2.ellipse(
            canvas,
            center,
            (radius_outer, radius_outer),
            -90,
            int(round(start_angle)),
            int(round(end_angle)),
            tuple(int(v) for v in color.tolist()),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        start_angle = end_angle

    cv2.circle(canvas, center, radius_inner, (10, 10, 12), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, center, radius_outer, (88, 84, 90), thickness=4, lineType=cv2.LINE_AA)
    cv2.circle(canvas, center, radius_inner, (88, 84, 90), thickness=3, lineType=cv2.LINE_AA)


def _render_spiral_signature(scenes_df: pd.DataFrame, palettes_df: pd.DataFrame, dominant_palette_df: pd.DataFrame) -> np.ndarray:
    size = 4096
    center = (size // 2, size // 2)
    dominant_colors = _dominant_scene_colors(scenes_df, palettes_df)
    scene_count = len(dominant_colors)

    bg = np.zeros((size, size, 3), dtype=np.float32)
    y = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xv, yv = np.meshgrid(x, y)
    radial = np.sqrt(xv * xv + yv * yv)
    bg[..., 0] = 0.035 + (1.0 - np.clip(radial, 0.0, 1.0)) * 0.015
    bg[..., 1] = 0.035 + (1.0 - np.clip(radial, 0.0, 1.0)) * 0.012
    bg[..., 2] = 0.045 + (1.0 - np.clip(radial, 0.0, 1.0)) * 0.020

    glow_layer = np.zeros((size, size, 3), dtype=np.float32)
    line_layer = np.zeros((size, size, 3), dtype=np.uint8)

    turns = 11.5
    radius_start = 380.0
    radius_end = 1720.0
    previous = None

    for idx, color in enumerate(dominant_colors):
        t = idx / max(scene_count - 1, 1)
        angle = (-0.5 * math.pi) + turns * 2.0 * math.pi * t
        radius = radius_start + (radius_end - radius_start) * t
        px = int(round(center[0] + math.cos(angle) * radius))
        py = int(round(center[1] + math.sin(angle) * radius))
        point = (px, py)
        if previous is not None:
            color_tuple = tuple(int(v) for v in color.tolist())
            thickness_glow = max(14, int(round(20 - t * 8)))
            thickness_line = max(4, int(round(7 - t * 2)))
            cv2.line(glow_layer, previous, point, color_tuple, thickness_glow, cv2.LINE_AA)
            cv2.line(line_layer, previous, point, color_tuple, thickness_line, cv2.LINE_AA)
        previous = point

    glow_layer = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=20.0, sigmaY=20.0)
    composed = np.clip(bg * 255.0 + glow_layer * 0.55 + line_layer.astype(np.float32), 0, 255).astype(np.uint8)

    _draw_palette_medallion(composed, center, radius_outer=280, radius_inner=138, dominant_df=dominant_palette_df)
    cv2.circle(composed, center, 340, (40, 38, 42), thickness=2, lineType=cv2.LINE_AA)
    composed = _add_vignette(composed, strength=0.18)
    composed = _add_grain(composed, strength=4.8)

    return _mount_on_matte(composed, margin=70)


def _render_fingerprint_tapestry(
    scenes_df: pd.DataFrame,
    canonical_df: pd.DataFrame,
    scene_matrix: np.ndarray,
) -> np.ndarray:
    durations = (scenes_df["end_time"] - scenes_df["start_time"]).clip(lower=0.1).to_numpy(dtype=np.float32)
    width = min(10000, max(4200, len(scenes_df) * 2))
    widths = _allocate_scene_widths(durations, width)

    repeated = _repeat_by_scene(scene_matrix, widths, axis=0).T
    repeated = _smooth_axis(repeated, sigma=max(2.0, repeated.shape[1] / 260.0), axis=1)
    repeated = np.clip(repeated, 0.0, None)
    repeated_sum = repeated.sum(axis=0, keepdims=True) + 1e-6
    repeated /= repeated_sum

    art_h = 1700
    art_w = repeated.shape[1]
    img = np.full((art_h, art_w, 3), DARK_BG, dtype=np.uint8)
    colors = _boost_rgb(canonical_df[["R", "G", "B"]].to_numpy(dtype=np.uint8), sat_scale=1.42, val_scale=1.05)

    cum = np.cumsum(repeated, axis=0)
    prev = np.zeros(art_w, dtype=np.float32)

    for color_idx, rgb in enumerate(colors):
        upper = cum[color_idx]
        y_top = np.round(art_h * (1.0 - upper)).astype(np.int32)
        y_bottom = np.round(art_h * (1.0 - prev)).astype(np.int32)
        for x in range(art_w):
            top = int(np.clip(y_top[x], 0, art_h - 1))
            bottom = int(np.clip(y_bottom[x], 0, art_h))
            if bottom > top:
                img[top:bottom, x] = rgb
        prev = upper

    img = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2, sigmaY=0.9)

    vertical_light = np.linspace(0.84, 1.08, art_h, dtype=np.float32)[:, None, None]
    horizontal_light = np.linspace(0.98, 1.02, art_w, dtype=np.float32)[None, :, None]
    img = np.clip(img.astype(np.float32) * vertical_light * horizontal_light, 0, 255).astype(np.uint8)
    img = _add_vignette(img, strength=0.18)
    img = _add_grain(img, strength=5.5)

    return _mount_on_matte(img, margin=78)


def _render_luminance_nebula(scenes_df: pd.DataFrame, palettes_df: pd.DataFrame) -> np.ndarray:
    bins = 64
    scene_count = len(scenes_df)
    durations = (scenes_df["end_time"] - scenes_df["start_time"]).clip(lower=0.1).to_numpy(dtype=np.float32)
    width = min(7200, max(3200, scene_count * 2))
    widths = _allocate_scene_widths(durations, width)

    scene_to_idx = {int(scene_id): i for i, scene_id in enumerate(scenes_df["scene_index"].tolist())}
    emission = np.zeros((bins, scene_count, 3), dtype=np.float32)

    for row in palettes_df.itertuples(index=False):
        if row.scene_index not in scene_to_idx:
            continue
        x = scene_to_idx[row.scene_index]
        luminance = float(np.clip(row.L, 0.0, 100.0))
        y = int(round((1.0 - luminance / 100.0) * (bins - 1)))
        boosted_color = _boost_rgb(np.array([[row.R, row.G, row.B]], dtype=np.uint8), sat_scale=1.7, val_scale=1.1)[0]
        color = boosted_color.astype(np.float32) / 255.0
        _, sat, _ = colorsys.rgb_to_hsv(color[0], color[1], color[2])
        strength = float(row.weight) * (0.45 + sat * 2.5) * (0.8 + 0.6 * min(float(row.pixel_weight), 1.0))

        for offset, factor in [(-1, 0.28), (0, 1.0), (1, 0.28)]:
            yy = y + offset
            if 0 <= yy < bins:
                emission[yy, x] += color * strength * factor

    emission = np.repeat(emission, widths, axis=1)
    target_h = 1700
    target_w = emission.shape[1]
    emission = cv2.resize(emission, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    emission = cv2.GaussianBlur(emission, (0, 0), sigmaX=max(10.0, target_w / 230.0), sigmaY=16.0)

    intensity = np.linalg.norm(emission, axis=2)
    if float(intensity.max()) > 1e-6:
        intensity /= float(intensity.max())

    bg = np.zeros((target_h, target_w, 3), dtype=np.float32)
    gradient = np.linspace(0.0, 1.0, target_h, dtype=np.float32)[:, None]
    bg[..., 0] = 0.05 + gradient * 0.04
    bg[..., 1] = 0.045 + gradient * 0.03
    bg[..., 2] = 0.065 + gradient * 0.055

    intensity = np.power(intensity, 0.72)
    glow = np.clip(emission * 4.6, 0.0, 1.0)
    glow += intensity[..., None] * np.array([0.14, 0.09, 0.2], dtype=np.float32)
    img = np.clip((bg + glow) * 255.0, 0, 255).astype(np.uint8)
    img = np.clip(np.power(img.astype(np.float32) / 255.0, 0.9) * 255.0, 0, 255).astype(np.uint8)
    img = _add_vignette(img, strength=0.28)
    img = _add_grain(img, strength=6.5)

    return _mount_on_matte(img, margin=78)


def _make_scene_tile(scene_rows: pd.DataFrame, tile_size: int = 156) -> np.ndarray:
    tile = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
    if scene_rows.empty:
        tile[:] = (24, 24, 26)
        return tile

    rows = scene_rows.sort_values("weight", ascending=False).head(5).copy()
    rows["weight_norm"] = rows["weight"] / max(float(rows["weight"].sum()), 1e-6)
    rows = rows.sort_values("L")

    cursor = 0
    for row in rows.itertuples(index=False):
        stripe_w = max(1, int(round(row.weight_norm * tile_size)))
        end = min(tile_size, cursor + stripe_w)
        boosted = _boost_rgb(np.array([[row.R, row.G, row.B]], dtype=np.uint8), sat_scale=1.3, val_scale=1.05)[0]
        tile[:, cursor:end] = boosted
        cursor = end

    if cursor < tile_size:
        tail = rows.iloc[-1]
        tile[:, cursor:] = (int(tail["R"]), int(tail["G"]), int(tail["B"]))

    overlay = np.zeros_like(tile, dtype=np.float32)
    for idx, row in enumerate(rows.itertuples(index=False)):
        center_y = int((idx + 0.8) / (len(rows) + 0.8) * tile_size)
        radius = max(18, int(tile_size * (0.16 + row.weight_norm * 0.32)))
        boosted = _boost_rgb(np.array([[row.R, row.G, row.B]], dtype=np.uint8), sat_scale=1.45, val_scale=1.08)[0]
        color = boosted.astype(np.float32) / 255.0
        yy, xx = np.ogrid[:tile_size, :tile_size]
        dist = ((yy - center_y) ** 2 + (xx - tile_size / 2) ** 2) / float(radius * radius)
        mask = np.exp(-dist * 1.6)[..., None]
        overlay += mask * color * (0.5 + 0.55 * float(row.weight_norm))

    overlay = np.clip(overlay, 0.0, 1.0)
    tile = np.clip(tile.astype(np.float32) * 0.58 + overlay * 255.0 * 0.9, 0, 255).astype(np.uint8)
    tile = cv2.GaussianBlur(tile, (0, 0), sigmaX=2.8, sigmaY=2.8)

    enlarged = cv2.copyMakeBorder(tile, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    matrix = cv2.getRotationMatrix2D((enlarged.shape[1] / 2, enlarged.shape[0] / 2), -24.0, 1.06)
    rotated = cv2.warpAffine(enlarged, matrix, (enlarged.shape[1], enlarged.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    y0 = (rotated.shape[0] - tile_size) // 2
    x0 = (rotated.shape[1] - tile_size) // 2
    tile = rotated[y0:y0 + tile_size, x0:x0 + tile_size]

    vignette = np.linspace(1.08, 0.88, tile_size, dtype=np.float32)
    tile = np.clip(tile.astype(np.float32) * vignette[:, None, None], 0, 255).astype(np.uint8)
    cv2.rectangle(tile, (0, 0), (tile_size - 1, tile_size - 1), (82, 78, 82), 2)
    return tile


def _render_scene_quilt(scenes_df: pd.DataFrame, palettes_df: pd.DataFrame) -> np.ndarray:
    scene_count = len(scenes_df)
    sample_target = min(144, scene_count)
    if sample_target <= 0:
        raise ValueError("No scenes available for quilt generation.")

    sample_positions = np.linspace(0, scene_count - 1, sample_target, dtype=int)
    sampled_scene_ids = scenes_df.iloc[sample_positions]["scene_index"].astype(int).tolist()

    columns = 12 if sample_target >= 72 else 10 if sample_target >= 40 else 8
    rows = int(math.ceil(sample_target / columns))
    tile = 156
    gap = 18
    margin = 90

    h = margin * 2 + rows * tile + max(0, rows - 1) * gap
    w = margin * 2 + columns * tile + max(0, columns - 1) * gap
    canvas = np.full((h, w, 3), DARK_BG, dtype=np.uint8)

    for idx, scene_id in enumerate(sampled_scene_ids):
        row = idx // columns
        col = idx % columns
        y0 = margin + row * (tile + gap)
        x0 = margin + col * (tile + gap)
        scene_rows = palettes_df[palettes_df["scene_index"] == scene_id]
        canvas[y0:y0 + tile, x0:x0 + tile] = _make_scene_tile(scene_rows, tile_size=tile)

    accent = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    canvas = np.clip(canvas.astype(np.float32) * (0.93 + accent[..., None] * 0.08), 0, 255).astype(np.uint8)
    canvas = _add_vignette(canvas, strength=0.20)
    canvas = _add_grain(canvas, strength=5.0)

    return _mount_on_matte(canvas, margin=72)


def create_art_gallery(analysis_dir: str) -> Dict[str, object]:
    analysis_dir = os.path.abspath(analysis_dir)
    scenes_df, palettes_df = _load_art_data(analysis_dir)

    video_name = safe_name(os.path.basename(os.path.normpath(analysis_dir)))
    art_dir = os.path.join(analysis_dir, "Art")
    ensure_dir(art_dir)

    canonical_df = _build_canonical_palette(palettes_df, palette_size=9)
    dominant_palette_df = _build_overall_dominant_palette(palettes_df, palette_size=9)
    identity_df = _aggregate_palette_identity(palettes_df, bin_size=16, max_colors=220)

    outputs = []
    artwork_specs = [
        ("01_Long_Color_Strip", "High-resolution four-band color strip built from the entire timeline with no random frame selection.", _render_long_color_strip(scenes_df, palettes_df)),
        ("02_Spiral_Signature", "High-resolution spiral fingerprint built from dominant scene colors with a weighted whole-video dominant palette at the center.", _render_spiral_signature(scenes_df, palettes_df, dominant_palette_df)),
        ("03_Color_Constellation", "High-resolution constellation built from the full palette identity of the game.", _render_color_constellation(identity_df)),
        ("04_Chromatic_Resonance", "Large-format fine-art abstract: the film's single dominant colour radiates as a luminous core through organically warped concentric strata of the full palette.", _render_chromatic_resonance_field(identity_df)),
    ]

    for stem, description, image in artwork_specs:
        filename = f"{video_name}_{stem}.png"
        out_path = os.path.join(art_dir, filename)
        _save_rgb(out_path, image)
        outputs.append({
            "file": filename,
            "path": out_path,
            "description": description,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
        })

    manifest = {
        "video": video_name,
        "analysis_dir": analysis_dir,
        "output_dir": art_dir,
        "scene_count": int(len(scenes_df)),
        "artworks": outputs,
    }
    manifest_path = os.path.join(art_dir, "art_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    manifest["manifest_path"] = manifest_path
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate gallery-style art pieces from a Chromanator analysis folder.")
    parser.add_argument("--analysis", "-a", required=True, help="Path to an analyzed video folder (e.g. outputs/MyVideo.mp4)")
    args = parser.parse_args()

    result = create_art_gallery(args.analysis)
    print(f"Created {len(result['artworks'])} artworks in {result['output_dir']}")
