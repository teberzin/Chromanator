import os
import json
import math
import argparse
import colorsys
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

from tools.art_module import _load_art_data, _boost_rgb, _mount_on_matte, _save_rgb, _add_grain, _add_vignette
from core.utils import ensure_dir, safe_name


def _aggregate_palette(palettes_df: pd.DataFrame, bin_size: int = 16, max_colors: int = 256) -> pd.DataFrame:
    work = palettes_df.copy()
    work["R_bin"] = (work["R"] // bin_size) * bin_size
    work["G_bin"] = (work["G"] // bin_size) * bin_size
    work["B_bin"] = (work["B"] // bin_size) * bin_size

    rows = []
    for _, group in work.groupby(["R_bin", "G_bin", "B_bin"], sort=False):
        weight = float(group["weight"].sum())
        rgb = np.average(group[["R", "G", "B"]].to_numpy(dtype=np.float32), axis=0, weights=group["weight"].to_numpy(dtype=np.float32))
        lum = float(np.average(group["L"].to_numpy(dtype=np.float32), weights=group["weight"].to_numpy(dtype=np.float32)))
        h, s, v = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
        rows.append({
            "weight": weight,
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


def _make_background(width: int, height: int, tone: Tuple[float, float, float] = (0.03, 0.03, 0.04)) -> np.ndarray:
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    xv, yv = np.meshgrid(x, y)
    radial = np.sqrt(xv * xv + yv * yv)
    bg = np.zeros((height, width, 3), dtype=np.float32)
    bg[..., 0] = tone[0] + (1.0 - np.clip(radial, 0.0, 1.0)) * 0.02
    bg[..., 1] = tone[1] + (1.0 - np.clip(radial, 0.0, 1.0)) * 0.018
    bg[..., 2] = tone[2] + (1.0 - np.clip(radial, 0.0, 1.0)) * 0.025
    return np.clip(bg * 255.0, 0, 255).astype(np.uint8)


def _palette_rgb(agg_df: pd.DataFrame, sat_scale: float = 1.3, val_scale: float = 1.05) -> np.ndarray:
    return _boost_rgb(agg_df[["R", "G", "B"]].to_numpy(dtype=np.uint8), sat_scale=sat_scale, val_scale=val_scale)


def _render_color_constellation(agg_df: pd.DataFrame) -> np.ndarray:
    size = 3200
    bg = _make_background(size, size, tone=(0.025, 0.026, 0.032))
    glow = np.zeros((size, size, 3), dtype=np.float32)
    core = bg.copy()
    colors = _palette_rgb(agg_df, sat_scale=1.45, val_scale=1.08)
    center = np.array([size / 2.0, size / 2.0], dtype=np.float32)

    for idx, row in enumerate(agg_df.itertuples(index=False)):
        angle = row.h * 2.0 * math.pi
        radius = (0.18 + 0.68 * row.s + 0.08 * math.sin(idx * 0.7)) * (size * 0.42)
        x = int(round(center[0] + math.cos(angle) * radius))
        y = int(round(center[1] + math.sin(angle) * radius))
        color = colors[idx].astype(np.float32)
        glow_r = max(18, int(150 * math.sqrt(row.weight_norm + 0.002)))
        core_r = max(2, int(18 * math.sqrt(row.weight_norm + 0.001)))
        cv2.circle(glow, (x, y), glow_r, tuple(float(v) for v in color), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(core, (x, y), core_r, tuple(int(v) for v in colors[idx].tolist()), thickness=-1, lineType=cv2.LINE_AA)

    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=28.0, sigmaY=28.0)
    img = np.clip(bg.astype(np.float32) + glow * 0.22 + core.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
    img = _add_vignette(img, strength=0.2)
    img = _add_grain(img, strength=4.5)
    return _mount_on_matte(img, margin=70)


def _render_pigment_cloud(agg_df: pd.DataFrame) -> np.ndarray:
    width, height = 3600, 2600
    bg = _make_background(width, height, tone=(0.03, 0.025, 0.03))
    layer = np.zeros((height, width, 3), dtype=np.float32)
    colors = _palette_rgb(agg_df, sat_scale=1.4, val_scale=1.08)
    center = np.array([width / 2.0, height / 2.0], dtype=np.float32)

    for idx, row in enumerate(agg_df.itertuples(index=False)):
        angle = row.h * 2.0 * math.pi + idx * 0.13
        radius = (0.1 + row.s * 0.55 + 0.15 * math.sin(idx * 0.23)) * min(width, height) * 0.33
        px = center[0] + math.cos(angle) * radius
        py = center[1] + math.sin(angle) * radius * 0.72
        rx = max(40, int(340 * math.sqrt(row.weight_norm + 0.001)))
        ry = max(26, int(rx * (0.55 + 0.35 * row.s)))
        patch_w = min(width, rx * 6)
        patch_h = min(height, ry * 6)
        x0 = int(max(0, min(width - patch_w, round(px - patch_w / 2))))
        y0 = int(max(0, min(height - patch_h, round(py - patch_h / 2))))
        yy, xx = np.mgrid[0:patch_h, 0:patch_w].astype(np.float32)
        cx = patch_w / 2.0 + math.sin(idx * 0.41) * rx * 0.4
        cy = patch_h / 2.0 + math.cos(idx * 0.29) * ry * 0.4
        blob = np.exp(-(((xx - cx) ** 2) / (2 * rx * rx) + ((yy - cy) ** 2) / (2 * ry * ry)))
        layer[y0:y0 + patch_h, x0:x0 + patch_w] += blob[..., None] * colors[idx].astype(np.float32) * (0.35 + row.s * 0.5)

    layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=24.0, sigmaY=24.0)
    img = np.clip(bg.astype(np.float32) + layer * 0.18, 0, 255).astype(np.uint8)
    img = _add_vignette(img, strength=0.22)
    img = _add_grain(img, strength=4.8)
    return _mount_on_matte(img, margin=70)


def _render_chromatic_topography(agg_df: pd.DataFrame) -> np.ndarray:
    width, height = 3600, 2400
    bg = _make_background(width, height, tone=(0.028, 0.028, 0.032))
    img = bg.copy()
    sorted_df = agg_df.sort_values(["L", "weight"], ascending=[False, False]).reset_index(drop=True)
    colors = _palette_rgb(sorted_df, sat_scale=1.38, val_scale=1.06)
    x = np.arange(width, dtype=np.float32)
    base_y = np.linspace(300, height - 260, len(sorted_df), dtype=np.float32)

    prev_curve = np.full(width, height - 80, dtype=np.float32)
    for idx, row in enumerate(sorted_df.itertuples(index=False)):
        amp = 20 + row.s * 90 + math.sqrt(row.weight_norm + 0.001) * 160
        f1 = 0.004 + row.h * 0.010
        f2 = 0.007 + row.v * 0.009
        phase = idx * 0.37
        curve = base_y[idx] + np.sin(x * f1 + phase) * amp + np.cos(x * f2 + phase * 0.6) * amp * 0.35
        curve = np.clip(curve, 40, height - 100)
        fill = np.minimum(prev_curve, curve)
        color = (colors[idx].astype(np.float32) * (0.48 + row.s * 0.18)).astype(np.uint8)
        for xx in range(width):
            top = int(min(fill[xx], prev_curve[xx]))
            bottom = int(max(fill[xx], prev_curve[xx]))
            img[top:bottom, xx] = np.maximum(img[top:bottom, xx], color)
        pts = np.column_stack([x.astype(np.int32), curve.astype(np.int32)]).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, tuple(int(v) for v in colors[idx].tolist()), thickness=2, lineType=cv2.LINE_AA)
        prev_curve = curve

    img = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2, sigmaY=1.2)
    img = _add_vignette(img, strength=0.18)
    img = _add_grain(img, strength=4.3)
    return _mount_on_matte(img, margin=68)


def _render_color_halo(agg_df: pd.DataFrame) -> np.ndarray:
    size = 3400
    img = _make_background(size, size, tone=(0.025, 0.025, 0.032))
    center = (size // 2, size // 2)
    sorted_df = agg_df.sort_values(["h", "weight"], ascending=[True, False]).reset_index(drop=True)
    colors = _palette_rgb(sorted_df, sat_scale=1.5, val_scale=1.1)
    weights = sorted_df["weight_norm"].to_numpy(dtype=np.float32)
    weights /= max(float(weights.sum()), 1e-6)
    cum = np.cumsum(weights)
    rings = 6

    for ring in range(rings):
        r_outer = 1350 - ring * 150
        thickness = 82 if ring < 2 else 70
        for idx, weight in enumerate(weights):
            start = 360.0 * (cum[idx - 1] if idx > 0 else 0.0)
            end = 360.0 * cum[idx]
            ring_color = np.clip(colors[idx].astype(np.float32) * (1.0 - ring * 0.06), 0, 255).astype(np.uint8)
            cv2.ellipse(img, center, (r_outer, r_outer), -90, start, end, tuple(int(v) for v in ring_color.tolist()), thickness=thickness, lineType=cv2.LINE_AA)

    img = cv2.GaussianBlur(img, (0, 0), sigmaX=2.0, sigmaY=2.0)
    img = _add_vignette(img, strength=0.16)
    img = _add_grain(img, strength=4.0)
    return _mount_on_matte(img, margin=68)


def _render_weighted_mosaic(agg_df: pd.DataFrame) -> np.ndarray:
    width, height = 3200, 3200
    img = _make_background(width, height, tone=(0.028, 0.028, 0.03))
    colors = _palette_rgb(agg_df, sat_scale=1.34, val_scale=1.06)
    tile_count = 1800
    weights = agg_df["weight_norm"].to_numpy(dtype=np.float32)
    probs = weights / max(float(weights.sum()), 1e-6)
    cdf = np.cumsum(probs)

    for idx in range(tile_count):
        u = ((idx * 0.61803398875) % 1.0)
        color_idx = int(np.searchsorted(cdf, u, side="left"))
        color_idx = min(color_idx, len(colors) - 1)
        gx = idx % 45
        gy = idx // 45
        base_w = width / 45.0
        base_h = height / 40.0
        x0 = int(round(gx * base_w + math.sin(idx * 0.37) * 6))
        y0 = int(round(gy * base_h + math.cos(idx * 0.29) * 6))
        w = max(18, int(round(base_w * (0.75 + probs[color_idx] * 50))))
        h = max(18, int(round(base_h * (0.75 + probs[color_idx] * 50))))
        x1 = min(width, x0 + w)
        y1 = min(height, y0 + h)
        color = colors[color_idx]
        img[y0:y1, x0:x1] = np.maximum(img[y0:y1, x0:x1], color)

    img = cv2.GaussianBlur(img, (0, 0), sigmaX=3.2, sigmaY=3.2)
    img = _add_vignette(img, strength=0.14)
    img = _add_grain(img, strength=4.4)
    return _mount_on_matte(img, margin=66)


def _render_chromatic_marble(agg_df: pd.DataFrame) -> np.ndarray:
    width, height = 3600, 2400
    colors = _palette_rgb(agg_df.sort_values("weight", ascending=False), sat_scale=1.42, val_scale=1.08)
    weights = agg_df.sort_values("weight", ascending=False)["weight_norm"].to_numpy(dtype=np.float32)
    stripe_h = max(1, height // max(len(colors), 1))
    canvas = np.zeros((height, width, 3), dtype=np.float32)

    y = 0
    for color, w in zip(colors, weights):
        h_seg = max(1, int(round(stripe_h * (0.6 + w * 90))))
        y1 = min(height, y + h_seg)
        canvas[y:y1] = color
        y = y1
        if y >= height:
            break
    if y < height:
        canvas[y:] = colors[-1]

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    map_x = xx + np.sin(yy * 0.012 + xx * 0.002) * 38 + np.cos(yy * 0.021) * 16
    map_y = yy + np.sin(xx * 0.008 + yy * 0.003) * 52 + np.cos(xx * 0.014) * 18
    map_x = np.clip(map_x, 0, width - 1).astype(np.float32)
    map_y = np.clip(map_y, 0, height - 1).astype(np.float32)
    warped = cv2.remap(canvas.astype(np.uint8), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    warped = cv2.GaussianBlur(warped, (0, 0), sigmaX=4.0, sigmaY=4.0)
    warped = _add_vignette(warped, strength=0.18)
    warped = _add_grain(warped, strength=4.1)
    return _mount_on_matte(warped, margin=68)


def _render_color_monolith(agg_df: pd.DataFrame) -> np.ndarray:
    width, height = 2600, 3600
    bg = _make_background(width, height, tone=(0.024, 0.024, 0.03))
    img = bg.copy()
    slab_x0, slab_x1 = 520, width - 520
    slab_y0, slab_y1 = 220, height - 220
    slab = np.full((slab_y1 - slab_y0, slab_x1 - slab_x0, 3), (18, 18, 20), dtype=np.uint8)
    colors = _palette_rgb(agg_df.sort_values("weight", ascending=False), sat_scale=1.36, val_scale=1.06)
    weights = agg_df.sort_values("weight", ascending=False)["weight_norm"].to_numpy(dtype=np.float32)

    x = np.linspace(0.0, 1.0, slab.shape[1], dtype=np.float32)
    for idx, (color, w) in enumerate(zip(colors, weights)):
        center = ((idx * 0.127) % 1.0)
        sigma = 0.018 + 0.16 * math.sqrt(w + 0.0002)
        vein = np.exp(-0.5 * ((x - center) / sigma) ** 2)
        if idx < 14:
            center2 = (center + 0.18 + 0.07 * math.sin(idx * 0.9)) % 1.0
            vein += 0.65 * np.exp(-0.5 * ((x - center2) / (sigma * 1.2)) ** 2)
        slab = np.clip(slab.astype(np.float32) + vein[None, :, None] * color[None, None, :] * (0.12 + w * 5.5), 0, 255).astype(np.uint8)

    slab = cv2.GaussianBlur(slab, (0, 0), sigmaX=9.0, sigmaY=1.0)
    img[slab_y0:slab_y1, slab_x0:slab_x1] = slab
    cv2.rectangle(img, (slab_x0, slab_y0), (slab_x1 - 1, slab_y1 - 1), (88, 84, 90), 3)
    img = _add_vignette(img, strength=0.18)
    img = _add_grain(img, strength=4.4)
    return _mount_on_matte(img, margin=70)


def generate_identity_exploration(analysis_dir: str) -> Dict[str, object]:
    analysis_dir = os.path.abspath(analysis_dir)
    _, palettes_df = _load_art_data(analysis_dir)
    agg_df = _aggregate_palette(palettes_df, bin_size=16, max_colors=220)
    base_name = safe_name(os.path.basename(os.path.normpath(analysis_dir)))

    out_dir = os.path.join(analysis_dir, "Art_Identity_Exploration")
    ensure_dir(out_dir)

    pieces = [
        ("01_Color_Constellation", "All palette colors mapped as a glowing star field.", _render_color_constellation(agg_df)),
        ("02_Pigment_Cloud", "All colors diffused into a painterly suspended cloud.", _render_pigment_cloud(agg_df)),
        ("03_Chromatic_Topography", "The total palette turned into layered topographic ridges.", _render_chromatic_topography(agg_df)),
        ("04_Color_Halo", "The full palette arranged into a ceremonial weighted halo.", _render_color_halo(agg_df)),
        ("05_Weighted_Mosaic_Field", "All colors expressed as a dense designed mosaic field.", _render_weighted_mosaic(agg_df)),
        ("06_Chromatic_Marble", "A marbled abstract print made from the entire palette.", _render_chromatic_marble(agg_df)),
        ("07_Color_Monolith", "A tall monolithic slab carrying the game's full color identity.", _render_color_monolith(agg_df)),
    ]

    outputs = []
    for stem, description, image in pieces:
        filename = f"{base_name}_{stem}.png"
        path = os.path.join(out_dir, filename)
        _save_rgb(path, image)
        outputs.append({
            "name": stem,
            "description": description,
            "path": path,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
        })

    manifest = {
        "analysis_dir": analysis_dir,
        "output_dir": out_dir,
        "options": outputs,
    }
    manifest_path = os.path.join(out_dir, "identity_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    manifest["manifest_path"] = manifest_path
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate abstract color-identity exploration artworks.")
    parser.add_argument("--analysis", "-a", required=True, help="Analyzed video folder")
    args = parser.parse_args()

    result = generate_identity_exploration(args.analysis)
    print(result["output_dir"])
