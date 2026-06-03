import os
import glob
import json
import math
import argparse
from typing import Dict, List, Tuple

import cv2
import numpy as np

from tools.art_module import (
    _load_art_data,
    _allocate_scene_widths,
    _build_canonical_palette,
    _scene_palette_matrix,
    _boost_rgb,
    _mount_on_matte,
    _save_rgb,
    _add_grain,
    _add_vignette,
)
from core.utils import ensure_dir, safe_name


def _scene_image_map(analysis_dir: str) -> Dict[int, str]:
    visual_dir = os.path.join(analysis_dir, "Visuals_Aesthetic")
    mapping: Dict[int, str] = {}
    for path in glob.glob(os.path.join(visual_dir, "scene*__original.png")):
        name = os.path.basename(path)
        try:
            scene_part = name.split("__", 1)[0]
            scene_idx = int(scene_part.replace("scene", ""))
        except Exception:
            continue
        mapping[scene_idx] = path
    return mapping


def _read_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError(f"Could not load image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _cover_resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max(width / max(w, 1), height / max(h, 1))
    resized = cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    rh, rw = resized.shape[:2]
    y0 = max(0, (rh - height) // 2)
    x0 = max(0, (rw - width) // 2)
    return resized[y0:y0 + height, x0:x0 + width]


def _sample_scene_ids(scene_ids: List[int], count: int) -> List[int]:
    if not scene_ids:
        return []
    count = min(count, len(scene_ids))
    idxs = np.linspace(0, len(scene_ids) - 1, count, dtype=int)
    return [scene_ids[i] for i in idxs]


def _dominant_scene_colors(scenes_df, palettes_df) -> np.ndarray:
    dominant = np.zeros((len(scenes_df), 3), dtype=np.uint8)
    palette_by_scene = {
        int(scene_id): group.sort_values("weight", ascending=False)
        for scene_id, group in palettes_df.groupby("scene_index")
    }

    for row_idx, scene_id in enumerate(scenes_df["scene_index"].astype(int).tolist()):
        group = palette_by_scene.get(scene_id)
        if group is None or group.empty:
            dominant[row_idx] = (30, 30, 30)
            continue
        top = group.iloc[0]
        dominant[row_idx] = _boost_rgb(np.array([[top["R"], top["G"], top["B"]]], dtype=np.uint8), sat_scale=1.38, val_scale=1.06)[0]

    return dominant


def _top_scene_bands(scenes_df, palettes_df, top_k: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    scene_ids = scenes_df["scene_index"].astype(int).tolist()
    palette_by_scene = {
        int(scene_id): group.sort_values("weight", ascending=False).head(top_k)
        for scene_id, group in palettes_df.groupby("scene_index")
    }
    colors = np.zeros((len(scene_ids), top_k, 3), dtype=np.float32)
    weights = np.zeros((len(scene_ids), top_k), dtype=np.float32)

    for idx, scene_id in enumerate(scene_ids):
        group = palette_by_scene.get(scene_id)
        if group is None or group.empty:
            continue
        rows = list(group.itertuples(index=False))
        while len(rows) < top_k:
            rows.append(rows[-1])
        for rank, row in enumerate(rows[:top_k]):
            boosted = _boost_rgb(np.array([[row.R, row.G, row.B]], dtype=np.uint8), sat_scale=1.45, val_scale=1.08)[0]
            colors[idx, rank] = boosted.astype(np.float32)
            weights[idx, rank] = float(row.weight)

    weight_sum = weights.sum(axis=1, keepdims=True) + 1e-6
    weights /= weight_sum
    return colors, weights


def _palette_strip(scene_rows, width: int, height: int) -> np.ndarray:
    strip = np.zeros((height, width, 3), dtype=np.uint8)
    if scene_rows.empty:
        strip[:] = (20, 20, 22)
        return strip

    rows = scene_rows.sort_values("weight", ascending=False).head(6).copy()
    rows["weight_norm"] = rows["weight"] / max(float(rows["weight"].sum()), 1e-6)
    cursor = 0
    for idx, row in enumerate(rows.itertuples(index=False)):
        seg_w = max(1, int(round(row.weight_norm * width)))
        if idx == len(rows) - 1:
            end = width
        else:
            end = min(width, cursor + seg_w)
        boosted = _boost_rgb(np.array([[row.R, row.G, row.B]], dtype=np.uint8), sat_scale=1.25, val_scale=1.04)[0]
        strip[:, cursor:end] = boosted
        cursor = end
    if cursor < width:
        strip[:, cursor:] = strip[:, max(0, cursor - 1):cursor]
    return strip


def _compress_scene_matrix(scene_matrix: np.ndarray, durations: np.ndarray, target_count: int) -> Tuple[np.ndarray, np.ndarray]:
    scene_count = len(durations)
    if scene_count <= target_count:
        return scene_matrix, durations

    edges = np.linspace(0, scene_count, target_count + 1, dtype=int)
    compressed_rows = []
    compressed_durations = []

    for start, end in zip(edges[:-1], edges[1:]):
        end = max(start + 1, end)
        chunk = scene_matrix[start:end]
        chunk_durations = durations[start:end]
        total = float(np.sum(chunk_durations))
        if total <= 1e-6:
            weights = np.full(len(chunk_durations), 1.0 / max(len(chunk_durations), 1), dtype=np.float32)
            total = 1.0
        else:
            weights = chunk_durations / total
        compressed_rows.append(np.sum(chunk * weights[:, None], axis=0))
        compressed_durations.append(total)

    return np.asarray(compressed_rows, dtype=np.float32), np.asarray(compressed_durations, dtype=np.float32)


def _render_threads(scene_matrix: np.ndarray, colors: np.ndarray, durations: np.ndarray, width: int, height: int) -> np.ndarray:
    scene_matrix, durations = _compress_scene_matrix(scene_matrix, durations, width)
    widths = _allocate_scene_widths(durations, width)
    repeated = np.repeat(scene_matrix, widths, axis=0).T
    repeated = cv2.GaussianBlur(repeated.astype(np.float32), (0, 0), sigmaX=max(8.0, width / 180.0), sigmaY=0.0)
    repeated = np.clip(repeated, 0.0, None)
    repeated /= repeated.sum(axis=0, keepdims=True) + 1e-6

    img = np.full((height, repeated.shape[1], 3), (12, 12, 14), dtype=np.uint8)
    cum = np.cumsum(repeated, axis=0)
    prev = np.zeros(repeated.shape[1], dtype=np.float32)

    boosted_colors = _boost_rgb(colors, sat_scale=1.5, val_scale=1.06)
    for color_idx, color in enumerate(boosted_colors):
        upper = cum[color_idx]
        y_top = np.round(height * (1.0 - upper)).astype(np.int32)
        y_bottom = np.round(height * (1.0 - prev)).astype(np.int32)
        for x in range(repeated.shape[1]):
            top = int(np.clip(y_top[x], 0, height - 1))
            bottom = int(np.clip(y_bottom[x], 0, height))
            if bottom > top:
                img[top:bottom, x] = color
        prev = upper

    img = cv2.GaussianBlur(img, (0, 0), sigmaX=1.4, sigmaY=1.2)
    return img


def _render_ranked_bands(colors_by_scene: np.ndarray, weights_by_scene: np.ndarray, durations: np.ndarray, width: int, height: int) -> np.ndarray:
    if len(durations) > width:
        edges = np.linspace(0, len(durations), width + 1, dtype=int)
        color_chunks = []
        weight_chunks = []
        duration_chunks = []
        for start, end in zip(edges[:-1], edges[1:]):
            end = max(start + 1, end)
            chunk_durations = durations[start:end]
            total = float(np.sum(chunk_durations))
            if total <= 1e-6:
                mix = np.full(len(chunk_durations), 1.0 / max(len(chunk_durations), 1), dtype=np.float32)
                total = 1.0
            else:
                mix = chunk_durations / total
            color_chunks.append(np.sum(colors_by_scene[start:end] * mix[:, None, None], axis=0))
            weight_chunks.append(np.sum(weights_by_scene[start:end] * mix[:, None], axis=0))
            duration_chunks.append(total)
        colors_by_scene = np.asarray(color_chunks, dtype=np.float32)
        weights_by_scene = np.asarray(weight_chunks, dtype=np.float32)
        durations = np.asarray(duration_chunks, dtype=np.float32)

    widths = _allocate_scene_widths(durations, width)
    repeated_colors = np.repeat(colors_by_scene, widths, axis=0)
    repeated_weights = np.repeat(weights_by_scene, widths, axis=0)
    repeated_colors = cv2.GaussianBlur(repeated_colors.astype(np.float32), (0, 0), sigmaX=max(8.0, width / 160.0), sigmaY=0.0)
    repeated_weights = cv2.GaussianBlur(repeated_weights.astype(np.float32), (0, 0), sigmaX=max(8.0, width / 160.0), sigmaY=0.0)
    repeated_weights = np.clip(repeated_weights, 0.0, None)
    repeated_weights /= repeated_weights.sum(axis=1, keepdims=True) + 1e-6

    img = np.full((height, width, 3), (12, 12, 15), dtype=np.uint8)
    cumulative = np.cumsum(repeated_weights, axis=1)
    previous = np.zeros(width, dtype=np.float32)

    for rank in range(repeated_weights.shape[1]):
        upper = cumulative[:, rank]
        y_top = np.round(height * (1.0 - upper)).astype(np.int32)
        y_bottom = np.round(height * (1.0 - previous)).astype(np.int32)
        rank_colors = repeated_colors[:, rank]
        for x in range(width):
            top = int(np.clip(y_top[x], 0, height - 1))
            bottom = int(np.clip(y_bottom[x], 0, height))
            if bottom > top:
                img[top:bottom, x] = rank_colors[x]
        previous = upper

    img = cv2.GaussianBlur(img, (0, 0), sigmaX=1.4, sigmaY=1.0)
    return img


def _make_timeline_poster(analysis_dir: str, scenes_df, palettes_df, scene_matrix, canonical_df, image_map) -> np.ndarray:
    scene_ids = scenes_df["scene_index"].astype(int).tolist()
    sample_ids = _sample_scene_ids(scene_ids, 14)

    panel_w = 220
    frame_h = 136
    field_h = 760
    gap = 16
    margin = 68
    inner_w = len(sample_ids) * panel_w + (len(sample_ids) - 1) * gap
    canvas = np.full((margin * 2 + frame_h + 28 + field_h, margin * 2 + inner_w, 3), (13, 13, 15), dtype=np.uint8)

    for idx, scene_id in enumerate(sample_ids):
        x = margin + idx * (panel_w + gap)
        if scene_id in image_map:
            frame = _cover_resize(_read_rgb(image_map[scene_id]), panel_w, frame_h)
            canvas[margin:margin + frame_h, x:x + panel_w] = frame
            cv2.rectangle(canvas, (x, margin), (x + panel_w - 1, margin + frame_h - 1), (78, 76, 82), 2)

        scene_rows = palettes_df[palettes_df["scene_index"] == scene_id].sort_values("weight", ascending=False).head(6).copy()
        scene_rows["weight_norm"] = scene_rows["weight"] / max(float(scene_rows["weight"].sum()), 1e-6)
        field = np.full((field_h, panel_w, 3), (18, 18, 20), dtype=np.uint8)
        y = 0
        for row in scene_rows.itertuples(index=False):
            h = max(30, int(round(row.weight_norm * field_h)))
            end = min(field_h, y + h)
            boosted = _boost_rgb(np.array([[row.R, row.G, row.B]], dtype=np.uint8), sat_scale=1.38, val_scale=1.06)[0]
            field[y:end] = boosted
            y = end
        if y < field_h:
            field[y:] = field[max(0, y - 1):y]

        field = cv2.GaussianBlur(field, (0, 0), sigmaX=0.8, sigmaY=4.8)
        field = _add_grain(field, strength=3.0)
        field_y = margin + frame_h + 28
        canvas[field_y:field_y + field_h, x:x + panel_w] = field
        cv2.rectangle(canvas, (x, field_y), (x + panel_w - 1, field_y + field_h - 1), (78, 76, 82), 2)

    return _mount_on_matte(canvas, margin=54)


def _make_scene_atlas(scenes_df, palettes_df, image_map) -> np.ndarray:
    scene_ids = scenes_df["scene_index"].astype(int).tolist()
    sample_ids = _sample_scene_ids(scene_ids, 24)

    cols = 4
    rows = int(math.ceil(len(sample_ids) / cols))
    tile_w = 360
    tile_h = 236
    gap = 26
    margin = 76

    canvas = np.full((
        margin * 2 + rows * tile_h + max(0, rows - 1) * gap,
        margin * 2 + cols * tile_w + max(0, cols - 1) * gap,
        3
    ), (14, 14, 16), dtype=np.uint8)

    for idx, scene_id in enumerate(sample_ids):
        row = idx // cols
        col = idx % cols
        x = margin + col * (tile_w + gap)
        y = margin + row * (tile_h + gap)
        frame = np.full((tile_h, tile_w, 3), (18, 18, 20), dtype=np.uint8)

        path = image_map.get(scene_id)
        if path:
            image = _cover_resize(_read_rgb(path), tile_w, 192)
            frame[:192] = image
        strip = _palette_strip(palettes_df[palettes_df["scene_index"] == scene_id], tile_w, 28)
        frame[200:228] = strip
        cv2.rectangle(frame, (0, 0), (tile_w - 1, tile_h - 1), (78, 76, 82), 2)
        canvas[y:y + tile_h, x:x + tile_w] = frame

    canvas = _add_grain(canvas, strength=4.0)
    return _mount_on_matte(canvas, margin=72)


def _make_spiral_signature(scenes_df, palettes_df, image_map) -> np.ndarray:
    dominant = _dominant_scene_colors(scenes_df, palettes_df)
    canvas = np.full((2200, 2200, 3), (12, 12, 15), dtype=np.uint8)
    center = np.array([1100.0, 1100.0], dtype=np.float32)
    scene_count = len(dominant)

    prev_pt = None
    max_radius = 910.0
    for idx, color in enumerate(dominant):
        t = idx / max(scene_count - 1, 1)
        angle = 18.0 * math.pi * t
        radius = 170.0 + max_radius * t * 0.78
        point = center + np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * radius
        point_i = tuple(np.round(point).astype(int))
        thickness = max(4, int(22 - t * 15))
        if prev_pt is not None:
            cv2.line(canvas, prev_pt, point_i, tuple(int(v) for v in color.tolist()), thickness, cv2.LINE_AA)
        prev_pt = point_i

    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=2.8, sigmaY=2.8)

    sample_ids = _sample_scene_ids(scenes_df["scene_index"].astype(int).tolist(), 4)
    tile = 240
    center_tiles = [
        (center[0] - tile - 10, center[1] - tile - 10),
        (center[0] + 10, center[1] - tile - 10),
        (center[0] - tile - 10, center[1] + 10),
        (center[0] + 10, center[1] + 10),
    ]
    for scene_id, (x, y) in zip(sample_ids, center_tiles):
        path = image_map.get(scene_id)
        if not path:
            continue
        frame = _cover_resize(_read_rgb(path), tile, tile)
        x = int(x)
        y = int(y)
        canvas[y:y + tile, x:x + tile] = frame
        cv2.rectangle(canvas, (x, y), (x + tile - 1, y + tile - 1), (90, 88, 94), 2)

    canvas = _add_vignette(canvas, strength=0.24)
    canvas = _add_grain(canvas, strength=5.5)
    return _mount_on_matte(canvas, margin=64)


def _make_chapter_bands(scenes_df, palettes_df, image_map) -> np.ndarray:
    sample_ids = _sample_scene_ids(scenes_df["scene_index"].astype(int).tolist(), 12)
    row_h = 150
    gap = 18
    margin = 76
    canvas = np.full((margin * 2 + len(sample_ids) * row_h + (len(sample_ids) - 1) * gap, 2400, 3), (14, 14, 16), dtype=np.uint8)

    for idx, scene_id in enumerate(sample_ids):
        y = margin + idx * (row_h + gap)
        if scene_id in image_map:
            image = _cover_resize(_read_rgb(image_map[scene_id]), 320, row_h)
            canvas[y:y + row_h, 80:400] = image
            cv2.rectangle(canvas, (80, y), (399, y + row_h - 1), (82, 80, 86), 2)

        band = _palette_strip(palettes_df[palettes_df["scene_index"] == scene_id], 1820, row_h)
        band = cv2.GaussianBlur(band, (0, 0), sigmaX=5.0, sigmaY=0.0)
        canvas[y:y + row_h, 500:2320] = band
        cv2.rectangle(canvas, (500, y), (2319, y + row_h - 1), (82, 80, 86), 2)

    canvas = _add_grain(canvas, strength=4.0)
    return _mount_on_matte(canvas, margin=64)


def _make_swatch_totems(scenes_df, palettes_df, image_map) -> np.ndarray:
    sample_ids = _sample_scene_ids(scenes_df["scene_index"].astype(int).tolist(), 8)
    card_w = 220
    card_h = 1080
    gap = 24
    margin = 70
    canvas = np.full((card_h + margin * 2, len(sample_ids) * card_w + (len(sample_ids) - 1) * gap + margin * 2, 3), (13, 13, 15), dtype=np.uint8)

    for idx, scene_id in enumerate(sample_ids):
        x = margin + idx * (card_w + gap)
        card = np.full((card_h, card_w, 3), (18, 18, 20), dtype=np.uint8)
        if scene_id in image_map:
            frame = _cover_resize(_read_rgb(image_map[scene_id]), card_w, 140)
            card[:140] = frame

        rows = palettes_df[palettes_df["scene_index"] == scene_id].sort_values("weight", ascending=False).head(6).copy()
        rows["weight_norm"] = rows["weight"] / max(float(rows["weight"].sum()), 1e-6)
        y = 180
        available = card_h - y - 40
        for row in rows.itertuples(index=False):
            h = max(36, int(round(row.weight_norm * available)))
            end = min(card_h - 40, y + h)
            boosted = _boost_rgb(np.array([[row.R, row.G, row.B]], dtype=np.uint8), sat_scale=1.28, val_scale=1.05)[0]
            card[y:end] = boosted
            y = end
        if y < card_h - 40:
            card[y:card_h - 40] = card[max(180, y - 1):y]

        cv2.rectangle(card, (0, 0), (card_w - 1, card_h - 1), (86, 84, 90), 2)
        canvas[margin:margin + card_h, x:x + card_w] = card

    canvas = _add_grain(canvas, strength=4.2)
    return _mount_on_matte(canvas, margin=60)


def generate_art_exploration(analysis_dir: str) -> Dict[str, object]:
    analysis_dir = os.path.abspath(analysis_dir)
    scenes_df, palettes_df = _load_art_data(analysis_dir)
    image_map = _scene_image_map(analysis_dir)

    canonical_df = _build_canonical_palette(palettes_df, palette_size=8)
    scene_matrix = _scene_palette_matrix(scenes_df, palettes_df, canonical_df)
    base_name = safe_name(os.path.basename(os.path.normpath(analysis_dir)))

    out_dir = os.path.join(analysis_dir, "Art_Exploration")
    ensure_dir(out_dir)

    prototypes = [
        ("01_Timeline_Poster", "A panoramic storyboard made of sampled scenes and softened palette columns. Best if you want a readable timeline piece without looking like a chart.", _make_timeline_poster(analysis_dir, scenes_df, palettes_df, scene_matrix, canonical_df, image_map)),
        ("02_Scene_Atlas", "Sampled scenes presented as a gallery grid with palette footers. Best if you want the work to stay readable and obviously tied to the source.", _make_scene_atlas(scenes_df, palettes_df, image_map)),
        ("03_Spiral_Signature", "A circular signature built from dominant scene colors with a keyframe core. Best if you want an iconic fingerprint piece.", _make_spiral_signature(scenes_df, palettes_df, image_map)),
        ("04_Chapter_Bands", "A chapter-by-chapter poster pairing scene imagery with weighted palette bands. Best if you want something editorial and exhibition-friendly.", _make_chapter_bands(scenes_df, palettes_df, image_map)),
        ("05_Swatch_Totems", "Tall exhibition-style palette columns tied to sampled scenes. Best if you want the work to feel like a curated gallery installation.", _make_swatch_totems(scenes_df, palettes_df, image_map)),
    ]

    output_items = []
    for stem, description, image in prototypes:
        filename = f"{base_name}_{stem}.png"
        out_path = os.path.join(out_dir, filename)
        _save_rgb(out_path, image)
        output_items.append({
            "name": stem,
            "description": description,
            "path": out_path,
        })

    manifest = {
        "analysis_dir": analysis_dir,
        "output_dir": out_dir,
        "options": output_items,
    }
    manifest_path = os.path.join(out_dir, "exploration_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    manifest["manifest_path"] = manifest_path
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate an exploration pack of art directions from a Chromanator analysis folder.")
    parser.add_argument("--analysis", "-a", required=True, help="Analyzed video folder")
    args = parser.parse_args()

    result = generate_art_exploration(args.analysis)
    print(result["output_dir"])
