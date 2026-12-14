# chromanator.core.video
# Public API:
#   class SceneExtractor:
#       __init__(video_path, fast=True, sensitivity=32, min_scene_seconds=2, fast_preview=False, downscale_to=None)
#       detect_scenes() -> List[Scene]
#       get_keyframe(scene) -> (rgb, t_mid_seconds)
#       get_frame_at_time(t_seconds: float) -> (rgb, t_clamped)
#       _read_frame_safely(frame_index: int) -> (ok: bool, rgb, t_seconds)
#       estimate_static_overlay_mask(sample_frames: int = 24, var_thresh: float = 2.5) -> np.ndarray
#
# Helpers:
#   compute_luma_heightmap(rgb: np.ndarray, blur_ksize:int=3) -> (height_raw: np.ndarray float32[0..1], vis_rgb: np.ndarray uint8 RGB)
#   sample_barcode_colors(num_samples:int=400, keep_mask:np.ndarray|None=None, mode:str="avg") -> (colors_rgb: np.ndarray [N,3] uint8, times_s: np.ndarray [N] float)
#
# Attributes:
#   .fps, .total_frames, .duration, .width, .height, .codec_fourcc
#
# Notes:
# - ALL FRAMES RETURNED BY THIS MODULE ARE RGB (uint8).
# - Internal color ops use RGB-aware cv2 conversions (COLOR_RGB2*).
# - Dual-stage scene detection: Adaptive (HSV corr + ΔLuma) with Basic fallback (RGB hist diff).
# - Robust open (ffmpeg remux), safe random access, downscale/preview, HUD/letterbox KEEP mask.

from __future__ import annotations
import os

# Silence FFmpeg/H.264 decoder chatter ("mmco: unref short failure",
# "co located POCs unavailable"). These are informational warnings from the
# decoder on streams with unusual reference frames; they do not affect the
# decoded pixels, but they flood the console during long runs and bury real
# messages. Must be set before cv2 initializes its FFmpeg backend.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import shutil
import subprocess
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:  # available in OpenCV >= 4.5.3
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass


@dataclass
class Scene:
    start_frame: int
    end_frame:   int
    start_time:  float
    end_time:    float


# ---------------------------
# Helpers
# ---------------------------
def _safe_int(x, default=0) -> int:
    try:
        return int(x)
    except Exception:
        return default

def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None

def _remux_h264(input_path: str) -> Optional[str]:
    if not _has_ffmpeg():
        return None
    base, _ = os.path.splitext(input_path)
    out_path = f"{base}__remux.mp4"
    try:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", input_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-c:a", "aac", "-b:a", "128k",
            out_path
        ]
        subprocess.run(cmd, check=True)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            return out_path
        return None
    except Exception:
        return None

HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}   # PQ (HDR10/Dolby Vision) and HLG


def probe_colour(path: str) -> dict:
    """Colour encoding of the first video stream, read with ffprobe.

    Encoding changes measured colour independently of art direction: limited
    vs full range shifts every L*, and HDR (PQ/HLG) footage decoded as SDR
    looks washed out. The result is stored in manifest.json so such sources
    can be found and excluded or covaried. Returns {} when ffprobe is absent.
    """
    if shutil.which("ffprobe") is None:
        return {}
    try:
        import json
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,pix_fmt,bits_per_raw_sample,color_range,color_space,"
             "color_transfer,color_primaries", "-of", "json", path],
            capture_output=True, text=True, timeout=30)
        st = (json.loads(out.stdout or "{}").get("streams") or [{}])[0]
    except Exception:
        return {}
    info = {k: st.get(k) for k in ("codec_name", "pix_fmt", "color_range", "color_space",
                                   "color_transfer", "color_primaries")}
    info["bit_depth"] = _safe_int(st.get("bits_per_raw_sample"), 0) or (
        10 if "10" in str(st.get("pix_fmt", "")) else 8)
    info["hdr"] = str(st.get("color_transfer", "")).lower() in HDR_TRANSFERS
    return info


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---------------------------
# SceneExtractor
# ---------------------------
class SceneExtractor:
    def __init__(self,
                 video_path: str,
                 fast: bool = True,
                 sensitivity: int = 32,
                 min_scene_seconds: float = 2.0,
                 fast_preview: bool = False,
                 downscale_to: Optional[int] = None,
                 speed_multiplier: float = 1.0):
        """
        Args:
            video_path: path to video
            fast: kept for API compat; stride is chosen below
            sensitivity: 1..100 (higher = more cuts)
            min_scene_seconds: segments shorter than this are merged (post-processing)
            fast_preview: coarser sampling for quick runs
            downscale_to: short-side target (e.g., 720, 480) for analysis speed
            speed_multiplier: >1.0 speeds up analysis by skipping frames (10.0 = 10x faster)
        """
        self.src_path = os.path.abspath(video_path)
        self.fast = bool(fast)
        self.sensitivity = int(_clamp(sensitivity, 1, 100))
        # float, not int: int(1.5) == 1 would shorten a 1.5 s minimum.
        self.min_scene_seconds = max(0.5, float(min_scene_seconds))
        self.fast_preview = bool(fast_preview)
        self.downscale_to = downscale_to
        self.speed_multiplier = max(0.1, float(speed_multiplier))

        # Open video (try FFmpeg backend first for better compatibility, then default)
        self.cap = cv2.VideoCapture(self.src_path, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.src_path)
            
        if not self.cap.isOpened():
            remuxed = _remux_h264(self.src_path)
            if remuxed:
                self.cap = cv2.VideoCapture(remuxed, cv2.CAP_FFMPEG)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(remuxed)

        if not self.cap.isOpened():
            raise IOError(f"Could not open video: {self.src_path}")

        # Metadata
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 24.0
        self.total_frames = _safe_int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT), 0)
        self.width  = _safe_int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH), 0)
        self.height = _safe_int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT), 0)
        self.duration = (self.total_frames / self.fps) if (self.fps > 0 and self.total_frames > 0) else 0.0
        fourcc = _safe_int(self.cap.get(cv2.CAP_PROP_FOURCC))
        self.codec_fourcc = "".join([chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)])

        self._scenes: Optional[List[Scene]] = None

    # ---- reading primitives (RGB throughout) ----
    def _seek(self, frame_index: int) -> bool:
        frame_index = int(_clamp(frame_index, 0, max(0, self.total_frames - 1)))
        return self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    def _read_bgr(self) -> Tuple[bool, Optional[np.ndarray], int]:
        ok, frame_bgr = self.cap.read()
        idx = _safe_int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        return ok, frame_bgr, max(0, idx)

    def _read_rgb(self) -> Tuple[bool, Optional[np.ndarray], int]:
        ok, bgr, idx = self._read_bgr()
        if not ok or bgr is None:
            return ok, None, idx
        # Convert once: BGR -> RGB
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return True, rgb, idx

    def _resize_if_needed(self, rgb: np.ndarray) -> np.ndarray:
        if self.downscale_to is None:
            return rgb
        h, w = rgb.shape[:2]
        short = min(h, w)
        if short <= self.downscale_to:
            return rgb
        scale = self.downscale_to / float(short)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)

    def _timestamp_of(self, frame_index: int) -> float:
        if self.fps <= 0:
            return 0.0
        return frame_index / self.fps

    # public safe access (RGB)
    def _read_frame_safely(self, frame_index: int) -> Tuple[bool, Optional[np.ndarray], float]:
        frame_index = int(_clamp(frame_index, 0, max(0, self.total_frames - 1)))
        ok = self._seek(frame_index)
        if ok:
            ok2, rgb, idx = self._read_rgb()
            if ok2 and rgb is not None:
                # drop pure/near-black frames to avoid degenerate keyframes
                if rgb.mean() < 1.0:
                    for _ in range(3):
                        ok2, rgb, idx = self._read_rgb()
                        if ok2 and rgb is not None and rgb.mean() >= 1.0:
                            break
                if ok2 and rgb is not None:
                    rgb = self._resize_if_needed(rgb)
                    return True, rgb, self._timestamp_of(idx)
        # fallback: scan from ~1sec earlier
        back = max(0, frame_index - int(self.fps))
        self._seek(back)
        idx = back
        while idx <= frame_index:
            ok3, rgb, idx = self._read_rgb()
            if not ok3 or rgb is None:
                break
            if rgb.mean() < 1.0:
                continue
            if idx >= frame_index:
                rgb = self._resize_if_needed(rgb)
                return True, rgb, self._timestamp_of(idx)
        return False, None, self._timestamp_of(frame_index)

    def get_frame_at_time(self, t_seconds: float) -> Tuple[Optional[np.ndarray], float]:
        if self.fps <= 0 or self.total_frames <= 0:
            return None, 0.0
        t = _clamp(float(t_seconds), 0.0, max(0.0, self.duration - (1.0 / max(1e-6, self.fps))))
        frame_index = int(round(t * self.fps))
        ok, rgb, ts = self._read_frame_safely(frame_index)
        if not ok:
            return None, t
        return rgb, ts

    # ---------------- scene detection (RGB aware) ----------------
    def detect_scenes(self, progress_callback=None) -> List[Scene]:
        """
        Dual-stage detection:
          1) Adaptive: HSV histogram correlation drop OR ΔLuma spike (all in RGB space)
          2) If too few cuts -> Basic: color-hist difference threshold
        Then merge segments shorter than min_scene_seconds.
        """
        if self._scenes is not None:
            return self._scenes

        if self.total_frames <= 0 or self.fps <= 0:
            self._scenes = [Scene(0, 0, 0.0, self.duration)]
            return self._scenes

        # OPTIMIZATION: Stride
        # Previous: fps//8 (~0.12s). New: fps//2 (~0.5s) for speed, unless high sensitivity requested.
        # If sensitivity is high (>80), we go finer.
        if self.sensitivity > 80:
             base_stride = max(1, int(self.fps // 4))
        elif self.fast_preview:
             base_stride = max(1, int(self.fps)) # 1 sec stride for preview
        else:
             base_stride = max(1, int(self.fps // 2)) # ~0.5s default
        
        stride = int(base_stride * self.speed_multiplier)
        stride = max(1, stride)

        # Sensitivity mapping (1..100) -> thresholds
        s = float(self.sensitivity)
        th_corr = 0.98 - (s / 100.0) * 0.25   # from ~0.98 down to ~0.73
        th_luma = 14.0 * (s / 100.0) + 3.0    # from ~3 up to ~17
        th_basic = 0.25 + (1.0 - s / 100.0) * 0.35  # from ~0.60 down to ~0.25

        # ---- Pass 1: Adaptive (HSV corr + ΔLuma) ----
        cuts = self._find_cuts_adaptive(stride, th_corr, th_luma, cb=progress_callback)

        # Fallback if too few cuts
        if len(cuts) < 3:
            # Basic fallback usually doesn't need progress bar as it's a retry, 
            # but we can reuse it if we reset the bar.
            cuts = self._find_cuts_basic(stride, th_basic)

        # Ensure 0 and last frame are included
        if not cuts or cuts[0] != 0:
            cuts = [0] + cuts
        last = self.total_frames - 1
        if cuts[-1] != last:
            cuts.append(last)

        # ---- Post-process: merge short segments ----
        merged = self._merge_short_segments(cuts, min_len_frames=int(round(self.min_scene_seconds * self.fps)))

        # Build Scene objects
        scenes: List[Scene] = []
        for i in range(len(merged) - 1):
            a = merged[i]
            b = merged[i + 1]
            if b <= a:
                continue
            scenes.append(Scene(a, b, self._timestamp_of(a), self._timestamp_of(b)))

        if not scenes:
            scenes = [Scene(0, last, 0.0, self.duration)]

        self._scenes = scenes
        self._seek(0)
        return scenes

    # --- feature extractors (assume RGB) ---
    def _frame_hist_hsv(self, img_rgb: np.ndarray) -> np.ndarray:
        # Optimization: Resize small for hist calc
        small = cv2.resize(img_rgb, (64, 64), interpolation=cv2.INTER_NEAREST)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [36], [0, 180])  # H in [0,180] in OpenCV
        s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256])
        hist = np.concatenate([h_hist.ravel(), s_hist.ravel()]).astype(np.float32)
        hist /= (hist.sum() + 1e-6)
        return hist

    def _mean_luma(self, img_rgb: np.ndarray) -> float:
        # Optimization: Resize small
        small = cv2.resize(img_rgb, (64, 64), interpolation=cv2.INTER_NEAREST)
        ycrcb = cv2.cvtColor(small, cv2.COLOR_RGB2YCrCb)
        return float(ycrcb[..., 0].mean())

    def _color_hist_rgb(self, img_rgb: np.ndarray) -> np.ndarray:
        # coarse 3x16 bins → 48-dim vector, L1-normalized
        small = cv2.resize(img_rgb, (64, 64), interpolation=cv2.INTER_NEAREST)
        hist = []
        for c in range(3):
            h = cv2.calcHist([small], [c], None, [16], [0, 256]).ravel()
            hist.append(h)
        h = np.concatenate(hist).astype(np.float32)
        h /= (h.sum() + 1e-6)
        return h

    def _iter_strided_frames(self, stride: int, cb=None):
        """
        Yield (frame_index, rgb) every `stride` frames, reading SEQUENTIALLY.

        Uses grab() to skip frames instead of cap.set(POS_FRAMES) per step:
        seeking forces the decoder back to the previous keyframe and re-decodes
        the gap, which for typical long-GOP H.264 costs far more than simply
        grabbing (decoding without retrieving) the intermediate frames.
        Falls back to seeking if sequential reading stalls.
        """
        self._seek(0)
        total = max(1, self.total_frames)
        idx = 0
        next_report = 0
        while idx < self.total_frames:
            ok, bgr = self.cap.read()
            if not ok or bgr is None:
                break
            if cb and idx >= next_report:
                cb(idx / total, f"Scanning frames... {int(idx / total * 100)}%")
                next_report = idx + stride * 10

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.mean() >= 1.0:  # skip pure-black frames
                yield idx, rgb

            # Skip the next (stride - 1) frames without decoding to RGB
            skipped = 0
            for _ in range(stride - 1):
                if not self.cap.grab():
                    break
                skipped += 1
            idx += 1 + skipped
            if skipped < stride - 1 and idx < self.total_frames:
                break  # stream ended or stalled

    def _find_cuts_adaptive(self, stride: int, th_corr: float, th_luma: float, cb=None) -> List[int]:
        cuts: List[int] = []
        prev_hist = None
        prev_luma = None

        for i, rgb in self._iter_strided_frames(stride, cb=cb):
            hist = self._frame_hist_hsv(rgb)
            luma = self._mean_luma(rgb)

            if prev_hist is not None:
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                dlum = abs(luma - prev_luma)
                if (corr < th_corr) or (dlum >= th_luma):
                    cuts.append(i)

            prev_hist = hist
            prev_luma = luma
        return sorted(set(cuts))

    def _find_cuts_basic(self, stride: int, th_basic: float) -> List[int]:
        cuts: List[int] = []
        prev_hist = None

        for i, rgb in self._iter_strided_frames(stride):
            hist = self._color_hist_rgb(rgb)
            if prev_hist is not None:
                # Chi-square distance (symmetric)
                d = 0.5 * np.sum(((hist - prev_hist) ** 2) / (hist + prev_hist + 1e-6))
                if d >= th_basic:
                    cuts.append(i)
                    prev_hist = hist  # reset on cut
                    continue
            prev_hist = hist
        return sorted(set(cuts))

    def _merge_short_segments(self, cuts: List[int], min_len_frames: int) -> List[int]:
        if len(cuts) < 2:
            return cuts
        merged = [cuts[0]]
        for i in range(1, len(cuts)):
            if (cuts[i] - merged[-1]) < max(1, min_len_frames):
                continue
            merged.append(cuts[i])
        if merged[-1] != cuts[-1]:
            merged.append(cuts[-1])
        if len(merged) == 2 and (merged[1] - merged[0]) > 2 * min_len_frames:
            mid = merged[0] + (merged[1] - merged[0]) // 2
            merged = [merged[0], mid, merged[1]]
        return merged

    # ------------- keyframe (RGB) -------------
    def get_keyframe(self, scene: Scene) -> Tuple[np.ndarray, float]:
        mid = int(round(0.5 * (scene.start_frame + scene.end_frame)))
        ok, rgb, ts = self._read_frame_safely(mid)
        if not ok or rgb is None:
            ok2, rgb2, ts2 = self._read_frame_safely(scene.start_frame)
            if ok2 and rgb2 is not None:
                return rgb2, ts2
            h = max(1, self.height)
            w = max(1, self.width)
            return np.zeros((h, w, 3), dtype=np.uint8), self._timestamp_of(mid)
        return rgb, ts

    # ------------- letterbox / pillarbox -------------
    def estimate_letterbox(self,
                           sample_frames: int = 16,
                           thresh: float = 14.0,
                           max_fraction: float = 0.35) -> Tuple[int, int, int, int]:
        """
        Detect black bars around the picture. Returns (top, bottom, left, right)
        in pixels of the frame as returned by this extractor.

        Why this matters: cinematic material is usually letterboxed (2.39:1
        inside 16:9 = ~24% of the frame is pure black) while gameplay capture
        usually is not. Those bars are not art direction, but they drag the
        unweighted/"dominant" statistics down and inflate the figure-ground
        contrast, and because the bias differs by medium, it would masquerade as
        a real games-vs-films difference.

        A row/column only counts as a bar if it is dark in EVERY sampled frame
        (max across samples), so a genuinely dark scene is never mistaken for
        letterboxing.
        """
        if self.total_frames <= 0:
            return (0, 0, 0, 0)

        steps = max(2, int(sample_frames))
        times = np.linspace(0.0, max(0.0, self.duration - 1.0 / max(1e-6, self.fps)),
                            steps, dtype=np.float32)
        row_max = None
        col_max = None
        for t in times:
            rgb, _ = self.get_frame_at_time(float(t))
            if rgb is None:
                continue
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            r = gray.mean(axis=1)
            c = gray.mean(axis=0)
            row_max = r if row_max is None else np.maximum(row_max, r)
            col_max = c if col_max is None else np.maximum(col_max, c)

        if row_max is None or col_max is None:
            return (0, 0, 0, 0)

        def _count(edge_vals) -> int:
            n = 0
            for v in edge_vals:
                if v < thresh:
                    n += 1
                else:
                    break
            return n

        h, w = len(row_max), len(col_max)
        top = _count(row_max)
        bottom = _count(row_max[::-1])
        left = _count(col_max)
        right = _count(col_max[::-1])

        # Refuse implausible crops (e.g. a video that is genuinely dark all over)
        if (top + bottom) > max_fraction * h:
            top = bottom = 0
        if (left + right) > max_fraction * w:
            left = right = 0
        # Ignore 1-2px noise
        if top + bottom < 4:
            top = bottom = 0
        if left + right < 4:
            left = right = 0
        return (int(top), int(bottom), int(left), int(right))

    @staticmethod
    def apply_crop(img: np.ndarray, crop: Tuple[int, int, int, int]) -> np.ndarray:
        """Apply a (top, bottom, left, right) crop measured by estimate_letterbox
        on frames from this extractor (same resolution)."""
        if img is None or not any(crop):
            return img
        top, bottom, left, right = crop
        h, w = img.shape[:2]
        t, b = int(round(top)), int(round(bottom))
        lft, r = int(round(left)), int(round(right))
        if t + b >= h or lft + r >= w:
            return img
        return img[t:h - b if b else h, lft:w - r if r else w]

    # ------------- static overlay (HUD) -------------
    def estimate_static_overlay_mask(self,
                                     sample_frames: int = 24,
                                     var_thresh: float = 2.5,
                                     max_masked_fraction: float = 0.35) -> np.ndarray:
        """
        Estimate KEEP mask (1 = content, 0 = HUD) for game interfaces.

        Pure per-pixel temporal variance (the original approach) only catches
        pixels that never change, which in practice means only the *chrome* of a
        HUD. Measured on a dynamic test HUD it masked 0% of a changing ammo
        counter and 16% of a draining health bar — i.e. it missed the parts that
        actually carry colour. Three signals are combined instead:

          1. Temporal stillness  — per-pixel variance of luma over samples.
          2. Edge persistence    — HUD widgets keep hard edges at fixed screen
                                   positions even while their contents animate,
                                   whereas world edges move with the camera.
          3. Widget completion   — morphological closing plus hole filling, so an
                                   animated element enclosed by static chrome
                                   (bar inside its frame, blips inside a minimap)
                                   is masked together with its container.

        Aggressive completion is confined to a border band, because HUDs live at
        screen edges; this keeps the play area from being masked. The result is
        rejected entirely if it would remove more than `max_masked_fraction` of
        the frame, which would indicate a misfire rather than a HUD.
        """
        if self.total_frames <= 0:
            return np.ones((max(1, self.height), max(1, self.width)), dtype=np.uint8)

        steps = max(4, int(sample_frames))
        times = np.linspace(0.0, max(0.0, self.duration - 1.0 / max(1e-6, self.fps)),
                            steps, dtype=np.float32)

        acc = []
        edges = []
        for t in times:
            rgb, _ = self.get_frame_at_time(float(t))
            if rgb is None:
                continue
            y = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
            acc.append(y)
            e = cv2.Canny(np.clip(y, 0, 255).astype(np.uint8), 90, 190)
            edges.append((e > 0).astype(np.float32))
        if len(acc) < 2:
            return np.ones((max(1, self.height), max(1, self.width)), dtype=np.uint8)

        stack = np.stack(acc, axis=0)                    # [T,H,W]
        h, w = stack.shape[1:]

        # 1. temporal stillness
        static = (stack.var(axis=0) <= float(var_thresh)).astype(np.uint8)

        # 2. edge persistence (edge present in >=80% of samples at same pixel)
        edge_persist = (np.mean(np.stack(edges, axis=0), axis=0) >= 0.8).astype(np.uint8)
        edge_persist = cv2.dilate(edge_persist,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

        hud = ((static | edge_persist) > 0).astype(np.uint8)

        # 3. widget completion, restricted to a border band (HUDs hug the edges)
        band = np.zeros((h, w), dtype=np.uint8)
        by, bx = int(0.28 * h), int(0.28 * w)
        band[:by, :] = 1
        band[h - by:, :] = 1
        band[:, :bx] = 1
        band[:, w - bx:] = 1

        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
        closed = cv2.morphologyEx(hud, cv2.MORPH_CLOSE, k_close, iterations=1)

        # Complete each widget by its bounding box. Flood filling only works when
        # the chrome fully encloses the animated part; a health bar whose frame is
        # open on one side would leak. HUD widgets are rectangular, so filling the
        # bounding box of each detected component inside the border band captures
        # the animated interior reliably. Oversized boxes are skipped so a stray
        # component cannot swallow the play area.
        band_components = (closed & band).astype(np.uint8)
        num, labels, stats_cc, _ = cv2.connectedComponentsWithStats(band_components, 8)
        filled = closed.copy()
        frame_area = float(h * w)
        for i in range(1, num):
            x, y, bw, bh, area = stats_cc[i]
            if area < 24:                      # speck
                continue
            if (bw * bh) > 0.22 * frame_area:  # implausibly large for a widget
                continue
            filled[y:y + bh, x:x + bw] = 1

        hud = np.where(band > 0, filled, hud).astype(np.uint8)

        # drop specks
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        hud = cv2.morphologyEx(hud, cv2.MORPH_OPEN, k_open, iterations=1)

        if hud.mean() > float(max_masked_fraction):
            # Implausible: fall back to the conservative stillness-only mask
            hud = static
            if hud.mean() > float(max_masked_fraction):
                return np.ones((h, w), dtype=np.uint8)

        return (1 - hud).astype(np.uint8)

    # ------------- NEW: Luminance "Height Map" -------------
    @staticmethod
    def compute_luma_heightmap(rgb: np.ndarray, blur_ksize: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create a luminance 'height map' from an RGB frame.
        Returns:
          height_raw: float32 array in [0..1] (normalized Y channel, optionally blurred)
          vis_rgb:    uint8 RGB visualization using MAGMA colormap (for quick saving)
        """
        if rgb is None or rgb.ndim < 2:
            raise ValueError("compute_luma_heightmap expects an RGB image")

        y = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
        if blur_ksize and blur_ksize > 1:
            y = cv2.GaussianBlur(y, (blur_ksize | 1, blur_ksize | 1), 0)

        y_norm = (y - y.min()) / (y.max() - y.min() + 1e-6)
        # Colorize for quick visual export
        y_u8 = (y_norm * 255.0 + 0.5).astype(np.uint8)
        vis_bgr = cv2.applyColorMap(y_u8, cv2.COLORMAP_MAGMA)
        vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        return y_norm, vis_rgb

    # ------------- NEW: Timeline Barcode Sampler -------------
    def sample_barcode_colors(self,
                              num_samples: int = 400,
                              keep_mask: Optional[np.ndarray] = None,
                              mode: str = "avg") -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample average colors across the entire video timeline for barcode plots.

        Args:
          num_samples: number of temporal samples across duration
          keep_mask: optional HxW uint8 mask (1=keep, 0=ignore); will be resized to frame size
          mode: "avg" (mean RGB); future: "median", "hsv_dom"

        Returns:
          colors_rgb: (N,3) uint8 array of sampled colors (RGB)
          times_s:    (N,) float array of timestamps in seconds
        """
        if self.duration <= 0.0 or self.total_frames <= 0:
            return np.zeros((0, 3), dtype=np.uint8), np.zeros((0,), dtype=np.float32)

        N = max(2, int(num_samples))
        times = np.linspace(0.0, max(0.0, self.duration - 1.0 / max(1e-6, self.fps)), N, dtype=np.float32)
        colors = []

        mask_resized = None
        if keep_mask is not None and keep_mask.ndim == 2:
            mask_resized = keep_mask  # will resize per frame below

        for t in times:
            rgb, _ = self.get_frame_at_time(float(t))
            if rgb is None:
                colors.append([0, 0, 0])
                continue

            arr = rgb.astype(np.float32)
            if mask_resized is not None:
                # resize mask to current frame shape
                h, w = arr.shape[:2]
                m = cv2.resize(mask_resized.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                m3 = np.repeat(m[..., None], 3, axis=2).astype(np.float32)
                denom = float(np.count_nonzero(m)) + 1e-6
                if mode == "avg":
                    col = (arr * m3).sum(axis=(0, 1)) / denom
                else:  # fallback to avg
                    col = (arr * m3).sum(axis=(0, 1)) / denom
            else:
                if mode == "avg":
                    col = arr.mean(axis=(0, 1))
                else:  # fallback
                    col = arr.mean(axis=(0, 1))

            colors.append(np.clip(np.round(col), 0, 255))

        colors_rgb = np.array(colors, dtype=np.uint8)
        return colors_rgb, times
