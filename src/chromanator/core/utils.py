import os
import re
import sys
from typing import Tuple
import colorsys

# ----------------------------------------------------------------------
# Console Utilities
# ----------------------------------------------------------------------

def enable_utf8_console() -> None:
    """
    Make stdout/stderr UTF-8 tolerant.

    Windows consoles default to cp1252, so a single emoji in a progress message
    (e.g. the checkmark in aggregate_results) raises UnicodeEncodeError and kills
    the script — which previously aborted the whole `chromanator run` pipeline.
    Call this at the top of every CLI entry point.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


# ----------------------------------------------------------------------
# Directory / Path Utilities
# ----------------------------------------------------------------------

def ensure_dir(path: str):
    """Ensure that a directory exists (creates recursively if needed)."""
    os.makedirs(path, exist_ok=True)

def safe_name(text: str) -> str:
    """
    Turn an arbitrary string into a filesystem-safe name.
    Keeps letters, numbers, dot, underscore, and hyphen.
    Collapses runs of unsafe chars to a single underscore.
    Strips leading/trailing underscores/spaces.
    """
    if text is None:
        return "unnamed"
    s = str(text).strip()
    # Replace path separators first
    s = s.replace("\\", "_").replace("/", "_").replace(":", "_")
    # Collapse any other unsafe characters
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    s = s.strip(" _.")
    return s or "unnamed"

# ----------------------------------------------------------------------
# Logging Utilities
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Color Utilities
# ----------------------------------------------------------------------

def rgb_to_hsv(r: int, g: int, b: int) -> Tuple[float, float, float]:
    """Convert RGB (0–255) to HSV (0–1 floats)."""
    return colorsys.rgb_to_hsv(r/255.0, g/255.0, b/255.0)

def hsv_to_rgb(h: float, s: float, v: float) -> Tuple[int, int, int]:
    """Convert HSV (0–1 floats) to RGB (0–255 ints)."""
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return int(r*255), int(g*255), int(b*255)

# ------------------------------------------------------------------------------
# Media discovery (shared by GUI, batch runner and watch folder)
# ------------------------------------------------------------------------------
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv", ".ts"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def media_kind(path: str) -> str:
    """'video', 'image', 'image_set' (a folder holding images) or ''."""
    if os.path.isdir(path):
        return "image_set" if list_images(path) else ""
    ext = os.path.splitext(path)[1].lower()
    if ext in VIDEO_EXTS:
        return "video"
    if ext in IMAGE_EXTS:
        return "image"
    return ""


def list_images(folder: str) -> list:
    """Images directly inside folder (not recursive), in name order."""
    try:
        names = sorted(os.listdir(folder), key=str.lower)
    except OSError:
        return []
    return [os.path.join(folder, n) for n in names
            if os.path.splitext(n)[1].lower() in IMAGE_EXTS
            and os.path.isfile(os.path.join(folder, n))]


def find_videos(root: str) -> list:
    out = []
    for dirpath, _dirs, files in os.walk(root):
        for n in files:
            if os.path.splitext(n)[1].lower() in VIDEO_EXTS:
                out.append(os.path.join(dirpath, n))
    return sorted(set(out), key=str.lower)


def find_image_sets(root: str) -> list:
    """Every folder under root (root included) that directly holds images.
    Each one is analysed as one title."""
    out = []
    for dirpath, _dirs, _files in os.walk(root):
        if list_images(dirpath):
            out.append(dirpath)
    return sorted(out, key=str.lower)


def batch_items(root: str, profile_name: str) -> list:
    """Work items for a batch run: image-set folders for the Stills preset,
    video files for everything else."""
    if str(profile_name) == "Stills":
        return find_image_sets(root)
    return find_videos(root)


def output_name(path: str) -> str:
    """Folder name under the output root for a source (video file name, or
    the image-set folder name)."""
    return safe_name(os.path.basename(os.path.normpath(path)))
