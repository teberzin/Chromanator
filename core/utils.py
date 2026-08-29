import os
import re
import sys
import logging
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
    the script — which previously aborted the whole analyze.py pipeline.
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

def unique_path(base_path: str, filename: str) -> str:
    """
    Ensure a unique file path by appending a numeric suffix if needed.
    Example: 'output.png' -> 'output_1.png' if already exists.
    """
    ensure_dir(base_path)
    file_path = os.path.join(base_path, filename)
    if not os.path.exists(file_path):
        return file_path
    name, ext = os.path.splitext(filename)
    counter = 1
    while True:
        new_file = os.path.join(base_path, f"{name}_{counter}{ext}")
        if not os.path.exists(new_file):
            return new_file
        counter += 1

# ----------------------------------------------------------------------
# Logging Utilities
# ----------------------------------------------------------------------

def setup_logger(name: str = "ChromaScope", level=logging.INFO) -> logging.Logger:
    """
    Create and configure a logger for the tool.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(message)s",
            "%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger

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

def clamp(value: float, min_value: float = 0.0, max_value: float = 1.0) -> float:
    """Clamp numeric values to a range."""
    return max(min_value, min(value, max_value))
