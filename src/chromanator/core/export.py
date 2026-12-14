# chromanator.core.export
from __future__ import annotations
import atexit as _atexit
import os
import json
from concurrent.futures import ThreadPoolExecutor as _TPE
from typing import Any, Optional, Sequence, Union

import numpy as np

# Optional deps
try:
    import imageio.v2 as imageio
    _IMGIO_OK = True
except Exception:
    imageio = None
    _IMGIO_OK = False

try:
    from PIL import Image
    _PIL_OK = True
except Exception:
    Image = None
    _PIL_OK = False

try:
    import cv2
    _CV2_OK = True
except Exception:
    cv2 = None
    _CV2_OK = False

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    import pandas as pd
except Exception:
    pd = None

from chromanator.core.utils import ensure_dir, safe_name

# ---------- internal helpers ----------
def _ensure_parent(path: str) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))

# ------- NEW: standardized naming helpers -------
def scene_tag(idx: int, t0: float, t1: float) -> str:
    """sceneNNN__tSS.SS-EE.EE"""
    return f"scene{idx:03d}__t{t0:.2f}-{t1:.2f}"

def fig_name(tag: str, variant: str) -> str:
    """sceneNNN__tSS.SS-EE.EE__variant.png"""
    return f"{tag}__{variant}.png"

def _as_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = np.clip(np.round(a), 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    if a.ndim == 3 and a.shape[2] == 4:
        a = a[..., :3]
    return a
# --- NEW: unified image writer with fallbacks ---
# PNG is lossless at every compression level; level 1 is roughly 5x faster to
# encode than the default and produces ~10-20% larger files. Pixels are
# identical.
PNG_COMPRESSION = 1

# Image writes run on a small background pool, so encoding never blocks
# analysis. Exporter.flush() (called at the end of every video) waits for
# them and re-raises nothing: failures are reported, not fatal.
_WRITER = _TPE(max_workers=3, thread_name_prefix="png")
_PENDING = []


def _imwrite_fast(path: str, arr_uint8_rgb: np.ndarray) -> bool:
    """cv2 PNG/JPEG encode + Python file write. imencode().tofile() also works
    for non-ASCII Windows paths, where cv2.imwrite silently fails."""
    if 'cv2' not in globals() or cv2 is None:
        return False
    ext = os.path.splitext(path)[1].lower() or ".png"
    params = []
    if ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION]
    elif ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    a = arr_uint8_rgb
    bgr = a[..., ::-1] if (a.ndim == 3 and a.shape[2] == 3) else a
    ok, buf = cv2.imencode(ext, np.ascontiguousarray(bgr), params)
    if not ok:
        return False
    buf.tofile(path)
    return True


def _imwrite_rgb(path: str, arr_uint8_rgb: np.ndarray, background: bool = True) -> None:
    """Queue an image write (default) or write synchronously."""
    _ensure_parent(path)
    if background:
        # Back-pressure: never hold more than ~48 frames in memory.
        while len(_PENDING) > 48:
            try:
                _PENDING.pop(0).result()
            except Exception as e:
                print(f"WARNING: image write failed: {e}")
        _PENDING.append(_WRITER.submit(_imwrite_rgb_sync, path,
                                       np.ascontiguousarray(arr_uint8_rgb)))
        return
    _imwrite_rgb_sync(path, arr_uint8_rgb)



def flush_writes() -> int:
    """Block until every queued image is on disk. Returns the failure count."""
    failed = 0
    while _PENDING:
        f = _PENDING.pop(0)
        try:
            f.result()
        except Exception as e:  # pragma: no cover - reported, not fatal
            failed += 1
            print(f"WARNING: image write failed: {e}")
    return failed


_atexit.register(lambda: flush_writes())


def _imwrite_rgb_sync(path: str, arr_uint8_rgb: np.ndarray) -> None:
    try:
        if _imwrite_fast(path, arr_uint8_rgb):
            return
    except Exception:
        pass
    # Try imageio (fallback)
    if 'imageio' in globals() and imageio is not None:
        try:
            imageio.imwrite(path, arr_uint8_rgb)
            return
        except Exception:
            pass
    # Try PIL
    if 'Image' in globals() and Image is not None:
        try:
            Image.fromarray(arr_uint8_rgb, mode="RGB").save(path, optimize=True)
            return
        except Exception:
            pass
    # Try OpenCV (expects BGR)
    if 'cv2' in globals() and cv2 is not None:
        try:
            cv2.imwrite(path, arr_uint8_rgb[..., ::-1])  # RGB→BGR
            return
        except Exception:
            pass
    # Last resort: numpy .npy. Warn loudly — otherwise a run "succeeds" while
    # producing .npy files no viewer can open, and the loss is only noticed
    # much later when the figures are needed.
    np.save(path + ".npy", arr_uint8_rgb)
    print(f"WARNING: no image encoder available for {os.path.basename(path)}; "
          f"saved raw array as {os.path.basename(path)}.npy instead. "
          f"Install Pillow or imageio to get real images.")


# ------- NEW: route-aware save helpers -------
def save_aesthetic(dir_root: str, rel: str, img: np.ndarray) -> str:
    """Write to <root>/Visuals_Aesthetic/<rel>"""
    out = os.path.join(dir_root, "Visuals_Aesthetic", rel)
    _imwrite_rgb(out, _as_uint8_rgb(img))
    return out

# ---------- module-level compatibility ----------
def _parse_args_for_save_image(*args, **kwargs):
    img = kwargs.pop("image", None)
    path = kwargs.pop("path", None)
    _ = kwargs.pop("params", None)
    if img is None or path is None:
        if len(args) == 2:
            a0, a1 = args
            if isinstance(a0, str):
                path, img = a0, a1
            else:
                img, path = a0, a1
        else:
            raise TypeError("save_image expects (img, path) or (path, img) or named image=..., path=...")
    return img, path

def save_image(*args, **kwargs) -> None:
    img, out_path = _parse_args_for_save_image(*args, **kwargs)
    _imwrite_rgb(out_path, _as_uint8_rgb(img))

def save_csv(path: str, data: Union['pd.DataFrame', Sequence[Sequence[Any]]]) -> None:
    _ensure_parent(path)
    if pd is not None and isinstance(data, pd.DataFrame):
        data.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        import csv
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            for row in data:
                writer.writerow(row)

def save_json(path: str, obj: Any, indent: int = 2) -> None:
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)

# ------- NEW: table & manifest helpers -------

# ---------- class API ----------
class Exporter:
    """
    <out_dir>/
      Visuals_Aesthetic/      # presentation stills
      Data/
        Visuals/              # analytical visuals (barcodes, height maps, charts)
        *.csv / *.json
    """
    def __init__(self, out_dir: str):
        self.base_dir = os.path.abspath(out_dir)
        ensure_dir(self.base_dir)
        self.dir_aesthetic = os.path.join(self.base_dir, "Visuals_Aesthetic")
        self.dir_data      = os.path.join(self.base_dir, "Data")
        self.dir_data_vis  = os.path.join(self.dir_data, "Visuals")
        ensure_dir(self.dir_aesthetic)
        ensure_dir(self.dir_data)
        ensure_dir(self.dir_data_vis)

    # images
    def save_image(self,
                   img_rgb: np.ndarray,
                   filename: str,
                   *,
                   aesthetic: Optional[bool] = None,
                   research: Optional[bool]  = None,
                   data_visual: Optional[bool] = None) -> None:
        """
        Tri-state routing to prevent accidental duplication:
          - data_visual=True -> Data/Visuals only
          - research=True (aesthetic not True) -> Data/Visuals only
          - aesthetic=True (research not True) -> Visuals_Aesthetic only
          - research=True AND aesthetic=True -> both
          - neither flag provided -> default to Visuals_Aesthetic
        """
        arr = _as_uint8_rgb(img_rgb)
        fn  = safe_name(filename)

        # Force data route
        if data_visual is True:
            _imwrite_rgb(os.path.join(self.dir_data_vis, fn), arr)
            return

        # Decide routing
        r = (research is True)
        a = (aesthetic is True)

        if r and not a:
            _imwrite_rgb(os.path.join(self.dir_data_vis, fn), arr)
            return
        if a and not r:
            _imwrite_rgb(os.path.join(self.dir_aesthetic, fn), arr)
            return
        if a and r:
            _imwrite_rgb(os.path.join(self.dir_data_vis, fn), arr)
            _imwrite_rgb(os.path.join(self.dir_aesthetic, fn), arr)
            return

        # default (legacy originals)
        _imwrite_rgb(os.path.join(self.dir_aesthetic, fn), arr)

    def flush(self) -> int:
        """Wait for queued image writes (see flush_writes)."""
        return flush_writes()

    def save_data_image(self, img_rgb: np.ndarray, filename: str) -> None:
        _imwrite_rgb(os.path.join(self.dir_data_vis, safe_name(filename)), _as_uint8_rgb(img_rgb))

    def save_plot(self,
                  fig,
                  filename: str,
                  *,
                  aesthetic: Optional[bool] = None,
                  research: Optional[bool]  = None,
                  dpi: int = 150,
                  tight: bool = True) -> None:
        if plt is None:
            raise RuntimeError("matplotlib is not available to save plots")
        fn = safe_name(filename)
        r = (research is True)
        a = (aesthetic is True)

        if r and not a:
            path = os.path.join(self.dir_data_vis, fn)
            _ensure_parent(path)
            fig.savefig(path, dpi=dpi, bbox_inches="tight" if tight else None)
        elif a and not r:
            path = os.path.join(self.dir_aesthetic, fn)
            _ensure_parent(path)
            fig.savefig(path, dpi=dpi, bbox_inches="tight" if tight else None)
        elif a and r:
            path_r = os.path.join(self.dir_data_vis, fn)
            path_a = os.path.join(self.dir_aesthetic, fn)
            _ensure_parent(path_r)
            _ensure_parent(path_a)
            fig.savefig(path_r, dpi=dpi, bbox_inches="tight" if tight else None)
            fig.savefig(path_a, dpi=dpi, bbox_inches="tight" if tight else None)
        else:
            # default to Data for plots (analytical)
            path = os.path.join(self.dir_data_vis, fn)
            _ensure_parent(path)
            fig.savefig(path, dpi=dpi, bbox_inches="tight" if tight else None)
        plt.close(fig)

    # CSV / JSON
    def save_csv(self, df_or_rows: Union['pd.DataFrame', Sequence[Sequence[Any]]], filename: str) -> None:
        save_csv(os.path.join(self.dir_data, safe_name(filename)), df_or_rows)

    def save_json(self, obj: Any, filename: str, indent: int = 2) -> None:
        save_json(os.path.join(self.dir_data, safe_name(filename)), obj, indent=indent)

    # barcode + height-map helpers
