"""Download and locate attention-model weights.

Weights are not shipped with the package (U2Net is 176 MB). They are fetched
once into the per-user models folder (see :mod:`chromanator.paths`) and checked
by size, so a truncated download or an HTML error page is never loaded.

    chromanator weights status
    chromanator weights download            # every model
    chromanator weights download unisal
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from chromanator._version import __version__
from chromanator.paths import model_path


@dataclass(frozen=True)
class ModelWeights:
    filename: str
    env_var: str
    urls: tuple
    size: int            # exact size in bytes of the official file
    licence: str
    source: str


MODELS = {
    "u2net": ModelWeights(
        filename="u2net.pth",
        env_var="CHROMANATOR_U2NET_WEIGHTS",
        # Mirror of the official u2net.pth (the original is on Google Drive).
        urls=("https://huggingface.co/Carve/u2net-universal/resolve/main/full_weights.pth",),
        size=176_290_937,
        licence="Apache-2.0",
        source="https://github.com/xuebinqin/U-2-Net",
    ),
    "unisal": ModelWeights(
        filename="unisal.pth",
        env_var="CHROMANATOR_UNISAL_WEIGHTS",
        # weights_best.pth of the official release: trained on DHF1K, Hollywood-2,
        # UCF Sports and SALICON. Deliberately NOT the MIT1003 fine-tuned file,
        # so that MIT1003 remains a held-out validation set.
        urls=("https://github.com/rdroste/unisal/raw/master/training_runs/"
              "pretrained_unisal/weights_best.pth",),
        size=15_368_928,
        licence="Apache-2.0",
        source="https://github.com/rdroste/unisal",
    ),
}


def path(name: str) -> Path:
    m = MODELS[name]
    return model_path(m.filename, m.env_var)


def available(name: str) -> bool:
    p = path(name)
    try:
        # Exact size for the default file; a user-supplied override only needs
        # to look like a real checkpoint.
        if os.environ.get(MODELS[name].env_var):
            return p.is_file() and p.stat().st_size > 1_000_000
        return p.is_file() and p.stat().st_size == MODELS[name].size
    except OSError:
        return False


def download(name: str, dest: Optional[Path] = None,
             progress_cb: Optional[Callable[[float, str], None]] = None) -> Path:
    """Fetch a model's weights. Raises RuntimeError if every mirror fails."""
    m = MODELS[name]
    dest = Path(dest or path(name))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for url in m.urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": f"Chromanator/{__version__}"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
                total = int(resp.headers.get("Content-Length") or m.size)
                done = 0
                while chunk := resp.read(1 << 19):
                    f.write(chunk)
                    done += len(chunk)
                    if progress_cb:
                        progress_cb(done / max(1, total),
                                    f"Downloading {name} weights... {done / 1e6:.0f}/{total / 1e6:.0f} MB")
            if tmp.stat().st_size != m.size:
                raise RuntimeError(f"expected {m.size} bytes, got {tmp.stat().st_size}")
            os.replace(tmp, dest)
            if progress_cb:
                progress_cb(1.0, f"{name} weights downloaded.")
            return dest
        except Exception as e:  # try the next mirror
            last_err = e
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {name} weights: {last_err}")
