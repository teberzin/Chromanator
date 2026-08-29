# core/saliency.py — Thesis build (v2.1, validated)
# Backends:
#   - "u2net": deep salient object detection (vendored arch + local weights)
#   - "spectral_residual": fast frequency-domain saliency (Hou & Zhang 2007)
#   - "fine_grained": local-contrast/texture saliency
#
# Public API preserved:
#   class SaliencyEngine:
#       __init__(backend: str, use_cuda: bool=False, scale_factor: float=1.0, **kwargs)
#       compute(rgb: np.ndarray) -> np.ndarray                 # float32 map in [0..1], HxW
#       threshold_to_roi(sal_or_weight: np.ndarray, top_percent: int) -> np.ndarray
#
# v2.1 changes (correctness + transparency):
# - U²Net no longer loaded via torch.hub (upstream repo has no hubconf.py, so the
#   old code NEVER loaded and silently fell back to spectral residual). The
#   architecture is now vendored (core/u2net_arch.py) and weights load from
#   models/u2net.pth (see download_u2net_weights / tools/get_u2net.py).
# - Correct U²Net preprocessing: RGB order, 320x320 resize, per-image max-scaling
#   + ImageNet mean/std normalization (matching the official u2net_test.py).
#   Single min-max normalization of d0 (forward already applies sigmoid).
# - NO MORE SILENT FALLBACK: the engine records `requested_backend`,
#   `active_backend` and `status_message`; callers (engine/GUI) must surface them.

from __future__ import annotations
from typing import Optional, Callable
import os
import numpy as np
import cv2

# Optional torch for U²Net
_TORCH_OK = True
try:
    import torch
except Exception:
    _TORCH_OK = False

# ---------------------------
# U²Net weights management
# ---------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
U2NET_WEIGHTS_PATH = os.environ.get(
    "CHROMANATOR_U2NET_WEIGHTS",
    os.path.join(_PROJECT_ROOT, "models", "u2net.pth")
)
# Mirror of the official u2net.pth (176,290,937 bytes, Apache-2.0).
# Original: https://github.com/xuebinqin/U-2-Net (Google Drive link in README).
U2NET_WEIGHTS_URLS = [
    "https://huggingface.co/Carve/u2net-universal/resolve/main/full_weights.pth",
]
U2NET_WEIGHTS_SIZE = 176_290_937


def u2net_weights_available(path: Optional[str] = None) -> bool:
    p = path or U2NET_WEIGHTS_PATH
    try:
        return os.path.isfile(p) and os.path.getsize(p) > 100_000_000
    except OSError:
        return False


def download_u2net_weights(dest: Optional[str] = None,
                           progress_cb: Optional[Callable[[float, str], None]] = None) -> str:
    """
    Download the official U²Net weights (~176 MB) to models/u2net.pth.
    progress_cb(fraction, message) is called during download.
    Returns the destination path. Raises RuntimeError on failure.
    """
    import urllib.request
    dest = dest or U2NET_WEIGHTS_PATH
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"

    last_err = None
    for url in U2NET_WEIGHTS_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Chromanator/2.1"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
                total = int(resp.headers.get("Content-Length") or U2NET_WEIGHTS_SIZE)
                done = 0
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if progress_cb:
                        progress_cb(done / max(1, total),
                                    f"Downloading U2Net weights... {done/1e6:.0f}/{total/1e6:.0f} MB")
            if os.path.getsize(tmp) < 100_000_000:
                raise RuntimeError("Downloaded file is too small — likely an error page.")
            os.replace(tmp, dest)
            if progress_cb:
                progress_cb(1.0, "U2Net weights downloaded.")
            return dest
        except Exception as e:
            last_err = e
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
    raise RuntimeError(f"Could not download U2Net weights: {last_err}")


# ---------------------------
# Utilities
# ---------------------------
def _normalize01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    mn = float(x.min())
    mx = float(x.max())
    if mx > mn:
        x = (x - mn) / (mx - mn)
    else:
        x = np.zeros_like(x, dtype=np.float32)
    return x


def _resize_like(img: np.ndarray, shape_hw) -> np.ndarray:
    H, W = shape_hw
    if img.shape[:2] == (H, W):
        return img
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)


# ---------------------------
# Spectral Residual Saliency
# ---------------------------
def _spectral_residual(gray32: np.ndarray) -> np.ndarray:
    """
    Fast spectral residual saliency (Hou & Zhang 2007 style).
    gray32 in [0..1], float32. Returns [0..1].
    """
    img_fft = np.fft.fft2(gray32)
    log_amp = np.log(np.abs(img_fft) + 1e-6)
    phase = np.angle(img_fft)

    avg_log_amp = cv2.blur(log_amp, (3, 3))
    spectral_res = log_amp - avg_log_amp

    sal = np.abs(np.fft.ifft2(np.exp(spectral_res + 1j * phase))) ** 2
    sal = cv2.GaussianBlur(sal, (9, 9), 2.5)
    return _normalize01(sal)


def _saliency_spectral_residual(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return _spectral_residual(gray)


# ---------------------------
# Fine-grained (local contrast)
# ---------------------------
def _local_contrast(gray01: np.ndarray) -> np.ndarray:
    lap = cv2.Laplacian(gray01, cv2.CV_32F, ksize=3)
    c = np.abs(lap)
    c = cv2.GaussianBlur(c, (5, 5), 0)
    return _normalize01(c)


def _saliency_fine_grained(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lc = _local_contrast(gray)
    edges = cv2.Canny((gray * 255).astype(np.uint8), 80, 160).astype(np.float32) / 255.0
    sal = _normalize01(0.75 * lc + 0.25 * cv2.GaussianBlur(edges, (5, 5), 0))
    return sal


# ---------------------------
# U²Net backend wrapper (vendored arch + local weights)
# ---------------------------
class _U2NetWrapper:
    """
    U²Net via vendored architecture (core/u2net_arch.py) + local weights.
    - Single cached model across instances.
    - Preprocessing matches the official u2net_test.py:
      RGB, resize 320x320, scale by per-image max, ImageNet mean/std.
    - Returns [0..1] float saliency at input resolution.
    Raises RuntimeError with a human-readable reason if load/infer fails.
    """
    _model = None
    _device = "cpu"
    _INPUT_SIZE = 320
    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, use_cuda: bool = False):
        if not _TORCH_OK:
            raise RuntimeError("PyTorch is not installed — U²Net backend unavailable.")
        if not u2net_weights_available():
            raise RuntimeError(
                f"U²Net weights not found at {U2NET_WEIGHTS_PATH}. "
                "Download them via the GUI button or: python tools/get_u2net.py"
            )
        if _U2NetWrapper._model is None:
            from core.u2net_arch import U2NET
            model = U2NET(3, 1)
            state = torch.load(U2NET_WEIGHTS_PATH, map_location="cpu")
            model.load_state_dict(state)
            model.eval()
            _U2NetWrapper._model = model
        device = "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu"
        if device != _U2NetWrapper._device:
            _U2NetWrapper._model = _U2NetWrapper._model.to(device)
            _U2NetWrapper._device = device

    @torch.no_grad() if _TORCH_OK else (lambda f: f)
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        arr = rgb.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        h, w = arr.shape[:2]

        # Official preprocessing: resize to 320, scale by max, ImageNet norm (RGB)
        small = cv2.resize(arr, (self._INPUT_SIZE, self._INPUT_SIZE),
                           interpolation=cv2.INTER_LINEAR)
        mx = float(small.max())
        if mx > 0:
            small = small / mx
        small = (small - self._MEAN) / self._STD

        ten = torch.from_numpy(small.transpose(2, 0, 1)[None, ...].copy()).float()
        ten = ten.to(_U2NetWrapper._device)
        d0 = _U2NetWrapper._model(ten)[0]  # forward already applies sigmoid
        sal = d0[0, 0].detach().float().cpu().numpy()
        sal = _normalize01(sal)
        return cv2.resize(sal, (w, h), interpolation=cv2.INTER_LINEAR)


# ---------------------------
# Saliency Engine (public)
# ---------------------------
class SaliencyEngine:
    """
    Example:
        se = SaliencyEngine("u2net", use_cuda=True, scale_factor=0.6)
        smap = se.compute(rgb)  # [0..1], HxW
        roi  = se.threshold_to_roi(smap, top_percent=25)

    Transparency attributes (read after construction / compute):
        requested_backend: str  — what the caller asked for
        active_backend: str     — what is actually being used
        status_message: str     — human-readable explanation (fallback reason etc.)
        fallback_count: int     — number of frames where a runtime fallback occurred
    """
    def __init__(self, backend: str,
                 use_cuda: bool = False,
                 scale_factor: float = 1.0,
                 **kwargs):
        self.backend = str(backend).lower()
        self.requested_backend = self.backend
        self.use_cuda = bool(use_cuda)
        self.scale = float(scale_factor) if scale_factor and scale_factor > 0 else 1.0
        # Optional fusion: None | "u2net+spectral" | "u2net+fine"
        self.fusion_mode = kwargs.get("fusion_mode", None)

        self.active_backend = self.backend
        self.status_message = f"Backend '{self.backend}' ready."
        self.fallback_count = 0

        self._u2 = None
        if self.backend == "u2net":
            try:
                self._u2 = _U2NetWrapper(use_cuda=self.use_cuda)
                dev = _U2NetWrapper._device
                self.status_message = f"U²Net loaded ({dev})."
            except Exception as e:
                # LOUD fallback: record it so the GUI/engine can show it.
                self._u2 = None
                self.active_backend = "spectral_residual"
                self.status_message = (
                    f"WARNING: U²Net unavailable — using spectral_residual instead. "
                    f"Reason: {e}"
                )

    # ---- helpers ----
    def _downscale(self, img: np.ndarray) -> np.ndarray:
        if self.scale >= 0.999:
            return img
        H, W = img.shape[:2]
        h = max(8, int(round(H * self.scale)))
        w = max(8, int(round(W * self.scale)))
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    def _upscale_like(self, small: np.ndarray, ref: np.ndarray) -> np.ndarray:
        return _resize_like(small, ref.shape[:2])

    # ---- core ----
    def compute(self, rgb: np.ndarray) -> np.ndarray:
        """
        Return saliency map in [0..1], same size as input.
        If the active backend fails at runtime, falls back to spectral residual
        and increments `fallback_count` (surfaced by the engine/GUI).
        """
        assert rgb.ndim == 3 and rgb.shape[2] == 3, "compute expects HxWx3 RGB"

        small = self._downscale(rgb)

        def _run(name: str, src: np.ndarray) -> np.ndarray:
            if name == "u2net":
                if self._u2 is None:
                    raise RuntimeError("U²Net not initialized")
                return self._u2(src)
            elif name == "spectral_residual":
                return _saliency_spectral_residual(src)
            elif name == "fine_grained":
                return _saliency_fine_grained(src)
            else:
                raise RuntimeError(f"Unknown saliency backend '{name}'")

        try:
            sal_small = _run(self.active_backend, small)
        except Exception as e:
            self.fallback_count += 1
            self.active_backend = "spectral_residual"
            self.status_message = (
                f"WARNING: backend failed at runtime, using spectral_residual. Reason: {e}"
            )
            sal_small = _saliency_spectral_residual(small)

        # Optional fusion
        if self.fusion_mode:
            try:
                if self.fusion_mode == "u2net+spectral":
                    aux = _run("spectral_residual", small) if self.active_backend == "u2net" else _run("u2net", small)
                    sal_small = np.sqrt(np.maximum(1e-6, sal_small) * np.maximum(1e-6, aux))
                elif self.fusion_mode == "u2net+fine":
                    aux = _run("fine_grained", small) if self.active_backend == "u2net" else _run("u2net", small)
                    sal_small = np.sqrt(np.maximum(1e-6, sal_small) * np.maximum(1e-6, aux))
            except Exception:
                pass  # keep primary map if fusion aux fails

        sal = self._upscale_like(sal_small, rgb)
        return _normalize01(sal)

    @staticmethod
    def threshold_to_roi(sal_or_weight: np.ndarray, top_percent: int) -> np.ndarray:
        """
        Keep top X% pixels by value → binary mask (0/1) uint8.
        """
        x = _normalize01(sal_or_weight.astype(np.float32))
        top_percent = int(max(1, min(99, top_percent)))
        thr = float(np.quantile(x, 1.0 - top_percent / 100.0))
        return (x >= thr).astype(np.uint8)
