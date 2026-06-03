# core/saliency.py — Thesis build (drop-in)
# Backends preserved:
#   - "u2net": deep salient object detection (preferred when available)
#   - "spectral_residual": fast frequency-domain saliency
#   - "fine_grained": local-contrast/texture saliency
#
# Public API preserved:
#   class SaliencyEngine:
#       __init__(backend: str, use_cuda: bool=False, scale_factor: float=1.0, **kwargs)
#       compute(rgb: np.ndarray) -> np.ndarray                 # returns float32 map in [0..1], HxW
#       threshold_to_roi(sal_or_weight: np.ndarray, top_percent: int) -> np.ndarray  # uint8 mask (0/1)
#
# Upgrades (no feature removals):
# - Robust U²Net load with single in-memory cache; automatic fallback to spectral if load/infer fails.
# - Consistent 0..1 normalization; safe downscale→compute→upscale via scale_factor.
# - Optional fusion (off by default) to blend u2net with spectral or fine_grained for better coverage of flat-chroma subjects.
# - Deterministic CPU path if CUDA disabled/unavailable.

from __future__ import annotations
from typing import Optional
import numpy as np
import cv2

# Optional torch for U²Net
_TORCH_OK = True
try:
    import torch
    from torch import nn  # noqa: F401  (kept for completeness; no direct use)
except Exception:
    _TORCH_OK = False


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
    # FFT
    img_fft = np.fft.fft2(gray32)
    log_amp = np.log(np.abs(img_fft) + 1e-6)
    phase = np.angle(img_fft)

    # Smooth log amplitude (3x3 box in spatial domain as approximation)
    avg_log_amp = cv2.blur(log_amp, (3, 3))
    spectral_res = log_amp - avg_log_amp

    # Inverse FFT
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
    # Laplacian magnitude + blur → stable local contrast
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
# U²Net backend wrapper
# ---------------------------
class _U2NetWrapper:
    """
    Minimal U²Net wrapper via torch.hub.
    - Single cached model across instances.
    - Returns [0..1] float saliency.
    Raises RuntimeError if load/infer fails.
    """
    _model = None
    _device = "cpu"

    def __init__(self, use_cuda: bool = False):
        if not _TORCH_OK:
            raise RuntimeError("PyTorch not available for U²Net backend.")
        if _U2NetWrapper._model is None:
            try:
                _U2NetWrapper._model = torch.hub.load("xuebinqin/U-2-Net", "u2net")
                _U2NetWrapper._model.eval()
            except Exception as e:
                raise RuntimeError(f"Failed to load U²Net: {e}")
        if use_cuda and torch.cuda.is_available():
            _U2NetWrapper._device = "cuda"
            _U2NetWrapper._model = _U2NetWrapper._model.to("cuda")
        else:
            _U2NetWrapper._device = "cpu"
            _U2NetWrapper._model = _U2NetWrapper._model.to("cpu")

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        arr = rgb.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        # U²Net is trained on BGR; convert and BCHW
        bgr = arr[:, :, ::-1].copy()
        ten = torch.from_numpy(bgr.transpose(2, 0, 1)[None, ...]).to(_U2NetWrapper._device)
        out_tuple = _U2NetWrapper._model(ten)
        pred = torch.sigmoid(out_tuple[0])
        sal = pred[0, 0].detach().float().cpu().numpy()
        return _normalize01(sal)


# ---------------------------
# Saliency Engine (public)
# ---------------------------
class SaliencyEngine:
    """
    Example:
        se = SaliencyEngine("u2net", use_cuda=True, scale_factor=0.6)
        smap = se.compute(rgb)  # [0..1], HxW
        roi  = se.threshold_to_roi(smap, top_percent=25)  # 0/1 uint8 mask
    """
    def __init__(self, backend: str,
                 use_cuda: bool = False,
                 scale_factor: float = 1.0,
                 **kwargs):
        self.backend = str(backend).lower()
        self.use_cuda = bool(use_cuda)
        self.scale = float(scale_factor) if scale_factor and scale_factor > 0 else 1.0
        # Optional fusion (kept OFF by default; enable via kwargs if you wire UI):
        #   None | "u2net+spectral" | "u2net+fine"
        self.fusion_mode = kwargs.get("fusion_mode", None)

        self._u2 = None
        if self.backend == "u2net" and _TORCH_OK:
            try:
                self._u2 = _U2NetWrapper(use_cuda=self.use_cuda)
            except Exception:
                # Defer fallback to compute(); keeps API stable even if model fetch fails offline
                self._u2 = None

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
        - If U²Net is selected but unavailable/failed, auto-fallback to spectral.
        - If fusion_mode set, blend maps (geometric mean). Default: off.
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
                # Unknown → spectral default
                return _saliency_spectral_residual(src)

        # Primary backend
        try:
            sal_small = _run(self.backend, small)
        except Exception:
            sal_small = _saliency_spectral_residual(small)

        # Optional fusion
        if self.fusion_mode:
            try:
                if self.fusion_mode == "u2net+spectral":
                    aux = _run("spectral_residual", small) if self.backend == "u2net" else _run("u2net", small)
                    sal_small = np.sqrt(np.maximum(1e-6, sal_small) * np.maximum(1e-6, aux))
                elif self.fusion_mode == "u2net+fine":
                    aux = _run("fine_grained", small) if self.backend == "u2net" else _run("u2net", small)
                    sal_small = np.sqrt(np.maximum(1e-6, sal_small) * np.maximum(1e-6, aux))
                # Unknown fusion tags are ignored
            except Exception:
                # If fusion fails (e.g., U²Net unavailable), keep primary map
                pass

        sal = self._upscale_like(sal_small, rgb)
        return _normalize01(sal)

    @staticmethod
    def threshold_to_roi(sal_or_weight: np.ndarray, top_percent: int) -> np.ndarray:
        """
        Keep top X% pixels by value → binary mask (0/1) uint8.
        (Used for both raw saliency maps and final pre-mask weight maps.)
        """
        x = _normalize01(sal_or_weight.astype(np.float32))
        top_percent = int(max(1, min(99, top_percent)))
        thr = float(np.quantile(x, 1.0 - top_percent / 100.0))
        return (x >= thr).astype(np.uint8)
