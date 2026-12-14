"""Attention maps for weighting colour measurements.

Backends (``SaliencyEngine(backend)``):

``unisal``
    UNISAL (Droste, Jiao & Noble, ECCV 2020), an eye-FIXATION model trained on
    human gaze over images and video (SALICON, DHF1K, Hollywood-2, UCF Sports).
    Predicts where viewers look. Vendored in ``chromanator.saliency.unisal``.
``u2net``
    U²Net (Qin et al., 2020), a salient-OBJECT segmenter: it outlines the main
    object, which is not the same as predicting gaze.
``spectral_residual``
    Model-free frequency-domain saliency (Hou & Zhang, 2007). No weights needed.
``fine_grained``
    Model-free local contrast and edges.

No silent fallback: when a requested model cannot load, the engine records
``requested_backend``, ``active_backend`` and ``status_message``, and every
caller (engine, GUI, manifest.json) reports them.

How well each map predicts human fixations, and how well it recovers the
colours people looked at, is measured by ``chromanator validate-saliency``
(see docs/validation.md).
"""
from __future__ import annotations
from typing import Optional, Callable
import os
import numpy as np
import cv2

from chromanator.saliency import weights as _weights

# Optional torch for U²Net
_TORCH_OK = True
try:
    import torch
except Exception:
    _TORCH_OK = False


U2NET_WEIGHTS_PATH = str(_weights.path("u2net"))


def u2net_weights_available(path: Optional[str] = None) -> bool:
    if path:
        return os.path.isfile(path) and os.path.getsize(path) > 100_000_000
    return _weights.available("u2net")


def download_u2net_weights(dest: Optional[str] = None,
                           progress_cb: Optional[Callable[[float, str], None]] = None) -> str:
    """Download the official U²Net weights (~176 MB). Returns the path."""
    return str(_weights.download("u2net", dest=dest, progress_cb=progress_cb))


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


def center_bias_map(h: int, w: int, sigma: float = 0.4) -> np.ndarray:
    # Cached per (h, w, sigma): every frame of a video has the same size, so
    # the Gaussian is built once instead of once per sampled frame. A copy is
    # returned so callers may modify it freely.
    return _center_bias_cached(int(h), int(w), float(sigma)).copy()


@__import__("functools").lru_cache(maxsize=16)
def _center_bias_cached(h: int, w: int, sigma: float) -> np.ndarray:
    """
    Gaussian centre prior in [0..1] over normalized coordinates [-1, 1].

    Used (a) as the engine's `weight_center` modulator and (b) as the standard
    content-free baseline in saliency validation: on photo benchmarks such as
    MIT1003 centre bias alone predicts fixations very well, so any attention
    model must be reported against it, not only against chance.
    """
    x = np.linspace(-1, 1, int(w))
    y = np.linspace(-1, 1, int(h))
    xv, yv = np.meshgrid(x, y)
    return np.exp(-0.5 * (xv ** 2 + yv ** 2) / (sigma ** 2)).astype(np.float32)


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
                f"U²Net weights not found at {_weights.path('u2net')}. "
                "Download them with the GUI button or: chromanator weights download u2net"
            )
        if _U2NetWrapper._model is None:
            from chromanator.saliency.u2net_arch import U2NET
            model = U2NET(3, 1)
            state = torch.load(_weights.path("u2net"), map_location="cpu", weights_only=True)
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
# UNISAL backend (vendored model + downloaded weights)
# ---------------------------
def _unisal_input_size(h: int, w: int):
    """UNISAL's own rule: a grid of 32-px cells with 100-120 cells, closest in
    aspect ratio to the frame (from its MIT300 data loader)."""
    ar = h / w
    best, size = -1.0, (288, 384)
    for n1 in range(7, 14):
        for n2 in range(7, 14):
            if 100 <= n1 * n2 <= 120:
                r = min(ar, n1 / n2) / max(ar, n1 / n2)
                if r > best:
                    best, size = r, (n1 * 32, n2 * 32)
    return size


class _UnisalWrapper:
    """UNISAL in static (image) mode, SALICON domain.

    The weights are the official ``weights_best.pth`` (not the MIT1003
    fine-tuned file), so MIT1003 stays a held-out benchmark. Output is the
    predicted fixation density, returned min-max scaled to [0..1].
    """
    _model = None
    _device = "cpu"
    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    _CFG = dict(
        rnn_input_channels=256, rnn_hidden_channels=256,
        cnn_cfg={"widen_factor": 1.0, "pretrained": False, "input_channel": 32, "last_channel": 1280},
        rnn_cfg={"kernel_size": [3, 3], "dropout": [False, True, False], "drop_prob": [0.2, 0.2, 0.2],
                 "input_size": [14, 24], "gate_ksize": [3, 3], "norm": "batch", "mobile": True,
                 "bn_momentum": 0.001},
        res_rnn=True, bypass_rnn=True, drop_probs=[0.0, 0.6, 0.6], gaussian_init="manual",
        n_gaussians=16, smoothing_ksize=41, bn_momentum=0.01, static_bn_momentum=0.1,
        sources=["DHF1K", "Hollywood", "UCFSports", "SALICON"], ds_bn=True,
        ds_adaptation=True, ds_smoothing=True, ds_gaussians=True, verbose=0,
    )

    def __init__(self, use_cuda: bool = False):
        if not _TORCH_OK:
            raise RuntimeError("PyTorch is not installed — UNISAL backend unavailable.")
        if not _weights.available("unisal"):
            raise RuntimeError(
                f"UNISAL weights not found at {_weights.path('unisal')}. "
                "Download them with: chromanator weights download unisal")
        if _UnisalWrapper._model is None:
            from chromanator.saliency.unisal.model import UNISAL
            model = UNISAL(**self._CFG)
            state = torch.load(_weights.path("unisal"), map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            _UnisalWrapper._model = model
        device = "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu"
        if device != _UnisalWrapper._device:
            _UnisalWrapper._model = _UnisalWrapper._model.to(device)
            _UnisalWrapper._device = device

    @torch.no_grad() if _TORCH_OK else (lambda f: f)
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        arr = rgb.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        h, w = arr.shape[:2]
        oh, ow = _unisal_input_size(h, w)
        x = cv2.resize(arr, (ow, oh), interpolation=cv2.INTER_AREA)
        x = (x - self._MEAN) / self._STD
        ten = torch.from_numpy(x.transpose(2, 0, 1)[None, None].copy()).float()
        ten = ten.to(_UnisalWrapper._device)
        logp = _UnisalWrapper._model(ten, target_size=(h, w), source="SALICON", static=True)
        return _normalize01(logp[0, 0, 0].exp().float().cpu().numpy())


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
        self._uni = None
        if self.backend == "unisal":
            try:
                self._uni = _UnisalWrapper(use_cuda=self.use_cuda)
                self.status_message = f"UNISAL loaded ({_UnisalWrapper._device})."
            except Exception as e:
                self.active_backend = "spectral_residual"
                self.status_message = (
                    f"WARNING: UNISAL unavailable — using spectral_residual instead. "
                    f"Reason: {e}"
                )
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
            if name == "unisal":
                if self._uni is None:
                    raise RuntimeError("UNISAL not initialized")
                return self._uni(src)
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
