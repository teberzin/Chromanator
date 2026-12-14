"""Chromanator: attention-weighted colour analysis of film and video-game footage.

The measurement instrument lives in :mod:`chromanator.core`, the attention
models in :mod:`chromanator.saliency`, and the corpus/statistics layer in
:mod:`chromanator.analysis`. Typical use::

    from chromanator import AnalysisEngine
    AnalysisEngine("Film", output_root="outputs").process_video("clip.mp4")

or from a shell: ``chromanator --help``.
"""
from chromanator import _bootstrap  # noqa: F401  (must precede any OpenCV import)
from chromanator._version import __version__

__all__ = ["__version__", "AnalysisEngine", "PROFILES", "SaliencyEngine"]


def __getattr__(name):
    # Lazy re-exports keep `import chromanator` light (no torch/cv2 on import).
    if name == "AnalysisEngine":
        from chromanator.core.engine import AnalysisEngine
        return AnalysisEngine
    if name == "PROFILES":
        from chromanator.core.config import PROFILES
        return PROFILES
    if name == "SaliencyEngine":
        from chromanator.saliency import SaliencyEngine
        return SaliencyEngine
    raise AttributeError(f"module 'chromanator' has no attribute {name!r}")
