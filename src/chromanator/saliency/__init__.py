"""Attention models used to weight colour measurements.

Backends: ``unisal`` (eye-fixation model for images and video), ``u2net``
(salient-object segmentation), ``spectral_residual`` and ``fine_grained``
(model-free). See :class:`SaliencyEngine`.
"""
from chromanator.saliency.engine import (  # noqa: F401
    SaliencyEngine,
    center_bias_map,
    download_u2net_weights,
    u2net_weights_available,
)
