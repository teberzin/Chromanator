"""Temporal / pacing metrics — how colour CHANGES across a work.

Scene-level colorimetry answers "what does this look like". These metrics
answer "how does it move", which is where linear and interactive media are
expected to diverge most sharply: film grading is composed in deliberate arcs,
whereas gameplay colour is reactive and driven by player action.

Two families are produced.

PER-SCENE (transition metrics, one value per scene, NaN for the first scene):
    delta_e_prev        CIEDE2000 between this scene's saliency-weighted mean
                        colour and the previous scene's — perceptual size of the cut.
    delta_L_prev        Signed change in weighted lightness.
    hue_shift_prev      Absolute circular hue change in degrees (0-180).
    palette_novelty     1 - histogram intersection of the two hue distributions
                        (0 = identical palette, 1 = completely new palette).
    color_velocity      delta_e_prev divided by the previous scene's duration
                        (ΔE per second) — change rate, not just change size.

PER-WORK (constant across the title's rows so per-title aggregation works):
    scenes_per_minute       colour-segment rate (segments/min; in gameplay
                            these are lighting/area changes, not camera cuts)
    mean_scene_duration     average shot length
    cv_scene_duration       SD/mean of shot length — rhythm regularity
                            (low = metronomic, high = varied pacing)
    mean_delta_e            average perceptual size of a transition
    mean_color_velocity     average rate of colour change
    luminance_autocorr      lag-1 autocorrelation of scene lightness
    chroma_autocorr         lag-1 autocorrelation of scene chroma
                            (high = smooth graded arc, ~0 = scene-to-scene
                             independence, negative = alternating)

All per-work values are written into every scene row of the title, so the
existing per-title aggregation (mean of a constant = the constant) carries them
through to the statistics unchanged.
"""
from __future__ import annotations

import re
from typing import List, Dict, Optional

import numpy as np

from chromanator.core.color_metrics import _delta_e_ciede2000

# Columns added by this module (used by the engine and the stats tools)
SCENE_COLUMNS = ["delta_e_prev", "delta_L_prev", "hue_shift_prev",
                 "palette_novelty", "color_velocity"]
WORK_COLUMNS = ["scenes_per_minute", "mean_scene_duration", "cv_scene_duration",
                "mean_delta_e", "mean_color_velocity",
                "luminance_autocorr", "chroma_autocorr"]


def _hue_angle(a: float, b: float) -> float:
    """Hue angle in degrees [0,360) from CIE a*/b*."""
    if not (np.isfinite(a) and np.isfinite(b)):
        return np.nan
    return float(np.degrees(np.arctan2(b, a)) % 360.0)


def _circular_delta(h1: float, h2: float) -> float:
    """Absolute circular distance between two hue angles, in [0,180]."""
    if not (np.isfinite(h1) and np.isfinite(h2)):
        return np.nan
    d = abs(h2 - h1) % 360.0
    return float(min(d, 360.0 - d))


_NP_SCALAR = re.compile(r"np\.\w+\(([^()]*)\)")   # np.float64(0.5) -> 0.5


def _as_array(h) -> np.ndarray:
    """
    Coerce a hue histogram to a float array.

    Rows read back from scenes.csv carry hue_hist as text: numpy's array
    form ("[0.0 0.5 ...]") or a list ("[0.0, 0.5, ...]"). Under numpy 2 a
    list of numpy scalars prints as "[np.float64(0.0), ...]"; the wrapper is
    removed before parsing, so every form reads back as the same numbers.
    """
    if h is None:
        return np.zeros(0, dtype=np.float64)
    if isinstance(h, str):
        cleaned = _NP_SCALAR.sub(r"\1", h).strip().strip("[]").replace(",", " ")
        try:
            return np.fromstring(cleaned, sep=" ", dtype=np.float64)
        except Exception:
            return np.zeros(0, dtype=np.float64)
    try:
        return np.asarray(h, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return np.zeros(0, dtype=np.float64)


def _hist_intersection(h1, h2) -> float:
    """Histogram intersection of two hue distributions, each normalized to sum 1."""
    a = _as_array(h1)
    b = _as_array(h2)
    if a.size == 0 or a.size != b.size:
        return np.nan
    sa, sb = a.sum(), b.sum()
    if sa <= 0 or sb <= 0:
        return np.nan
    return float(np.minimum(a / sa, b / sb).sum())


def _lag1_autocorr(x: np.ndarray) -> float:
    """
    Lag-1 autocorrelation. High values mean each scene resembles the one before
    it (a smooth arc); values near zero mean successive scenes are independent.
    """
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=np.float64)
    if x.size < 3:
        return np.nan
    x = x - x.mean()
    denom = float((x * x).sum())
    if denom <= 1e-12:
        return np.nan
    return float((x[:-1] * x[1:]).sum() / denom)


def compute_scene_deltas(rows: List[Dict]) -> List[Dict]:
    """
    Add transition metrics to a list of scene records (ordered by scene_index).
    Returns the same list with SCENE_COLUMNS filled in; the first scene has NaN
    for every transition metric because it has no predecessor.
    """
    if not rows:
        return rows

    ordered = sorted(rows, key=lambda r: r.get("scene_index", 0))
    prev = None
    for r in ordered:
        for c in SCENE_COLUMNS:
            r[c] = np.nan
        if prev is not None:
            L1, a1, b1 = (prev.get("avg_L"), prev.get("avg_a"), prev.get("avg_b"))
            L2, a2, b2 = (r.get("avg_L"), r.get("avg_a"), r.get("avg_b"))
            if all(v is not None and np.isfinite(v) for v in (L1, a1, b1, L2, a2, b2)):
                lab1 = np.array([[L1, a1, b1]], dtype=np.float64)
                lab2 = np.array([[L2, a2, b2]], dtype=np.float64)
                de = float(_delta_e_ciede2000(lab1, lab2)[0, 0])
                r["delta_e_prev"] = de
                r["delta_L_prev"] = float(L2 - L1)
                r["hue_shift_prev"] = _circular_delta(_hue_angle(a1, b1),
                                                      _hue_angle(a2, b2))
                # Rate of change: perceptual distance per second of the
                # preceding shot. A big cut after a long held shot is a slower
                # colour rhythm than the same cut after a quick one.
                dur_prev = float(prev.get("end_time", 0)) - float(prev.get("start_time", 0))
                if dur_prev > 1e-6:
                    r["color_velocity"] = de / dur_prev

            h1, h2 = prev.get("hue_hist"), r.get("hue_hist")
            if h1 is not None and h2 is not None:
                inter = _hist_intersection(h1, h2)
                if np.isfinite(inter):
                    r["palette_novelty"] = float(1.0 - inter)
        prev = r
    return ordered


def compute_work_summary(rows: List[Dict], duration: Optional[float] = None) -> Dict:
    """Video-level pacing summary (see module docstring)."""
    out = {c: np.nan for c in WORK_COLUMNS}
    if not rows:
        return out

    durations = np.array([float(r.get("end_time", 0)) - float(r.get("start_time", 0))
                          for r in rows], dtype=np.float64)
    durations = durations[np.isfinite(durations) & (durations > 0)]

    total = float(duration) if (duration and duration > 0) else float(durations.sum())
    if total > 0:
        out["scenes_per_minute"] = float(len(rows) / (total / 60.0))
    if durations.size:
        mean_d = float(durations.mean())
        out["mean_scene_duration"] = mean_d
        if mean_d > 1e-6 and durations.size > 1:
            out["cv_scene_duration"] = float(durations.std(ddof=1) / mean_d)

    def _finite(key):
        return np.array([r.get(key, np.nan) for r in rows], dtype=np.float64)

    de = _finite("delta_e_prev")
    de = de[np.isfinite(de)]
    if de.size:
        out["mean_delta_e"] = float(de.mean())
    cv = _finite("color_velocity")
    cv = cv[np.isfinite(cv)]
    if cv.size:
        out["mean_color_velocity"] = float(cv.mean())

    out["luminance_autocorr"] = _lag1_autocorr(_finite("avg_L"))
    out["chroma_autocorr"] = _lag1_autocorr(_finite("avg_C"))
    return out


def annotate(rows: List[Dict], duration: Optional[float] = None) -> List[Dict]:
    """
    Full temporal pass: per-scene transitions + per-work summary broadcast onto
    every row (so per-title aggregation carries the work-level values through).
    """
    ordered = compute_scene_deltas(rows)
    summary = compute_work_summary(ordered, duration=duration)
    for r in ordered:
        r.update(summary)
    return ordered
