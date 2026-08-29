"""Chromanator validation suite.

Ground-truth checks that guard the color science against regressions
(these exact classes of bug existed before v2.1: a −128 Lab offset that
inflated chroma, a ×2 hue scaling that corrupted the hue histogram, an
incorrect CIEDE2000 G-term, and a silently failing U²Net loader).

Run:  python -m pytest tests/ -v        (preferred)
  or: python tests/test_validation.py   (plain runner, no pytest needed)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2

from core.color_metrics import (
    analyze_frame_metrics,
    rgb_to_lab,
    lab_to_rgb,
    roi_palette_kmeans,
    nearest_palette_index,
    _delta_e_ciede2000,
)
from core.saliency import SaliencyEngine


FULL = np.ones((32, 32), dtype=np.uint8)


def _solid(r, g, b, h=32, w=32):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = r, g, b
    return img


# ---------------------------------------------------------------------------
# Lab / chroma correctness
# ---------------------------------------------------------------------------
def test_gray_has_zero_chroma():
    """A neutral gray image must have chroma ~0 (was 181 before the fix)."""
    m = analyze_frame_metrics(_solid(128, 128, 128), FULL)
    assert abs(m["avg_C"]) < 1.0, f"avg_C for gray = {m['avg_C']}"
    assert 50 < m["avg_L"] < 57, f"avg_L for mid gray = {m['avg_L']}"


def test_black_white_luminance():
    assert analyze_frame_metrics(_solid(0, 0, 0), FULL)["avg_L"] < 1.0
    assert analyze_frame_metrics(_solid(255, 255, 255), FULL)["avg_L"] > 99.0


def test_saturated_red_has_high_chroma():
    m = analyze_frame_metrics(_solid(255, 0, 0), FULL)
    # sRGB red: C* ~= 104.6
    assert 95 < m["avg_C"] < 115, f"avg_C for red = {m['avg_C']}"


def test_lab_roundtrip():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (64, 3), dtype=np.uint8)
    back = lab_to_rgb(rgb_to_lab(rgb))
    assert np.abs(back.astype(int) - rgb.astype(int)).max() <= 2


# ---------------------------------------------------------------------------
# Hue histogram correctness
# ---------------------------------------------------------------------------
def test_hue_bins_for_primaries():
    """Peak hue bin center must lie within 10 deg of the true hue.

    (Angular tolerance because primary hues sit exactly on bin edges, where
    float32 rounding can legitimately land in the adjacent bin. The pre-fix
    bug was off by 120-240 deg, far outside this tolerance.)
    """
    cases = [
        (_solid(255, 0, 0), 0),       # red
        (_solid(255, 255, 0), 60),    # yellow
        (_solid(0, 255, 0), 120),     # green
        (_solid(0, 255, 255), 180),   # cyan
        (_solid(0, 0, 255), 240),     # blue
        (_solid(255, 0, 255), 300),   # magenta
    ]
    for img, true_hue in cases:
        hist = analyze_frame_metrics(img, FULL)["hue_hist"]
        center = int(np.argmax(hist)) * 10 + 5
        diff = abs((center - true_hue + 180) % 360 - 180)
        assert diff <= 10, f"hue {true_hue}: peak bin center {center} (off by {diff})"


def test_hue_hist_sums_to_one():
    hist = analyze_frame_metrics(_solid(30, 200, 100), FULL)["hue_hist"]
    assert abs(float(hist.sum()) - 1.0) < 1e-3


# ---------------------------------------------------------------------------
# CIEDE2000 correctness
# ---------------------------------------------------------------------------
def test_ciede2000_identity():
    lab = np.array([[50.0, 20.0, -30.0]], dtype=np.float32)
    assert float(_delta_e_ciede2000(lab, lab)[0, 0]) < 1e-4


def test_ciede2000_against_reference():
    """Sharma et al. (2005) published test pairs (subset)."""
    pairs = [
        # L1, a1, b1, L2, a2, b2, expected dE00
        (50.0, 2.6772, -79.7751, 50.0, 0.0, -82.7485, 2.0425),
        (50.0, 3.1571, -77.2803, 50.0, 0.0, -82.7485, 2.8615),
        (50.0, 2.8361, -74.0200, 50.0, 0.0, -82.7485, 3.4412),
        (50.0, 2.5000, 0.0000, 50.0, 0.0, -2.5000, 4.3065),
        (60.2574, -34.0099, 36.2677, 60.4626, -34.1751, 39.4387, 1.2644),
        (63.0109, -31.0961, -5.8663, 62.8187, -29.7946, -4.0864, 1.2630),
    ]
    for L1, a1, b1, L2, a2, b2, expected in pairs:
        got = float(_delta_e_ciede2000(
            np.array([[L1, a1, b1]], dtype=np.float64),
            np.array([[L2, a2, b2]], dtype=np.float64))[0, 0])
        assert abs(got - expected) < 0.01, f"dE00={got}, expected {expected}"


def test_nearest_palette_index():
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255],
                       [128, 128, 128]], dtype=np.uint8)
    labs = rgb_to_lab(colors)
    for i in range(4):
        assert nearest_palette_index(labs[i], labs) == i
    # A dark red should match red, not gray
    dark_red = rgb_to_lab(np.array([[180, 30, 30]], dtype=np.uint8))[0]
    assert nearest_palette_index(dark_red, labs) == 0


# ---------------------------------------------------------------------------
# Palette / weighting behavior
# ---------------------------------------------------------------------------
def test_saliency_weighting_shifts_palette():
    """With saliency focused on the red half, red must dominate the palette."""
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[:, :16] = (255, 0, 0)
    img[:, 16:] = (0, 0, 255)
    sal = np.zeros((32, 32), dtype=np.float32)
    sal[:, :16] = 1.0
    sal[:, 16:] = 0.01
    c_rgb, _, props, _ = roi_palette_kmeans(img, FULL, k=2, saliency_map=sal)
    top = c_rgb[0]  # sorted by weight desc
    assert top[0] > 200 and top[2] < 60, f"top cluster should be red, got {top}"
    assert props[0] > 0.9


def test_guidance_delta_zero_for_uniform():
    """Uniform image: weighted and unweighted means coincide."""
    sal = np.random.default_rng(1).random((32, 32)).astype(np.float32)
    m = analyze_frame_metrics(_solid(90, 140, 200), FULL, saliency_map=sal)
    assert m["saliency_guidance_delta"] < 1e-3


def test_entropy_ordering():
    """A colorful noise image must have higher chroma entropy than a flat one."""
    rng = np.random.default_rng(2)
    noisy = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    flat = _solid(200, 60, 60, 64, 64)
    full = np.ones((64, 64), dtype=np.uint8)
    e_noisy = analyze_frame_metrics(noisy, full)["chroma_entropy"]
    e_flat = analyze_frame_metrics(flat, full)["chroma_entropy"]
    assert e_noisy > e_flat + 0.5


# ---------------------------------------------------------------------------
# Saliency engine transparency
# ---------------------------------------------------------------------------
def test_saliency_backend_is_reported():
    se = SaliencyEngine("spectral_residual")
    assert se.active_backend == "spectral_residual"
    s = se.compute(np.random.default_rng(3).integers(0, 255, (60, 80, 3)).astype(np.uint8))
    assert s.shape == (60, 80) and 0.0 <= s.min() and s.max() <= 1.0


def test_u2net_fallback_is_loud_when_unavailable():
    se = SaliencyEngine("u2net", use_cuda=False)
    if se.active_backend != "u2net":
        # Weights absent: must be explicit about the substitution
        assert se.active_backend == "spectral_residual"
        assert "WARNING" in se.status_message
        assert se.requested_backend == "u2net"


# ---------------------------------------------------------------------------
# Lab convention consistency across ALL modules
# (the original chroma bug survived because only one module was checked)
# ---------------------------------------------------------------------------
def test_motif_lab_convention():
    """core/motif.py must return true CIE Lab, not a -128 shifted copy."""
    from core.motif import _rgb_to_lab
    lab = _rgb_to_lab(_solid(128, 128, 128))
    a, b = float(lab[..., 1].mean()), float(lab[..., 2].mean())
    assert abs(a) < 1.0 and abs(b) < 1.0, f"gray must have a*,b* ~0, got {a}, {b}"
    lab_red = _rgb_to_lab(_solid(255, 0, 0))
    assert lab_red[..., 1].mean() > 50, "red must have strongly positive a*"


def test_art_module_lab_matches_core():
    """
    art_module's strip-derived palette must use the same Lab convention as
    roi_palette_kmeans — both write into dominant_palettes.csv.
    """
    from tools.art_module import _extract_palette_from_strip
    strip = np.zeros((20, 60, 3), dtype=np.uint8)
    strip[:, :30] = (200, 40, 40)
    strip[:, 30:] = (40, 40, 200)
    _, c_lab, _ = _extract_palette_from_strip(strip)
    # True CIE Lab: L* within 0..100 and a*/b* centered (never the uint8 +128 form)
    assert c_lab[:, 0].max() <= 100.0, f"L* out of CIE range: {c_lab[:, 0]}"
    assert np.abs(c_lab[:, 1:]).max() < 128.0
    assert (c_lab[:, 1] < 0).any() or (c_lab[:, 2] < 0).any(), \
        "a*/b* should be signed in true CIE Lab"


def test_stats_reject_pseudo_replication():
    """Inference must refuse to run when a group has too few titles."""
    from core.stats_utils import compare_groups
    r = compare_groups([1.0, 2.0], [5.0, 6.0])
    assert not r["sufficient"] and "Insufficient" in r["note"]


def test_holm_correction_is_conservative():
    from core.stats_utils import holm_bonferroni
    out = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert all(o["p_adjusted"] >= o["p_raw"] - 1e-12 for o in out)
    assert abs(out[3]["p_adjusted"] - 0.02) < 1e-9


# ---------------------------------------------------------------------------
# Plain runner (no pytest required)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import traceback
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception:
            failed += 1
            print(f"  FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} tests passed.")
    raise SystemExit(1 if failed else 0)
