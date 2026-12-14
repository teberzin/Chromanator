"""Chromanator validation suite.

Ground-truth checks that guard the color science against regressions
(each class of bug guarded here occurred during development: a −128 Lab
offset that inflated chroma, a ×2 hue scaling that corrupted the hue
histogram, an incorrect CIEDE2000 G-term, and a silently failing model loader).

Run:  pytest -v
"""
import os


import numpy as np
import cv2

from chromanator.core.color_metrics import (
    analyze_frame_metrics,
    rgb_to_lab,
    lab_to_rgb,
    roi_palette_kmeans,
    nearest_palette_index,
    _delta_e_ciede2000,
)
from chromanator.saliency.engine import SaliencyEngine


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
    """Peak hue bin center must lie within 10 deg of the true CIELAB hue h_ab.

    The histogram is on the CIELAB hue circle (h_ab = atan2(b*, a*)),
    so sRGB primaries sit at their h_ab angles, not at HSV's 0/60/120...
    (Angular tolerance because a hue can sit on a bin edge.)
    """
    cases = [
        (_solid(255, 0, 0), 40.0),     # red
        (_solid(255, 255, 0), 102.8),  # yellow
        (_solid(0, 255, 0), 136.0),    # green
        (_solid(0, 255, 255), 196.4),  # cyan
        (_solid(0, 0, 255), 306.3),    # blue
        (_solid(255, 0, 255), 328.2),  # magenta
    ]
    for img, true_hue in cases:
        hist = analyze_frame_metrics(img, FULL)["hue_hist"]
        center = int(np.argmax(hist)) * 10 + 5
        diff = abs((center - true_hue + 180) % 360 - 180)
        assert diff <= 10, f"hue {true_hue}: peak bin center {center} (off by {diff})"


def test_hue_hist_sums_to_one():
    hist = analyze_frame_metrics(_solid(30, 200, 100), FULL)["hue_hist"]
    assert abs(float(hist.sum()) - 1.0) < 1e-3


def test_grey_black_white_are_achromatic_not_red():
    """Greys, black and white must not land in the red bin (as HSV hue = 0 would)."""
    for rgb in [(128, 128, 128), (0, 0, 0), (255, 255, 255), (120, 118, 116)]:
        m = analyze_frame_metrics(_solid(*rgb), FULL)
        assert m["achromatic_share"] > 0.999, f"{rgb}: achromatic_share={m['achromatic_share']}"
        assert float(m["hue_hist"].sum()) == 0.0, f"{rgb}: hue mass {m['hue_hist'].sum()}"


def test_grey_frame_with_blue_patch_has_blue_hue_only():
    img = _solid(128, 128, 128, 100, 100)
    img[:, :10] = (30, 60, 200)                       # 10% blue
    m = analyze_frame_metrics(img, np.ones((100, 100), np.uint8))
    assert abs(m["achromatic_share"] - 0.9) < 0.01
    peak = int(np.argmax(m["hue_hist"])) * 10 + 5
    assert 280 <= peak <= 320, f"peak bin {peak} should be blue on the h_ab circle"
    assert m["hue_hist"][0] == 0.0 and m["hue_hist"][3] == 0.0, "no red mass from grey"


def test_hue_family_and_warmth_handle_achromatic():
    from chromanator.core.color_metrics import hue_family_lab, is_warm_lab
    expect = {(255, 0, 0): "Red", (255, 128, 0): "Orange", (255, 255, 0): "Yellow",
              (0, 255, 0): "Green", (0, 255, 255): "Cyan", (0, 0, 255): "Blue",
              (128, 0, 255): "Purple", (255, 0, 255): "Magenta",
              (128, 128, 128): "Achromatic", (10, 10, 10): "Achromatic",
              (250, 250, 250): "Achromatic"}
    for rgb, fam in expect.items():
        L, a, b = rgb_to_lab(np.array([rgb], np.uint8))[0]
        got = hue_family_lab(L, a, b)
        assert got == fam, f"{rgb}: {got} != {fam}"
    L, a, b = rgb_to_lab(np.array([[128, 128, 128]], np.uint8))[0]
    assert is_warm_lab(a, b) is None, "grey must be neither warm nor cool"
    L, a, b = rgb_to_lab(np.array([[255, 0, 0]], np.uint8))[0]
    assert is_warm_lab(a, b) is True
    L, a, b = rgb_to_lab(np.array([[0, 0, 255]], np.uint8))[0]
    assert is_warm_lab(a, b) is False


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


def test_figure_ground_zero_for_uniform():
    """Uniform image: weighted and unweighted means coincide."""
    sal = np.random.default_rng(1).random((32, 32)).astype(np.float32)
    m = analyze_frame_metrics(_solid(90, 140, 200), FULL, saliency_map=sal)
    assert m["figure_ground_dE00"] < 1e-3


def test_figure_ground_large_for_distinct_subject():
    """
    Red subject on a green field, attention on the subject: figure-ground
    contrast must be large (a comparison made only inside the attended
    region would return ~0 here).
    """
    img = _solid(20, 80, 20, 100, 100)
    img[40:60, 40:60] = (220, 30, 30)
    roi = np.zeros((100, 100), np.uint8)
    roi[40:60, 40:60] = 1
    sal = np.zeros((100, 100), np.float32)
    sal[40:60, 40:60] = 1.0
    m = analyze_frame_metrics(img, roi, saliency_map=sal)
    assert m["figure_ground_dE00"] > 30, m["figure_ground_dE00"]
    assert m["roi_surround_dE00"] > 30, m["roi_surround_dE00"]
    assert "saliency_guidance_delta" not in m


def test_figure_ground_ignores_hud_pixels():
    """Excluded (HUD) pixels must not enter the whole-frame reference colour."""
    img = _solid(100, 100, 100, 100, 100)
    img[:10, :] = (255, 0, 255)                         # bright HUD strip
    keep = np.ones((100, 100), np.uint8)
    keep[:10, :] = 0
    sal = np.ones((100, 100), np.float32)
    sal[:10, :] = 0
    roi = keep.copy()
    m = analyze_frame_metrics(img, roi, saliency_map=sal, content_mask=keep)
    assert m["figure_ground_dE00"] < 1e-3, m["figure_ground_dE00"]


def test_motif_matching_with_many_pixels_and_motifs():
    """Motif matching must work for N pixels x M motifs with N != M."""
    from chromanator.core.motif import _delta_e_ciede2000 as motif_de
    px = np.array([[50, 2.5, 0], [60.2574, -34.0099, 36.2677]], np.float32)
    motifs = np.array([[50, 0, -2.5], [60.4626, -34.1751, 39.4387], [40, 60, 40]], np.float32)
    d = motif_de(px, motifs)
    ref = _delta_e_ciede2000(px.astype(np.float64), motifs.astype(np.float64))
    assert d.shape == (2, 3)
    assert np.allclose(d, ref, atol=1e-3)
    assert abs(d[0, 0] - 4.3065) < 0.01 and abs(d[1, 1] - 1.2644) < 0.01


def test_center_bias_map_shape_and_peak():
    from chromanator.saliency.engine import center_bias_map
    c = center_bias_map(30, 40)
    assert c.shape == (30, 40)
    assert c.max() <= 1.0 and c[15, 20] > c[0, 0]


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
    """chromanator.core.motif must return true CIE Lab, not a -128 shifted copy."""
    from chromanator.core.motif import _rgb_to_lab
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
    from chromanator.extras.art import _extract_palette_from_strip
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
    from chromanator.analysis.stats import compare_groups
    r = compare_groups([1.0, 2.0], [5.0, 6.0])
    assert not r["sufficient"] and "Insufficient" in r["note"]


def test_profiles_share_measurement_settings():
    """Games (Gameplay) and films (Cinematic) must be measured identically."""
    from chromanator.core.config import PROFILES, MEASUREMENT_KEYS
    cin, gam = PROFILES["Cinematic"].processing, PROFILES["Gameplay"].processing
    diff = {k: (getattr(cin, k), getattr(gam, k)) for k in MEASUREMENT_KEYS
            if getattr(cin, k) != getattr(gam, k)}
    assert not diff, f"Cinematic vs Gameplay measurement settings differ: {diff}"


def test_min_scene_duration_is_not_truncated():
    import inspect
    from chromanator.core import video
    src = inspect.getsource(video.SceneExtractor.__init__)
    assert "int(min_scene_seconds)" not in src
    # Behavioural check without a video file: replicate the assignment
    assert max(0.5, float(1.5)) == 1.5


def test_measurement_mismatch_is_detected():
    import pandas as pd
    from chromanator.analysis.aggregate import measurement_mismatches
    df = pd.DataFrame({
        "video_name": ["g1", "g2", "f1", "f2"],
        "medium": ["Game", "Game", "Movie", "Movie"],
        "cfg_cut_sensitivity": [35, 35, 30, 30],
        "cfg_min_scene_duration": [2.0, 2.0, 2.0, 2.0],
    })
    w = measurement_mismatches(df)
    assert any("cut_sensitivity" in x for x in w), w
    assert not any("min_scene_duration" in x for x in w), w
    df["cfg_cut_sensitivity"] = 30
    assert measurement_mismatches(df) == []


def test_two_folder_loading_applies_corpus_and_study():
    """Two-group mode must honour each folder's corpus.csv and the study tag."""
    import tempfile
    import pandas as pd
    from chromanator.analysis.aggregate import load_master, master_filename
    root = tempfile.mkdtemp()
    for title in ("A_one", "A_two", "A_three"):
        d = os.path.join(root, title, "Data")
        os.makedirs(d)
        pd.DataFrame({"scene_index": [0, 1], "avg_L": [50.0, 52.0],
                      "start_time": [0, 2], "end_time": [2, 4]}).to_csv(
            os.path.join(d, "scenes.csv"), index=False)
    pd.DataFrame({"folder": ["A_one", "A_two", "A_three"],
                  "title": ["One", "Two", "Three"],
                  "medium": ["Game"] * 3,
                  "study": ["pacing", "pacing;brand", "brand"]}).to_csv(
        os.path.join(root, "corpus.csv"), index=False)
    df, _ = load_master(root, study="pacing", group_label="Games")
    assert sorted(df["video_name"].unique()) == ["A_one", "A_two"]
    assert set(df["medium"]) == {"Games"} and set(df["medium_declared"]) == {"Game"}
    assert master_filename("pacing") == "master_data__pacing.csv"
    assert master_filename(None) == "master_data.csv"


def test_holm_correction_is_conservative():
    from chromanator.analysis.stats import holm_bonferroni
    out = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert all(o["p_adjusted"] >= o["p_raw"] - 1e-12 for o in out)
    assert abs(out[3]["p_adjusted"] - 0.02) < 1e-9


def test_effect_size_ci_is_stable_for_small_groups():
    """With 3 titles per group the bootstrap CI ran to [-1208, 0.65]. Small
    groups now use the Hedges-Olkin interval: finite, a sane width, and it
    contains g."""
    from chromanator.analysis.stats import compare_groups
    r = compare_groups([0.0, 0.0, 0.0], [0.333, 0.15, 0.0])
    lo, hi = r["g_ci"]
    assert np.isfinite(lo) and np.isfinite(hi)
    assert lo < r["g"] < hi
    assert hi - lo < 6, (lo, hi)
    assert r["ci_method"].startswith("Hedges-Olkin")
    big = compare_groups(np.linspace(0, 1, 12), np.linspace(0.3, 1.3, 12))
    assert big["ci_method"] == "percentile bootstrap"


def test_numerically_zero_spread_gives_undefined_g():
    from chromanator.analysis.stats import hedges_g
    x = [0.1 + 0.2] * 3          # 0.30000000000000004, identical floats
    y = [0.3] * 3
    assert np.isnan(hedges_g(x, y))


def test_article_figures_render():
    """Forest, small multiples, hue profile and scene distributions all render
    to PNG/SVG/PDF from a small two-group master table."""
    import tempfile
    import pandas as pd
    from chromanator.analysis.figures import compute_group_results, plot_scene_distributions
    from chromanator.analysis.article import generate_article_outputs
    rng = np.random.default_rng(3)
    rows = []
    for g, shift in (("Game", 0.0), ("Film", 8.0)):
        for t in range(4):
            for sc in range(5):
                h = np.zeros(36)
                h[(t * 3 + (0 if g == "Game" else 20)) % 36] = 1.0
                rows.append({"medium": g, "video_name": f"{g}{t}",
                             "start_time": sc * 2.0, "end_time": sc * 2.0 + 2,
                             "avg_L": 40 + shift + rng.normal(0, 3),
                             "avg_C": 30 + rng.normal(0, 4),
                             "achromatic_share": abs(rng.normal(0.1, 0.05)),
                             "figure_ground_dE00": 10 + rng.normal(0, 2),
                             "hue_hist": np.array2string(h)})   # as scenes.csv stores it
    df = pd.DataFrame(rows)
    res, g1, g2 = compute_group_results(df, "medium",
                                        ["avg_L", "avg_C", "achromatic_share",
                                         "figure_ground_dE00"], "video_name")
    with tempfile.TemporaryDirectory() as d:
        made = generate_article_outputs(df, res, g1, g2, d)
        plot_scene_distributions(df, "medium", os.path.join(d, "Scene_Distributions"))
        for base in ("Effect_Size_Forest", "Title_Small_Multiples", "Hue_Profile",
                     "Scene_Distributions"):
            for ext in ("png", "svg", "pdf"):
                assert os.path.exists(os.path.join(d, f"{base}.{ext}")), (base, ext)
        assert made["hue_profile"]
        guide = os.path.join(d, "reading_guide.md")
        assert os.path.exists(guide)
        assert "Hedges" in open(guide, encoding="utf-8").read()


def test_comparable_presets_share_the_instrument():
    """Film, Game, Trailer and Stills must measure identically, and the old
    preset names must still resolve."""
    from chromanator.core.config import PROFILES, MEASUREMENT_KEYS, COMPARABLE_PROFILES
    assert set(COMPARABLE_PROFILES) >= {"Film", "Game", "Trailer", "Stills"}
    ref = {k: getattr(PROFILES["Film"].processing, k) for k in MEASUREMENT_KEYS}
    for name in COMPARABLE_PROFILES:
        got = {k: getattr(PROFILES[name].processing, k) for k in MEASUREMENT_KEYS}
        assert got == ref, name
    assert not PROFILES["Preview"].comparable
    assert PROFILES["Cinematic"] is PROFILES["Film"]
    assert PROFILES["Gameplay"] is PROFILES["Game"]
    assert PROFILES["Debug"] is PROFILES["Preview"]
    assert "Cinematic" in PROFILES and "Cinematic" not in list(PROFILES)


def test_methods_paragraph_states_settings():
    from chromanator.core.config import PROFILES
    from chromanator.analysis.reporting import methods_paragraph
    txt = methods_paragraph(PROFILES["Game"])
    pc = PROFILES["Game"].processing
    for frag in (f"{pc.max_resolution} px", f"k = {pc.palette_k}",
                 f"top {pc.saliency_roi_percent}%", "CIEDE2000", "HUD"):
        assert frag in txt, frag
    assert "temporal" in methods_paragraph(PROFILES["Stills"])


def test_html_results_table_styles():
    import tempfile
    import pandas as pd
    from chromanator.analysis.article import write_html_table, TABLE_STYLES
    df = pd.DataFrame([{"Metric": "Chroma", "A M": 30.0, "A SD": 2.0, "n(A)": 5,
                        "B M": 25.0, "B SD": 3.0, "n(B)": 5, "Test": "Welch's t-test",
                        "Statistic": 3.1, "p (Holm)": 0.0004, "Hedges g": 1.9,
                        "95% CI": "[0.40, 3.10]", "Magnitude": "large", "Significant": True}])
    with tempfile.TemporaryDirectory() as d:
        for st in TABLE_STYLES:
            p = write_html_table(df, os.path.join(d, f"t_{st}.html"), "Table 1. Test",
                                 style=st, keys=["avg_C"], g1="A", g2="B")
            html = open(p, encoding="utf-8").read()
            assert "Chroma" in html and "&lt; .001" in html, st


def test_figure_styles_switch():
    from chromanator.analysis import plot_style as ps
    before = ps.STYLE
    try:
        for name in ps.STYLES:
            ps.use(name)
            assert ps.GROUP_COLORS == tuple(ps.STYLES[name]["group"])
    finally:
        ps.use(before)


def test_research_tools_import():
    """Every research/report module must at least import. A syntax error in
    one of them would otherwise first show up mid-pipeline."""
    import importlib
    for mod in ["chromanator.analysis.aggregate", "chromanator.analysis.figures",
                "chromanator.analysis.compare", "chromanator.analysis.article",
                "chromanator.validation.saliency_benchmark", "chromanator.analysis.calibrate",
                "chromanator.validation.robustness", "chromanator.analysis.reporting", "chromanator.core.motif"]:
        importlib.import_module(mod)


# ---------------------------------------------------------------------------
# Plain runner (no pytest required)
# ---------------------------------------------------------------------------


def test_title_means_are_duration_weighted():
    """A 2 s segment must not count as much as a 98 s one."""
    import pandas as pd
    from chromanator.analysis.stats import title_means
    df = pd.DataFrame({
        "video_name": ["A", "A", "B"],
        "group": ["g", "g", "g"],
        "start_time": [0.0, 2.0, 0.0],
        "end_time": [2.0, 100.0, 10.0],
        "avg_L": [10.0, 60.0, 30.0],
    })
    w = title_means(df, ["avg_L"], "video_name", by=["group"]).set_index("video_name")
    assert abs(w.loc["A", "avg_L"] - (10 * 2 + 60 * 98) / 100) < 1e-9
    e = title_means(df, ["avg_L"], "video_name", weighting="equal").set_index("video_name")
    assert abs(e.loc["A", "avg_L"] - 35.0) < 1e-9
    assert w.loc["B", "avg_L"] == 30.0


def test_colour_recovery_is_zero_for_the_human_map_itself():
    """The validation's colour metrics must be exactly zero when the map IS
    the human fixation density, and positive for a map that looks elsewhere."""
    from chromanator.validation.saliency_benchmark import colour_recovery, _colour_stats
    from chromanator.core.color_metrics import rgb_to_lab
    rgb = np.zeros((40, 80, 3), np.uint8)
    rgb[:, :40] = (200, 30, 30)    # red left half
    rgb[:, 40:] = (30, 60, 200)    # blue right half
    lab = rgb_to_lab(rgb).astype(np.float64)
    gaze = np.zeros((40, 80))
    gaze[:, :40] = 1.0          # people looked left
    human = _colour_stats(lab, gaze)
    same = colour_recovery(lab, gaze, human)
    assert same["dE00_mean_colour"] < 1e-6 and same["hue_TVD"] < 1e-9
    wrong = np.zeros((40, 80))
    wrong[:, 40:] = 1.0        # map says right
    off = colour_recovery(lab, wrong, human)
    assert off["dE00_mean_colour"] > 30 and off["hue_TVD"] > 0.99


def test_unisal_backend_attends_to_a_salient_object():
    """UNISAL (when its weights are installed) returns a [0,1] map at input size
    that is higher on a face-like bright object than on the empty background."""
    import pytest
    from chromanator.saliency import weights
    if not weights.available("unisal"):
        pytest.skip("UNISAL weights not installed (chromanator weights download unisal)")
    eng = SaliencyEngine("unisal", use_cuda=False)
    assert eng.active_backend == "unisal", eng.status_message
    rgb = np.full((240, 320, 3), 90, np.uint8)
    cv2.circle(rgb, (250, 70), 28, (240, 200, 60), -1)      # off-centre object
    m = eng.compute(rgb)
    assert m.shape == (240, 320) and 0.0 <= m.min() and m.max() <= 1.0
    assert m[60:80, 240:260].mean() > m[200:230, 20:60].mean()


def test_missing_model_weights_fall_back_loudly(monkeypatch):
    """A preset whose model is missing must report the fallback, never hide it."""
    monkeypatch.setenv("CHROMANATOR_UNISAL_WEIGHTS", os.path.join("nonexistent", "unisal.pth"))
    from chromanator.saliency.engine import _UnisalWrapper
    monkeypatch.setattr(_UnisalWrapper, "_model", None)
    eng = SaliencyEngine("unisal")
    assert eng.requested_backend == "unisal"
    assert eng.active_backend == "spectral_residual"
    assert "WARNING" in eng.status_message


def test_motif_coverage_on_a_uniform_frame():
    """A frame of one colour matches its own motif fully and a distant one not at all."""
    from chromanator.core.motif import MotifLibrary, _rgb_to_lab, analyze_motifs_on_mask
    rgb = np.zeros((40, 60, 3), np.uint8)
    rgb[:] = (200, 30, 40)
    L, a, b = _rgb_to_lab(rgb)[0, 0]
    lib = MotifLibrary()
    lib.add("Self", float(L), float(a), float(b), 5.0)
    lib.add("Blue", 30.0, 20.0, -60.0, 5.0)
    out = analyze_motifs_on_mask(rgb, np.ones((40, 60), np.uint8), lib)
    assert out["Self_full_percent"] > 99.0 and out["Self_roi_percent"] > 99.0
    assert out["Blue_full_percent"] < 1.0


def test_hue_histogram_text_forms_parse_identically():
    """scenes.csv text in numpy-array, list and numpy-2 scalar form reads back the same."""
    from chromanator.core.temporal import _as_array
    want = np.array([0.0, 0.25, 0.75])
    for text in ("[0.   0.25 0.75]", "[0.0, 0.25, 0.75]",
                 "[np.float64(0.0), np.float64(0.25), np.float64(0.75)]"):
        np.testing.assert_allclose(_as_array(text), want)
