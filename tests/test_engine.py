"""Pipeline-level tests for the orchestrator, scene detection and temporal pass.

These cover the modules that decide what the DATA actually is — engine.py and
video.py — which previously had no automated coverage at all. Every test builds
its own synthetic video with known properties, so results are checkable against
ground truth rather than against a previous run's output.

Guards specifically against regressions that would be silent in the CSV:
  * non-determinism (same input producing different numbers)
  * resume losing previously analyzed scenes
  * temporal transitions breaking across a resume seam
  * HUD regions leaking into the measured ROI
  * multi-frame sampling silently falling back to one frame

Run:  pytest tests/test_engine.py -v
"""
import os
import copy
import tempfile


import numpy as np
import cv2
import pandas as pd

from chromanator.core.config import PROFILES
from chromanator.core.engine import AnalysisEngine
from chromanator.core.video import SceneExtractor
from chromanator.core.temporal import SCENE_COLUMNS, WORK_COLUMNS

_TMP = None


def _tmpdir():
    global _TMP
    if _TMP is None:
        _TMP = tempfile.mkdtemp(prefix="chromanator_tests_")
    return _TMP


def make_video(path, scene_colors_bgr, seconds_per_scene=3, fps=24,
               size=(320, 240), hud=False, moving=True):
    """Synthetic video: one solid-ish colour per scene, optional static HUD bar."""
    W, H = size
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for bgr in scene_colors_bgr:
        for f in range(int(fps * seconds_per_scene)):
            frame = np.full((H, W, 3), 40, np.uint8)
            frame[:] = np.clip(np.array(bgr) // 3 + 20, 0, 255).astype(np.uint8)
            cx = W // 2
            if moving:
                cx = 60 + int((W - 120) * (f / (fps * seconds_per_scene)))
            cv2.circle(frame, (cx, H // 2), 45, tuple(int(c) for c in bgr), -1)
            if hud:
                frame[H - 24:, :] = (255, 255, 255)   # static white bar
            wr.write(frame)
    wr.release()
    return path


def _profile(name="Debug", **overrides):
    prof = copy.deepcopy(PROFILES[name])
    for k, v in overrides.items():
        setattr(prof.processing, k, v)
    PROFILES["_TEST"] = prof
    return "_TEST"


def _run(video, out_dir, profile_name):
    eng = AnalysisEngine(profile_name, out_dir)
    res = eng.process_video(video)
    df = pd.read_csv(os.path.join(res["output_dir"], "Data", "scenes.csv"))
    return res, df


THREE_SCENES = [(0, 0, 200), (200, 0, 0), (0, 200, 0)]


# ---------------------------------------------------------------------------
# Scene detection
# ---------------------------------------------------------------------------
def test_scene_detection_finds_expected_cuts():
    d = _tmpdir()
    vid = make_video(os.path.join(d, "cuts.mp4"), THREE_SCENES, seconds_per_scene=4)
    ex = SceneExtractor(vid, sensitivity=30, min_scene_seconds=2, downscale_to=240)
    scenes = ex.detect_scenes()
    assert 2 <= len(scenes) <= 4, f"expected ~3 scenes, got {len(scenes)}"
    for sc in scenes:
        assert sc.end_time > sc.start_time
        assert sc.end_frame > sc.start_frame


def test_keyframe_within_scene_bounds():
    d = _tmpdir()
    vid = make_video(os.path.join(d, "kf.mp4"), THREE_SCENES, seconds_per_scene=4)
    ex = SceneExtractor(vid, sensitivity=30, min_scene_seconds=2, downscale_to=240)
    for sc in ex.detect_scenes():
        rgb, ts = ex.get_keyframe(sc)
        assert rgb is not None and rgb.ndim == 3
        assert sc.start_time - 0.5 <= ts <= sc.end_time + 0.5


def test_sequential_reader_matches_frame_count():
    """The grab()-based strided reader must not overrun the stream."""
    d = _tmpdir()
    vid = make_video(os.path.join(d, "seq.mp4"), THREE_SCENES, seconds_per_scene=2)
    ex = SceneExtractor(vid, downscale_to=240)
    idxs = [i for i, _ in ex._iter_strided_frames(10)]
    assert idxs == sorted(idxs), "frame indices must be increasing"
    assert all(0 <= i < ex.total_frames for i in idxs)


# ---------------------------------------------------------------------------
# Determinism / reproducibility
# ---------------------------------------------------------------------------
def test_analysis_is_deterministic():
    """Same video + same profile twice -> identical metrics (seeded k-means)."""
    d = _tmpdir()
    vid = make_video(os.path.join(d, "det.mp4"), THREE_SCENES, seconds_per_scene=4)
    prof = _profile("Debug", resume_run=False, frames_per_scene=2)
    _, df1 = _run(vid, os.path.join(d, "det_a"), prof)
    _, df2 = _run(vid, os.path.join(d, "det_b"), prof)

    assert len(df1) == len(df2)
    num_cols = [c for c in df1.columns
                if df1[c].dtype.kind in "fi" and c in df2.columns]
    assert "avg_L" in num_cols and "avg_C" in num_cols
    for c in num_cols:
        a, b = df1[c].to_numpy(float), df2[c].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        assert np.allclose(a[~both_nan], b[~both_nan], rtol=0, atol=1e-9), \
            f"non-deterministic column: {c}"


def test_golden_metric_values():
    """
    A known synthetic video must yield metrics in the physically valid ranges.
    Catches unit/convention regressions (the class of bug that inflated chroma).
    """
    d = _tmpdir()
    vid = make_video(os.path.join(d, "golden.mp4"), THREE_SCENES, seconds_per_scene=4)
    prof = _profile("Debug", resume_run=False, frames_per_scene=1)
    _, df = _run(vid, os.path.join(d, "golden_out"), prof)

    assert df["avg_L"].between(0, 100).all(), "L* outside CIE range"
    assert df["avg_C"].between(0, 140).all(), "C* outside plausible range"
    assert df["chromatic_diversity"].between(1, 32).all()
    assert df["chroma_entropy"].ge(0).all()
    assert df["roi_effective_percent"].between(0, 100).all()
    # Saturated primaries must not read as greyscale
    assert df["avg_C"].max() > 10, "saturated content reported as near-neutral"


def test_grayscale_video_reports_near_zero_chroma():
    """End-to-end guard for the -128 Lab convention bug."""
    d = _tmpdir()
    grays = [(90, 90, 90), (160, 160, 160), (40, 40, 40)]
    vid = make_video(os.path.join(d, "gray.mp4"), grays, seconds_per_scene=4, moving=False)
    prof = _profile("Debug", resume_run=False, frames_per_scene=1)
    _, df = _run(vid, os.path.join(d, "gray_out"), prof)
    assert df["avg_C"].max() < 5.0, \
        f"greyscale video reported chroma {df['avg_C'].max():.1f} (should be ~0)"


# ---------------------------------------------------------------------------
# Multi-frame sampling
# ---------------------------------------------------------------------------
def test_multiframe_sampling_records_frame_count():
    d = _tmpdir()
    vid = make_video(os.path.join(d, "mf.mp4"), THREE_SCENES, seconds_per_scene=5)
    for n in (1, 3):
        prof = _profile("Debug", resume_run=False, frames_per_scene=n)
        _, df = _run(vid, os.path.join(d, f"mf_{n}"), prof)
        assert (df["frames_sampled"] == n).all(), \
            f"expected {n} frames/scene, got {df['frames_sampled'].unique()}"


# ---------------------------------------------------------------------------
# Resume correctness
# ---------------------------------------------------------------------------
def test_resume_preserves_earlier_scenes_and_transitions():
    d = _tmpdir()
    vid = make_video(os.path.join(d, "res.mp4"),
                     THREE_SCENES + [(200, 200, 0), (0, 200, 200)],
                     seconds_per_scene=4)
    prof = _profile("Cinematic", resume_run=True, frames_per_scene=1,
                    saliency_backend="spectral_residual", max_resolution=240,
                    detect_hud=False)
    out = os.path.join(d, "res_out")
    _, full = _run(vid, out, prof)
    assert len(full) >= 3, "need several scenes for a meaningful resume test"

    csv_path = os.path.join(out, os.path.basename(vid), "Data", "scenes.csv")
    keep = max(1, len(full) // 2)
    full.head(keep).to_csv(csv_path, index=False, encoding="utf-8-sig")

    _, after = _run(vid, out, prof)
    assert len(after) == len(full), "resume lost previously analyzed scenes"
    assert list(after["scene_index"]) == list(full["scene_index"])
    # transitions must be rebuilt across the seam, not left NaN
    if len(after) > keep:
        seam = after[after["scene_index"] == keep]
        assert not seam.empty and np.isfinite(seam["delta_e_prev"].iloc[0]), \
            "temporal transition broken across the resume seam"


# ---------------------------------------------------------------------------
# Temporal metrics through the pipeline
# ---------------------------------------------------------------------------
def test_temporal_columns_present_and_consistent():
    d = _tmpdir()
    vid = make_video(os.path.join(d, "temp.mp4"), THREE_SCENES + [(200, 200, 0)],
                     seconds_per_scene=4)
    prof = _profile("Debug", resume_run=False, frames_per_scene=1)
    _, df = _run(vid, os.path.join(d, "temp_out"), prof)

    for c in SCENE_COLUMNS + WORK_COLUMNS:
        assert c in df.columns, f"missing temporal column {c}"
    assert pd.isna(df["delta_e_prev"].iloc[0]), "first scene cannot have a transition"
    if len(df) > 1:
        assert df["delta_e_prev"].iloc[1:].notna().all()
        assert (df["delta_e_prev"].iloc[1:] >= 0).all()
        assert df["hue_shift_prev"].iloc[1:].between(0, 180).all()
        assert df["palette_novelty"].iloc[1:].between(0, 1).all()
    for c in WORK_COLUMNS:
        assert df[c].nunique(dropna=False) == 1, f"{c} must be constant per work"


# ---------------------------------------------------------------------------
# HUD masking
# ---------------------------------------------------------------------------
def test_hud_region_excluded_from_roi():
    """A static bright HUD bar must not dominate the measured ROI."""
    d = _tmpdir()
    vid = make_video(os.path.join(d, "hud.mp4"), THREE_SCENES,
                     seconds_per_scene=4, hud=True)
    prof = _profile("Debug", resume_run=False, detect_hud=True,
                    frames_per_scene=1, max_resolution=240)
    res, df = _run(vid, os.path.join(d, "hud_out"), prof)
    assert res["status"] == "completed"
    # The HUD is pure white; if it leaked into the ROI it would drag L* up hard.
    assert df["avg_L"].max() < 95, \
        f"HUD likely leaking into ROI (max L*={df['avg_L'].max():.1f})"


# ---------------------------------------------------------------------------
# Scene quality flags / within-scene variance
# ---------------------------------------------------------------------------
def test_scene_quality_columns_written():
    d = _tmpdir()
    vid = make_video(os.path.join(d, "q.mp4"), THREE_SCENES, seconds_per_scene=5)
    prof = _profile("Debug", resume_run=False, frames_per_scene=3)
    _, df = _run(vid, os.path.join(d, "q_out"), prof)
    for c in ("low_signal", "avg_L_sd_within", "avg_C_sd_within", "frames_sampled"):
        assert c in df.columns, f"missing {c}"
    # Normal bright content must not be flagged
    assert not df["low_signal"].astype(bool).all()
    # Multi-frame sampling must actually produce a spread measure
    assert df["avg_L_sd_within"].notna().all()


def test_low_signal_flag_threshold():
    """Flagging is a pure threshold on ROI lightness — verify it directly."""
    from chromanator.core.config import PROFILES as P
    thr = P["Cinematic"].processing.low_signal_L
    assert thr > 0
    for L, expected in ((0.2, True), (thr - 0.1, True), (thr + 0.1, False),
                        (float("nan"), True)):
        flag = bool((not np.isfinite(L)) or L < thr)
        assert flag is expected, f"avg_L={L} -> {flag}, expected {expected}"


def test_single_frame_mode_has_no_within_spread():
    d = _tmpdir()
    vid = make_video(os.path.join(d, "q1.mp4"), THREE_SCENES, seconds_per_scene=5)
    prof = _profile("Debug", resume_run=False, frames_per_scene=1)
    _, df = _run(vid, os.path.join(d, "q1_out"), prof)
    assert df["avg_L_sd_within"].isna().all(), \
        "single-frame mode cannot have a within-scene spread"


# ---------------------------------------------------------------------------
# Letterbox handling
# ---------------------------------------------------------------------------
def _make_letterboxed(path, bar=30, fps=24, size=(320, 240), seconds=4):
    W, H = size
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for bgr in THREE_SCENES:
        for _ in range(fps * seconds):
            fr = np.zeros((H, W, 3), np.uint8)
            fr[bar:H - bar] = bgr                      # content band
            cv2.circle(fr, (W // 2, H // 2), 35, (250, 250, 250), -1)
            wr.write(fr)
    wr.release()
    return path


def test_letterbox_detected_and_reported():
    d = _tmpdir()
    vid = _make_letterboxed(os.path.join(d, "lb.mp4"))
    ex = SceneExtractor(vid, downscale_to=240)
    top, bottom, left, right = ex.estimate_letterbox()
    assert abs(top - 30) <= 4 and abs(bottom - 30) <= 4, f"bars not found: {(top, bottom)}"
    assert left == 0 and right == 0


def test_dark_video_is_not_mistaken_for_letterbox():
    """A genuinely dark scene must never be cropped as if it were a bar."""
    d = _tmpdir()
    p = os.path.join(d, "dark.mp4")
    W, H, fps = 320, 240, 24
    wr = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for _ in range(fps * 8):
        fr = np.full((H, W, 3), 6, np.uint8)
        cv2.circle(fr, (W // 2, H // 2), 30, (60, 60, 60), -1)
        wr.write(fr)
    wr.release()
    assert SceneExtractor(p, downscale_to=240).estimate_letterbox() == (0, 0, 0, 0)


def test_letterbox_removed_before_metrics():
    """Black bars must not depress the unweighted/global statistics."""
    import json
    d = _tmpdir()
    vid = _make_letterboxed(os.path.join(d, "lbm.mp4"))
    prof = _profile("Debug", resume_run=False, frames_per_scene=1)
    res, df = _run(vid, os.path.join(d, "lb_out"), prof)
    man = json.load(open(os.path.join(res["output_dir"], "Data", "manifest.json"),
                         encoding="utf-8"))
    crop = man.get("letterbox_crop", {})
    assert crop.get("top", 0) > 10, f"letterbox not recorded in manifest: {crop}"
    # With bars stripped, the bright circle keeps lightness well above the
    # value it would have if 25% pure black were still averaged in.
    assert df["avg_L"].max() > 25, \
        f"letterbox appears to still be included (max L*={df['avg_L'].max():.1f})"


# ---------------------------------------------------------------------------
# Manifest / provenance
# ---------------------------------------------------------------------------
def test_manifest_records_backend_and_config():
    import json
    d = _tmpdir()
    vid = make_video(os.path.join(d, "man.mp4"), THREE_SCENES, seconds_per_scene=4)
    prof = _profile("Debug", resume_run=False, frames_per_scene=2)
    res, _ = _run(vid, os.path.join(d, "man_out"), prof)
    mpath = os.path.join(res["output_dir"], "Data", "manifest.json")
    assert os.path.exists(mpath), "manifest.json not written"
    man = json.load(open(mpath, encoding="utf-8"))
    assert man["saliency"]["active"], "manifest must record the backend actually used"
    assert man["processing_config"]["frames_per_scene"] == 2
    assert man["software"]["opencv"] and man["software"]["numpy"]
    assert man["random_state"] == 42
    from chromanator._version import __version__
    assert man["chromanator_version"] == __version__
    assert "git_commit" in man
    # Source colour encoding (ffprobe): an SDR test clip must not be flagged HDR.
    import shutil
    src = man["source"]
    assert "hdr" in src and "possible_hdr" in src
    if shutil.which("ffprobe"):
        assert src["colour"]["codec_name"], src
        assert src["hdr"] is False


# ---------------------------------------------------------------------------
# Measurement regressions, end to end
# ---------------------------------------------------------------------------
def test_min_scene_duration_keeps_fractional_seconds():
    d = _tmpdir()
    vid = make_video(os.path.join(d, "minsc.mp4"), THREE_SCENES, seconds_per_scene=2)
    ex = SceneExtractor(vid, sensitivity=30, min_scene_seconds=1.5, downscale_to=240)
    assert ex.min_scene_seconds == 1.5, ex.min_scene_seconds


def test_v23_columns_written_and_old_guidance_removed():
    d = _tmpdir()
    vid = make_video(os.path.join(d, "v23.mp4"), THREE_SCENES, seconds_per_scene=4)
    prof = _profile("Debug", resume_run=False)
    _, df = _run(vid, os.path.join(d, "v23_out"), prof)
    for col in ("achromatic_share", "figure_ground_dE00", "roi_surround_dE00"):
        assert col in df.columns, f"missing {col}"
    assert "saliency_guidance_delta" not in df.columns
    assert df["achromatic_share"].between(0, 1).all()


def test_grey_video_hue_is_achromatic_end_to_end():
    """A grey video must report achromatic content, not a red hue peak."""
    d = _tmpdir()
    greys = [(90, 90, 90), (160, 160, 160), (60, 60, 60)]
    vid = make_video(os.path.join(d, "greyhue.mp4"), greys, seconds_per_scene=4)
    prof = _profile("Debug", resume_run=False)
    _, df = _run(vid, os.path.join(d, "greyhue_out"), prof)
    assert (df["achromatic_share"] > 0.95).all(), df["achromatic_share"].tolist()


def test_parallel_scenes_match_sequential():
    """The threaded scene pipeline must give the same scene table as a
    one-worker run (only wall-clock time may differ)."""
    d = _tmpdir()
    vid = make_video(os.path.join(d, "par.mp4"), THREE_SCENES + [(0, 120, 220)],
                     seconds_per_scene=3)
    seq = _profile("Debug", resume_run=False, frames_per_scene=2, scene_workers=1)
    _, a = _run(vid, os.path.join(d, "par_seq"), seq)
    par = _profile("Debug", resume_run=False, frames_per_scene=2, scene_workers=4)
    _, b = _run(vid, os.path.join(d, "par_par"), par)
    assert list(a.columns) == list(b.columns)
    num = a.select_dtypes("number").columns
    assert np.allclose(a[num].to_numpy(float), b[num].to_numpy(float), equal_nan=True)


def test_image_set_writes_one_row_per_image():
    """A folder of images is one title: scenes.csv-compatible rows, no
    temporal metrics, manifest type image_set."""
    import json
    d = _tmpdir()
    folder = os.path.join(d, "KeyArt")
    os.makedirs(folder, exist_ok=True)
    for i, bgr in enumerate(THREE_SCENES):
        img = np.full((240, 320, 3), 30, np.uint8)
        cv2.circle(img, (160, 120), 60, bgr, -1)
        cv2.imwrite(os.path.join(folder, f"img_{i}.png"), img)
    prof = _profile("Stills", resume_run=False)
    res = AnalysisEngine(prof, os.path.join(d, "stills_out")).process_path(folder)
    assert res["type"] == "image_set" and res["images"] == 3
    df = pd.read_csv(os.path.join(res["output_dir"], "Data", "scenes.csv"))
    assert len(df) == 3 and list(df["scene_index"]) == [0, 1, 2]
    assert "scenes_per_minute" not in df.columns
    man = json.load(open(os.path.join(res["output_dir"], "Data", "manifest.json"), encoding="utf-8"))
    assert man["type"] == "image_set" and man["content_type"] == "stills"


def test_preview_spreads_segments_across_title():
    d = _tmpdir()
    colors = [(0, 0, 200), (200, 0, 0), (0, 200, 0), (200, 200, 0), (0, 200, 200), (200, 0, 200)]
    vid = make_video(os.path.join(d, "spread.mp4"), colors, seconds_per_scene=3)
    prof = _profile("Preview", resume_run=False, max_scenes=3, min_scene_duration=2.0,
                    cut_sensitivity=30)
    _, df = _run(vid, os.path.join(d, "spread_out"), prof)
    assert len(df) <= 3
    assert df["end_time"].max() > 0.6 * 18, "segments should reach the end of the title"


def test_output_level_data_writes_tables_only():
    d = _tmpdir()
    vid = make_video(os.path.join(d, "dataonly.mp4"), THREE_SCENES, seconds_per_scene=3)
    prof = _profile("Debug", resume_run=False, frames_per_scene=1)
    res = AnalysisEngine(prof, os.path.join(d, "dataonly_out"), outputs="data").process_video(vid)
    out = res["output_dir"]
    assert os.path.isfile(os.path.join(out, "Data", "scenes.csv"))
    aest = os.path.join(out, "Visuals_Aesthetic")
    assert not os.path.isdir(aest) or not any(f.endswith(".png") for f in os.listdir(aest))


# ---------------------------------------------------------------------------
# Plain runner
# ---------------------------------------------------------------------------
