"""Robustness of colour metrics to the choice of attention weighting.

For a sample of images (e.g. exported keyframes), computes the core metrics
under several weightings and reports, for each metric, how closely every
weighting agrees with the reference (the first one): Pearson r, Spearman rho
and mean absolute difference.

Weightings: any saliency backend (unisal, u2net, spectral_residual,
fine_grained), ``centre`` (content-free centre prior) and ``uniform`` (no
attention weighting at all). If a games-vs-films difference holds under
``uniform`` as well as under ``unisal``, it does not depend on the attention
model.

Usage:
    chromanator robustness -i "path/to/frames_dir" [-n 50] [-o report.csv]
        [-b unisal,u2net,centre,uniform]
"""
# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import chromanator._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import os
import glob
import argparse


import numpy as np
import cv2
import pandas as pd
from scipy import stats as sps

from chromanator.saliency.engine import SaliencyEngine, center_bias_map
from chromanator.core.color_metrics import analyze_frame_metrics

METRICS = ["avg_L", "avg_C", "chromatic_diversity", "chroma_entropy",
           "achromatic_share", "figure_ground_dE00"]


def collect_images(input_dir, limit):
    exts = ("*.png", "*.jpg", "*.jpeg")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(input_dir, "**", e), recursive=True))
    files = sorted(set(files))
    if len(files) > limit:
        idx = np.linspace(0, len(files) - 1, limit, dtype=int)
        files = [files[i] for i in idx]
    return files


class _FixedMap:
    """Content-free weightings, with the SaliencyEngine interface."""
    def __init__(self, kind):
        self.kind = self.active_backend = kind
        self.status_message = f"{kind} weighting"

    def compute(self, rgb):
        h, w = rgb.shape[:2]
        if self.kind == "centre":
            return center_bias_map(h, w)
        return np.ones((h, w), np.float32)


def make_weighting(name, use_cuda=True):
    if name in ("centre", "uniform"):
        return _FixedMap(name)
    return SaliencyEngine(name, use_cuda=use_cuda)


def analyze_with(engine, rgb, roi_percent=25):
    sal = engine.compute(rgb)
    thr = np.percentile(sal, 100 - roi_percent)
    roi = (sal >= thr).astype(np.uint8)
    m = analyze_frame_metrics(rgb, roi, saliency_map=sal)
    return {k: m[k] for k in METRICS}


def main():
    ap = argparse.ArgumentParser(description="Agreement of colour metrics across weightings.")
    ap.add_argument("--input", "-i", required=True, help="Directory of images/keyframes")
    ap.add_argument("--limit", "-n", type=int, default=50)
    ap.add_argument("--output", "-o", default="robustness_report.csv")
    ap.add_argument("--max-side", type=int, default=720)
    ap.add_argument("--backends", "-b", default="unisal,u2net,centre,uniform",
                    help="Comma-separated weightings; the first is the reference")
    args = ap.parse_args()

    names = [b.strip() for b in args.backends.split(",") if b.strip()]
    engines = {}
    for n in names:
        e = make_weighting(n)
        if e.active_backend != n:
            print(f"  ! skipping '{n}': {e.status_message}")
            continue
        engines[n] = e
    if len(engines) < 2:
        print("Need at least two usable weightings.")
        return 1
    ref = next(iter(engines))

    files = collect_images(args.input, args.limit)
    if len(files) < 5:
        print(f"Need at least 5 images, found {len(files)} in {args.input}")
        return 1

    print(f"Comparing {list(engines)} on {len(files)} images (reference: {ref})...")
    rows = []
    for i, f in enumerate(files):
        bgr = cv2.imread(f)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if min(h, w) > args.max_side:
            s = args.max_side / min(h, w)
            rgb = cv2.resize(rgb, (0, 0), fx=s, fy=s)
        row = {"file": os.path.basename(f)}
        for n, e in engines.items():
            for k, v in analyze_with(e, rgb).items():
                row[f"{k}__{n}"] = v
        rows.append(row)
        print(f"  [{i+1}/{len(files)}] {os.path.basename(f)}")

    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")

    summary = []
    print(f"\n=== AGREEMENT WITH {ref.upper()} ===")
    print(f"{'metric':24s} {'weighting':18s} {'pearson_r':>10s} {'spearman':>10s} {'mean|diff|':>11s}")
    for k in METRICS:
        a = df[f"{k}__{ref}"].astype(float)
        for n in list(engines)[1:]:
            b = df[f"{k}__{n}"].astype(float)
            ok = a.notna() & b.notna()
            if ok.sum() < 3 or a[ok].std() == 0 or b[ok].std() == 0:
                r = rho = np.nan
            else:
                r, _ = sps.pearsonr(a[ok], b[ok])
                rho, _ = sps.spearmanr(a[ok], b[ok])
            mad = float(np.abs(a[ok] - b[ok]).mean()) if ok.any() else np.nan
            summary.append({"metric": k, "reference": ref, "weighting": n,
                            "pearson_r": r, "spearman_rho": rho, "mean_abs_diff": mad})
            print(f"{k:24s} {n:18s} {r:10.3f} {rho:10.3f} {mad:11.3f}")

    base, ext = os.path.splitext(args.output)
    pd.DataFrame(summary).to_csv(base + "_summary" + ext, index=False, encoding="utf-8-sig")
    print(f"\nPer-image data: {args.output}")
    print(f"Summary:        {base + '_summary' + ext}")
    print("\nInterpretation: r >= 0.8 -> the metric barely depends on the weighting;")
    print("r < 0.5 -> it is sensitive to the attention model: report both.")
    return 0


if __name__ == "__main__":
    from chromanator.core.utils import enable_utf8_console
    enable_utf8_console()
    raise SystemExit(main())
