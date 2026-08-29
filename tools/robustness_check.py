"""Saliency backend robustness analysis.

For a sample of images (or video keyframes), computes the core Chromanator
metrics under BOTH saliency backends (u2net and spectral_residual) and reports
their agreement (Pearson r, Spearman rho, mean absolute difference).

Purpose for the thesis: demonstrates how sensitive your conclusions are to the
choice of attention model. High agreement means the aesthetic findings are not
an artifact of one particular saliency algorithm.

Usage:
    python tools/robustness_check.py -i "path/to/frames_dir" [-n 50] [-o report.csv]
    (the directory may contain .png/.jpg images, e.g. exported keyframes from
     outputs/<Video>/Visuals_Aesthetic)
"""
# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if _os.path.basename(_os.path.dirname(_os.path.abspath(__file__))) == 'tools' else _os.path.dirname(_os.path.abspath(__file__)))
import core._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import os
import sys
import glob
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import pandas as pd
from scipy import stats as sps

from core.saliency import SaliencyEngine, u2net_weights_available
from core.color_metrics import analyze_frame_metrics

METRICS = ["avg_L", "avg_C", "chromatic_diversity", "chroma_entropy",
           "saliency_guidance_delta"]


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


def analyze_with(engine, rgb, roi_percent=25):
    sal = engine.compute(rgb)
    thr = np.percentile(sal, 100 - roi_percent)
    roi = (sal >= thr).astype(np.uint8)
    m = analyze_frame_metrics(rgb, roi, saliency_map=sal)
    return {k: m[k] for k in METRICS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", "-i", required=True, help="Directory of images/keyframes")
    ap.add_argument("--limit", "-n", type=int, default=50)
    ap.add_argument("--output", "-o", default="robustness_report.csv")
    ap.add_argument("--max-side", type=int, default=720)
    args = ap.parse_args()

    if not u2net_weights_available():
        print("ERROR: U2Net weights not found — run: python tools/get_u2net.py")
        return 1

    files = collect_images(args.input, args.limit)
    if len(files) < 5:
        print(f"Need at least 5 images, found {len(files)} in {args.input}")
        return 1

    print(f"Comparing backends on {len(files)} images...")
    eng_a = SaliencyEngine("u2net", use_cuda=True)
    eng_b = SaliencyEngine("spectral_residual")
    if eng_a.active_backend != "u2net":
        print(f"ERROR: U2Net failed to initialize: {eng_a.status_message}")
        return 1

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
        ma = analyze_with(eng_a, rgb)
        mb = analyze_with(eng_b, rgb)
        row = {"file": os.path.basename(f)}
        for k in METRICS:
            row[f"{k}__u2net"] = ma[k]
            row[f"{k}__spectral"] = mb[k]
        rows.append(row)
        print(f"  [{i+1}/{len(files)}] {os.path.basename(f)}")

    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")

    print("\n=== BACKEND AGREEMENT (u2net vs spectral_residual) ===")
    print(f"{'metric':28s} {'pearson_r':>10s} {'spearman':>10s} {'mean|diff|':>11s}")
    summary = []
    for k in METRICS:
        a = df[f"{k}__u2net"].astype(float)
        b = df[f"{k}__spectral"].astype(float)
        ok = a.notna() & b.notna()
        r, _ = sps.pearsonr(a[ok], b[ok])
        rho, _ = sps.spearmanr(a[ok], b[ok])
        mad = float(np.abs(a[ok] - b[ok]).mean())
        summary.append({"metric": k, "pearson_r": r, "spearman_rho": rho, "mean_abs_diff": mad})
        print(f"{k:28s} {r:10.3f} {rho:10.3f} {mad:11.3f}")

    base, ext = os.path.splitext(args.output)
    pd.DataFrame(summary).to_csv(base + "_summary" + ext, index=False, encoding="utf-8-sig")
    print(f"\nPer-image data: {args.output}")
    print(f"Summary:        {base + '_summary' + ext}")
    print("\nInterpretation: r >= 0.8 -> conclusions robust to backend choice;")
    print("r < 0.5 -> metric is sensitive to the attention model, report both.")
    return 0


if __name__ == "__main__":
    from core.utils import enable_utf8_console
    enable_utf8_console()
    raise SystemExit(main())
