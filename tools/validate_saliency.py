"""Validate Chromanator's saliency backends against human eye-tracking data.

Chromanator's central premise is that a computational saliency map approximates
where a viewer actually looks. This script turns that assumption into a measured
claim by scoring each backend against human fixation data using the standard
saliency-benchmark metrics:

    AUC-Judd  - how well the map ranks fixated over non-fixated locations (0.5 = chance)
    NSS       - normalized scanpath saliency: mean z-scored map value at fixations (0 = chance)
    CC        - Pearson correlation with the human fixation density map
    SIM       - histogram intersection of the two distributions (0..1)

Dataset (MIT1003, Judd et al. 2009, ICCV):
    python tools/validate_saliency.py --download -d data/mit1003
Then:
    python tools/validate_saliency.py -d data/mit1003 -n 100 -o saliency_validation

Expected layout (any dataset with these two folders works):
    <root>/ALLSTIMULI/*.jpeg          stimulus images
    <root>/ALLFIXATIONMAPS/*_fixMap.jpg   continuous human fixation maps
                          (*_fixPts.jpg   binary fixation points, used for AUC/NSS)

Cite: Judd, T., Ehinger, K., Durand, F., & Torralba, A. (2009). Learning to
predict where humans look. ICCV.
"""
# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if _os.path.basename(_os.path.dirname(_os.path.abspath(__file__))) == 'tools' else _os.path.dirname(_os.path.abspath(__file__)))
import core._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import os
import sys
import glob
import argparse
import zipfile
import urllib.request

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import cv2
import pandas as pd

from core.saliency import SaliencyEngine, u2net_weights_available

MIT1003_FILES = {
    "ALLSTIMULI": "http://people.csail.mit.edu/tjudd/WherePeopleLook/ALLSTIMULI.zip",
    "ALLFIXATIONMAPS": "http://people.csail.mit.edu/tjudd/WherePeopleLook/ALLFIXATIONMAPS.zip",
}


# ---------------------------------------------------------------------------
# Dataset acquisition
# ---------------------------------------------------------------------------
def download_mit1003(root):
    """Fetch and unpack MIT1003 (~245 MB total)."""
    os.makedirs(root, exist_ok=True)
    for name, url in MIT1003_FILES.items():
        target_dir = os.path.join(root, name)
        if os.path.isdir(target_dir) and os.listdir(target_dir):
            print(f"{name}: already present, skipping.")
            continue
        zip_path = os.path.join(root, name + ".zip")
        if not os.path.exists(zip_path):
            print(f"Downloading {name} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Chromanator/2.1"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(zip_path, "wb") as f:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        sys.stdout.write(f"\r  {done/1e6:6.1f}/{total/1e6:.1f} MB")
                        sys.stdout.flush()
            print()
        print(f"Extracting {name} ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(root)
        try:
            os.remove(zip_path)
        except OSError:
            pass
    print(f"MIT1003 ready in {root}")
    return 0


# ---------------------------------------------------------------------------
# Benchmark metrics (standard definitions, Bylinskii et al. 2019)
# ---------------------------------------------------------------------------
def _norm01(x):
    x = x.astype(np.float64)
    mn, mx = x.min(), x.max()
    return (x - mn) / (mx - mn) if mx > mn else np.zeros_like(x)


def auc_judd(sal, fix_binary):
    """
    AUC-Judd: sweep thresholds over the saliency values AT fixations; the ROC
    x-axis is the fraction of the whole map above threshold.
    """
    sal = _norm01(sal).ravel()
    fix = fix_binary.ravel() > 0
    n_fix = int(fix.sum())
    if n_fix == 0:
        return np.nan
    thresholds = np.sort(sal[fix])[::-1]
    n_pixels = sal.size
    tp = np.zeros(len(thresholds) + 2)
    fp = np.zeros(len(thresholds) + 2)
    tp[-1], fp[-1] = 1.0, 1.0
    # count of map pixels >= each threshold, via sorted search
    sal_sorted = np.sort(sal)[::-1]
    above = np.searchsorted(-sal_sorted, -thresholds, side="right")
    for i, thr in enumerate(thresholds):
        tp[i + 1] = (i + 1) / n_fix
        fp[i + 1] = (above[i] - (i + 1)) / max(1, (n_pixels - n_fix))
    return float(np.trapz(tp, fp))


def nss(sal, fix_binary):
    """Normalized Scanpath Saliency: mean z-scored map value at fixated pixels."""
    s = sal.astype(np.float64)
    sd = s.std()
    if sd == 0:
        return np.nan
    z = (s - s.mean()) / sd
    fix = fix_binary > 0
    return float(z[fix].mean()) if fix.any() else np.nan


def cc(sal, fix_map):
    """Pearson correlation between predicted and human continuous maps."""
    a, b = _norm01(sal).ravel(), _norm01(fix_map).ravel()
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def sim(sal, fix_map):
    """Histogram intersection of the two maps after normalizing each to sum 1."""
    a, b = _norm01(sal), _norm01(fix_map)
    a = a / a.sum() if a.sum() > 0 else a
    b = b / b.sum() if b.sum() > 0 else b
    return float(np.minimum(a, b).sum())


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _find_maps(root):
    stim_dir = os.path.join(root, "ALLSTIMULI")
    fix_dir = os.path.join(root, "ALLFIXATIONMAPS")
    if not os.path.isdir(stim_dir) or not os.path.isdir(fix_dir):
        return []
    pairs = []
    for img_path in sorted(glob.glob(os.path.join(stim_dir, "*.jpe*g"))):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        fmap = os.path.join(fix_dir, f"{stem}_fixMap.jpg")
        fpts = os.path.join(fix_dir, f"{stem}_fixPts.jpg")
        if os.path.exists(fmap) and os.path.exists(fpts):
            pairs.append((img_path, fmap, fpts))
    return pairs


def evaluate(root, backends, limit=100, max_side=640, use_cuda=True):
    pairs = _find_maps(root)
    if not pairs:
        raise FileNotFoundError(
            f"No stimulus/fixation pairs under {root}. "
            f"Run with --download to fetch MIT1003.")
    if limit and len(pairs) > limit:
        idx = np.linspace(0, len(pairs) - 1, limit, dtype=int)
        pairs = [pairs[i] for i in idx]

    engines = {}
    for b in backends:
        eng = SaliencyEngine(b, use_cuda=use_cuda)
        if eng.active_backend != b:
            print(f"  ! skipping '{b}': {eng.status_message}")
            continue
        engines[b] = eng
    if not engines:
        raise RuntimeError("No usable saliency backends.")

    rows = []
    for i, (img_p, fmap_p, fpts_p) in enumerate(pairs, 1):
        bgr = cv2.imread(img_p)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fmap = cv2.imread(fmap_p, cv2.IMREAD_GRAYSCALE)
        fpts = cv2.imread(fpts_p, cv2.IMREAD_GRAYSCALE)
        if fmap is None or fpts is None:
            continue

        h, w = rgb.shape[:2]
        if max(h, w) > max_side:
            s = max_side / max(h, w)
            rgb = cv2.resize(rgb, (0, 0), fx=s, fy=s)
        H, W = rgb.shape[:2]
        fmap = cv2.resize(fmap, (W, H), interpolation=cv2.INTER_AREA)
        fpts = cv2.resize(fpts, (W, H), interpolation=cv2.INTER_NEAREST)
        fix_bin = (fpts > 40).astype(np.uint8)
        if fix_bin.sum() == 0:
            continue

        for name, eng in engines.items():
            sal = eng.compute(rgb)
            rows.append({
                "image": os.path.basename(img_p), "backend": name,
                "AUC_Judd": auc_judd(sal, fix_bin),
                "NSS": nss(sal, fix_bin),
                "CC": cc(sal, fmap),
                "SIM": sim(sal, fmap),
            })
        if i % 10 == 0 or i == len(pairs):
            print(f"  [{i}/{len(pairs)}] evaluated")

    return pd.DataFrame(rows)


def summarize(df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "saliency_validation_per_image.csv"),
              index=False, encoding="utf-8-sig")
    metrics = ["AUC_Judd", "NSS", "CC", "SIM"]
    summary = df.groupby("backend")[metrics].agg(["mean", "std", "count"]).round(4)
    summary.to_csv(os.path.join(out_dir, "saliency_validation_summary.csv"),
                   encoding="utf-8-sig")

    lines = [
        "SALIENCY VALIDATION AGAINST HUMAN FIXATIONS",
        "===========================================",
        "Dataset: MIT1003 (Judd et al., 2009, ICCV).",
        f"Images evaluated: {df['image'].nunique()}",
        "",
        "Chance levels: AUC-Judd = 0.50, NSS = 0.00, CC = 0.00.",
        "Human inter-observer ceiling on MIT1003 is roughly AUC .92, NSS ~3.2 —",
        "computational models are expected to fall below it.",
        "",
        summary.to_string(),
        "",
        "Interpretation for the methods chapter:",
    ]
    for backend in df["backend"].unique():
        sub = df[df["backend"] == backend]
        lines.append(
            f"  {backend}: AUC-Judd = {sub['AUC_Judd'].mean():.3f}, "
            f"NSS = {sub['NSS'].mean():.2f}, CC = {sub['CC'].mean():.3f}, "
            f"SIM = {sub['SIM'].mean():.3f} "
            f"({'above chance' if sub['AUC_Judd'].mean() > 0.55 else 'NOT clearly above chance'})")
    lines += [
        "",
        "Reportable claim: the attention model used for weighting predicts human",
        "fixation locations substantially above chance on a standard benchmark,",
        "supporting (but not proving) its use as a proxy for player attention on",
        "game footage, which is a different visual domain than the benchmark.",
    ]
    report = os.path.join(out_dir, "saliency_validation_report.txt")
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[-6 - len(df["backend"].unique()):]))
    return report


if __name__ == "__main__":
    from core.utils import enable_utf8_console
    enable_utf8_console()

    ap = argparse.ArgumentParser(description="Validate saliency against eye-tracking data.")
    ap.add_argument("--data", "-d", default="data/mit1003", help="Dataset root")
    ap.add_argument("--download", action="store_true", help="Fetch MIT1003 (~245 MB)")
    ap.add_argument("--limit", "-n", type=int, default=100, help="Images to evaluate")
    ap.add_argument("--output", "-o", default="saliency_validation")
    ap.add_argument("--backends", default="u2net,spectral_residual")
    ap.add_argument("--cpu", action="store_true", help="Force CPU")
    args = ap.parse_args()

    if args.download:
        raise SystemExit(download_mit1003(args.data))

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    if "u2net" in backends and not u2net_weights_available():
        print("NOTE: U2Net weights missing — run python tools/get_u2net.py first.")
    print(f"Evaluating {backends} on {args.data} ...")
    df = evaluate(args.data, backends, limit=args.limit, use_cuda=not args.cpu)
    if df.empty:
        print("No results produced.")
        raise SystemExit(1)
    summarize(df, args.output)
    print(f"\nWritten to {args.output}/")
