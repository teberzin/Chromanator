"""Validate Chromanator's attention maps against human eye-tracking data.

Chromanator weights colour by where viewers are predicted to look. This tool
measures two things on a human fixation benchmark (MIT1003 by default):

1. Fixation prediction, with the standard metrics (Bylinskii et al., 2019):
     AUC-Judd  ranks fixated over non-fixated pixels (0.5 = chance)
     NSS       mean z-scored map value at fixations (0 = chance)
     CC        correlation with the human fixation density map
     SIM       histogram intersection with that density (0..1)
2. Colour recovery, the question Chromanator actually depends on: weighting
   the image by the map, how close are the colour statistics to those
   obtained by weighting it with the HUMAN fixation density?
     dE00_mean_colour  CIEDE2000 between the two weighted mean colours
     hue_TVD           total-variation distance of the chromatic hue histograms
     chroma_bias       weighted mean C* minus the gaze-weighted mean C*

Every map is reported next to two content-free baselines, the centre prior
and uniform weighting (no attention model), with bootstrap 95% CIs and the
paired difference from the centre prior.

    chromanator validate-saliency --download -d data/mit1003
    chromanator validate-saliency -d data/mit1003 -o saliency_validation

Cite: Judd, T., Ehinger, K., Durand, F., & Torralba, A. (2009). Learning to
predict where humans look. ICCV.
"""
# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import chromanator._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import os
import sys
import glob
import argparse
import zipfile
import urllib.request


import numpy as np
import cv2
import pandas as pd

from chromanator.saliency.engine import SaliencyEngine, center_bias_map
from chromanator.saliency import weights as _weights
from chromanator.core.color_metrics import rgb_to_lab, _delta_e_ciede2000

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
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2 renamed trapz
    return float(trapezoid(tp, fp))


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


CENTER_BASELINE = "baseline_center_prior"
UNIFORM_BASELINE = "baseline_uniform"
WEIGHTMAP_PREFIX = "weightmap_"
FIXATION_METRICS = ["AUC_Judd", "NSS", "CC", "SIM"]
COLOUR_METRICS = ["dE00_mean_colour", "hue_TVD", "chroma_bias"]
METRICS = FIXATION_METRICS + COLOUR_METRICS


def _colour_stats(lab, w):
    """Weighted mean Lab, chromatic hue histogram (36 bins) and mean C*."""
    w = w.astype(np.float64)
    w = w / w.sum()
    mean = (lab.reshape(-1, 3) * w.reshape(-1, 1)).sum(0)
    a, b = lab[..., 1].ravel(), lab[..., 2].ravel()
    C = np.hypot(a, b)
    chromatic = C >= 6.0
    h = np.degrees(np.arctan2(b, a)) % 360
    ww = w.ravel()
    hist = np.bincount((h[chromatic] // 10).astype(int) % 36,
                       weights=ww[chromatic], minlength=36)
    if hist.sum() > 0:
        hist = hist / hist.sum()
    return mean, hist, float((C * ww).sum())


def colour_recovery(lab, smap, human_stats):
    hm, hh, hc = human_stats
    mm, mh, mc = _colour_stats(lab, np.maximum(smap, 0) + 1e-12)
    return {
        "dE00_mean_colour": float(_delta_e_ciede2000(mm[None], hm[None]).ravel()[0]),
        "hue_TVD": float(0.5 * np.abs(mh - hh).sum()),
        "chroma_bias": mc - hc,
    }


def evaluate(root, backends, limit=0, max_side=640, use_cuda=True,
             baselines=True, weight_profiles=("Film",)):
    """Score each map against human fixations and human-gaze colour statistics.

    limit=0 evaluates every image. Content-free baselines (centre prior and
    uniform weighting) are included unless baselines=False. weight_profiles
    also scores the FINAL weight map W of those presets, i.e. the map the
    pipeline actually uses, not only the raw backend output.
    """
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
    if not engines and not baselines:
        raise RuntimeError("No usable saliency backends.")

    weight_engines = {}
    for prof in (weight_profiles or ()):
        try:
            from chromanator.core.engine import AnalysisEngine
            ae = AnalysisEngine(prof, output_root=os.path.join("saliency_validation", "_tmp"))
            ae._init_engines()
            if ae.saliency_engine.active_backend != ae.pc.saliency_backend:
                print(f"  ! skipping weight map '{prof}': "
                      f"{ae.saliency_engine.status_message}")
                continue
            weight_engines[WEIGHTMAP_PREFIX + prof] = ae
        except Exception as e:
            print(f"  ! skipping weight map '{prof}': {e}")

    rows = []
    for i, (img_p, fmap_p, fpts_p) in enumerate(pairs, 1):
        bgr = cv2.imread(img_p)
        fmap = cv2.imread(fmap_p, cv2.IMREAD_GRAYSCALE)
        fpts = cv2.imread(fpts_p, cv2.IMREAD_GRAYSCALE)
        if bgr is None or fmap is None or fpts is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        ys, xs = np.nonzero(fpts > 40)
        if max(h, w) > max_side:
            s = max_side / max(h, w)
            rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        H, W = rgb.shape[:2]
        sy, sx = H / h, W / w
        fmap = cv2.resize(fmap, (W, H), interpolation=cv2.INTER_AREA).astype(np.float64)
        # Keep every fixation when downscaling (nearest-neighbour resizing can drop points).
        fix_bin = np.zeros((H, W), np.uint8)
        fix_bin[np.minimum((ys * sy).astype(int), H - 1), np.minimum((xs * sx).astype(int), W - 1)] = 1
        if fix_bin.sum() == 0 or fmap.sum() == 0:
            continue
        lab = rgb_to_lab(rgb).astype(np.float64)
        human = _colour_stats(lab, fmap)

        maps = {name: eng.compute(rgb) for name, eng in engines.items()}
        if baselines:
            maps[CENTER_BASELINE] = center_bias_map(H, W)
            maps[UNIFORM_BASELINE] = np.ones((H, W), np.float32)
        for name, ae in weight_engines.items():
            sal = ae.saliency_engine.compute(rgb)
            maps[name] = ae._build_weight_map(rgb, sal)
        for name, smap in maps.items():
            row = {"image": os.path.basename(img_p), "backend": name}
            if name == UNIFORM_BASELINE:   # a constant map predicts no location
                row.update(AUC_Judd=0.5, NSS=0.0, CC=np.nan, SIM=sim(smap, fmap))
            else:
                row.update(AUC_Judd=auc_judd(smap, fix_bin), NSS=nss(smap, fix_bin),
                           CC=cc(smap, fmap), SIM=sim(smap, fmap))
            row.update(colour_recovery(lab, smap, human))
            rows.append(row)
        if i % 50 == 0 or i == len(pairs):
            print(f"  [{i}/{len(pairs)}] evaluated", flush=True)

    return pd.DataFrame(rows)


def _boot(x, rng, n=2000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def summarize(df, out_dir, dataset="MIT1003 (Judd et al., 2009, ICCV)"):
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "saliency_validation_per_image.csv"),
              index=False, encoding="utf-8-sig")
    rng = np.random.default_rng(0)
    ref = df[df.backend == CENTER_BASELINE].set_index("image")
    rows = []
    for name, sub in df.groupby("backend", sort=False):
        sub = sub.set_index("image")
        rec = {"map": name, "n_images": len(sub)}
        for m in METRICS:
            mu, lo, hi = _boot(sub[m], rng)
            rec[m], rec[m + "_ci_lo"], rec[m + "_ci_hi"] = mu, lo, hi
            if not ref.empty and name != CENTER_BASELINE:
                d = (sub[m] - ref[m].reindex(sub.index)).dropna()
                dmu, dlo, dhi = _boot(d, rng)
                rec[m + "_minus_centre"] = dmu
                rec[m + "_minus_centre_ci"] = f"[{dlo:+.3f}, {dhi:+.3f}]"
        rows.append(rec)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(out_dir, "saliency_validation_summary.csv"),
             index=False, encoding="utf-8-sig")

    def fmt(r, m, d=3):
        return f"{r[m]:.{d}f} [{r[m + '_ci_lo']:.{d}f}, {r[m + '_ci_hi']:.{d}f}]"

    lines = [
        "ATTENTION MAPS AGAINST HUMAN EYE-TRACKING",
        "=========================================",
        f"Dataset: {dataset}. Images: {df['image'].nunique()}.",
        "Means with bootstrap 95% CIs over images.",
        "",
        "1. Fixation prediction (higher is better; chance AUC 0.50, NSS 0, CC 0;",
        "   human inter-observer ceiling on MIT1003 about AUC 0.92).",
        "",
    ]
    width = max(len(n) for n in S["map"]) + 2
    lines.append(f"{'map':<{width}}{'AUC-Judd':>24}{'NSS':>24}{'CC':>24}")
    for _, r in S.iterrows():
        lines.append(f"{r['map']:<{width}}{fmt(r, 'AUC_Judd'):>24}{fmt(r, 'NSS', 2):>24}"
                     f"{fmt(r, 'CC'):>24}")
    lines += [
        "",
        "2. Colour recovery against gaze-weighted colour (lower |value| is better).",
        "",
        f"{'map':<{width}}{'dE00 mean colour':>24}{'hue TVD':>24}{'chroma bias (C*)':>24}",
    ]
    for _, r in S.iterrows():
        lines.append(f"{r['map']:<{width}}{fmt(r, 'dE00_mean_colour', 2):>24}"
                     f"{fmt(r, 'hue_TVD'):>24}{fmt(r, 'chroma_bias', 2):>24}")
    lines += ["", "3. Paired difference from the centre prior (95% CI excluding 0 = reliable):", ""]
    for _, r in S.iterrows():
        if r["map"] == CENTER_BASELINE or "CC_minus_centre" not in r or pd.isna(r.get("CC_minus_centre")):
            continue
        lines.append(f"  {r['map']}: CC {r['CC_minus_centre']:+.3f} {r['CC_minus_centre_ci']}, "
                     f"dE00 {r['dE00_mean_colour_minus_centre']:+.2f} "
                     f"{r['dE00_mean_colour_minus_centre_ci']}")
    lines += [
        "",
        "Reading: a map is informative about CONTENT only where it beats the",
        "centre prior. Report scores next to both baselines. MIT1003 holds natural",
        "photographs viewed freely; game footage and play (rather than viewing)",
        "may differ, so validate on footage of your own medium when you can.",
    ]
    report = os.path.join(out_dir, "saliency_validation_report.txt")
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return report


def main(argv=None):
    from chromanator.core.utils import enable_utf8_console
    enable_utf8_console()

    ap = argparse.ArgumentParser(description="Validate attention maps against eye-tracking data.")
    ap.add_argument("--data", "-d", default="data/mit1003", help="Dataset root")
    ap.add_argument("--download", action="store_true", help="Fetch MIT1003 (~245 MB)")
    ap.add_argument("--limit", "-n", type=int, default=0,
                    help="Images to evaluate, spread evenly (0 = all)")
    ap.add_argument("--output", "-o", default="saliency_validation")
    ap.add_argument("--backends", default="unisal,u2net,spectral_residual")
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--cpu", action="store_true", help="Force CPU")
    ap.add_argument("--no-baselines", action="store_true",
                    help="Skip the centre-prior and uniform baselines (not recommended)")
    ap.add_argument("--weight-profiles", default="Film",
                    help="Comma-separated presets whose final weight map W is also "
                         "scored ('' to skip)")
    args = ap.parse_args(argv)

    if args.download:
        return download_mit1003(args.data)

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    missing = [b for b in backends if b in _weights.MODELS and not _weights.available(b)]
    if missing:
        print(f"NOTE: weights missing for {missing}: run  chromanator weights download")
    print(f"Evaluating {backends} on {args.data} ...")
    profiles = tuple(p.strip() for p in args.weight_profiles.split(",") if p.strip())
    df = evaluate(args.data, backends, limit=args.limit, max_side=args.max_side,
                  use_cuda=not args.cpu, baselines=not args.no_baselines,
                  weight_profiles=profiles)
    if df.empty:
        print("No results produced.")
        return 1
    summarize(df, args.output)
    print(f"\nWritten to {args.output}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
