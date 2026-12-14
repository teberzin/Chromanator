"""Held-out experiment behind the 1.0 attention defaults (docs/validation.md, section 3).

Questions:
  1. Does post-processing (Gaussian blur, mixing with a centre prior) make an
     attention map agree better with human gaze? Parameters are fitted on half
     of MIT1003 (even-numbered images) and evaluated on the other half.
  2. Do the multiplicative modulators (centre, contrast, chroma) help the
     default model, and do they bias the measured colour?

Usage (after `chromanator validate-saliency --download -d data/mit1003`):
    python scripts/attention_fusion_experiment.py -d data/mit1003 -o fusion_experiment

Takes about 15 minutes on a GPU. Writes per-image scores, a summary with
bootstrap CIs and the fitted parameters.
"""
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

from chromanator.core.color_metrics import rgb_to_lab
from chromanator.saliency import SaliencyEngine, center_bias_map
from chromanator.validation.saliency_benchmark import (
    _find_maps, _colour_stats, colour_recovery, auc_judd, nss, cc, sim,
)

SIDE = 320          # analysis size (long side); maps are computed at 640
BACKENDS = ("spectral_residual", "u2net", "unisal")


def load(root):
    engines = {b: SaliencyEngine(b, use_cuda=True) for b in BACKENDS}
    for b, e in engines.items():
        if e.active_backend != b:
            raise SystemExit(f"{b} unavailable: {e.status_message}")
    items = []
    for i, (img_p, fmap_p, fpts_p) in enumerate(_find_maps(root)):
        bgr, fmap, fpts = cv2.imread(img_p), cv2.imread(fmap_p, 0), cv2.imread(fpts_p, 0)
        if bgr is None or fmap is None or fpts is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        s = 640 / max(h, w)
        rgb_m = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        s2 = SIDE / max(h, w)
        W, H = round(w * s2), round(h * s2)

        def small(m, size=(W, H)):
            return cv2.resize(m.astype(np.float32), size, interpolation=cv2.INTER_AREA)

        ys, xs = np.nonzero(fpts > 40)
        pts = np.zeros((H, W), np.uint8)
        pts[np.minimum((ys * s2).astype(int), H - 1), np.minimum((xs * s2).astype(int), W - 1)] = 1
        rgb_a = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        d = {"name": os.path.basename(img_p), "rgb": rgb_a,
             "lab": rgb_to_lab(rgb_a).astype(np.float64),
             "fixmap": small(fmap).astype(np.float64), "fixpts": pts}
        for b, e in engines.items():
            d[b] = small(e.compute(rgb_m))
        d["human"] = _colour_stats(d["lab"], d["fixmap"])
        items.append(d)
        if i % 100 == 0:
            print(f"  maps: {i}", flush=True)
    return items


def norm_sum(m):
    m = np.maximum(m.astype(np.float64), 0)
    return m / m.sum() if m.sum() > 0 else np.full_like(m, 1.0 / m.size)


def modulators(d, chroma=True, contrast=True):
    M = np.ones(d["rgb"].shape[:2], np.float32)
    if contrast:
        g = cv2.cvtColor(d["rgb"], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        lap = cv2.GaussianBlur(np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3)), (5, 5), 0)
        M *= 0.6 + 0.4 * lap / max(lap.max(), 1e-6)
    if chroma:
        C = np.hypot(d["lab"][..., 1], d["lab"][..., 2])
        M *= 0.6 + 0.4 * C / max(C.max(), 1e-6)
    return M


def make(d, kind, p):
    H, W = d["fixmap"].shape
    cp = center_bias_map(H, W, sigma=p.get("csig", 0.4))
    if kind == "centre":
        return norm_sum(cp)
    if kind.startswith("mod:"):                      # mod:<backend>:<centre|contrast|chroma...>
        _, b, mods = kind.split(":")
        m = d[b].astype(np.float64)
        if "centre" in mods:
            m = m * cp
        return norm_sum(m * modulators(d, chroma="chroma" in mods, contrast="contrast" in mods))
    S = d[kind]
    if p.get("blur", 0) > 0:
        S = cv2.GaussianBlur(S, (0, 0), p["blur"] * max(S.shape))
    a = p.get("alpha", 0.0)
    return (1 - a) * norm_sum(S) + a * norm_sum(cp)


def score(d, m):
    r = {"AUC_Judd": auc_judd(m, d["fixpts"]), "NSS": nss(m, d["fixpts"]),
         "CC": cc(m, d["fixmap"]), "SIM": sim(m, d["fixmap"])}
    r.update(colour_recovery(d["lab"], m, d["human"]))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--data", default="data/mit1003")
    ap.add_argument("-o", "--output", default="fusion_experiment")
    a = ap.parse_args()
    os.makedirs(a.output, exist_ok=True)
    data = load(a.data)
    train, test = data[0::2], data[1::2]
    print(f"{len(data)} images: {len(train)} train, {len(test)} test")

    grids = {"centre": [dict(csig=s) for s in (0.25, 0.3, 0.35, 0.4, 0.5, 0.6)]}
    for b in BACKENDS:
        grids[b] = [dict(blur=bl, alpha=al, csig=s)
                    for bl in (0, 0.01, 0.02, 0.04, 0.06)
                    for al in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
                    for s in (0.3, 0.4, 0.5)]
    best = {}
    for kind, grid in grids.items():   # criterion: mean CC on the training half
        best[kind] = max(grid, key=lambda p: np.nanmean([cc(make(d, kind, p), d["fixmap"]) for d in train]))
        print(f"  fitted {kind}: {best[kind]}", flush=True)

    conditions = {
        "centre prior (fitted)": ("centre", best["centre"]),
        "spectral residual": ("spectral_residual", {}),
        "U2Net": ("u2net", {}),
        "UNISAL": ("unisal", {}),
        "spectral residual + blur + centre (fitted)": ("spectral_residual", best["spectral_residual"]),
        "U2Net + blur + centre (fitted)": ("u2net", best["u2net"]),
        "UNISAL + blur + centre (fitted)": ("unisal", best["unisal"]),
        "U2Net x centre x contrast x chroma (2.3 default)": ("mod:u2net:centre+contrast+chroma", {}),
        "UNISAL x contrast": ("mod:unisal:contrast", {}),
        "UNISAL x chroma": ("mod:unisal:chroma", {}),
        "UNISAL x centre x contrast x chroma": ("mod:unisal:centre+contrast+chroma", {}),
    }
    rows = [dict(image=d["name"], condition=c, **score(d, make(d, k, p)))
            for d in test for c, (k, p) in conditions.items()]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.output, "per_image_test.csv"), index=False)
    rng = np.random.default_rng(0)
    metrics = ["AUC_Judd", "NSS", "CC", "SIM", "dE00_mean_colour", "hue_TVD", "chroma_bias"]
    out = []
    for c in conditions:
        sub = df[df.condition == c]
        rec = {"condition": c}
        for m in metrics:
            x = sub[m].dropna().to_numpy()
            bs = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
            rec[m] = x.mean()
            rec[m + "_ci"] = f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"
        out.append(rec)
    S = pd.DataFrame(out)
    S.to_csv(os.path.join(a.output, "summary_test.csv"), index=False)
    json.dump(best, open(os.path.join(a.output, "fitted_parameters.json"), "w"), indent=2)
    pd.set_option("display.width", 200)
    print(S[["condition"] + metrics].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
