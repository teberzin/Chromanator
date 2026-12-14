"""Render the Chromanator mark: a rounded rectangle filled with a smooth
colour gradient, interpolated in OKLab so the blend has no muddy or
over-bright bands.

    python scripts/make_logo.py                # default variant
    python scripts/make_logo.py --all          # also renders every variant

Outputs: src/chromanator/gui/assets/chromanator.ico (16-256 px, the app
icon), docs/images/logo.png (256 px, the README logo) and, with --all,
docs/images/logo_<variant>.png.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "src", "chromanator", "gui", "assets")
DOCS_IMAGES = os.path.join(ROOT, "docs", "images")


# --- OKLab <-> linear sRGB (Ottosson 2020) ----------------------------------
def _srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def hex_to_oklab(h):
    h = h.lstrip("#")
    rgb = _srgb_to_linear(np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0)
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                   [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    lms = np.cbrt(m1 @ rgb)
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    return m2 @ lms


def oklab_to_rgb8(lab):
    """lab: (..., 3) OKLab -> (..., 3) uint8 sRGB."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3  # noqa: E741  (OKLab's LMS notation)
    r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    rgb = _linear_to_srgb(np.stack([r, g, bb], axis=-1))
    return (rgb * 255 + 0.5).astype(np.uint8)


def oklch(L, C, h_deg):
    h = np.deg2rad(h_deg)
    return np.stack([np.broadcast_to(L, np.shape(h)), C * np.cos(h), C * np.sin(h)], axis=-1)


def _smooth(t):
    return t * t * (3 - 2 * t)


def ramp(stops, t):
    """Piecewise OKLab interpolation through hex stops at t in [0, 1]."""
    labs = np.array([hex_to_oklab(s) for s in stops])
    pos = np.linspace(0, 1, len(stops))
    t = np.clip(t, 0, 1)
    out = np.empty(t.shape + (3,))
    for c in range(3):
        out[..., c] = np.interp(t, pos, labs[:, c])
    return out


# --- variants ----------------------------------------------------------------
def v_aurora(x, y):
    """Diagonal sweep, cool to warm, through OKLab."""
    t = _smooth(np.clip(0.62 * x + 0.38 * (1 - y), 0, 1))
    return ramp(["#1d3fb8", "#1597a8", "#7cc47a", "#f2b33d", "#e2525c"], t)


def v_spectrum(x, y):
    """Constant-lightness hue circle segment (OKLCH), slight vertical lift."""
    h = 250 - 230 * x
    L = 0.70 + 0.06 * (1 - y)
    return oklch(L, 0.13, h)


def v_barcode(x, y):
    """A film colour barcode, softened: bands melt into one another."""
    stops = ["#14213d", "#2a6f97", "#61a5c2", "#e9c46a", "#f4a261", "#9d4edd", "#14213d"]
    return ramp(stops, x)


def v_field(x, y):
    """Four-corner colour field (bilinear in OKLab)."""
    c = [hex_to_oklab(h) for h in ("#2b59c3", "#16a39a", "#e0477a", "#f5b13d")]
    xx, yy = x[..., None], y[..., None]
    top = c[0] * (1 - xx) + c[1] * xx
    bot = c[2] * (1 - xx) + c[3] * xx
    return top * (1 - yy) + bot * yy


def v_ink(x, y):
    """Ink ground with soft pools of colour (OKLab mesh): navy, steel blue,
    a violet shadow and one warm accent. Pairs with the glass finish."""
    base = hex_to_oklab("#15171c")
    pools = [  # (x, y, radius, colour, strength)
        (0.14, 0.18, 0.50, "#2c3d6b", 1.00),
        (0.74, 0.12, 0.46, "#3f7fd0", 1.05),
        (0.10, 0.74, 0.44, "#4b3a82", 0.95),
        (0.80, 0.80, 0.38, "#f0874a", 1.10),
        (0.46, 0.50, 0.34, "#22768a", 0.70),
        (0.96, 0.46, 0.22, "#b0477a", 0.45),
    ]
    num = np.zeros(x.shape + (3,))
    den = np.full(x.shape, 0.35)
    num += den[..., None] * base
    for px, py, r, col, k in pools:
        w = k * np.exp(-((x - px) ** 2 + (y - py) ** 2) / (2 * (r * 0.55) ** 2))
        num += w[..., None] * hex_to_oklab(col)
        den += w
    return num / den[..., None]


GLASS = {"ink"}


def _glass(rgb, u, v, d, S, seed=7):
    """Frosted-glass finish on an sRGB float image (0..1): a soft diagonal
    sheen, a curved reflection across the top, a light rim that fades
    downwards, a faint lower inner shadow and fine grain against banding."""
    out = rgb.copy()
    # diagonal sheen from the top-left
    t = np.clip(1.0 - (0.62 * u + 0.38 * v) / 0.75, 0, 1)
    out += (1 - out) * (0.07 * t ** 2)[..., None]
    # curved reflection: inside a large circle above the icon
    cx, cy, R = 0.30, -0.95, 1.38
    dist = np.hypot(u - cx, v - cy) - R
    edge = _smooth(np.clip(0.5 - dist / 0.09, 0, 1))
    out += (1 - out) * (0.05 * edge)[..., None]
    # rim light, strongest at the top
    th = 0.018 * S
    rim = np.clip(1 - np.abs(d + th / 2) / (th / 2), 0, 1)
    out += (1 - out) * (rim * (0.32 * (1 - v) ** 1.6 + 0.05))[..., None]
    # faint inner shadow along the bottom
    sh = np.clip(1 - np.abs(d + th * 1.5) / (th * 1.5), 0, 1) * v ** 3
    out *= (1 - 0.18 * sh)[..., None]
    # grain
    rng = np.random.default_rng(seed)
    out += rng.normal(0, 0.006, out.shape)
    return np.clip(out, 0, 1)


VARIANTS = {"aurora": v_aurora, "spectrum": v_spectrum, "barcode": v_barcode,
            "field": v_field, "ink": v_ink}
DEFAULT = "ink"


def render(variant=DEFAULT, size=1024, aspect=1.0, radius=0.2, ss=3, margin=0.06):
    """Rounded rectangle on a transparent canvas. aspect = width/height of the
    rectangle inside the square canvas; radius as a fraction of its height."""
    S = size * ss
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float64) + 0.5
    m = margin * S
    if aspect >= 1:
        w_, h_ = S - 2 * m, (S - 2 * m) / aspect
    else:
        w_, h_ = (S - 2 * m) * aspect, S - 2 * m
    x0, y0 = (S - w_) / 2, (S - h_) / 2
    r = radius * h_
    # signed distance to a rounded box
    cx, cy = xx - (x0 + w_ / 2), yy - (y0 + h_ / 2)
    qx, qy = np.abs(cx) - (w_ / 2 - r), np.abs(cy) - (h_ / 2 - r)
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    alpha = np.clip(0.5 - d, 0, 1)
    u = np.clip((xx - x0) / w_, 0, 1)
    v = np.clip((yy - y0) / h_, 0, 1)
    rgb = oklab_to_rgb8(VARIANTS[variant](u, v))
    if variant in GLASS:
        rgb = (_glass(rgb / 255.0, u, v, d, S) * 255 + 0.5).astype(np.uint8)
    img = np.dstack([rgb, (alpha * 255 + 0.5).astype(np.uint8)])
    im = Image.fromarray(img, "RGBA")
    return im.resize((size, size), Image.LANCZOS) if ss > 1 else im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=DEFAULT, choices=list(VARIANTS))
    ap.add_argument("--all", action="store_true", help="Also write every variant")
    a = ap.parse_args()
    os.makedirs(ASSETS, exist_ok=True)
    os.makedirs(DOCS_IMAGES, exist_ok=True)
    im = render(a.variant)
    im.resize((256, 256), Image.LANCZOS).save(os.path.join(DOCS_IMAGES, "logo.png"), optimize=True)
    im.save(os.path.join(ASSETS, "chromanator.ico"),
            sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    if a.all:
        for name in VARIANTS:
            render(name, size=512).save(os.path.join(DOCS_IMAGES, f"logo_{name}.png"))
    print("written:", ASSETS, "and", DOCS_IMAGES)


if __name__ == "__main__":
    main()
