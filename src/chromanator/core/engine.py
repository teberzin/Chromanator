import os
import time
import collections
from concurrent.futures import ThreadPoolExecutor
import platform
import datetime
import cv2
import numpy as np
import pandas as pd
import warnings
from typing import List, Optional, Dict

import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning

from chromanator._version import __version__
from chromanator.core.config import Profile, PROFILES, make_outputs
from chromanator.core.video import SceneExtractor, probe_colour
from chromanator.saliency.engine import SaliencyEngine, center_bias_map
from chromanator.core.color_metrics import (
    analyze_frame_metrics,
    roi_palette_kmeans,
    palette_strip_weighted,
    saliency_weighted_mean_rgb,
    hue_bin_colors,
    HUE_BINS,
)
from chromanator.core.temporal import _as_array as _hist_from_cell
from chromanator.core.temporal import annotate as temporal_annotate
from chromanator.core.export import Exporter, scene_tag, fig_name
from chromanator.analysis.reporting import AcademicReporter
from chromanator.core.utils import ensure_dir, safe_name, list_images, media_kind

# K-Means warns on low-colour scenes; the palette is still valid.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
plt.switch_backend("Agg")  # non-interactive backend: figures are drawn in worker threads


def _git_commit() -> Optional[str]:
    """Commit hash of the Chromanator checkout (None if not a git checkout)."""
    try:
        import subprocess
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=5)
        if out.returncode != 0:
            return None
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=root, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return None


def _hue_plots(exporter, hue_hist: np.ndarray, title_suffix: str, rose_only: bool = False) -> None:
    """Hue histogram + rose on the CIELAB hue circle, bars coloured per bin."""
    colors = hue_bin_colors(HUE_BINS)
    if not rose_only:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(range(HUE_BINS), hue_hist, color=colors)
        ax.set_xticks(range(0, HUE_BINS, 3))
        ax.set_xticklabels([f"{i*10}°" for i in range(0, HUE_BINS, 3)])
        ax.set_xlabel("CIELAB hue angle h_ab (chromatic pixels only)")
        ax.set_title(f"Global Hue Distribution {title_suffix}")
        exporter.save_plot(fig, "Global_Hue_Histogram.png", research=True)

    fig3, ax3 = plt.subplots(figsize=(6, 6), subplot_kw={'projection': 'polar'})
    theta = (np.arange(HUE_BINS) + 0.5) * (2 * np.pi / HUE_BINS)
    width = (2 * np.pi) / HUE_BINS
    # h_ab = 0 points along +a* (towards magenta-red); counter-clockwise like
    # the CIELAB a*b* plane, so the rose reads as the colour plane seen from above.
    ax3.set_theta_zero_location("E")
    ax3.set_theta_direction(1)
    ax3.bar(theta, hue_hist, width=width, bottom=0.0, color=colors, alpha=0.9)
    ax3.set_title(f"Hue Rose {title_suffix}", va='bottom')
    ax3.set_yticklabels([])
    exporter.save_plot(fig3, "Global_Hue_Rose.png", research=True)

class AnalysisEngine:
    def __init__(self, profile_name: str, output_root: str, outputs=None):
        """outputs: None (the preset's own), an output level ('data',
        'standard', 'full') or an OutputConfig. Outputs never change a
        measured value."""
        self.profile: Profile = PROFILES.get(profile_name, PROFILES["Film"])
        self.output_root = output_root
        self.reporter = AcademicReporter()

        # Config shortcuts
        self.pc = self.profile.processing
        if isinstance(outputs, str):
            self.oc = make_outputs(outputs)
            self.output_level = outputs
        elif outputs is not None:
            self.oc = outputs
            self.output_level = "custom"
        else:
            self.oc = self.profile.outputs
            self.output_level = "preset"

        # Engine State
        self.saliency_engine: Optional[SaliencyEngine] = None
        
    def _init_engines(self):
        """Lazy load heavy engines (U2Net)"""
        if self.saliency_engine is None:
            self.saliency_engine = SaliencyEngine(
                backend=self.pc.saliency_backend,
                use_cuda=self.pc.use_gpu,
                scale_factor=1.0
            )

    def saliency_status(self) -> Dict:
        """Expose the actually-used saliency backend for GUI/manifest transparency."""
        se = self.saliency_engine
        if se is None:
            return {"requested": self.pc.saliency_backend, "active": None,
                    "message": "Not initialized yet.", "fallback_count": 0}
        return {"requested": se.requested_backend, "active": se.active_backend,
                "message": se.status_message, "fallback_count": se.fallback_count}

    def _build_weight_map(self,
                          frame_rgb: np.ndarray,
                          saliency_map: np.ndarray,
                          motion_ref_rgb: Optional[np.ndarray] = None,
                          keep_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Combine saliency with the configured modulators into the final weight map W.
        Modulators multiply W by (0.6 + 0.4 * feature) so they refine attention
        without overriding the saliency model:
          - weight_center:   Gaussian center bias (foveal prior)
          - weight_contrast: local contrast (Laplacian magnitude)
          - weight_chroma:   CIE chroma C* (colorfulness attracts attention)
          - weight_motion:   |frame difference| vs a nearby frame (if provided)
        keep_mask (1=content, 0=HUD/letterbox) zeroes excluded regions BEFORE
        normalization so the ROI percentile is computed on content only.
        """
        W = saliency_map.astype(np.float32).copy()
        rows, cols = W.shape

        if self.pc.weight_center:
            W *= center_bias_map(rows, cols, sigma=0.4)

        if getattr(self.pc, "weight_contrast", False):
            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
            lap = cv2.GaussianBlur(lap, (5, 5), 0)
            mx = float(lap.max())
            if mx > 0:
                W *= (0.6 + 0.4 * (lap / mx))

        if getattr(self.pc, "weight_chroma", False):
            lab = cv2.cvtColor(frame_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
            C = np.sqrt(lab[..., 1]**2 + lab[..., 2]**2)
            mx = float(C.max())
            if mx > 0:
                W *= (0.6 + 0.4 * (C / mx))

        if getattr(self.pc, "weight_motion", False) and motion_ref_rgb is not None:
            if motion_ref_rgb.shape[:2] != frame_rgb.shape[:2]:
                motion_ref_rgb = cv2.resize(motion_ref_rgb,
                                            (frame_rgb.shape[1], frame_rgb.shape[0]))
            g1 = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            g2 = cv2.cvtColor(motion_ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            diff = cv2.GaussianBlur(np.abs(g1 - g2), (9, 9), 0)
            mx = float(diff.max())
            if mx > 0:
                W *= (0.6 + 0.4 * (diff / mx))

        if keep_mask is not None:
            km = cv2.resize(keep_mask, (cols, rows), interpolation=cv2.INTER_NEAREST)
            W *= (km > 0).astype(np.float32)

        rng = W.max() - W.min()
        if rng > 1e-6:
            W = (W - W.min()) / rng
        return W

    def _roi_from_weights(self, W: np.ndarray,
                          keep_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Top-X% threshold computed over CONTENT pixels only (HUD/letterbox excluded),
        so a bright HUD can no longer distort the percentile.
        """
        if keep_mask is not None:
            km = cv2.resize(keep_mask, (W.shape[1], W.shape[0]),
                            interpolation=cv2.INTER_NEAREST) > 0
            vals = W[km]
        else:
            km = None
            vals = W.ravel()
        if vals.size == 0:
            return np.zeros(W.shape, dtype=np.uint8)
        thr = np.percentile(vals, 100 - self.pc.saliency_roi_percent)
        roi = (W >= thr).astype(np.uint8)
        if km is not None:
            roi &= km.astype(np.uint8)
        return roi

    def _scene_workers(self) -> int:
        """Worker threads for per-scene colour maths. 0 in the profile means
        automatic: physical cores - 2 (decoding and the GPU keep the rest
        busy), capped at 4, where the gain levels off."""
        n = int(getattr(self.pc, "scene_workers", 0) or 0)
        if n > 0:
            return n
        try:
            import psutil
            cores = psutil.cpu_count(logical=False) or os.cpu_count() or 2
        except Exception:
            cores = os.cpu_count() or 2
        return max(1, min(4, int(cores) - 2))

    @staticmethod
    def _average_metrics(metric_dicts: List[Dict]) -> Dict:
        """
        Average per-frame metrics into one scene-level record.

        Scalars are averaged (ignoring NaN); the hue histogram is averaged
        bin-wise and renormalized so it still sums to 1; chromatic_diversity is
        rounded back to an integer cluster count.
        """
        out: Dict = {}
        keys = metric_dicts[0].keys()
        for k in keys:
            vals = [m[k] for m in metric_dicts if k in m]
            if k == "hue_hist":
                # Each frame's histogram is normalized over its CHROMATIC mass,
                # so frames are weighted by how much chromatic content they
                # have: a near-grey frame must not count as much as a vivid one.
                arr = np.vstack([np.asarray(v, dtype=np.float32) for v in vals])
                wts = []
                for m in metric_dicts:
                    ach = m.get("achromatic_share", np.nan)
                    wts.append(1.0 - float(ach) if np.isfinite(ach) else 1.0)
                wts = np.asarray(wts, dtype=np.float32)
                if float(wts.sum()) <= 0:
                    wts = np.ones_like(wts)
                mean_hist = (arr * wts[:, None]).sum(axis=0) / float(wts.sum())
                total = float(mean_hist.sum())
                out[k] = (mean_hist / total) if total > 0 else mean_hist
                continue
            nums = [float(v) for v in vals
                    if isinstance(v, (int, float, np.floating, np.integer))
                    and np.isfinite(float(v))]
            if not nums:
                out[k] = vals[0] if vals else np.nan
            elif k == "chromatic_diversity":
                out[k] = int(round(float(np.mean(nums))))
            else:
                out[k] = float(np.mean(nums))
        return out

    def _write_manifest(self, exporter: Exporter, source_path: str, extra: Dict) -> None:
        """Reproducibility manifest: exact software + parameters of this run."""
        if not self.oc.export_json:
            return
        try:
            import sklearn
            sk_ver = sklearn.__version__
        except Exception:
            sk_ver = None
        try:
            import torch
            torch_ver = torch.__version__
            cuda = torch.cuda.is_available()
        except Exception:
            torch_ver, cuda = None, False
        manifest = {
            "chromanator_version": __version__,
            "git_commit": _git_commit(),
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "source": os.path.abspath(source_path),
            "profile": self.profile.name,
            "content_type": getattr(self.profile, "content_type", None),
            "comparable": bool(getattr(self.profile, "comparable", True)),
            "output_level": self.output_level,
            "processing_config": {k: v for k, v in vars(self.pc).items()},
            "saliency": self.saliency_status(),
            "random_state": 42,
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "opencv": cv2.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sk_ver,
                "torch": torch_ver,
                "cuda_available": cuda,
            },
            **extra,
        }
        exporter.save_json(manifest, "manifest.json")

    def _load_still(self, image_path: str):
        """Read an image as RGB, strip letterbox bars, and return
        (full-resolution frame, analysis frame at max_resolution)."""
        frame_bgr = cv2.imread(image_path)
        if frame_bgr is None:
            # cv2.imread cannot open non-ASCII paths on Windows
            try:
                data = np.fromfile(image_path, dtype=np.uint8)
                frame_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            except Exception:
                frame_bgr = None
        if frame_bgr is None:
            raise ValueError(f"Could not load image: {image_path}")
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Strip letterbox bars from stills too (same rationale as video)
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        rows, cols = gray.mean(axis=1), gray.mean(axis=0)

        def _edge(vals):
            n = 0
            for v in vals:
                if v < 14.0:
                    n += 1
                else:
                    break
            return n

        t_, b_ = _edge(rows), _edge(rows[::-1])
        l_, r_ = _edge(cols), _edge(cols[::-1])
        H_, W_ = frame_rgb.shape[:2]
        if 4 <= (t_ + b_) <= 0.35 * H_ or 4 <= (l_ + r_) <= 0.35 * W_:
            t_ = t_ if 4 <= (t_ + b_) <= 0.35 * H_ else 0
            b_ = b_ if t_ or (4 <= (t_ + b_) <= 0.35 * H_) else 0
            l_ = l_ if 4 <= (l_ + r_) <= 0.35 * W_ else 0
            r_ = r_ if l_ or (4 <= (l_ + r_) <= 0.35 * W_) else 0
            frame_rgb = frame_rgb[t_:H_ - b_ if b_ else H_, l_:W_ - r_ if r_ else W_]

        h, w = frame_rgb.shape[:2]
        if min(h, w) > self.pc.max_resolution:
            sc_ = self.pc.max_resolution / min(h, w)
            frame_analyze = cv2.resize(frame_rgb, (0, 0), fx=sc_, fy=sc_)
        else:
            frame_analyze = frame_rgb
        return frame_rgb, frame_analyze

    def process_path(self, path: str, progress_callback=None) -> Dict:
        """One entry point for the GUI and scripts: a video file, a single
        image, or a folder of images (analysed as one image set)."""
        kind = media_kind(path)
        if kind == "image_set":
            return self.process_image_set(path, progress_callback=progress_callback)
        if kind == "image":
            return self.process_image(path, progress_callback=progress_callback)
        return self.process_video(path, progress_callback=progress_callback)

    def process_image_set(self, folder: str, progress_callback=None) -> Dict:
        """
        Analyse every image directly inside `folder` as one title.

        Each image becomes one row of Data/scenes.csv (scene_index = image
        order, a nominal 1 s duration so every image weighs the same), with
        the same per-frame measurement as a video keyframe. Temporal metrics
        are not computed: image order carries no time. The output therefore
        aggregates and compares like any video title.
        """
        self._init_engines()
        images = list_images(folder)
        if not images:
            raise ValueError(f"No images in {folder}")
        set_name = safe_name(os.path.basename(os.path.normpath(folder)))
        out_dir = os.path.join(self.output_root, set_name)
        ensure_dir(out_dir)
        exporter = Exporter(out_dir)

        need_palettes = self.oc.export_scene_palettes or self.oc.export_csv
        k_pal = self.pc.palette_k
        n_workers = self._scene_workers()
        pool = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None

        def _measure(frame_analyze, roi_mask, W):
            m = analyze_frame_metrics(frame_analyze, roi_mask, saliency_map=W,
                                      diversity_k=12,
                                      achromatic_chroma=self.pc.achromatic_chroma)
            pal = None
            if need_palettes:
                full_mask = np.ones(frame_analyze.shape[:2], dtype=np.uint8)
                c_rgb, c_lab, props_w, _ = roi_palette_kmeans(frame_analyze, roi_mask, k=k_pal, saliency_map=W)
                _, _, props_p, _ = roi_palette_kmeans(frame_analyze, roi_mask, k=k_pal, saliency_map=None)
                c_dom_rgb, c_dom_lab, props_dom, _ = roi_palette_kmeans(frame_analyze, full_mask, k=k_pal, saliency_map=None)
                pal = (c_rgb, c_lab, props_w, props_p, c_dom_rgb, c_dom_lab, props_dom)
            return m, pal

        rows, palette_data, dominant_palette_data = [], [], []
        summaries_sal, summaries_dom = [], []
        pending = collections.deque()

        def _finish(ctx, m, pal):
            j, name = ctx["j"], ctx["name"]
            frame_rgb, frame_analyze = ctx["frame_rgb"], ctx["frame_analyze"]
            W, roi_mask, saliency_map = ctx["W"], ctx["roi_mask"], ctx["saliency_map"]
            m["frames_sampled"] = 1
            m["avg_L_sd_within"] = np.nan
            m["avg_C_sd_within"] = np.nan
            _L = m.get("avg_L", np.nan)
            m["low_signal"] = bool((not np.isfinite(_L)) or
                                   _L < float(getattr(self.pc, "low_signal_L", 5.0)))
            tag = f"I{j:04d}_{os.path.splitext(safe_name(name))[0]}"
            if self.oc.export_frames:
                exporter.save_image(frame_rgb, fig_name(tag, "original"), aesthetic=True)
            if self.oc.export_overlays:
                overlay = self.reporter.create_aesthetic_overlay(frame_rgb, roi_mask)
                exporter.save_image(overlay, fig_name(tag, "overlay"), research=True)
            pal_sal = None
            if pal is not None:
                c_rgb, c_lab, props_w, props_p, c_dom_rgb, c_dom_lab, props_dom = pal
            if self.oc.export_scene_palettes:
                pal_sal = palette_strip_weighted(c_lab, props_w)
                exporter.save_image(pal_sal, fig_name(tag, "palette_saliency"), aesthetic=True)
                pal_dom = palette_strip_weighted(c_dom_lab, props_dom)
                exporter.save_image(pal_dom, fig_name(tag, "palette_dominant"), aesthetic=True)
            if self.oc.export_methodology and pal_sal is not None:
                grid = self.reporter.create_methodology_grid(frame_analyze, saliency_map, W, pal_sal)
                exporter.save_image(grid, fig_name(tag, "methodology"), research=True)
            rows.append({"video": set_name, "scene_index": j,
                         "start_time": float(j), "end_time": float(j + 1),
                         "image": name, **m})
            if self.oc.export_csv:
                for idx, (rgb_val, lab_val, pw, pp) in enumerate(zip(c_rgb, c_lab, props_w, props_p)):
                    palette_data.append([set_name, j, idx, *rgb_val, *lab_val, pw, pp])
                for idx, (rgb_val, lab_val, dom_prop) in enumerate(zip(c_dom_rgb, c_dom_lab, props_dom)):
                    dominant_palette_data.append({
                        "video": set_name, "scene_index": j, "idx": idx,
                        "R": int(rgb_val[0]), "G": int(rgb_val[1]), "B": int(rgb_val[2]),
                        "L": float(lab_val[0]), "a": float(lab_val[1]), "b": float(lab_val[2]),
                        "weight": float(dom_prop)})
            if self.oc.export_barcode_saliency:
                summaries_sal.append({"duration": 1.0,
                                      "color": saliency_weighted_mean_rgb(frame_analyze, W, roi_mask)})
            if self.oc.export_barcode_dominant:
                summaries_dom.append({"duration": 1.0,
                                      "color": frame_analyze.mean(axis=(0, 1)).astype(np.uint8)})

        def _drain(keep):
            while len(pending) > keep:
                ctx, fut = pending.popleft()
                m, pal = fut.result() if pool is not None else fut
                _finish(ctx, m, pal)

        n = len(images)
        try:
            for j, path in enumerate(images):
                if progress_callback:
                    progress_callback(0.05 + 0.85 * j / n, f"Image {j+1}/{n}")
                try:
                    frame_rgb, frame_analyze = self._load_still(path)
                except ValueError as e:
                    print(e)
                    continue
                saliency_map = self.saliency_engine.compute(frame_analyze)
                W = self._build_weight_map(frame_analyze, saliency_map)
                roi_mask = self._roi_from_weights(W)
                ctx = {"j": j, "name": os.path.basename(path), "frame_rgb": frame_rgb,
                       "frame_analyze": frame_analyze, "saliency_map": saliency_map,
                       "W": W, "roi_mask": roi_mask}
                fut = pool.submit(_measure, frame_analyze, roi_mask, W) if pool is not None \
                    else _measure(frame_analyze, roi_mask, W)
                pending.append((ctx, fut))
                _drain(n_workers if pool is not None else 0)
            _drain(0)
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)

        if progress_callback:
            progress_callback(0.92, "Writing tables...")
        df = pd.DataFrame(rows)
        if self.oc.export_csv and rows:
            exporter.save_csv(df, "scenes.csv")
            if palette_data:
                exporter.save_csv(palette_data, "palettes.csv")
            if dominant_palette_data:
                exporter.save_csv(pd.DataFrame(dominant_palette_data), "dominant_palettes.csv")

        def _strip(sums, height=200, width=3000):
            bc = np.zeros((height, width, 3), dtype=np.uint8)
            if not sums:
                return bc
            edges = np.linspace(0, width, len(sums) + 1).round().astype(int)
            for k_, s_ in enumerate(sums):
                bc[:, edges[k_]:max(edges[k_] + 1, edges[k_ + 1]), :] = s_["color"]
            return bc

        if summaries_sal:
            exporter.save_image(_strip(summaries_sal), f"{set_name}_Barcode_Saliency.png", aesthetic=True)
        if summaries_dom:
            exporter.save_image(_strip(summaries_dom), f"{set_name}_Barcode_Dominant.png", aesthetic=True)

        if self.oc.save_data_vis and rows and "hue_hist" in df.columns:
            try:
                H = np.vstack([np.asarray(_hist_from_cell(h_), dtype=float) for h_ in df["hue_hist"]])
                wts = 1.0 - df["achromatic_share"].fillna(0).to_numpy(dtype=float)
                hist = (H * wts[:, None]).sum(axis=0)
                if hist.sum() > 0:
                    hist = hist / hist.sum()
                ach = float(df["achromatic_share"].mean())
                _hue_plots(exporter, hist,
                           f"({n} images; saliency weighted; {100*ach:.0f}% achromatic excluded)",
                           rose_only=True)
            except Exception as e:
                print(f"Hue chart skipped: {e}")

        self._write_manifest(exporter, folder, {"type": "image_set", "n_images": len(rows)})
        exporter.flush()
        if progress_callback:
            progress_callback(1.0, "Done!")
        return {"status": "completed", "type": "image_set", "images": len(rows),
                "output_dir": out_dir, **self.saliency_status()}

    def process_image(self, image_path: str, progress_callback=None) -> Dict:
        """
        Main entry point for processing a single image.
        """
        self._init_engines()

        img_name = safe_name(os.path.basename(image_path))
        img_base_name = os.path.splitext(img_name)[0]
        out_dir = os.path.join(self.output_root, img_base_name)
        ensure_dir(out_dir)

        exporter = Exporter(out_dir)

        if progress_callback:
            progress_callback(0.1, f"Loading Image {img_name}...")
        frame_rgb, frame_analyze = self._load_still(image_path)

        if progress_callback:
            progress_callback(0.3, "Computing Saliency...")

        # Saliency Calculation
        saliency_map = self.saliency_engine.compute(frame_analyze)

        # Weighting (center/contrast/chroma modulators per profile config)
        W = self._build_weight_map(frame_analyze, saliency_map)

        # ROI Thresholding
        roi_mask = self._roi_from_weights(W)

        if progress_callback:
            progress_callback(0.6, "Analyzing Colors...")

        # Metrics
        metrics = analyze_frame_metrics(
            frame_analyze,
            roi_mask,
            saliency_map=W,
            diversity_k=12,
            achromatic_chroma=self.pc.achromatic_chroma,
        )
        
        tag = img_base_name
        
        # --- EXPORTS ---
        if self.oc.export_frames:
            exporter.save_image(frame_rgb, fig_name(tag, "original"), aesthetic=True)

        if self.oc.export_overlays:
            overlay = self.reporter.create_aesthetic_overlay(frame_rgb, roi_mask)
            exporter.save_image(overlay, fig_name(tag, "overlay"), research=True)
        # Palettes: cluster ONCE per variant, render strips from the centers
        # (previously each strip re-ran K-Means internally).
        need_palettes = self.oc.export_scene_palettes or self.oc.export_csv
        pal_sal = None
        if need_palettes:
            full_mask = np.ones(frame_analyze.shape[:2], dtype=np.uint8)
            c_rgb, c_lab, props_w, _ = roi_palette_kmeans(frame_analyze, roi_mask, k=self.pc.palette_k, saliency_map=W)
            _, _, props_p, _ = roi_palette_kmeans(frame_analyze, roi_mask, k=self.pc.palette_k, saliency_map=None)
            c_dom_rgb, c_dom_lab, props_dom, _ = roi_palette_kmeans(frame_analyze, full_mask, k=self.pc.palette_k, saliency_map=None)

        if self.oc.export_scene_palettes:
            # 1. Saliency-oriented Palette (Visuals_Aesthetic AND Data/Visuals)
            pal_sal = palette_strip_weighted(c_lab, props_w)
            exporter.save_image(pal_sal, fig_name(tag, "palette_saliency"), aesthetic=True)
            exporter.save_image(pal_sal, fig_name(tag, "palette_saliency"), data_visual=True)

            # 2. Global Dominant Palette
            pal_dom = palette_strip_weighted(c_dom_lab, props_dom)
            exporter.save_image(pal_dom, fig_name(tag, "palette_dominant"), aesthetic=True)

            # 3. Comparison Stack (Visuals_Aesthetic)
            h, w, c = pal_sal.shape
            divider = np.zeros((int(h/4), w, c), dtype=np.uint8)
            pal_comp = np.vstack([pal_sal, divider, pal_dom])
            exporter.save_image(pal_comp, fig_name(tag, "palette_comparison"), aesthetic=True)

        # Methodology Figure
        if self.oc.export_methodology and pal_sal is not None:
            grid = self.reporter.create_methodology_grid(frame_analyze, saliency_map, W, pal_sal)
            exporter.save_image(grid, fig_name(tag, "methodology"), research=True)

        # Text Narrative
        txt_report = []
        if self.oc.export_txt:
            narrative = self.reporter.generate_narrative(0, "Image", metrics)
            txt_report.append(narrative)

            report_dir = os.path.join(out_dir, "Reports")
            ensure_dir(report_dir)
            with open(os.path.join(report_dir, "analysis_report.txt"), "w", encoding="utf-8") as f:
                f.write(narrative)

        # Data Collection
        row = {
            "image": img_name,
            **metrics
        }

        if self.oc.export_csv:
            exporter.save_csv(pd.DataFrame([row]), "image_metrics.csv")

            palette_data = []
            dominant_palette_data = []
            for idx, (rgb_val, lab_val, pw, pp) in enumerate(zip(c_rgb, c_lab, props_w, props_p)):
                palette_data.append([img_name, idx, *rgb_val, *lab_val, pw, pp])
            for idx, (rgb_val, lab_val, dom_prop) in enumerate(zip(c_dom_rgb, c_dom_lab, props_dom)):
                dominant_palette_data.append({
                    "image": img_name,
                    "idx": idx,
                    "R": int(rgb_val[0]),
                    "G": int(rgb_val[1]),
                    "B": int(rgb_val[2]),
                    "L": float(lab_val[0]),
                    "a": float(lab_val[1]),
                    "b": float(lab_val[2]),
                    "weight": float(dom_prop),
                })
            exporter.save_csv(palette_data, "image_palette.csv")
            exporter.save_csv(pd.DataFrame(dominant_palette_data), "image_palette_dominant.csv")

        # Hue Rose for Image
        if self.oc.save_data_vis and 'hue_hist' in metrics:
            _hue_plots(exporter, np.asarray(metrics['hue_hist'], dtype=float),
                       f"(saliency weighted; {100*metrics.get('achromatic_share', 0):.0f}% achromatic excluded)",
                       rose_only=True)

        self._write_manifest(exporter, image_path, {"type": "image"})
        exporter.flush()

        if progress_callback:
            progress_callback(1.0, "Done!")
        return {"status": "completed", "type": "image",
                "output_dir": out_dir, **self.saliency_status()}

    def process_video(self, video_path: str, progress_callback=None) -> Dict:
        """
        Main entry point for processing a single video.
        """
        self._init_engines()
        
        vid_name = safe_name(os.path.basename(video_path))
        video_out_dir = os.path.join(self.output_root, vid_name)
        ensure_dir(video_out_dir)
        
        exporter = Exporter(video_out_dir)
        
        # Colour encoding of the source (range, transfer, primaries). OpenCV
        # decodes HDR (PQ/HLG) to 8-bit without tone mapping, so such footage
        # would be measured washed out: say so loudly rather than silently.
        colour = probe_colour(video_path)
        if colour.get("hdr") and progress_callback:
            progress_callback(0, f"WARNING: {vid_name} is HDR ({colour.get('color_transfer')}); "
                                 "colours are decoded without tone mapping. Use an SDR "
                                 "version for comparable measurements.")

        # 1. Detect Scenes
        if progress_callback:
            progress_callback(0, f"Detecting scenes for {vid_name}...")
        
        extractor = SceneExtractor(
            video_path, 
            sensitivity=self.pc.cut_sensitivity, 
            min_scene_seconds=self.pc.min_scene_duration,
            downscale_to=self.pc.max_resolution,
            speed_multiplier=self.pc.speed_multiplier
        )
        
        def _scene_cb(pct, msg):
            if progress_callback:
                progress_callback(pct * 0.2, msg) # First 20% is detection
                
        scenes = extractor.detect_scenes(progress_callback=_scene_cb)
        
        # Letterbox / pillarbox detection — ALWAYS on, for every profile.
        # Black bars are not art direction; leaving them in depresses the
        # unweighted "dominant" statistics and inflates the saliency guidance
        # delta. Cinematic sources are letterboxed far more often than gameplay
        # capture, so this would otherwise bias games-vs-films comparisons.
        letterbox = (0, 0, 0, 0)
        try:
            letterbox = extractor.estimate_letterbox()
            if any(letterbox):
                if progress_callback:
                    progress_callback(0.2, f"Cropping letterbox {letterbox}...")
        except Exception as e:
            print(f"Letterbox detection failed: {e}")

        def _crop(img):
            return extractor.apply_crop(img, letterbox)

        # HUD Detection (Gameplay Mode)
        hud_mask = None
        if self.pc.detect_hud:
            if progress_callback:
                progress_callback(0.2, "Detecting Static HUD...")
            try:
                # Use a few more samples for robustness
                hud_mask = extractor.estimate_static_overlay_mask(sample_frames=40)
                # keep the mask aligned with the cropped analysis frames
                hud_mask = _crop(hud_mask)
            except Exception as e:
                print(f"HUD detection failed: {e}")
                hud_mask = None

        # Manual HUD regions (exact, reproducible; complements auto-detection
        # for sweeping bars / bare text that temporal statistics cannot find)
        manual_regions = getattr(self.pc, "hud_regions", None)
        if manual_regions:
            probe, _ = extractor.get_keyframe(scenes[0]) if scenes else (None, 0)
            probe = _crop(probe) if probe is not None else None
            if probe is not None:
                mh, mw = probe.shape[:2]
                if hud_mask is None:
                    hud_mask = np.ones((mh, mw), dtype=np.uint8)
                elif hud_mask.shape[:2] != (mh, mw):
                    hud_mask = cv2.resize(hud_mask, (mw, mh),
                                          interpolation=cv2.INTER_NEAREST)
                for reg in manual_regions:
                    try:
                        x0, y0, x1, y1 = [float(v) for v in reg]
                    except Exception:
                        continue
                    a = int(max(0, min(1, y0)) * mh)
                    b = int(max(0, min(1, y1)) * mh)
                    c = int(max(0, min(1, x0)) * mw)
                    d = int(max(0, min(1, x1)) * mw)
                    if b > a and d > c:
                        hud_mask[a:b, c:d] = 0

        # Diagnostic: show exactly what was excluded, so HUD masking is
        # auditable instead of an invisible transformation of the data.
        if hud_mask is not None and self.oc.save_data_vis:
            try:
                probe, _ = extractor.get_keyframe(scenes[0]) if scenes else (None, 0)
                probe = _crop(probe) if probe is not None else None
                if probe is not None:
                    hm = cv2.resize(hud_mask, (probe.shape[1], probe.shape[0]),
                                    interpolation=cv2.INTER_NEAREST)
                    vis = probe.copy()
                    red = np.zeros_like(vis)
                    red[..., 0] = 255
                    excl = (hm == 0)
                    vis[excl] = (0.45 * vis[excl] + 0.55 * red[excl]).astype(np.uint8)
                    pct = 100.0 * float((hm == 0).mean())
                    cv2.putText(vis, f"HUD masked: {pct:.1f}% (red)", (12, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    exporter.save_image(vis, "HUD_Mask_Diagnostic.png", research=True)
            except Exception as e:
                print(f"HUD diagnostic export failed: {e}")
        
        # Resume Check.
        # old_df is loaded ONCE here and carried through: checkpoints and the
        # final save always write old_df + new rows. (Previously checkpoints
        # overwrote scenes.csv with only the new rows, so resuming a run
        # destroyed all earlier results.)
        processed_indices = set()
        old_df = None
        csv_path = os.path.join(video_out_dir, "Data", "scenes.csv")
        legacy_csv = os.path.join(video_out_dir, "Data", "tables", "scenes.csv")
        if not os.path.exists(csv_path) and os.path.exists(legacy_csv):
            csv_path = legacy_csv
        if self.pc.resume_run and os.path.exists(csv_path):
            try:
                old_df = pd.read_csv(csv_path)
                processed_indices = set(old_df["scene_index"].tolist())
            except Exception:
                old_df = None

        results = []
        palette_data = []
        dominant_palette_data = []
        txt_report = []
        
        # Accumulators for Barcodes
        summaries_sal = [] # Saliency Weighted
        summaries_dom = [] # Simple Dominant (Average)

        total_scenes = len(scenes)
        max_sc = int(getattr(self.pc, "max_scenes", 0) or 0)
        if max_sc and total_scenes > max_sc:
            # Spread across the whole title rather than the first few
            # segments (usually logos and opening titles).
            pick = np.unique(np.linspace(0, total_scenes - 1, max_sc).round().astype(int))
            scenes = [scenes[j] for j in pick]
            total_scenes = len(scenes)

        t_loop_start = time.time()
        n_done = 0

        # Three-stage scene pipeline.
        #   A (this thread, in order): decode frames, saliency, weight maps.
        #     The saliency model owns the GPU, so this stays sequential.
        #   B (worker threads): per-frame colour metrics and the three palette
        #     fits. Pure NumPy/OpenCV/scikit-learn; they release the GIL.
        #   C (this thread, in scene order): averaging, exports, rows.
        # Each scene goes through exactly the same calls as a sequential run,
        # so the numbers are identical; only wall-clock time changes.
        n_workers = self._scene_workers()
        pool = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
        pending = collections.deque()
        max_pending = n_workers + 1
        need_palettes = self.oc.export_scene_palettes or self.oc.export_csv
        n_extra = max(1, int(getattr(self.pc, "frames_per_scene", 1))) - 1
        k_pal = self.pc.palette_k
        ach_c = self.pc.achromatic_chroma

        def _measure(samples):
            ms = [analyze_frame_metrics(f_, r_, saliency_map=w_, diversity_k=12,
                                        content_mask=hud_mask,
                                        achromatic_chroma=ach_c)
                  for f_, r_, w_ in samples]
            pal = None
            if need_palettes:
                f0, r0, w0 = samples[0]
                full_mask = np.ones(f0.shape[:2], dtype=np.uint8)
                c_rgb, c_lab, props_w, _ = roi_palette_kmeans(f0, r0, k=k_pal, saliency_map=w0)
                _, _, props_p, _ = roi_palette_kmeans(f0, r0, k=k_pal, saliency_map=None)
                c_dom_rgb, c_dom_lab, props_dom, _ = roi_palette_kmeans(f0, full_mask, k=k_pal, saliency_map=None)
                pal = (c_rgb, c_lab, props_w, props_p, c_dom_rgb, c_dom_lab, props_dom)
            return ms, pal

        def _finish(ctx, ms, pal):
            nonlocal n_done
            i, sc, ts_mid = ctx["i"], ctx["sc"], ctx["ts_mid"]
            frame_rgb, frame_analyze = ctx["frame_rgb"], ctx["frame_analyze"]
            saliency_map, W, roi_mask = ctx["saliency_map"], ctx["W"], ctx["roi_mask"]

            metrics = ms[0]
            # Multi-frame scene sampling: a single midpoint frame is one
            # arbitrary instant standing in for the whole shot, so extra
            # frames across the scene are averaged in.
            if ctx["multi"]:
                if len(ms) > 1:
                    # Within-scene spread BEFORE collapsing to the mean: direct
                    # evidence of how much one keyframe would misrepresent it.
                    spread = {
                        "avg_L_sd_within": float(np.nanstd([m["avg_L"] for m in ms], ddof=0)),
                        "avg_C_sd_within": float(np.nanstd([m["avg_C"] for m in ms], ddof=0)),
                    }
                    metrics = self._average_metrics(ms)
                    metrics.update(spread)
                metrics["frames_sampled"] = len(ms)
            else:
                metrics["frames_sampled"] = 1
                metrics["avg_L_sd_within"] = np.nan
                metrics["avg_C_sd_within"] = np.nan

            # Scene-quality flag (fades, black frames, title cards)
            _L = metrics.get("avg_L", np.nan)
            metrics["low_signal"] = bool(
                (not np.isfinite(_L)) or _L < float(getattr(self.pc, "low_signal_L", 5.0))
            )

            tag = scene_tag(i, float(sc.start_time), float(sc.end_time))

            # --- EXPORTS ---
            if self.oc.export_frames:
                exporter.save_image(frame_rgb, fig_name(tag, "original"), aesthetic=True)

            if self.oc.export_overlays:
                overlay = self.reporter.create_aesthetic_overlay(frame_rgb, roi_mask)
                exporter.save_image(overlay, fig_name(tag, "overlay"), research=True)

            pal_sal = None
            if pal is not None:
                c_rgb, c_lab, props_w, props_p, c_dom_rgb, c_dom_lab, props_dom = pal

            if self.oc.export_scene_palettes:
                pal_sal = palette_strip_weighted(c_lab, props_w)
                exporter.save_image(pal_sal, fig_name(tag, "palette_saliency"), aesthetic=True)
                exporter.save_image(pal_sal, fig_name(tag, "palette_saliency"), data_visual=True)

                pal_dom = palette_strip_weighted(c_dom_lab, props_dom)
                exporter.save_image(pal_dom, fig_name(tag, "palette_dominant"), aesthetic=True)

                h, w, c = pal_sal.shape
                divider = np.zeros((int(h/4), w, c), dtype=np.uint8)
                pal_comp = np.vstack([pal_sal, divider, pal_dom])
                exporter.save_image(pal_comp, fig_name(tag, "palette_comparison"), aesthetic=True)

            if self.oc.export_methodology and pal_sal is not None:
                grid = self.reporter.create_methodology_grid(frame_analyze, saliency_map, W, pal_sal)
                exporter.save_image(grid, fig_name(tag, "methodology"), research=True)

            if self.oc.export_txt:
                narrative = self.reporter.generate_narrative(i, f"{ts_mid:.2f}s", metrics)
                txt_report.append(narrative)

            row = {
                "video": vid_name,
                "scene_index": i,
                "start_time": sc.start_time,
                "end_time": sc.end_time,
                **metrics
            }
            results.append(row)

            if self.oc.export_csv:
                for idx, (rgb_val, lab_val, pw, pp) in enumerate(zip(c_rgb, c_lab, props_w, props_p)):
                    palette_data.append([vid_name, i, idx, *rgb_val, *lab_val, pw, pp])
                for idx, (rgb_val, lab_val, dom_prop) in enumerate(zip(c_dom_rgb, c_dom_lab, props_dom)):
                    dominant_palette_data.append({
                        "video": vid_name,
                        "scene_index": i,
                        "idx": idx,
                        "R": int(rgb_val[0]),
                        "G": int(rgb_val[1]),
                        "B": int(rgb_val[2]),
                        "L": float(lab_val[0]),
                        "a": float(lab_val[1]),
                        "b": float(lab_val[2]),
                        "weight": float(dom_prop),
                    })

            if self.oc.export_barcode_saliency:
                avg_sal = saliency_weighted_mean_rgb(frame_analyze, W, roi_mask)
                summaries_sal.append({"duration": sc.end_time - sc.start_time, "color": avg_sal})

            if self.oc.export_barcode_dominant:
                avg_dom = frame_analyze.mean(axis=(0,1)).astype(np.uint8)
                summaries_dom.append({"duration": sc.end_time - sc.start_time, "color": avg_dom})

            n_done += 1

            # Checkpointing: always merge with pre-existing rows so a resumed
            # run never loses earlier data.
            if i % 5 == 0 and self.oc.export_csv:
                ckpt = pd.DataFrame(results)
                if old_df is not None:
                    ckpt = pd.concat([old_df, ckpt]).drop_duplicates(subset=['scene_index']).sort_values('scene_index')
                exporter.save_csv(ckpt, "scenes.csv")

        def _drain(keep):
            while len(pending) > keep:
                ctx, fut = pending.popleft()
                ms, pal = fut.result() if pool is not None else fut
                _finish(ctx, ms, pal)

        try:
            for i, sc in enumerate(scenes):
                if i in processed_indices:
                    continue

                if progress_callback:
                    # 20% to 90% is processing; include ETA once we have a sample
                    pct = 0.2 + (0.7 * (i / total_scenes))
                    msg = f"Analyzing Scene {i+1}/{total_scenes}"
                    if n_done >= 2:
                        per_scene = (time.time() - t_loop_start) / n_done
                        remaining = per_scene * (total_scenes - i)
                        msg += f"  (ETA {int(remaining//60)}m {int(remaining%60):02d}s)"
                    progress_callback(pct, msg)

                # Get Frame (letterbox removed before ANY measurement)
                frame_rgb, ts_mid = extractor.get_keyframe(sc)
                frame_rgb = _crop(frame_rgb)

                h, w = frame_rgb.shape[:2]
                if min(h, w) > self.pc.max_resolution:
                    scale = self.pc.max_resolution / min(h, w)
                    frame_analyze = cv2.resize(frame_rgb, (0,0), fx=scale, fy=scale)
                else:
                    frame_analyze = frame_rgb

                # Motion reference frame (only fetched if motion weighting is on)
                motion_ref = None
                if getattr(self.pc, "weight_motion", False):
                    ref_rgb, _ = extractor.get_frame_at_time(ts_mid + 0.15)
                    ref_rgb = _crop(ref_rgb)
                    if ref_rgb is not None:
                        if ref_rgb.shape[:2] != frame_analyze.shape[:2]:
                            ref_rgb = cv2.resize(ref_rgb, (frame_analyze.shape[1], frame_analyze.shape[0]))
                        motion_ref = ref_rgb

                # Weighting: saliency x configured modulators, HUD zeroed BEFORE
                # the ROI percentile so a bright HUD cannot distort the threshold.
                saliency_map = self.saliency_engine.compute(frame_analyze)
                W = self._build_weight_map(frame_analyze, saliency_map,
                                           motion_ref_rgb=motion_ref,
                                           keep_mask=hud_mask)
                roi_mask = self._roi_from_weights(W, keep_mask=hud_mask)
                samples = [(frame_analyze, roi_mask, W)]

                multi = n_extra > 0 and sc.end_time > sc.start_time
                if multi:
                    # interior sample points, excluding the boundaries and the
                    # midpoint already measured
                    fracs = np.linspace(0.0, 1.0, n_extra + 2)[1:-1]
                    span = sc.end_time - sc.start_time
                    for fr in fracs:
                        t_s = sc.start_time + span * float(fr)
                        if abs(t_s - ts_mid) < 1e-3:
                            continue
                        f_rgb, _ = extractor.get_frame_at_time(t_s)
                        if f_rgb is None:
                            continue
                        f_rgb = _crop(f_rgb)
                        if min(f_rgb.shape[:2]) > self.pc.max_resolution:
                            s_ = self.pc.max_resolution / min(f_rgb.shape[:2])
                            f_rgb = cv2.resize(f_rgb, (0, 0), fx=s_, fy=s_)
                        if f_rgb.shape[:2] != frame_analyze.shape[:2]:
                            f_rgb = cv2.resize(f_rgb, (frame_analyze.shape[1], frame_analyze.shape[0]))
                        # Same weighting recipe as the midpoint frame (motion
                        # included when enabled): one instrument for all frames.
                        f_motion = None
                        if getattr(self.pc, "weight_motion", False):
                            f_ref, _ = extractor.get_frame_at_time(t_s + 0.15)
                            f_ref = _crop(f_ref)
                            if f_ref is not None:
                                f_motion = cv2.resize(f_ref, (f_rgb.shape[1], f_rgb.shape[0]))
                        f_sal = self.saliency_engine.compute(f_rgb)
                        f_W = self._build_weight_map(f_rgb, f_sal, motion_ref_rgb=f_motion,
                                                     keep_mask=hud_mask)
                        f_roi = self._roi_from_weights(f_W, keep_mask=hud_mask)
                        samples.append((f_rgb, f_roi, f_W))

                ctx = {"i": i, "sc": sc, "ts_mid": ts_mid, "multi": multi,
                       "frame_rgb": frame_rgb, "frame_analyze": frame_analyze,
                       "saliency_map": saliency_map, "W": W, "roi_mask": roi_mask}
                fut = pool.submit(_measure, samples) if pool is not None else _measure(samples)
                pending.append((ctx, fut))
                _drain(max_pending - 1 if pool is not None else 0)
            _drain(0)
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)

        # --- FINAL AGGREGATION (90% - 100%) ---
        if progress_callback:
            progress_callback(0.9, "Generating Final Reports...")
        
        # Save CSVs (old_df was captured before processing; checkpoints already
        # merged, but write the authoritative final union here)
        df_results = pd.DataFrame(results)
        if results:
            # Temporal/pacing metrics are computed on the COMPLETE, ordered set
            # of scenes (including any resumed from a previous run), because a
            # transition metric needs the actual preceding scene.
            merged_rows = results
            if old_df is not None:
                seen = {int(r["scene_index"]) for r in results}
                old_rows = [r for r in old_df.to_dict("records")
                            if int(r.get("scene_index", -1)) not in seen]
                merged_rows = old_rows + results
            annotated = temporal_annotate(merged_rows, duration=extractor.duration)
            df_results = pd.DataFrame(annotated).sort_values("scene_index")

        if self.oc.export_csv:
            if results:
                final_df = df_results
                exporter.save_csv(final_df, "scenes.csv")
                    
            if palette_data:
                exporter.save_csv(palette_data, "palettes.csv") 
            if dominant_palette_data:
                exporter.save_csv(pd.DataFrame(dominant_palette_data), "dominant_palettes.csv")

        # Save Text Report (Fix: Ensure Dir)
        if self.oc.export_txt and txt_report:
            report_dir = os.path.join(video_out_dir, "Reports")
            ensure_dir(report_dir)
            
            # Generate Global Summary
            global_summary = self.reporter.generate_global_narrative(df_results)
            full_report = [global_summary, "\n--- SCENE BREAKDOWN ---\n"] + txt_report
            
            with open(os.path.join(report_dir, "analysis_report.txt"), "w", encoding="utf-8") as f:
                f.write("\n\n".join(full_report))

        # Generate Barcodes (Comparative)
        if summaries_sal:
            def _make_bc(sums):
                total_dur = sum(s['duration'] for s in sums)
                bc_width = 3000
                bc = np.zeros((200, bc_width, 3), dtype=np.uint8)
                x_pos = 0.0
                for s in sums:
                    w_px = (s['duration'] / total_dur) * bc_width
                    w_int = max(1, int(round(w_px)))
                    start = int(x_pos)
                    end = min(bc_width, start + w_int)
                    bc[:, start:end, :] = s['color']
                    x_pos += w_px
                return bc

            if self.oc.export_barcode_saliency:
                bc_sal = _make_bc(summaries_sal)
                exporter.save_image(bc_sal, f"{vid_name}_Barcode_Saliency.png", aesthetic=True)
            
            if self.oc.export_barcode_dominant:
                bc_dom = _make_bc(summaries_dom)
                exporter.save_image(bc_dom, f"{vid_name}_Barcode_Dominant.png", aesthetic=True)

        # Generate Full-Length Color Script (High-Res 5-Color Art Piece)
        if getattr(self.oc, 'export_color_script', False) and results and palette_data:
            if progress_callback:
                progress_callback(0.95, "Building High-Res 5-Color Script...")
            try:
                total_dur = sum((r['end_time'] - r['start_time']) for r in results)
                target_height = 2160 # 4K High-Res Art Piece
                max_width = 24000
                scale_px_per_sec = min(200, max_width / max(1e-6, total_dur))
                
                # Group palette data by scene_index
                # format: [vid_name, i, idx, R, G, B, L, A, B_val, p]
                scene_palettes = {}
                for row in palette_data:
                    si = row[1]
                    rgb = (row[3], row[4], row[5])
                    p = row[9]
                    if si not in scene_palettes:
                        scene_palettes[si] = []
                    scene_palettes[si].append((p, rgb))
                    
                script_slices = []
                bands = 5
                band_h = target_height // bands
                
                for r in results:
                    dur = r['end_time'] - r['start_time']
                    w_px = max(1, int(round(dur * scale_px_per_sec)))
                    si = r['scene_index']
                    
                    # Create empty slice
                    slice_img = np.zeros((target_height, w_px, 3), dtype=np.uint8)
                    
                    if si in scene_palettes:
                        # Sort by proportion descending, take top 5
                        colors = sorted(scene_palettes[si], key=lambda x: x[0], reverse=True)[:bands]
                        # If fewer than 5 colors, pad with the last color
                        while len(colors) > 0 and len(colors) < bands:
                            colors.append(colors[-1])
                        
                        if colors:
                            for idx_b in range(bands):
                                rgb = colors[idx_b][1]
                                y_start = idx_b * band_h
                                y_end = target_height if idx_b == bands - 1 else (idx_b + 1) * band_h
                                slice_img[y_start:y_end, :, :] = rgb
                    
                    script_slices.append(slice_img)
                
                if script_slices:
                    color_script_img = np.hstack(script_slices)
                    exporter.save_image(color_script_img, f"{vid_name}_Full_Color_Script.png", aesthetic=True)
            except Exception as e:
                print(f"Failed to generate Color Script: {e}")

        # Generate Global Charts (New)
        if self.oc.save_data_vis and not df_results.empty:
            # 1. Hue Histogram — over ALL scenes (including any resumed from a
            # previous run), excluding low-signal scenes, each weighted by its
            # duration and its chromatic (non-achromatic) share.
            hue_hist = np.zeros(HUE_BINS)
            for r in df_results.to_dict("records"):
                h = _hist_from_cell(r.get('hue_hist'))
                if h.size != HUE_BINS or bool(r.get('low_signal', False)):
                    continue
                ach = r.get('achromatic_share', np.nan)
                ach = float(ach) if ach is not None and np.isfinite(ach) else 0.0
                dur = max(0.0, float(r.get('end_time', 0)) - float(r.get('start_time', 0)))
                hue_hist += h * dur * (1.0 - ach)
            if hue_hist.sum() > 0:
                hue_hist = hue_hist / hue_hist.sum()
            _hue_plots(exporter, hue_hist, "(saliency weighted, chromatic pixels)")

            # 2. Luma/Chroma Timeline
            fig2, ax2 = plt.subplots(figsize=(12, 5))
            ax2.plot(df_results['start_time'], df_results['avg_L'], label='Luminance', color='black', alpha=0.7)
            ax2.plot(df_results['start_time'], df_results['avg_C'], label='Chroma', color='purple', alpha=0.7)
            ax2.set_title("Luminance & Chroma Dynamics Over Time")
            ax2.legend()
            exporter.save_plot(fig2, "Timeline_LumaChroma.png", research=True)

        self._write_manifest(exporter, video_path, {
            "type": "video",
            "scene_count": total_scenes,
            "scenes_processed_this_run": n_done,
            "hud_mask_used": hud_mask is not None,
            "letterbox_crop": {"top": letterbox[0], "bottom": letterbox[1],
                               "left": letterbox[2], "right": letterbox[3]},
            # Source characteristics: encoding differences (resolution, codec,
            # frame rate, possible HDR) shift measured colour independently of
            # art direction, so they are recorded for the limitations section
            # and can be checked for confounding across groups.
            "source": {
                "width": extractor.width,
                "height": extractor.height,
                "fps": round(float(extractor.fps), 3),
                "duration_s": round(float(extractor.duration), 2),
                "codec_fourcc": extractor.codec_fourcc,
                # ffprobe's reading of the stream; the size/codec heuristic is
                # only used when ffprobe is not installed.
                "colour": colour,
                "hdr": bool(colour["hdr"]) if colour else None,
                "possible_hdr": bool(colour["hdr"]) if colour else bool(
                    extractor.height >= 1440 and
                    str(extractor.codec_fourcc).lower() in ("hev1", "hvc1", "av01")),
            },
        })

        exporter.flush()
        if progress_callback:
            progress_callback(1.0, "Done!")
        return {"status": "completed", "scenes": total_scenes,
                "output_dir": video_out_dir, **self.saliency_status()}
