import os
import sys
import time
import platform
import datetime
import cv2
import numpy as np
import pandas as pd
import warnings
from typing import List, Optional, Generator, Dict

# Suppress K-Means warnings for low-color scenes
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

from core.config import Profile, PROFILES
from core.video import SceneExtractor
from core.saliency import SaliencyEngine
from core.color_metrics import (
    analyze_frame_metrics,
    roi_palette_image,
    roi_palette_kmeans,
    palette_strip_weighted,
    saliency_weighted_mean_rgb,
    rgb_to_lab,
    nearest_palette_index
)
from core.export import Exporter, scene_tag, fig_name
from core.temporal import annotate as temporal_annotate
from core.reporting import AcademicReporter
from core.utils import ensure_dir, safe_name
import matplotlib.pyplot as plt
plt.switch_backend('Agg') # Force non-interactive backend for thread safety

class AnalysisEngine:
    def __init__(self, profile_name: str, output_root: str):
        self.profile: Profile = PROFILES.get(profile_name, PROFILES["Cinematic"])
        self.output_root = output_root
        self.reporter = AcademicReporter()
        
        # Config shortcuts
        self.pc = self.profile.processing
        self.oc = self.profile.outputs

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
            x = np.linspace(-1, 1, cols)
            y = np.linspace(-1, 1, rows)
            xv, yv = np.meshgrid(x, y)
            W *= np.exp(-0.5 * (xv**2 + yv**2) / (0.4**2))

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
                arr = np.vstack([np.asarray(v, dtype=np.float32) for v in vals])
                mean_hist = arr.mean(axis=0)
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
            "chromanator_version": "2.2",
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "source": os.path.abspath(source_path),
            "profile": self.profile.name,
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

    def process_image(self, image_path: str, progress_callback=None) -> Dict:
        """
        Main entry point for processing a single image.
        """
        self._init_engines()
        
        img_name = safe_name(os.path.basename(image_path))
        # Remove extension from name for folder
        img_base_name = os.path.splitext(img_name)[0]
        out_dir = os.path.join(self.output_root, img_base_name)
        ensure_dir(out_dir)
        
        exporter = Exporter(out_dir)
        
        if progress_callback: progress_callback(0.1, f"Loading Image {img_name}...")
        
        # Load Image
        frame_bgr = cv2.imread(image_path)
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

        # Downscale if needed
        h, w = frame_rgb.shape[:2]
        scale = 1.0
        if min(h, w) > self.pc.max_resolution:
            scale = self.pc.max_resolution / min(h, w)
            frame_analyze = cv2.resize(frame_rgb, (0,0), fx=scale, fy=scale)
        else:
            frame_analyze = frame_rgb

        if progress_callback: progress_callback(0.3, "Computing Saliency...")

        # Saliency Calculation
        saliency_map = self.saliency_engine.compute(frame_analyze)

        # Weighting (center/contrast/chroma modulators per profile config)
        W = self._build_weight_map(frame_analyze, saliency_map)

        # ROI Thresholding
        roi_mask = self._roi_from_weights(W)

        if progress_callback: progress_callback(0.6, "Analyzing Colors...")

        # Metrics
        metrics = analyze_frame_metrics(
            frame_analyze, 
            roi_mask, 
            saliency_map=W, 
            diversity_k=12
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
            fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={'projection': 'polar'})
            theta = np.linspace(0, 2*np.pi, 36, endpoint=False)
            width = (2*np.pi) / 36
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            colors = plt.cm.hsv(np.linspace(0, 1, 36))
            ax.bar(theta, metrics['hue_hist'], width=width, bottom=0.0, color=colors, alpha=0.8)
            ax.set_title("Hue Distribution (Saliency Weighted)", va='bottom')
            ax.set_yticklabels([])
            exporter.save_plot(fig, "Global_Hue_Rose.png", research=True)

        self._write_manifest(exporter, image_path, {"type": "image"})

        if progress_callback: progress_callback(1.0, "Done!")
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
        
        # 1. Detect Scenes
        if progress_callback: progress_callback(0, f"Detecting scenes for {vid_name}...")
        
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
            if progress_callback: progress_callback(0.2, "Detecting Static HUD...")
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
                    a = int(max(0, min(1, y0)) * mh); b = int(max(0, min(1, y1)) * mh)
                    c = int(max(0, min(1, x0)) * mw); d = int(max(0, min(1, x1)) * mw)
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
                    red = np.zeros_like(vis); red[..., 0] = 255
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
        if self.profile.name == "Debug":
            total_scenes = min(total_scenes, 5) 
            scenes = scenes[:total_scenes]

        t_loop_start = time.time()
        n_done = 0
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

            # Downscale
            h, w = frame_rgb.shape[:2]
            scale = 1.0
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

            # Saliency Calculation
            saliency_map = self.saliency_engine.compute(frame_analyze)

            # Weighting: saliency x configured modulators, HUD zeroed BEFORE the
            # ROI percentile so a bright HUD cannot distort the threshold.
            W = self._build_weight_map(frame_analyze, saliency_map,
                                       motion_ref_rgb=motion_ref,
                                       keep_mask=hud_mask)
            roi_mask = self._roi_from_weights(W, keep_mask=hud_mask)

            # Metrics for the representative (midpoint) frame
            metrics = analyze_frame_metrics(
                frame_analyze,
                roi_mask,
                saliency_map=W,
                diversity_k=12
            )

            # Multi-frame scene sampling: a single midpoint frame is one
            # arbitrary instant standing in for the whole shot. Sample
            # additional frames across the scene and average the metrics so
            # lighting changes within a shot are represented.
            n_extra = max(1, int(getattr(self.pc, "frames_per_scene", 1))) - 1
            if n_extra > 0 and sc.end_time > sc.start_time:
                extra_metrics = [metrics]
                # interior sample points, excluding the boundaries and the
                # midpoint we already measured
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
                    f_sal = self.saliency_engine.compute(f_rgb)
                    f_W = self._build_weight_map(f_rgb, f_sal, keep_mask=hud_mask)
                    f_roi = self._roi_from_weights(f_W, keep_mask=hud_mask)
                    extra_metrics.append(analyze_frame_metrics(
                        f_rgb, f_roi, saliency_map=f_W, diversity_k=12))

                if len(extra_metrics) > 1:
                    # Within-scene spread BEFORE collapsing to the mean: this is
                    # direct evidence of how much a single keyframe would have
                    # misrepresented the shot.
                    spread = {
                        "avg_L_sd_within": float(np.nanstd([m["avg_L"] for m in extra_metrics], ddof=0)),
                        "avg_C_sd_within": float(np.nanstd([m["avg_C"] for m in extra_metrics], ddof=0)),
                    }
                    metrics = self._average_metrics(extra_metrics)
                    metrics.update(spread)
                metrics["frames_sampled"] = len(extra_metrics)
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

            # Palettes: cluster once per variant, render strips from centers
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
            if self.oc.export_txt:
                narrative = self.reporter.generate_narrative(i, f"{ts_mid:.2f}s", metrics)
                txt_report.append(narrative)

            # Data Collection
            row = {
                "video": vid_name,
                "scene_index": i,
                "start_time": sc.start_time,
                "end_time": sc.end_time,
                **metrics
            }
            results.append(row)
            
            # Palette Data (reuses the clusters computed above)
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

            # Accumulate Barcodes (Comparative)
            if self.oc.export_barcode_saliency:
                avg_sal = saliency_weighted_mean_rgb(frame_analyze, W, roi_mask)
                summaries_sal.append({"duration": sc.end_time - sc.start_time, "color": avg_sal})
            
            if self.oc.export_barcode_dominant:
                avg_dom = frame_analyze.mean(axis=(0,1)).astype(np.uint8)
                summaries_dom.append({"duration": sc.end_time - sc.start_time, "color": avg_dom})

            n_done += 1

            # Checkpointing — always merge with pre-existing rows so a resumed
            # run never loses earlier data.
            if i % 5 == 0 and self.oc.export_csv:
                ckpt = pd.DataFrame(results)
                if old_df is not None:
                    ckpt = pd.concat([old_df, ckpt]).drop_duplicates(subset=['scene_index']).sort_values('scene_index')
                exporter.save_csv(ckpt, "scenes.csv")

        # --- FINAL AGGREGATION (90% - 100%) ---
        if progress_callback: progress_callback(0.9, "Generating Final Reports...")
        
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
            if progress_callback: progress_callback(0.95, "Building High-Res 5-Color Script...")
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
            # 1. Hue Histogram
            hue_hist = np.zeros(36)
            for r in results:
                if 'hue_hist' in r:
                    hue_hist += r['hue_hist']
            
            fig, ax = plt.subplots(figsize=(10, 4))
            # Generate colors for each of the 36 hue bins
            colors = plt.cm.hsv(np.linspace(0, 1, 36))
            ax.bar(range(36), hue_hist, color=colors)
            ax.set_title("Global Hue Distribution (Saliency Weighted)")
            exporter.save_plot(fig, "Global_Hue_Histogram.png", research=True)
            
            # 2. Luma/Chroma Timeline
            fig2, ax2 = plt.subplots(figsize=(12, 5))
            ax2.plot(df_results['start_time'], df_results['avg_L'], label='Luminance', color='black', alpha=0.7)
            ax2.plot(df_results['start_time'], df_results['avg_C'], label='Chroma', color='purple', alpha=0.7)
            ax2.set_title("Luminance & Chroma Dynamics Over Time")
            ax2.legend()
            exporter.save_plot(fig2, "Timeline_LumaChroma.png", research=True)

            # 3. Hue Rose (Polar Plot)
            fig3, ax3 = plt.subplots(figsize=(6, 6), subplot_kw={'projection': 'polar'})
            theta = np.linspace(0, 2*np.pi, 36, endpoint=False)
            width = (2*np.pi) / 36
            # Rotate so Red (0) is at top? Matplotlib 0 is East. 
            # Standard color wheels often have Red at Top or Right. Let's align 0 to Top (N)
            ax3.set_theta_zero_location("N")
            ax3.set_theta_direction(-1) # Clockwise
            
            bars = ax3.bar(theta, hue_hist, width=width, bottom=0.0, color=colors, alpha=0.8)
            ax3.set_title("Global Hue Rose", va='bottom')
            ax3.set_yticklabels([]) # Hide radial ticks
            exporter.save_plot(fig3, "Global_Hue_Rose.png", research=True)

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
                "possible_hdr": bool(extractor.height >= 1440 and
                                     str(extractor.codec_fourcc).lower()
                                     in ("hev1", "hvc1", "av01")),
            },
        })

        if progress_callback: progress_callback(1.0, "Done!")
        return {"status": "completed", "scenes": total_scenes,
                "output_dir": video_out_dir, **self.saliency_status()}
