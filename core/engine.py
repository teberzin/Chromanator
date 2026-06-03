import os
import time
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
    saliency_weighted_mean_rgb,
    rgb_to_lab,
    nearest_palette_index
)
from core.export import Exporter, scene_tag, fig_name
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
            # print(f"Loading Saliency Engine ({self.pc.saliency_backend})...") # GUI handles logs
            self.saliency_engine = SaliencyEngine(
                backend=self.pc.saliency_backend,
                use_cuda=self.pc.use_gpu,
                scale_factor=1.0 
            )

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
        
        # Weighting
        W = saliency_map.copy()
        if self.pc.weight_center:
            rows, cols = W.shape
            x = np.linspace(-1, 1, cols)
            y = np.linspace(-1, 1, rows)
            xv, yv = np.meshgrid(x, y)
            center_bias = np.exp(-0.5 * (xv**2 + yv**2) / (0.4**2)) 
            W *= center_bias

        W = (W - W.min()) / (W.max() - W.min() + 1e-6)

        # ROI Thresholding
        thr = np.percentile(W, 100 - self.pc.saliency_roi_percent)
        roi_mask = (W >= thr).astype(np.uint8)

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
        # Palette Strips
        if self.oc.export_scene_palettes:
            # 1. Saliency-oriented Palette (Visuals_Aesthetic AND Data/Visuals)
            pal_sal = roi_palette_image(frame_analyze, roi_mask, k=self.pc.palette_k, saliency_map=W, visualize_weights=True)
            exporter.save_image(pal_sal, fig_name(tag, "palette_saliency"), aesthetic=True)
            exporter.save_image(pal_sal, fig_name(tag, "palette_saliency"), data_visual=True)
            
            # 2. Global Dominant Palette (Visuals_Aesthetic - Moved per request)
            pal_dom = roi_palette_image(frame_analyze, np.ones_like(roi_mask), k=self.pc.palette_k, saliency_map=None)
            exporter.save_image(pal_dom, fig_name(tag, "palette_dominant"), aesthetic=True)

            # 3. Comparison Stack (Visuals_Aesthetic)
            # Stack vertically with a small black divider
            h, w, c = pal_sal.shape
            divider = np.zeros((int(h/4), w, c), dtype=np.uint8)
            pal_comp = np.vstack([pal_sal, divider, pal_dom])
            exporter.save_image(pal_comp, fig_name(tag, "palette_comparison"), aesthetic=True)

        # Methodology Figure
        if self.oc.export_methodology:
            grid = self.reporter.create_methodology_grid(frame_analyze, saliency_map, W, pal_sal)
            exporter.save_image(grid, fig_name(tag, "methodology"), research=True)

        # Text Narrative
        txt_report = []
        if self.oc.export_txt:
            narrative = self.reporter.generate_narrative(0, "Image", metrics)
            txt_report.append(narrative)
            
            report_dir = os.path.join(out_dir, "Reports")
            ensure_dir(report_dir)
            with open(os.path.join(report_dir, "analysis_report.txt"), "w") as f:
                f.write(narrative)

        # Data Collection
        row = {
            "image": img_name,
            **metrics
        }
        
        if self.oc.export_csv:
            exporter.save_csv(pd.DataFrame([row]), "image_metrics.csv")
            
            # Palette Data
            palette_data = []
            dominant_palette_data = []
            # Weighted (Saliency)
            c_rgb, c_lab, props_w, _ = roi_palette_kmeans(frame_analyze, roi_mask, k=self.pc.palette_k, saliency_map=W)
            # Unweighted (Pixel Dominance)
            _, _, props_p, _ = roi_palette_kmeans(frame_analyze, roi_mask, k=self.pc.palette_k, saliency_map=None)
            full_mask = np.ones(frame_analyze.shape[:2], dtype=np.uint8)
            c_dom_rgb, c_dom_lab, props_dom, _ = roi_palette_kmeans(frame_analyze, full_mask, k=self.pc.palette_k, saliency_map=None)
            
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

        if progress_callback: progress_callback(1.0, "Done!")
        return {"status": "completed", "type": "image"}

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
        
        # HUD Detection (Gameplay Mode)
        hud_mask = None
        if self.pc.detect_hud:
            if progress_callback: progress_callback(0.2, "Detecting Static HUD...")
            try:
                # Use a few more samples for robustness
                hud_mask = extractor.estimate_static_overlay_mask(sample_frames=40)
            except Exception as e:
                print(f"HUD detection failed: {e}")
                hud_mask = None
        
        # Resume Check
        processed_indices = set()
        csv_path = os.path.join(video_out_dir, "Data", "tables", "scenes.csv")
        if self.pc.resume_run and os.path.exists(csv_path):
            try:
                existing_df = pd.read_csv(csv_path)
                processed_indices = set(existing_df["scene_index"].tolist())
            except:
                pass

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

        for i, sc in enumerate(scenes):
            if i in processed_indices:
                continue

            if progress_callback:
                # 20% to 90% is processing
                pct = 0.2 + (0.7 * (i / total_scenes))
                progress_callback(pct, f"Analyzing Scene {i+1}/{total_scenes}")

            # Get Frame
            frame_rgb, ts_mid = extractor.get_keyframe(sc)
            
            # Downscale
            h, w = frame_rgb.shape[:2]
            scale = 1.0
            if min(h, w) > self.pc.max_resolution:
                scale = self.pc.max_resolution / min(h, w)
                frame_analyze = cv2.resize(frame_rgb, (0,0), fx=scale, fy=scale)
            else:
                frame_analyze = frame_rgb

            # Saliency Calculation
            saliency_map = self.saliency_engine.compute(frame_analyze)
            
            # Weighting
            W = saliency_map.copy()
            if self.pc.weight_center:
                rows, cols = W.shape
                x = np.linspace(-1, 1, cols)
                y = np.linspace(-1, 1, rows)
                xv, yv = np.meshgrid(x, y)
                center_bias = np.exp(-0.5 * (xv**2 + yv**2) / (0.4**2)) 
                W *= center_bias

            W = (W - W.min()) / (W.max() - W.min() + 1e-6)

            # ROI Thresholding
            thr = np.percentile(W, 100 - self.pc.saliency_roi_percent)
            roi_mask = (W >= thr).astype(np.uint8)

            # Apply HUD Mask (Remove static elements)
            if hud_mask is not None:
                # Resize HUD mask to current analysis resolution
                hm_resized = cv2.resize(hud_mask, (roi_mask.shape[1], roi_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
                roi_mask = cv2.bitwise_and(roi_mask, roi_mask, mask=hm_resized)

            # Metrics
            metrics = analyze_frame_metrics(
                frame_analyze, 
                roi_mask, 
                saliency_map=W, 
                diversity_k=12
            )
            
            tag = scene_tag(i, float(sc.start_time), float(sc.end_time))
            
            # --- EXPORTS ---
            if self.oc.export_frames:
                exporter.save_image(frame_rgb, fig_name(tag, "original"), aesthetic=True)

            if self.oc.export_overlays:
                overlay = self.reporter.create_aesthetic_overlay(frame_rgb, roi_mask)
                exporter.save_image(overlay, fig_name(tag, "overlay"), research=True)

            # Palette Strips
            if self.oc.export_scene_palettes:
                # 1. Saliency-oriented Palette (Visuals_Aesthetic AND Data/Visuals)
                pal_sal = roi_palette_image(frame_analyze, roi_mask, k=self.pc.palette_k, saliency_map=W, visualize_weights=True)
                exporter.save_image(pal_sal, fig_name(tag, "palette_saliency"), aesthetic=True)
                exporter.save_image(pal_sal, fig_name(tag, "palette_saliency"), data_visual=True)
                
                # 2. Global Dominant Palette (Visuals_Aesthetic - Moved per request)
                pal_dom = roi_palette_image(frame_analyze, np.ones_like(roi_mask), k=self.pc.palette_k, saliency_map=None)
                exporter.save_image(pal_dom, fig_name(tag, "palette_dominant"), aesthetic=True)

                # 3. Comparison Stack (Visuals_Aesthetic)
                h, w, c = pal_sal.shape
                divider = np.zeros((int(h/4), w, c), dtype=np.uint8)
                pal_comp = np.vstack([pal_sal, divider, pal_dom])
                exporter.save_image(pal_comp, fig_name(tag, "palette_comparison"), aesthetic=True)

            # Methodology Figure
            if self.oc.export_methodology:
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
            
            # Palette Data
            # Compute weighted and unweighted palette for CSV
            if self.oc.export_csv:
                c_rgb, c_lab, props_w, _ = roi_palette_kmeans(frame_analyze, roi_mask, k=self.pc.palette_k, saliency_map=W)
                _, _, props_p, _ = roi_palette_kmeans(frame_analyze, roi_mask, k=self.pc.palette_k, saliency_map=None)
                full_mask = np.ones(frame_analyze.shape[:2], dtype=np.uint8)
                c_dom_rgb, c_dom_lab, props_dom, _ = roi_palette_kmeans(frame_analyze, full_mask, k=self.pc.palette_k, saliency_map=None)
                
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

            # Checkpointing
            if i % 5 == 0 and self.oc.export_csv:
                exporter.save_csv(pd.DataFrame(results), "scenes.csv")

        # --- FINAL AGGREGATION (90% - 100%) ---
        if progress_callback: progress_callback(0.9, "Generating Final Reports...")
        
        # Save CSVs
        df_results = pd.DataFrame(results)
        if self.oc.export_csv:
            if results: 
                if processed_indices and os.path.exists(csv_path):
                    old_df = pd.read_csv(csv_path)
                    final_df = pd.concat([old_df, df_results]).drop_duplicates(subset=['scene_index']).sort_values('scene_index')
                    exporter.save_csv(final_df, "scenes.csv")
                else:
                    exporter.save_csv(df_results, "scenes.csv")
                    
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
            
            with open(os.path.join(report_dir, "analysis_report.txt"), "w") as f:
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

        if progress_callback: progress_callback(1.0, "Done!")
        return {"status": "completed", "scenes": total_scenes}
