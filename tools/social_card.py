# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if _os.path.basename(_os.path.dirname(_os.path.abspath(__file__))) == 'tools' else _os.path.dirname(_os.path.abspath(__file__)))
import core._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import os
import sys
import argparse
import numpy as np
import cv2
import pandas as pd
from glob import glob

# Add core to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.utils import safe_name, enable_utf8_console

def create_social_card(output_dir, video_name, scene_index=None, mode="scene"):
    """
    Generates a 9:16 social media card.
    Modes:
      - "scene": Highlights a specific scene (Keyframe + Palette Strip)
      - "global": Highlights the whole video (Barcode + Stats)
    """
    vid_safe = safe_name(video_name)
    vid_root = os.path.join(output_dir, vid_safe)
    
    if not os.path.exists(vid_root):
        print(f"Error: Could not find output folder: {vid_root}")
        return

    # Load Data
    csv_path = os.path.join(vid_root, "Data", "tables", "scenes.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(vid_root, "Data", "scenes.csv") # Fallback
    
    if not os.path.exists(csv_path):
        print("No CSV data found.")
        return

    df = pd.read_csv(csv_path)

    # Canvas Setup (1080x1920)
    W, H = 1080, 1920
    canvas = np.ones((H, W, 3), dtype=np.uint8) * 20 # #141414
    margin = 60
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # --- GLOBAL MODE ---
    if mode == "global":
        print(f"Generating GLOBAL card for {video_name}...")
        
        # Find Barcode (Prefer Saliency, then Dominant)
        bc_path = os.path.join(vid_root, "Visuals_Aesthetic", f"{vid_safe}_Barcode_Saliency.png")
        if not os.path.exists(bc_path):
            bc_path = os.path.join(vid_root, "Visuals_Aesthetic", f"{vid_safe}_Barcode_Dominant.png")
            
        if not os.path.exists(bc_path):
            print(f"Barcode not found at {bc_path}. Run analysis with Barcode enabled.")
            return

        img_bc = cv2.imread(bc_path)
        
        # Layout: Title -> Barcode (Large) -> Stats
        
        # 1. Barcode
        # Target height ~1200
        target_w = W - 2*margin
        bc_h, bc_w = img_bc.shape[:2]
        scale = target_w / bc_w # Fit width
        new_h = int(bc_h * scale)
        # If too short, stretch it (barcodes stretch well)
        if new_h < 800: new_h = 1000
        
        img_resized = cv2.resize(img_bc, (target_w, new_h), interpolation=cv2.INTER_NEAREST)
        
        y_start = 400
        canvas[y_start:y_start+new_h, margin:margin+target_w] = img_resized
        
        # 2. Text
        text = video_name.replace(".", " ").replace("_", " ")
        cv2.putText(canvas, text.upper(), (margin, y_start - 100), font, 2.0, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, "COLOR SCRIPT & PALETTE ANALYSIS", (margin, y_start - 40), font, 1.0, (150, 150, 150), 1, cv2.LINE_AA)

        # 3. Stats
        avg_l = df['avg_L'].mean()
        avg_c = df['avg_C'].mean()
        div = df['chromatic_diversity'].mean()
        
        stat_y = y_start + new_h + 100
        cv2.putText(canvas, f"LUMINANCE: {avg_l:.1f}", (margin, stat_y), font, 1.2, (200, 200, 200), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"SATURATION: {avg_c:.1f}", (margin, stat_y + 60), font, 1.2, (200, 200, 200), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"COMPLEXITY: {div:.1f}", (margin, stat_y + 120), font, 1.2, (200, 200, 200), 2, cv2.LINE_AA)

        out_name = f"{vid_safe}_SocialCard_Global.jpg"

    # --- SCENE MODE ---
    else:
        # Pick Scene
        if scene_index is not None:
            row = df[df['scene_index'] == scene_index].iloc[0]
        else:
            row = df.loc[df['avg_C'].idxmax()]
        
        idx = int(row['scene_index'])
        print(f"Selected Scene {idx} (Chroma: {row['avg_C']:.1f})")

        # Find Images
        aes_dir = os.path.join(vid_root, "Visuals_Aesthetic")
        orig_candidates = glob(os.path.join(aes_dir, f"scene{idx:03d}__*__original.png"))
        
        lut_candidates = glob(os.path.join(aes_dir, f"scene{idx:03d}__*__palette_comparison.png"))
        if not lut_candidates: lut_candidates = glob(os.path.join(aes_dir, f"scene{idx:03d}__*__palette_saliency.png"))
        if not lut_candidates: lut_candidates = glob(os.path.join(aes_dir, f"scene{idx:03d}__*__palette.png"))
        
        if not orig_candidates or not lut_candidates:
            print(f"Missing images for scene {idx}")
            return

        img_orig = cv2.imread(orig_candidates[0])
        img_lut = cv2.imread(lut_candidates[0])
        
        target_w = W - 2*margin
        h_orig, w_orig = img_orig.shape[:2]
        scale = target_w / w_orig
        new_h = int(h_orig * scale)
        img_resized = cv2.resize(img_orig, (target_w, new_h), interpolation=cv2.INTER_AREA)
        
        y_start = 300
        canvas[y_start:y_start+new_h, margin:margin+target_w] = img_resized
        
        lut_h = 150
        img_lut_resized = cv2.resize(img_lut, (target_w, lut_h), interpolation=cv2.INTER_NEAREST)
        
        y_lut = y_start + new_h + 40
        canvas[y_lut:y_lut+lut_h, margin:margin+target_w] = img_lut_resized
        
        text = video_name.replace(".", " ").replace("_", " ")
        cv2.putText(canvas, text, (margin, y_start - 50), font, 1.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Scene {idx} | Chroma: {row['avg_C']:.1f}", (margin, y_lut + lut_h + 60), font, 1.0, (150, 150, 150), 1, cv2.LINE_AA)
        
        out_name = f"{vid_safe}_SocialCard_Scene{idx}.jpg"

    # Save
    out_path = os.path.join(output_dir, out_name)
    cv2.imwrite(out_path, canvas)
    print(f"✅ Created Social Card: {out_path}")


if __name__ == "__main__":
    enable_utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", "-d", required=True, help="Outputs folder")
    parser.add_argument("--video", "-v", required=True, help="Name of the video folder (e.g. 'The_Matrix')")
    parser.add_argument("--scene", "-s", type=int, help="Specific scene index (optional)")
    parser.add_argument("--mode", "-m", default="scene", choices=["scene", "global"], help="Card mode")
    args = parser.parse_args()
    
    create_social_card(args.dir, args.video, args.scene, args.mode)
