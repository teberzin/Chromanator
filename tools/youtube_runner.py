import os
import sys
import argparse
import time
import shutil
import yt_dlp

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.engine import AnalysisEngine
from core.config import PROFILES

def process_youtube_video(url, output_root, profile_name="Cinematic", progress_callback=None):
    """
    Downloads a YouTube video, runs Chromanator analysis, and cleans up.
    """
    temp_dir = os.path.join(os.getcwd(), "temp_yt")
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    if progress_callback: progress_callback(0, f"Fetching: {url}")
    else: print(f"🎥 Fetching: {url}")
    
    # 1. Download
    ydl_opts = {
        # Prefer h264 (avc1) to avoid decoding issues in OpenCV
        'format': 'bestvideo[height<=720][vcodec^=avc1]+bestaudio/best[height<=720][ext=mp4]/best',
        'outtmpl': os.path.join(temp_dir, '%(title)s.%(ext)s'),
        'merge_output_format': 'mp4',
        'quiet': True,
        'no_warnings': True
    }
    
    video_path = None
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_title = info.get('title', 'video')
            # yt-dlp might change extension on merge, search for the file
            for f in os.listdir(temp_dir):
                if f.startswith(video_title[:10]): # heuristic match
                    video_path = os.path.join(temp_dir, f)
                    break
    except Exception as e:
        msg = f"Download Failed: {e}"
        if progress_callback: progress_callback(0, f"❌ {msg}")
        else: print(f"❌ {msg}")
        return

    if not video_path or not os.path.exists(video_path):
        msg = "Could not locate downloaded file."
        if progress_callback: progress_callback(0, f"❌ {msg}")
        else: print(f"❌ {msg}")
        return

    if progress_callback: progress_callback(0.1, f"Downloaded: {os.path.basename(video_path)}")
    else: print(f"✅ Downloaded: {os.path.basename(video_path)}")
    
    if progress_callback: progress_callback(0.1, f"Starting Analysis ({profile_name})...")
    else: print(f"🚀 Starting Analysis ({profile_name})...")

    # 2. Analyze
    try:
        engine = AnalysisEngine(profile_name, output_root)
        
        def internal_cb(pct, msg):
            # Map analysis 0-100% to 10-90% of total task
            total_pct = 0.1 + (pct * 0.8)
            if progress_callback: progress_callback(total_pct, msg)
            else:
                sys.stdout.write(f"\r  {int(pct*100)}% | {msg}")
                sys.stdout.flush()

        res = engine.process_video(video_path, progress_callback=internal_cb)
        
        if progress_callback: progress_callback(0.95, f"Analysis Complete! Scenes: {res.get('scenes')}")
        else:
            print(f"\n✅ Analysis Complete! Processed {res.get('scenes')} scenes.")
            print(f"📂 Output saved to: {output_root}")
        
    except Exception as e:
        if progress_callback: progress_callback(0, f"Analysis Failed: {e}")
        else:
            print(f"\n❌ Analysis Failed: {e}")
            import traceback
            traceback.print_exc()

    # 3. Cleanup
    if progress_callback: progress_callback(0.98, "Cleaning up...")
    try:
        if os.path.exists(video_path):
            os.remove(video_path)
            # Remove temp dir if empty
            if not os.listdir(temp_dir):
                os.rmdir(temp_dir)
        if progress_callback: progress_callback(1.0, "Done")
        else: print("🧹 Cleaned up temporary files.")
    except Exception as e:
        print(f"⚠️ Warning: Could not delete temp file: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze a YouTube video directly.")
    parser.add_argument("url", help="YouTube Video URL")
    parser.add_argument("--output", "-o", default="outputs", help="Output root folder")
    parser.add_argument("--profile", "-p", default="Cinematic", choices=PROFILES.keys(), help="Profile to use")
    
    args = parser.parse_args()
    
    process_youtube_video(args.url, args.output, args.profile)