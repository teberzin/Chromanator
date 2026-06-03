import os
import sys
import glob
import time
import argparse
import traceback

# Add project root to path so we can import core modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.engine import AnalysisEngine
from core.config import PROFILES

def get_video_files(root_dir):
    """Recursively find video files."""
    exts = ['*.mp4', '*.mkv', '*.mov', '*.avi']
    files = []
    for ext in exts:
        # Recursive glob
        files.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))
    return sorted(list(set(files)))

def main():
    parser = argparse.ArgumentParser(description="Batch process videos for Chromanator Thesis.")
    parser.add_argument("--input", "-i", required=True, help="Input folder containing videos (recursive)")
    parser.add_argument("--output", "-o", required=True, help="Output root folder")
    parser.add_argument("--profile", "-p", default="Academic", choices=PROFILES.keys(), help="Profile to use")
    parser.add_argument("--resume", action="store_true", help="Skip videos that already have a complete output folder")
    
    args = parser.parse_args()
    
    video_files = get_video_files(args.input)
    print(f"Found {len(video_files)} videos in {args.input}")
    
    if not video_files:
        print("No videos found. Exiting.")
        return

    # Initialize Engine
    print(f"Initializing Engine with Profile: {args.profile}")
    
    # We create one engine instance (reusing heavy models like U2Net)
    engine = AnalysisEngine(args.profile, args.output)
    
    # Trackers
    success_list = []
    fail_list = []
    
    start_time_global = time.time()
    
    for idx, vid_path in enumerate(video_files):
        vid_name = os.path.basename(vid_path)
        print(f"\n[{idx+1}/{len(video_files)}] Processing: {vid_name}")
        
        try:
            start_t = time.time()
            
            def progress_cb(pct, msg):
                # Simple CLI progress bar
                bar_len = 30
                filled = int(pct * bar_len)
                bar = "█" * filled + "-" * (bar_len - filled)
                sys.stdout.write(f"\r  {bar} {int(pct*100)}% | {msg}")
                sys.stdout.flush()

            result = engine.process_video(vid_path, progress_callback=progress_cb)
            
            dur = time.time() - start_t
            print(f"\n  ✅ Completed in {dur:.1f}s. Scenes: {result.get('scenes', 0)}")
            success_count += 1
            success_list.append(f"{vid_name} ({dur:.1f}s, {result.get('scenes', 0)} scenes)")
            
        except KeyboardInterrupt:
            print("\n\nUser interrupted batch processing.")
            break
        except Exception as e:
            print(f"\n  ❌ FAILED: {str(e)}")
            # traceback.print_exc()
            fail_count += 1
            fail_list.append(f"{vid_name} | ERROR: {str(e)}")

    total_duration = time.time() - start_time_global
    
    # Generate Report
    report_name = f"batch_report_{int(time.time())}.txt"
    report_path = os.path.join(args.output, report_name)
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"CHROMANATOR BATCH REPORT\n")
        f.write(f"========================\n")
        f.write(f"Date: {time.ctime()}\n")
        f.write(f"Profile: {args.profile}\n")
        f.write(f"Total Duration: {total_duration/60:.1f} minutes\n")
        f.write(f"Total Videos: {len(video_files)}\n")
        f.write(f"Success: {success_count}\n")
        f.write(f"Failed:  {fail_count}\n\n")
        
        f.write("FAILED VIDEOS:\n")
        f.write("--------------\n")
        if fail_list:
            for item in fail_list:
                f.write(f"[X] {item}\n")
        else:
            f.write("None. Clean run!\n")
            
        f.write("\nSUCCESSFUL VIDEOS:\n")
        f.write("------------------\n")
        for item in success_list:
            f.write(f"[OK] {item}\n")

    print(f"\nBatch Finished. Success: {success_count}, Failed: {fail_count}")
    print(f"📝 Report saved to: {report_path}")

if __name__ == "__main__":
    main()
