# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import chromanator._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import os
import sys
import time
import argparse

# Add project root to path so we can import core modules

from chromanator.core.engine import AnalysisEngine
from chromanator.core.config import PROFILES, PROFILE_CHOICES
from chromanator.core.utils import enable_utf8_console, batch_items, output_name

def get_video_files(root_dir, profile_name="Film"):
    """Work items: video files, or image-set folders for the Stills preset."""
    return batch_items(root_dir, PROFILES[profile_name].name)

def main():
    parser = argparse.ArgumentParser(description="Analyze every video (or image set) in a folder.")
    parser.add_argument("--input", "-i", required=True, help="Input folder containing videos (recursive)")
    parser.add_argument("--output", "-o", required=True, help="Output root folder")
    parser.add_argument("--profile", "-p", default="Film",
                        choices=PROFILE_CHOICES,
                        help="Preset to use")
    parser.add_argument("--outputs", choices=["data", "standard", "full"], default=None,
                        help="Override the preset's outputs (never changes measurements)")
    parser.add_argument("--resume", action="store_true", help="Skip videos that already have a manifest.json (completed run)")

    args = parser.parse_args()

    video_files = get_video_files(args.input, args.profile)
    print(f"Found {len(video_files)} videos in {args.input}")

    if not video_files:
        print("No videos found. Exiting.")
        return

    if args.resume:
        def _is_done(vp):
            return os.path.exists(os.path.join(args.output, output_name(vp), "Data", "manifest.json"))
        skipped = [v for v in video_files if _is_done(v)]
        video_files = [v for v in video_files if not _is_done(v)]
        if skipped:
            print(f"Resume: skipping {len(skipped)} already-completed videos.")

    # Initialize Engine
    print(f"Initializing Engine with Profile: {args.profile}")

    # We create one engine instance (reusing heavy models like U2Net)
    engine = AnalysisEngine(args.profile, args.output, outputs=args.outputs)

    # Trackers
    success_list = []
    fail_list = []
    success_count = 0
    fail_count = 0
    saliency_note = None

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

            result = engine.process_path(vid_path, progress_callback=progress_cb)

            if saliency_note is None:
                saliency_note = f"{result.get('active')} ({result.get('message', '')})"
                if result.get('active') != result.get('requested'):
                    print(f"\n  !! SALIENCY FALLBACK: requested {result.get('requested')}, "
                          f"using {result.get('active')} — {result.get('message')}")

            dur = time.time() - start_t
            print(f"\n  OK  Completed in {dur:.1f}s. Scenes: {result.get('scenes', 0)}")
            success_count += 1
            success_list.append(f"{vid_name} ({dur:.1f}s, {result.get('scenes', 0)} scenes)")
            
        except KeyboardInterrupt:
            print("\n\nUser interrupted batch processing.")
            break
        except Exception as e:
            print(f"\n  FAILED: {str(e)}")
            # traceback.print_exc()
            fail_count += 1
            fail_list.append(f"{vid_name} | ERROR: {str(e)}")

    total_duration = time.time() - start_time_global
    
    # Generate Report
    report_name = f"batch_report_{int(time.time())}.txt"
    report_path = os.path.join(args.output, report_name)
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("CHROMANATOR BATCH REPORT\n")
        f.write("========================\n")
        f.write(f"Date: {time.ctime()}\n")
        f.write(f"Profile: {args.profile}\n")
        f.write(f"Saliency backend: {saliency_note or 'n/a'}\n")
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
    print(f"Report saved to: {report_path}")

if __name__ == "__main__":
    enable_utf8_console()
    main()
