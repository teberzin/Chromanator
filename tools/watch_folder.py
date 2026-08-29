"""Watch-folder intake for Chromanator.

Monitors a folder for new video files and analyzes each one automatically as
soon as it finishes copying/recording, then moves it aside. Designed for the
"record gameplay with OBS, drop it in, forget it" workflow.

Layout (created on first run):
    <watch_dir>/            <- drop recordings here
    <watch_dir>/_done/      <- successfully analyzed sources are moved here
    <watch_dir>/_failed/    <- sources whose analysis failed
    <watch_dir>/watch_log.txt

A file is only picked up once its size has been stable for `--settle` seconds,
so partially-written recordings are never analyzed.

CLI:
    python tools/watch_folder.py -w "D:/Incoming" -o outputs -p Gameplay
    python tools/watch_folder.py -w "D:/Incoming" -o outputs --once   # drain and exit
    python tools/watch_folder.py -w "D:/Incoming" -o outputs --keep   # don't move sources
"""
# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if _os.path.basename(_os.path.dirname(_os.path.abspath(__file__))) == 'tools' else _os.path.dirname(_os.path.abspath(__file__)))
import core._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import os
import sys
import time
import shutil
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.engine import AnalysisEngine
from core.config import PROFILES

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv", ".ts"}
DONE_DIR = "_done"
FAILED_DIR = "_failed"
LOG_NAME = "watch_log.txt"


def _log(watch_dir, msg, echo=True):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    if echo:
        print(line, flush=True)
    try:
        with open(os.path.join(watch_dir, LOG_NAME), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def list_candidates(watch_dir):
    """Video files sitting directly in watch_dir (subfolders are ignored)."""
    out = []
    try:
        for name in sorted(os.listdir(watch_dir)):
            p = os.path.join(watch_dir, name)
            if not os.path.isfile(p):
                continue
            if os.path.splitext(name)[1].lower() in VIDEO_EXTS:
                out.append(p)
    except OSError:
        pass
    return out


def is_stable(path, settle_seconds, _sizes={}):
    """
    True when the file size has not changed for `settle_seconds`.
    Guards against analyzing a recording that is still being written.
    """
    try:
        size = os.path.getsize(path)
    except OSError:
        return False
    now = time.time()
    prev_size, since = _sizes.get(path, (None, now))
    if prev_size != size:
        _sizes[path] = (size, now)
        return False
    if size == 0:
        return False
    # Also require the file to be openable for exclusive-ish read (Windows lock)
    if now - since >= settle_seconds:
        try:
            with open(path, "rb") as f:
                f.read(1)
        except OSError:
            return False
        return True
    return False


def _move_aside(path, watch_dir, subdir, keep=False):
    if keep:
        return path
    dest_dir = os.path.join(watch_dir, subdir)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, os.path.basename(path))
    if os.path.exists(dest):
        base, ext = os.path.splitext(os.path.basename(path))
        dest = os.path.join(dest_dir, f"{base}_{int(time.time())}{ext}")
    try:
        shutil.move(path, dest)
        return dest
    except OSError as e:
        _log(watch_dir, f"WARNING: could not move {os.path.basename(path)}: {e}")
        return path


def process_one(engine, path, watch_dir, keep=False, progress_callback=None):
    """Analyze a single file; move it to _done/_failed. Returns result dict."""
    name = os.path.basename(path)
    _log(watch_dir, f"Analyzing: {name}")
    t0 = time.time()
    try:
        def cb(pct, msg):
            if progress_callback:
                progress_callback(pct, f"{name}: {msg}")
            else:
                sys.stdout.write(f"\r  {int(pct*100):3d}% | {msg[:80]:80s}")
                sys.stdout.flush()

        res = engine.process_video(path, progress_callback=cb)
        if not progress_callback:
            print()
        dur = time.time() - t0
        _log(watch_dir, f"OK: {name} ({res.get('scenes', 0)} scenes, {dur:.0f}s, "
                        f"saliency={res.get('active')})")
        _move_aside(path, watch_dir, DONE_DIR, keep)
        return {"status": "completed", "file": name, **res}
    except Exception as e:
        if not progress_callback:
            print()
        _log(watch_dir, f"FAILED: {name} — {e}")
        _move_aside(path, watch_dir, FAILED_DIR, keep)
        return {"status": "failed", "file": name, "error": str(e)}


def watch(watch_dir, output_root, profile_name="Gameplay", interval=5.0,
          settle=8.0, once=False, keep=False, progress_callback=None,
          stop_flag=None, status_callback=None):
    """
    Main loop. Returns a summary dict when it exits (--once, or stop_flag).
    stop_flag: optional callable -> True to stop after the current file.
    status_callback(msg): optional idle/status notifications for a GUI.
    """
    os.makedirs(watch_dir, exist_ok=True)
    os.makedirs(output_root, exist_ok=True)
    _log(watch_dir, f"Watching {watch_dir} -> {output_root} (profile: {profile_name})")

    engine = AnalysisEngine(profile_name, output_root)
    completed = failed = 0
    seen_idle = False

    while True:
        if stop_flag and stop_flag():
            _log(watch_dir, "Stop requested — exiting watch loop.")
            break

        candidates = list_candidates(watch_dir)
        ready = [p for p in candidates if is_stable(p, settle)]

        if ready:
            seen_idle = False
            for path in ready:
                if stop_flag and stop_flag():
                    break
                res = process_one(engine, path, watch_dir, keep=keep,
                                  progress_callback=progress_callback)
                if res["status"] == "completed":
                    completed += 1
                else:
                    failed += 1
        else:
            if once and not candidates:
                break
            if once and candidates:
                # waiting for files to settle
                if status_callback:
                    status_callback(f"Waiting for {len(candidates)} file(s) to finish writing...")
                time.sleep(interval)
                continue
            if not seen_idle:
                msg = "Idle — waiting for new files..."
                if status_callback:
                    status_callback(msg)
                else:
                    _log(watch_dir, msg, echo=True)
                seen_idle = True
            time.sleep(interval)
            continue

        if once and not list_candidates(watch_dir):
            break

    _log(watch_dir, f"Watch session ended: {completed} analyzed, {failed} failed.")
    return {"completed": completed, "failed": failed}


if __name__ == "__main__":
    from core.utils import enable_utf8_console
    enable_utf8_console()
    ap = argparse.ArgumentParser(description="Auto-analyze videos dropped into a folder.")
    ap.add_argument("--watch", "-w", required=True, help="Folder to monitor")
    ap.add_argument("--output", "-o", required=True, help="Analysis output root")
    ap.add_argument("--profile", "-p", default="Gameplay", choices=PROFILES.keys())
    ap.add_argument("--interval", type=float, default=5.0, help="Poll seconds")
    ap.add_argument("--settle", type=float, default=8.0,
                    help="Seconds a file size must stay unchanged before analysis")
    ap.add_argument("--once", action="store_true",
                    help="Analyze what's there now, then exit (no waiting loop)")
    ap.add_argument("--keep", action="store_true",
                    help="Do not move source files into _done/_failed")
    args = ap.parse_args()

    try:
        summary = watch(args.watch, args.output, args.profile,
                        interval=args.interval, settle=args.settle,
                        once=args.once, keep=args.keep)
        print(f"\nDone: {summary['completed']} analyzed, {summary['failed']} failed.")
    except KeyboardInterrupt:
        print("\nStopped by user.")
