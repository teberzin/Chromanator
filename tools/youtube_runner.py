"""YouTube intake for Chromanator — single videos, queues, playlists, clip ranges.

Queue line format (one per line, '#' comments allowed):
    https://www.youtube.com/watch?v=XXXX
    https://www.youtube.com/watch?v=YYYY | 5:00-25:00     <- only analyze 5m-25m
    https://www.youtube.com/playlist?list=ZZZZ            <- expands to entries

CLI:
    python tools/youtube_runner.py URL [-o outputs] [-p Cinematic] [--clip 5:00-25:00]
    python tools/youtube_runner.py --queue my_urls.txt -o outputs -p Gameplay
"""
# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if _os.path.basename(_os.path.dirname(_os.path.abspath(__file__))) == 'tools' else _os.path.dirname(_os.path.abspath(__file__)))
import core._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import os
import sys
import argparse
import time
import yt_dlp

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.engine import AnalysisEngine
from core.config import PROFILES
from core.utils import enable_utf8_console


# ---------------------------------------------------------------------------
# Queue parsing
# ---------------------------------------------------------------------------
def _parse_ts(s: str) -> float:
    """'5:00' -> 300.0 ; '1:02:30' -> 3750.0 ; '90' -> 90.0"""
    parts = [p.strip() for p in s.strip().split(":")]
    if not all(p.replace(".", "", 1).isdigit() for p in parts):
        raise ValueError(f"Bad timestamp: '{s}'")
    sec = 0.0
    for p in parts:
        sec = sec * 60 + float(p)
    return sec


def parse_queue_line(line: str):
    """
    Returns (url, start_s, end_s) — start/end are None when no clip range given.
    Accepts 'URL', 'URL | 5:00-25:00', 'URL|300-1500'.
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    if "|" in line:
        url, rng = [p.strip() for p in line.split("|", 1)]
        if "-" not in rng:
            raise ValueError(f"Clip range must be START-END, got '{rng}'")
        a, b = [p.strip() for p in rng.split("-", 1)]
        start_s, end_s = _parse_ts(a), _parse_ts(b)
        if end_s <= start_s:
            raise ValueError(f"Clip end must be after start: '{rng}'")
        return (url, start_s, end_s)
    return (line, None, None)


def expand_playlist(url: str):
    """If url is a playlist/channel, return the entry URLs; else [url]."""
    if "list=" not in url and "/playlist" not in url and "/@" not in url:
        return [url]
    try:
        with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True,
                               "no_warnings": True}) as ydl:
            info = ydl.extract_info(url, download=False)
        entries = info.get("entries") or []
        urls = [e.get("url") or e.get("webpage_url") for e in entries if e]
        urls = [u for u in urls if u]
        return urls if urls else [url]
    except Exception:
        return [url]


# ---------------------------------------------------------------------------
# Single video
# ---------------------------------------------------------------------------
def _is_auth_error(msg: str) -> bool:
    """Age-gate / login-required failures that a browser session can satisfy."""
    m = str(msg).lower()
    return any(k in m for k in (
        "sign in to confirm your age", "age-restricted", "age restricted",
        "confirm your age", "sign in to confirm", "login required",
        "this video may be inappropriate", "private video",
    ))


# Browsers yt-dlp can read cookies from, in the order we try them.
COOKIE_BROWSERS = ("chrome", "edge", "firefox", "brave", "opera", "vivaldi", "chromium")


def process_youtube_video(url, output_root, profile_name="Cinematic",
                          progress_callback=None, clip=None, engine=None,
                          cookies_from_browser=None):
    """
    Downloads a YouTube video (optionally only clip=(start_s, end_s)),
    runs Chromanator analysis, and deletes the download.
    Returns a result dict: {"status": "completed"|"failed", "url": ..., ...}
    """
    temp_dir = os.path.join(os.getcwd(), "temp_yt")
    os.makedirs(temp_dir, exist_ok=True)

    def report(pct, msg):
        if progress_callback:
            progress_callback(pct, msg)
        else:
            sys.stdout.write(f"\r  {int(pct*100):3d}% | {msg[:90]:90s}")
            sys.stdout.flush()

    report(0, f"Fetching: {url}")

    # 1. Download (h264/avc1 preferred for OpenCV decode reliability)
    ydl_opts = {
        'format': 'bestvideo[height<=720][vcodec^=avc1]+bestaudio/best[height<=720][ext=mp4]/best',
        'outtmpl': os.path.join(temp_dir, '%(id)s.%(ext)s'),
        'merge_output_format': 'mp4',
        'noplaylist': True,
        'quiet': True,
        'no_warnings': True,
        'progress_hooks': [lambda d: report(
            0.08 * (d.get('downloaded_bytes', 0) / max(1, d.get('total_bytes')
                    or d.get('total_bytes_estimate') or 1)),
            f"Downloading... {d.get('_percent_str', '').strip()}"
        ) if d.get('status') == 'downloading' else None],
    }
    if clip:
        start_s, end_s = clip
        ydl_opts['download_ranges'] = yt_dlp.utils.download_range_func(
            None, [(start_s, end_s)])
        ydl_opts['force_keyframes_at_cuts'] = True

    def _attempt(opts):
        """Run one download attempt; returns (video_path, title)."""
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            title = info.get('title', 'video')
            rd = info.get('requested_downloads') or []
            if rd and rd[0].get('filepath'):
                path = rd[0]['filepath']
            else:
                path = ydl.prepare_filename(info)
                base = os.path.splitext(path)[0]
                if not os.path.exists(path) and os.path.exists(base + ".mp4"):
                    path = base + ".mp4"
            return path, title

    # A manually exported cookies.txt bypasses every browser-lock problem.
    cookie_file = os.environ.get("CHROMANATOR_COOKIES")
    if cookie_file and os.path.isfile(cookie_file):
        ydl_opts['cookiefile'] = cookie_file

    video_path = None
    video_title = "video"
    try:
        if cookies_from_browser:
            ydl_opts['cookiesfrombrowser'] = (cookies_from_browser,)
        video_path, video_title = _attempt(ydl_opts)
    except Exception as e:
        # Age-restricted / login-gated videos need an authenticated session.
        # Retry using the cookies of a browser where the user is already
        # signed in to YouTube (yt-dlp reads them locally; nothing is sent
        # anywhere except to YouTube itself as the user's normal session).
        if _is_auth_error(e) and not cookies_from_browser:
            report(0.02, "Age-restricted video — retrying with browser cookies...")
            last_err = e
            for browser in COOKIE_BROWSERS:
                try:
                    opts = dict(ydl_opts)
                    opts['cookiesfrombrowser'] = (browser,)
                    video_path, video_title = _attempt(opts)
                    report(0.05, f"Authenticated via {browser} cookies.")
                    last_err = None
                    break
                except Exception as e2:
                    last_err = e2
                    continue
            if last_err is not None:
                # Chrome/Edge v127+ encrypt their cookie store with app-bound
                # DPAPI keys that yt-dlp cannot read while the browser is
                # running (and often not at all). Firefox has no such lock, so
                # it is the reliable route; a manually exported cookies.txt
                # always works.
                err_txt = str(last_err).lower()
                if "dpapi" in err_txt or "could not copy" in err_txt:
                    hint = ("Chrome/Edge cookies are locked by Windows DPAPI. "
                            "Easiest fix: sign in to YouTube in FIREFOX and retry "
                            "(Firefox cookies are readable). Alternatively export "
                            "cookies.txt and set CHROMANATOR_COOKIES=<path>.")
                else:
                    hint = ("Sign in to YouTube in Firefox (recommended) or Chrome, "
                            "fully close the browser, and retry. Alternatively "
                            "export cookies.txt and set CHROMANATOR_COOKIES=<path>.")
                report(0, f"❌ Age-restricted, no usable session. {hint}")
                return {"status": "failed", "url": url,
                        "error": f"age-restricted: {hint}"}
        else:
            report(0, f"❌ Download Failed: {e}")
            return {"status": "failed", "url": url, "error": f"download: {e}"}

    if not video_path or not os.path.exists(video_path):
        report(0, "❌ Could not locate downloaded file.")
        return {"status": "failed", "url": url, "error": "file not found after download"}

    clip_note = f" [clip {clip[0]:.0f}s-{clip[1]:.0f}s]" if clip else ""
    report(0.1, f"Downloaded: {video_title}{clip_note}")

    # Give the analysis output a human-readable name: rename id.mp4 -> title.mp4
    try:
        from core.utils import safe_name
        nice = safe_name(video_title)[:120] or "video"
        nice_path = os.path.join(temp_dir, nice + os.path.splitext(video_path)[1])
        if nice_path != video_path and not os.path.exists(nice_path):
            os.rename(video_path, nice_path)
            video_path = nice_path
    except OSError:
        pass

    # 2. Analyze (engine reuse across a queue keeps U2Net loaded)
    result = {"status": "failed", "url": url, "title": video_title}
    try:
        if engine is None:
            engine = AnalysisEngine(profile_name, output_root)

        def internal_cb(pct, msg):
            report(0.1 + pct * 0.85, msg)

        res = engine.process_video(video_path, progress_callback=internal_cb)
        result.update(res)
        result["status"] = "completed"
        report(0.97, f"Analysis Complete! Scenes: {res.get('scenes')}")
    except Exception as e:
        result["error"] = f"analysis: {e}"
        report(0, f"❌ Analysis Failed: {e}")
        if not progress_callback:
            import traceback
            traceback.print_exc()

    # 3. Cleanup
    try:
        if os.path.exists(video_path):
            os.remove(video_path)
        if os.path.isdir(temp_dir) and not os.listdir(temp_dir):
            os.rmdir(temp_dir)
        report(1.0, "Done")
    except Exception as e:
        print(f"\n⚠️ Warning: Could not delete temp file: {e}")

    return result


# ---------------------------------------------------------------------------
# Queue
# ---------------------------------------------------------------------------
def process_youtube_queue(lines, output_root, profile_name="Cinematic",
                          progress_callback=None, stop_flag=None,
                          cookies_from_browser=None):
    """
    Process a list of queue lines (see module docstring for the format).
    Playlists expand to their entries (clip ranges apply per-line, so a range
    on a playlist line applies to every entry).
    progress_callback(frac, msg) covers the whole queue.
    stop_flag: optional callable returning True to stop after the current item.
    Returns a summary dict.
    """
    # Parse + expand
    items = []
    errors = []
    for raw in lines:
        try:
            parsed = parse_queue_line(raw)
        except ValueError as e:
            errors.append(str(e))
            continue
        if parsed is None:
            continue
        url, s, e = parsed
        for u in expand_playlist(url):
            items.append((u, (s, e) if s is not None else None))

    total = len(items)
    if total == 0:
        return {"total": 0, "completed": 0, "failed": 0,
                "errors": errors or ["No valid URLs in queue."], "results": []}

    engine = AnalysisEngine(profile_name, output_root)
    results = []
    completed = failed = 0
    for i, (url, clip) in enumerate(items):
        if stop_flag and stop_flag():
            break

        def cb(pct, msg, _i=i):
            if progress_callback:
                progress_callback((_i + pct) / total, f"[{_i+1}/{total}] {msg}")

        res = process_youtube_video(url, output_root, profile_name,
                                    progress_callback=cb, clip=clip, engine=engine,
                                    cookies_from_browser=cookies_from_browser)
        results.append(res)
        if res.get("status") == "completed":
            completed += 1
        else:
            failed += 1
            errors.append(f"{url}: {res.get('error', 'unknown error')}")

    if progress_callback:
        progress_callback(1.0, f"Queue done: {completed} ok, {failed} failed.")
    return {"total": total, "completed": completed, "failed": failed,
            "errors": errors, "results": results,
            **{k: results[-1].get(k) for k in ("requested", "active", "message")
               if results and results[-1].get(k) is not None}}


if __name__ == "__main__":
    enable_utf8_console()
    parser = argparse.ArgumentParser(description="Analyze YouTube videos directly.")
    parser.add_argument("url", nargs="?", help="YouTube Video/Playlist URL")
    parser.add_argument("--queue", "-q", help="Text file with one URL per line "
                                              "(optional '| START-END' clip range)")
    parser.add_argument("--clip", help="Clip range for a single URL, e.g. 5:00-25:00")
    parser.add_argument("--output", "-o", default="outputs", help="Output root folder")
    parser.add_argument("--profile", "-p", default="Cinematic", choices=PROFILES.keys())
    args = parser.parse_args()

    if args.queue:
        with open(args.queue, encoding="utf-8") as f:
            queue_lines = f.readlines()
        summary = process_youtube_queue(queue_lines, args.output, args.profile)
        print(f"\nQueue finished: {summary['completed']}/{summary['total']} ok.")
        for err in summary["errors"]:
            print(f"  ! {err}")
    elif args.url:
        line = args.url + (f" | {args.clip}" if args.clip else "")
        parsed = parse_queue_line(line)
        url, s, e = parsed
        process_youtube_video(url, args.output, args.profile,
                              clip=(s, e) if s is not None else None)
        print()
    else:
        parser.error("Provide a URL or --queue FILE")
