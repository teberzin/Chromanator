"""Process-level setup that MUST run before OpenCV/FFmpeg are imported.

OpenCV reads these environment variables once, when its FFmpeg backend is first
loaded. Setting them inside a module that already imported cv2 is too late,
which is why the H.264 decoder chatter ("mmco: unref short failure",
"co located POCs unavailable") kept flooding the console: those lines come from
FFmpeg itself, not from Python logging, so they cannot be filtered afterwards.

Import this module FIRST in every entry point (GUI, CLI tools, pipeline).
"""
import os

# AV_LOG_QUIET — suppress FFmpeg's own decoder diagnostics.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")


def silence_opencv() -> None:
    """Also quiet OpenCV's own logger once cv2 is available."""
    try:
        import cv2
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass
