"""Command-line entry point: ``chromanator <command> [options]``.

Each research step is an ordinary module with its own argument parser, so
``chromanator <command> --help`` shows that step's options, and the same step
also runs as ``python -m chromanator.<module>``.
"""
from __future__ import annotations

import argparse
import runpy
import sys

from chromanator import _bootstrap  # noqa: F401  (must precede any OpenCV import)
from chromanator._version import __version__

# command -> (module, one-line help)
COMMANDS = {
    # measurement
    "analyze":   (None, "Analyze one video, image or image folder"),
    "batch":     ("chromanator.pipeline.batch", "Analyze every video (or image set) in a folder"),
    "watch":     ("chromanator.pipeline.watch", "Analyze recordings as they appear in a folder"),
    "run":       ("chromanator.pipeline.run", "One-command pipeline: batch -> aggregate -> figures and statistics"),
    # corpus and statistics
    "corpus":    ("chromanator.analysis.corpus", "Create or check corpus.csv (medium, genre, year per title)"),
    "study":     ("chromanator.analysis.study", "Create, list or check per-study protocols"),
    "aggregate": ("chromanator.analysis.aggregate", "Merge per-title results into one master table"),
    "figures":   ("chromanator.analysis.figures", "Figures and group statistics from a master table"),
    "compare":   ("chromanator.analysis.compare", "Side-by-side visual comparison of two analysed titles"),
    "article":   ("chromanator.analysis.article", "Results tables, drafted prose and summary figures"),
    "calibrate": ("chromanator.analysis.calibrate", "Calibrate descriptive language to your corpus quartiles"),
    # validation
    "validate-saliency": ("chromanator.validation.saliency_benchmark",
                          "Score attention maps against human eye-tracking data (MIT1003)"),
    "robustness": ("chromanator.validation.robustness",
                   "How much do metrics change between attention models?"),
    # setup
    "weights":   (None, "Download or locate model weights (u2net, unisal)"),
    "gui":       ("chromanator.gui.app", "Start the desktop application"),
    # optional
    "youtube":   ("chromanator.extras.youtube", "[extras] Analyze YouTube videos or playlists"),
}


def _run_module(module: str, argv: list[str], prog: str) -> int:
    sys.argv = [prog] + argv
    try:
        runpy.run_module(module, run_name="__main__")  # keeps sys.argv[0] as the prog name
    except SystemExit as e:
        return int(e.code or 0) if not isinstance(e.code, str) else 1
    return 0


def _analyze(argv: list[str]) -> int:
    from chromanator.core.config import PROFILE_CHOICES
    ap = argparse.ArgumentParser(prog="chromanator analyze",
                                 description="Analyze one video, image or image folder.")
    ap.add_argument("input", help="Video file, image file or folder of images")
    ap.add_argument("-o", "--output", default="outputs", help="Output root (default: outputs)")
    ap.add_argument("-p", "--profile", default="Film", choices=PROFILE_CHOICES,
                    help="Preset (default: Film)")
    ap.add_argument("--outputs", choices=["data", "standard", "full"], default=None,
                    help="Which files to write (never changes a measured value)")
    a = ap.parse_args(argv)

    from chromanator.core.engine import AnalysisEngine
    from chromanator.core.utils import enable_utf8_console
    enable_utf8_console()

    def progress(pct, msg):
        sys.stdout.write(f"\r  {int(pct * 100):3d}% | {msg[:70]:<70}")
        sys.stdout.flush()

    res = AnalysisEngine(a.profile, output_root=a.output, outputs=a.outputs).process_path(
        a.input, progress_callback=progress)
    print()
    if res.get("active") and res.get("active") != res.get("requested"):
        print(f"WARNING: saliency fallback - requested {res.get('requested')}, "
              f"used {res.get('active')}: {res.get('message')}")
    kind = res.get("type", "video")
    what = ("1 image" if kind == "image" else f"{res.get('images', 0)} images"
            if kind == "image_set" else f"{res.get('scenes', 0)} segments")
    print(f"Done: {what} -> {res.get('output_dir')}")
    return 0


def _weights(argv: list[str]) -> int:
    from chromanator.saliency import weights
    ap = argparse.ArgumentParser(prog="chromanator weights",
                                 description="Manage attention-model weights.")
    ap.add_argument("action", choices=["status", "download"])
    ap.add_argument("model", nargs="?", default="all", choices=["all", *weights.MODELS])
    a = ap.parse_args(argv)
    names = list(weights.MODELS) if a.model == "all" else [a.model]
    for name in names:
        if a.action == "download" and not weights.available(name):
            def cb(frac, msg):
                sys.stdout.write(f"\r  {msg}")
                sys.stdout.flush()
            weights.download(name, progress_cb=cb)
            print()
        state = "present" if weights.available(name) else "missing"
        print(f"{name:8s} {state:8s} {weights.path(name)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        width = max(map(len, COMMANDS))
        print(f"Chromanator {__version__}: attention-weighted colour analysis of film "
              f"and game footage\n\nusage: chromanator <command> [options]\n\ncommands:")
        for name, (_, help_) in COMMANDS.items():
            print(f"  {name:<{width}}  {help_}")
        print("\n'chromanator <command> --help' shows a command's options.")
        return 0
    if argv[0] in ("-V", "--version"):
        print(__version__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd not in COMMANDS:
        print(f"chromanator: unknown command '{cmd}'. See 'chromanator --help'.", file=sys.stderr)
        return 2
    if cmd == "analyze":
        return _analyze(rest)
    if cmd == "weights":
        return _weights(rest)
    if cmd == "gui":
        from chromanator.gui import main as gui_main
        return gui_main() or 0
    return _run_module(COMMANDS[cmd][0], rest, f"chromanator {cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
