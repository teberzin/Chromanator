"""Chromanator one-command research pipeline.

Chains:  batch analysis -> master-CSV aggregation -> thesis charts + statistics.
Re-running after a code fix regenerates everything with a single command.

Examples:
    # Analyze one folder of videos, then aggregate + visualize:
    python analyze.py -i "D:/Corpus/Games" -o outputs/Games -p Gameplay

    # Two-group comparison (runs stats Games vs Movies at the end):
    python analyze.py -i "D:/Corpus/Games" -o outputs/Games -p Gameplay ^
                      --compare "outputs/Movies"

    # Skip re-analysis, only rebuild aggregation + charts from existing outputs:
    python analyze.py -o outputs/Games --skip-analysis --compare outputs/Movies
"""
# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if _os.path.basename(_os.path.dirname(_os.path.abspath(__file__))) == 'tools' else _os.path.dirname(_os.path.abspath(__file__)))
import core._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import os
import sys
import argparse
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
PY = sys.executable


def run_step(name, argv):
    print(f"\n{'='*60}\nSTEP: {name}\n{'='*60}")
    r = subprocess.run([PY] + argv, cwd=ROOT)
    if r.returncode != 0:
        print(f"Step '{name}' failed (exit {r.returncode}). Aborting pipeline.")
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser(description="Chromanator full pipeline")
    ap.add_argument("--input", "-i", help="Folder of videos to analyze (recursive)")
    ap.add_argument("--output", "-o", required=True, help="Output root for this group")
    ap.add_argument("--profile", "-p", default="Cinematic",
                    choices=["Cinematic", "Gameplay", "Debug", "Custom"])
    ap.add_argument("--compare", help="Second output root (e.g. the other medium) "
                                      "for cross-group statistics")
    ap.add_argument("--skip-analysis", action="store_true",
                    help="Only aggregate + visualize existing outputs")
    ap.add_argument("--resume", action="store_true",
                    help="Skip videos already completed (manifest.json present)")
    ap.add_argument("--corpus", help="corpus.csv with declared medium/genre per title "
                                     "(default: <output>/corpus.csv if present)")
    ap.add_argument("--init-corpus", action="store_true",
                    help="Create/update <output>/corpus.csv from analyzed titles, then stop")
    ap.add_argument("--study", "-s", help="Build results for one study only "
                                          "(corpus.csv 'study' column). Lets one "
                                          "corpus serve several articles.")
    args = ap.parse_args()

    if args.init_corpus:
        run_step("Initialize corpus sheet",
                 ["tools/corpus.py", "init", "-d", args.output])
        print("\nFill in the 'medium' (and genre/year) columns, then re-run without "
              "--init-corpus.")
        return

    if not args.skip_analysis:
        if not args.input:
            ap.error("--input is required unless --skip-analysis is set")
        batch_args = ["tools/batch_runner.py", "-i", args.input, "-o", args.output,
                      "-p", args.profile]
        if args.resume:
            batch_args.append("--resume")
        run_step("Batch analysis", batch_args)

    agg_args = ["tools/aggregate_results.py", "-d", args.output]
    if args.corpus:
        agg_args += ["-c", args.corpus]
    if args.study:
        agg_args += ["-s", args.study]
    run_step("Aggregate master CSV", agg_args)

    # Each study gets its own results folder, so articles never overwrite
    # one another's tables and figures.
    charts_dir = (os.path.join(args.output, "studies", args.study, "Results")
                  if args.study else os.path.join(args.output, "Thesis_Charts"))
    if args.compare:
        run_step("Thesis charts + statistics (two groups)",
                 ["tools/visualize_thesis.py", "-A", args.output,
                  "-B", args.compare, "-o", charts_dir])
    else:
        master = os.path.join(args.output, "master_thesis_data.csv")
        if os.path.exists(master):
            run_step("Thesis charts (single group)",
                     ["tools/visualize_thesis.py", "-i", master, "-o", charts_dir])

    print("\nPipeline complete.")
    print(f"  Outputs:      {args.output}")
    print(f"  Master CSV:   {os.path.join(args.output, 'master_thesis_data.csv')}")
    print(f"  Charts/stats: {charts_dir}")
    if args.study:
        print(f"  Study:        {args.study} "
              f"(protocol: {os.path.join(args.output, 'studies', args.study, 'protocol.md')})")


if __name__ == "__main__":
    from core.utils import enable_utf8_console
    enable_utf8_console()
    main()
