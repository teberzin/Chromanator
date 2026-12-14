"""Chromanator one-command research pipeline.

Chains:  batch analysis -> master-CSV aggregation -> figures + statistics.
Re-running after a code fix regenerates everything with a single command.

Examples:
    # Analyze one folder of videos, then aggregate + visualize:
    chromanator run -i "D:/Corpus/Games" -o outputs/Games -p Gameplay

    # Two-group comparison (runs stats Games vs Movies at the end):
    chromanator run -i "D:/Corpus/Games" -o outputs/Games -p Gameplay ^
                    --compare "outputs/Movies"

    # Skip re-analysis, only rebuild aggregation + charts from existing outputs:
    chromanator run -o outputs/Games --skip-analysis --compare outputs/Movies
"""
# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import chromanator._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import os
import sys
import argparse
import subprocess

PY = sys.executable


def run_step(name, argv):
    print(f"\n{'='*60}\nSTEP: {name}\n{'='*60}")
    r = subprocess.run([PY, "-m", "chromanator"] + argv)
    if r.returncode != 0:
        print(f"Step '{name}' failed (exit {r.returncode}). Aborting pipeline.")
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser(description="Chromanator full pipeline")
    ap.add_argument("--input", "-i", help="Folder of videos to analyze (recursive)")
    ap.add_argument("--output", "-o", required=True, help="Output root for this group")
    ap.add_argument("--profile", "-p", default="Film",
                    choices=["Film", "Game", "Trailer", "Stills", "Preview", "Custom",
                             "Cinematic", "Gameplay", "Debug"],
                    help="Preset (Cinematic/Gameplay/Debug are the old names)")
    ap.add_argument("--outputs", choices=["data", "standard", "full"], default=None,
                    help="Override the preset's outputs (never changes measurements)")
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
                 ["corpus", "init", "-d", args.output])
        print("\nFill in the 'medium' (and genre/year) columns, then re-run without "
              "--init-corpus.")
        return

    if not args.skip_analysis:
        if not args.input:
            ap.error("--input is required unless --skip-analysis is set")
        batch_args = ["batch", "-i", args.input, "-o", args.output,
                      "-p", args.profile]
        if args.resume:
            batch_args.append("--resume")
        if args.outputs:
            batch_args += ["--outputs", args.outputs]
        run_step("Batch analysis", batch_args)

    agg_args = ["aggregate", "-d", args.output]
    if args.corpus:
        agg_args += ["-c", args.corpus]
    if args.study:
        agg_args += ["-s", args.study]
    run_step("Aggregate master CSV", agg_args)

    # Each study gets its own results folder, so articles never overwrite
    # one another's tables and figures.
    charts_dir = (os.path.join(args.output, "studies", args.study, "Results")
                  if args.study else os.path.join(args.output, "Results"))
    from chromanator.analysis.aggregate import master_filename
    master = os.path.join(args.output, master_filename(args.study))
    if args.compare:
        # Both groups go through the same loader as the master CSV, so each
        # folder's corpus.csv and the study filter apply to both.
        vis_args = ["figures", "-A", args.output,
                    "-B", args.compare, "-o", charts_dir]
        if args.corpus:
            vis_args += ["--corpus_a", args.corpus]
        if args.study:
            vis_args += ["--study", args.study]
        run_step("Figures + statistics (two groups)", vis_args)
    else:
        if os.path.exists(master):
            run_step("Figures (single group)",
                     ["figures", "-i", master, "-o", charts_dir])

    print("\nPipeline complete.")
    print(f"  Outputs:      {args.output}")
    print(f"  Master CSV:   {master}")
    print(f"  Charts/stats: {charts_dir}")
    if args.study:
        print(f"  Study:        {args.study} "
              f"(protocol: {os.path.join(args.output, 'studies', args.study, 'protocol.md')})")


if __name__ == "__main__":
    from chromanator.core.utils import enable_utf8_console
    enable_utf8_console()
    main()
