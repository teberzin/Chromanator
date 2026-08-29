"""Calibrate the report's descriptive language to YOUR corpus.

The default adjectives ("muted", "high-key") come from hard-coded cutoffs with
no empirical basis. This tool replaces them with quartiles computed from your
own analyzed dataset, so a scene is described relative to the distribution it
actually belongs to ("in the highest quartile of chroma for this corpus")
rather than against an arbitrary constant.

    python tools/calibrate_reporting.py -i outputs/master_thesis_data.csv

Writes reporting_calibration.json next to the project root (or --output).
Delete that file to return to the documented default bands.
"""
import os
import sys
import json
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd

from core.reporting import CALIBRATION_FILENAME

CALIBRATED_METRICS = ["avg_L", "avg_C", "chromatic_diversity", "chroma_entropy",
                      "saliency_guidance_delta", "mean_delta_e",
                      "mean_color_velocity", "scenes_per_minute"]


def calibrate(csv_path, out_path=None, group_col="medium"):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    out_path = out_path or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        CALIBRATION_FILENAME)

    cal = {"_source": os.path.abspath(csv_path), "_n_scenes": int(len(df))}
    title_col = next((c for c in ("video_name", "video") if c in df.columns), None)
    if title_col:
        cal["_n_titles"] = int(df[title_col].nunique())

    for m in CALIBRATED_METRICS:
        if m not in df.columns:
            continue
        s = df[m].dropna()
        if len(s) < 8:
            continue
        cal[m] = [round(float(s.quantile(q)), 4) for q in (0.25, 0.5, 0.75)]

    # Per-group quartiles are informative for the write-up even though the
    # reporter uses the pooled ones.
    if group_col in df.columns:
        cal["_by_group"] = {}
        for grp, sub in df.groupby(group_col):
            cal["_by_group"][str(grp)] = {
                m: [round(float(sub[m].dropna().quantile(q)), 4) for q in (0.25, 0.5, 0.75)]
                for m in CALIBRATED_METRICS
                if m in sub.columns and sub[m].dropna().shape[0] >= 8
            }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)
    return out_path, cal


if __name__ == "__main__":
    from core.utils import enable_utf8_console
    enable_utf8_console()

    ap = argparse.ArgumentParser(description="Corpus-calibrate report descriptions.")
    ap.add_argument("--input", "-i", required=True, help="master_thesis_data.csv")
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument("--group", default="medium")
    args = ap.parse_args()

    path, cal = calibrate(args.input, args.output, args.group)
    metrics = [k for k in cal if not k.startswith("_")]
    print(f"Calibration written to {path}")
    print(f"  scenes: {cal.get('_n_scenes')}  titles: {cal.get('_n_titles', 'n/a')}")
    print(f"  calibrated metrics ({len(metrics)}):")
    for m in metrics:
        q1, q2, q3 = cal[m]
        print(f"    {m:26s} Q1={q1:8.3f}  median={q2:8.3f}  Q3={q3:8.3f}")
    print("\nReports will now describe scenes relative to this distribution.")
    print(f"Delete {os.path.basename(path)} to revert to the default bands.")
