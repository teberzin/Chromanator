import os
import sys
import pandas as pd
import argparse
import glob

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tools.corpus import join_metadata


def aggregate_data(output_root, dataset_name="master_dataset.csv", corpus_path=None,
                   study=None):
    """
    Crawls the output_root for all 'scenes.csv' files and combines them.
    Tries to infer 'Medium' (Movie vs Game) from the folder structure if possible,
    or leaves it for manual labeling.
    """
    print(f"Scanning {output_root} for analysis data...")
    
    # Pattern: output_root/<VideoName>/Data/tables/scenes.csv (or just Data/scenes.csv depending on engine version)
    # We'll search recursively for scenes.csv
    csv_files = glob.glob(os.path.join(output_root, "**", "scenes.csv"), recursive=True)
    
    if not csv_files:
        print("No scenes.csv files found.")
        return

    print(f"Found {len(csv_files)} datasets. Merging...")
    
    all_dfs = []
    
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            
            # Extract Video Name from path (usually the parent of Data)
            # path: .../VideoName/Data/tables/scenes.csv
            # parts: [..., VideoName, Data, tables, scenes.csv]
            parts = os.path.normpath(f).split(os.sep)
            
            # Robust way to find the video root folder name relative to output_root
            # This is tricky because output_root might be relative.
            # Let's just use the folder name 3 levels up from the csv file
            # scenes.csv -> tables -> Data -> VideoName
            # OR scenes.csv -> Data -> VideoName (older versions)
            
            if "tables" in parts:
                vid_name = parts[-4]
            else:
                vid_name = parts[-3]
            
            df['video_name'] = vid_name

            # Fallback grouping from folder names. A corpus.csv (if present)
            # overrides this below — declared metadata beats path guessing.
            if "Games" in parts or "Gameplay" in parts:
                df['medium'] = "Game"
            elif "Movies" in parts or "Film" in parts:
                df['medium'] = "Movie"
            else:
                df['medium'] = "Unknown"

            all_dfs.append(df)
            
        except Exception as e:
            print(f"Error reading {f}: {e}")

    if not all_dfs:
        print("No valid data frames extracted.")
        return

    master_df = pd.concat(all_dfs, ignore_index=True)

    # Scene-quality reporting: near-black scenes (fades, black frames, title
    # cards) are kept in the master CSV but flagged, so downstream statistics
    # can exclude them rather than averaging blackness into a title's identity.
    if 'low_signal' in master_df.columns:
        n_low = int(master_df['low_signal'].fillna(False).astype(bool).sum())
        if n_low:
            pct = 100.0 * n_low / max(1, len(master_df))
            print(f"   Scene quality: {n_low} near-black/low-signal scene(s) "
                  f"flagged ({pct:.1f}%) — excluded from statistics by default.")

    # Join declared corpus metadata (medium/genre/year/source) when available
    if corpus_path is None:
        default_corpus = os.path.join(output_root, "corpus.csv")
        corpus_path = default_corpus if os.path.exists(default_corpus) else None
    master_df, corpus_note = join_metadata(master_df, corpus_path)

    # Restrict to one study when asked, so several articles can be built from
    # the same analyzed corpus without re-running any analysis.
    if study:
        if 'study' not in master_df.columns:
            print(f"   WARNING: --study '{study}' requested but corpus.csv has no "
                  f"'study' column; using all titles.")
        else:
            before_titles = master_df['video_name'].nunique()
            mask = master_df['study'].fillna("").astype(str).apply(
                lambda s: study.strip() in [t.strip() for t in s.split(";") if t.strip()])
            master_df = master_df[mask]
            after_titles = master_df['video_name'].nunique() if not master_df.empty else 0
            print(f"   Study filter '{study}': {after_titles}/{before_titles} titles kept.")
            if master_df.empty:
                print(f"   No titles tagged '{study}'. Tag them in corpus.csv "
                      f"('study' column), then re-run.")
                return

    out_path = os.path.join(output_root, dataset_name)
    master_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"✅ Success! Master dataset saved to:\n   {out_path}")
    print(f"   Total Scenes: {len(master_df)}")
    print(f"   Unique Videos: {master_df['video_name'].nunique()}")
    print(f"   Metadata: {corpus_note}")
    if 'medium' in master_df.columns:
        per_title = master_df.groupby('medium')['video_name'].nunique()
        print("   Titles per group (unit of statistical inference):")
        for medium, n in per_title.items():
            warn = "" if n >= 3 else "   <-- too few titles for a meaningful test"
            print(f"     {medium}: {n}{warn}")
        if master_df['medium'].isna().any() or (master_df['medium'] == 'Unknown').any():
            print("   Tip: run  python tools/corpus.py init -d "
                  f"\"{output_root}\"  to declare medium/genre per title.")
    print("   Columns:", list(master_df.columns))

if __name__ == "__main__":
    from core.utils import enable_utf8_console
    enable_utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", "-d", required=True, help="Path to the 'outputs' folder")
    parser.add_argument("--name", "-n", default="master_thesis_data.csv", help="Output filename")
    parser.add_argument("--corpus", "-c", default=None,
                        help="corpus.csv with declared metadata "
                             "(default: <dir>/corpus.csv if it exists)")
    parser.add_argument("--study", "-s", default=None,
                        help="Only include titles tagged with this study "
                             "(corpus.csv 'study' column)")
    args = parser.parse_args()

    aggregate_data(args.dir, args.name, corpus_path=args.corpus, study=args.study)
