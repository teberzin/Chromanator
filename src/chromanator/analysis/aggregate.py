"""Merge per-title scenes.csv files into one master table.

This is the one loading path for every statistical tool. Single-group
and two-group studies both go through `load_master()`, so corpus metadata
(corpus.csv) and the study filter are always applied, and each title's
measurement configuration (from its manifest.json) travels with its rows so
that `measurement_mismatches()` can detect groups measured differently.
"""
import os
import json
import argparse
import glob


import pandas as pd

from chromanator.analysis.corpus import join_metadata
from chromanator.core.config import MEASUREMENT_KEYS

CFG_PREFIX = "cfg_"
CONTENT_TYPE_MEDIUM = {"film": "Movie", "game": "Game", "trailer": "Trailer",
                       "stills": "Stills"}


def master_filename(study=None, base="master_data.csv"):
    """A study gets its own master file, so the full corpus master is never
    overwritten by a filtered subset."""
    if not study:
        return base
    stem, ext = os.path.splitext(base)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in study.strip())
    return f"{stem}__{safe}{ext}"


LEGACY_MASTER = "master_thesis_data.csv"   # name used before 1.0


def find_master(folder, study=None):
    """Path of the master table in `folder`, accepting the pre-1.0 file name."""
    p = os.path.join(folder, master_filename(study))
    if not os.path.exists(p):
        legacy = os.path.join(folder, master_filename(study, base=LEGACY_MASTER))
        if os.path.exists(legacy):
            return legacy
    return p


def _title_from_csv_path(path):
    parts = os.path.normpath(path).split(os.sep)
    return parts[-4] if "tables" in parts else parts[-3]


def _manifest_columns(scenes_csv):
    """Provenance + measurement settings for one title, from its manifest.json."""
    data_dir = os.path.dirname(scenes_csv)
    if os.path.basename(data_dir) == "tables":
        data_dir = os.path.dirname(data_dir)
    path = os.path.join(data_dir, "manifest.json")
    out = {f"{CFG_PREFIX}profile": None, f"{CFG_PREFIX}chromanator_version": None,
           f"{CFG_PREFIX}saliency_active": None, f"{CFG_PREFIX}content_type": None,
           f"{CFG_PREFIX}source_type": None, f"{CFG_PREFIX}comparable": None}
    for k in MEASUREMENT_KEYS:
        out[CFG_PREFIX + k] = None
    if not os.path.isfile(path):
        return out
    try:
        with open(path, "r", encoding="utf-8") as f:
            man = json.load(f)
    except Exception:
        return out
    pc = man.get("processing_config", {}) or {}
    out[f"{CFG_PREFIX}profile"] = man.get("profile")
    out[f"{CFG_PREFIX}chromanator_version"] = man.get("chromanator_version")
    out[f"{CFG_PREFIX}saliency_active"] = (man.get("saliency") or {}).get("active")
    out[f"{CFG_PREFIX}content_type"] = man.get("content_type")
    out[f"{CFG_PREFIX}source_type"] = man.get("type")
    out[f"{CFG_PREFIX}comparable"] = man.get("comparable")
    for k in MEASUREMENT_KEYS:
        v = pc.get(k)
        out[CFG_PREFIX + k] = json.dumps(v) if isinstance(v, (list, dict)) else v
    return out


def load_scenes(output_root, label_medium_from_folder=None):
    """
    Read every scenes.csv under output_root into one DataFrame with
    video_name, medium (folder-name guess or the given label) and cfg_* columns.
    """
    csv_files = glob.glob(os.path.join(output_root, "**", "scenes.csv"), recursive=True)
    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"Error reading {f}: {e}")
            continue
        df["video_name"] = _title_from_csv_path(f)
        parts = os.path.normpath(f).split(os.sep)
        if label_medium_from_folder:
            df["medium"] = label_medium_from_folder
        elif "Games" in parts or "Gameplay" in parts:
            df["medium"] = "Game"
        elif "Movies" in parts or "Film" in parts:
            df["medium"] = "Movie"
        else:
            df["medium"] = "Unknown"
        man_cols = _manifest_columns(f)
        for k, v in man_cols.items():
            df[k] = v
        # Fall back to the preset's content type (Film/Game/Trailer/Stills)
        # when neither the caller nor the folder name gave a group.
        ct = man_cols.get(f"{CFG_PREFIX}content_type")
        if not label_medium_from_folder and (df["medium"] == "Unknown").all() and ct:
            df["medium"] = CONTENT_TYPE_MEDIUM.get(ct, str(ct).title())
        dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def apply_study_filter(df, study):
    """Keep titles tagged with `study` in corpus.csv's 'study' column."""
    if not study:
        return df
    if "study" not in df.columns:
        print(f"   WARNING: study '{study}' requested but corpus.csv has no "
              f"'study' column; using all titles.")
        return df
    before = df["video_name"].nunique()
    mask = df["study"].fillna("").astype(str).apply(
        lambda s: study.strip() in [t.strip() for t in s.split(";") if t.strip()])
    out = df[mask]
    print(f"   Study filter '{study}': {out['video_name'].nunique() if not out.empty else 0}"
          f"/{before} titles kept.")
    return out


def load_master(output_root, corpus_path=None, study=None, group_label=None):
    """
    The single loading path: scenes + manifest config + corpus metadata +
    study filter. `group_label` forces the grouping value (two-folder mode:
    each folder is one group); the declared medium is kept in
    'medium_declared' when corpus.csv provides it.
    """
    df = load_scenes(output_root, label_medium_from_folder=None)
    if df.empty:
        return df, "no data"
    if corpus_path is None:
        default_corpus = os.path.join(output_root, "corpus.csv")
        corpus_path = default_corpus if os.path.exists(default_corpus) else None
    df, note = join_metadata(df, corpus_path)
    if group_label is not None:
        if "medium" in df.columns:
            df["medium_declared"] = df["medium"]
        df["medium"] = group_label
    df = apply_study_filter(df, study)
    return df, note


def measurement_mismatches(df, group_col="medium", title_col="video_name"):
    """
    Measurement settings that are not identical across the titles being
    compared. Returns a list of human-readable warnings (empty = comparable).
    Titles without a manifest (outputs of old builds) are reported as unverifiable.
    """
    warnings = []
    if df is None or df.empty or title_col not in df.columns:
        return warnings
    cfg_cols = [CFG_PREFIX + k for k in MEASUREMENT_KEYS if CFG_PREFIX + k in df.columns]
    cfg_cols += [c for c in (f"{CFG_PREFIX}saliency_active",
                             f"{CFG_PREFIX}chromanator_version") if c in df.columns]
    if not cfg_cols:
        return ["No measurement configuration found (re-run the analysis with Chromanator 1.0 or later); "
                "comparability across groups cannot be verified."]
    per_title = df.groupby(title_col)[cfg_cols + ([group_col] if group_col in df.columns else [])].first()
    missing = per_title[cfg_cols].isna().all(axis=1)
    if missing.any():
        names = ", ".join(sorted(map(str, per_title.index[missing]))[:8])
        warnings.append(f"{int(missing.sum())} title(s) have no manifest.json, so their "
                        f"measurement settings cannot be verified: {names}"
                        f"{' ...' if missing.sum() > 8 else ''}")
    known = per_title[~missing]
    for c in cfg_cols:
        vals = known[c].dropna().astype(str).unique()
        if len(vals) <= 1:
            continue
        key = c[len(CFG_PREFIX):]
        if group_col in known.columns:
            by_group = (known.groupby(group_col)[c]
                        .apply(lambda s: sorted(s.dropna().astype(str).unique())).to_dict())
            detail = "; ".join(f"{g}: {', '.join(v)}" for g, v in by_group.items())
        else:
            detail = ", ".join(sorted(vals))
        warnings.append(f"'{key}' differs between titles ({detail}).")
    return warnings


def aggregate_data(output_root, dataset_name="master_data.csv", corpus_path=None,
                   study=None):
    """
    Crawl output_root for scenes.csv files, join metadata and write the master
    CSV. With a study, the file is named master_data__<study>.csv so the
    full-corpus master is left untouched.
    """
    print(f"Scanning {output_root} for analysis data...")
    master_df, corpus_note = load_master(output_root, corpus_path=corpus_path, study=study)
    if master_df.empty:
        print("No scenes.csv files found." if corpus_note == "no data"
              else f"No titles left after the study filter '{study}'. Tag them in "
                   f"corpus.csv ('study' column), then re-run.")
        return None

    # Scene-quality reporting: near-black scenes (fades, black frames, title
    # cards) are kept in the master CSV but flagged, so downstream statistics
    # can exclude them rather than averaging blackness into a title's identity.
    if 'low_signal' in master_df.columns:
        n_low = int(master_df['low_signal'].fillna(False).astype(bool).sum())
        if n_low:
            pct = 100.0 * n_low / max(1, len(master_df))
            print(f"   Scene quality: {n_low} near-black/low-signal scene(s) "
                  f"flagged ({pct:.1f}%) — excluded from statistics by default.")

    out_path = os.path.join(output_root, master_filename(study, dataset_name))
    master_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"Master dataset saved to:\n   {out_path}")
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
            print("   Tip: run  chromanator corpus init -d "
                  f"\"{output_root}\"  to declare medium/genre per title.")
    for w in measurement_mismatches(master_df):
        print(f"   COMPARABILITY WARNING: {w}")
    return out_path


if __name__ == "__main__":
    from chromanator.core.utils import enable_utf8_console
    enable_utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", "-d", required=True, help="Path to the 'outputs' folder")
    parser.add_argument("--name", "-n", default="master_data.csv", help="Output filename")
    parser.add_argument("--corpus", "-c", default=None,
                        help="corpus.csv with declared metadata "
                             "(default: <dir>/corpus.csv if it exists)")
    parser.add_argument("--study", "-s", default=None,
                        help="Only include titles tagged with this study "
                             "(corpus.csv 'study' column); writes "
                             "master_data__<study>.csv")
    args = parser.parse_args()

    aggregate_data(args.dir, args.name, corpus_path=args.corpus, study=args.study)
