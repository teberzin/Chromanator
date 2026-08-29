"""Corpus metadata for Chromanator.

Replaces folder-name guessing ("does the path contain 'game'?") with an
explicit, citable corpus sheet. This is what makes your dataset describable in
a methods section: every analyzed title has a declared medium, genre, year and
source.

corpus.csv columns
------------------
Required:
    folder   - the output folder name for the title (matches video_name in the
               aggregated CSV, e.g. "Hades_Longplay.mp4")
    title    - human-readable title ("Hades")
    medium   - the grouping variable for statistics ("Game" / "Movie")
Optional (recommended):
    genre, year, developer_studio, source, url, notes

CLI
---
    # 1. Generate a template from what you have already analyzed:
    python tools/corpus.py init -d outputs -o outputs/corpus.csv

    # 2. Fill in medium/genre/year in Excel, then check it:
    python tools/corpus.py check -d outputs -c outputs/corpus.csv
"""
import os
import sys
import argparse
import glob

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd

REQUIRED = ["folder", "title", "medium"]
# 'study' assigns a title to one or more articles (semicolon-separated), so a
# single corpus can serve several papers with different sampling rules.
OPTIONAL = ["genre", "year", "developer_studio", "source", "url", "study", "notes"]
COLUMNS = REQUIRED + OPTIONAL


def discover_folders(output_root):
    """Folder names of analyzed titles (those containing a scenes.csv)."""
    found = []
    for pat in ("*/Data/scenes.csv", "*/Data/tables/scenes.csv"):
        for p in glob.glob(os.path.join(output_root, pat)):
            rel = os.path.relpath(p, output_root)
            found.append(rel.split(os.sep)[0])
    return sorted(set(found))


def _guess_medium(folder):
    f = folder.lower()
    if any(k in f for k in ("game", "gameplay", "longplay", "playthrough")):
        return "Game"
    if any(k in f for k in ("movie", "film", "trailer_movie")):
        return "Movie"
    return ""  # leave blank on purpose — force an explicit decision


def init_corpus(output_root, out_path, overwrite=False):
    folders = discover_folders(output_root)
    if not folders:
        print(f"No analyzed titles found under {output_root}.")
        return 1

    existing = None
    if os.path.exists(out_path) and not overwrite:
        existing = pd.read_csv(out_path, encoding="utf-8-sig")
        known = set(existing["folder"].astype(str))
        new = [f for f in folders if f not in known]
        if not new:
            print(f"{out_path} is already up to date ({len(folders)} titles).")
            return 0
        rows = [{"folder": f, "title": os.path.splitext(f)[0].replace("_", " "),
                 "medium": _guess_medium(f)} for f in new]
        df = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
        print(f"Added {len(new)} new title(s) to {out_path}.")
    else:
        rows = [{"folder": f, "title": os.path.splitext(f)[0].replace("_", " "),
                 "medium": _guess_medium(f)} for f in folders]
        df = pd.DataFrame(rows)
        print(f"Created {out_path} with {len(rows)} title(s).")

    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    df = df[COLUMNS + [c for c in df.columns if c not in COLUMNS]]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    blanks = int((df["medium"].astype(str).str.strip() == "").sum())
    if blanks:
        print(f"  -> {blanks} row(s) need a 'medium' value. Open it in Excel and fill them in.")
    return 0


def load_corpus(corpus_path):
    """Read and validate a corpus sheet. Returns a DataFrame."""
    df = pd.read_csv(corpus_path, encoding="utf-8-sig")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"corpus.csv is missing required column(s): {missing}")
    # Empty cells come back as NaN -> str() would make the literal "nan",
    # which must not be mistaken for a declared value.
    for col in ("folder", "medium"):
        df[col] = (df[col].astype(str).str.strip()
                   .replace({"nan": "", "NaN": "", "None": ""}))
    return df


def check_corpus(output_root, corpus_path):
    """Report mismatches between analyzed folders and the corpus sheet."""
    df = load_corpus(corpus_path)
    folders = set(discover_folders(output_root))
    listed = set(df["folder"])

    missing_meta = sorted(folders - listed)
    stale = sorted(listed - folders)
    blank = sorted(df[df["medium"] == ""]["folder"])
    dupes = sorted(df[df["folder"].duplicated()]["folder"])

    print(f"Analyzed titles : {len(folders)}")
    print(f"Corpus rows     : {len(df)}")
    for label, items in (("Analyzed but NOT in corpus", missing_meta),
                         ("In corpus but not analyzed", stale),
                         ("Missing 'medium' value", blank),
                         ("Duplicate folder rows", dupes)):
        if items:
            print(f"\n{label} ({len(items)}):")
            for i in items[:20]:
                print(f"  - {i}")
            if len(items) > 20:
                print(f"  ... and {len(items)-20} more")

    if not (missing_meta or blank or dupes):
        counts = df[df["folder"].isin(folders)]["medium"].value_counts()
        print("\nCorpus is complete. Titles per group:")
        for medium, n in counts.items():
            flag = "" if n >= 3 else "   <-- too few titles for a meaningful test"
            print(f"  {medium}: {n}{flag}")
        return 0
    print("\nCorpus is INCOMPLETE — fix the items above before running statistics.")
    return 1


def join_metadata(df, corpus_path, folder_col="video_name"):
    """
    Left-join corpus metadata onto an aggregated scenes DataFrame.
    Corpus columns win over any inferred ones (e.g. a guessed 'medium').
    Returns (joined_df, note_string).
    """
    if not corpus_path or not os.path.exists(corpus_path):
        return df, "no corpus.csv (medium inferred from folder names)"
    meta = load_corpus(corpus_path)
    meta_cols = [c for c in meta.columns if c != "folder"]
    df = df.copy()
    df["_folder_key"] = df[folder_col].astype(str).str.strip()
    drop = [c for c in meta_cols if c in df.columns]
    if drop:
        df = df.drop(columns=drop)
    out = df.merge(meta, how="left", left_on="_folder_key", right_on="folder")
    out = out.drop(columns=["_folder_key"] + (["folder"] if "folder" in out.columns else []))
    matched = int(out["medium"].notna().sum()) if "medium" in out.columns else 0
    note = f"corpus.csv joined ({matched}/{len(out)} scene rows matched)"
    return out, note


if __name__ == "__main__":
    from core.utils import enable_utf8_console
    enable_utf8_console()
    ap = argparse.ArgumentParser(description="Manage the Chromanator corpus sheet.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Create/update a corpus.csv template")
    p_init.add_argument("--dir", "-d", required=True, help="Outputs root")
    p_init.add_argument("--out", "-o", default=None, help="corpus.csv path")
    p_init.add_argument("--overwrite", action="store_true")

    p_check = sub.add_parser("check", help="Validate corpus.csv against outputs")
    p_check.add_argument("--dir", "-d", required=True, help="Outputs root")
    p_check.add_argument("--corpus", "-c", default=None, help="corpus.csv path")

    args = ap.parse_args()
    if args.cmd == "init":
        out = args.out or os.path.join(args.dir, "corpus.csv")
        raise SystemExit(init_corpus(args.dir, out, args.overwrite))
    else:
        corpus = args.corpus or os.path.join(args.dir, "corpus.csv")
        if not os.path.exists(corpus):
            print(f"No corpus at {corpus}. Run: python tools/corpus.py init -d {args.dir}")
            raise SystemExit(1)
        raise SystemExit(check_corpus(args.dir, corpus))
