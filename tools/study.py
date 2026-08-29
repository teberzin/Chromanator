"""Per-study protocols — one corpus, many articles.

A sampling protocol is not a property of the tool, it is a property of a
*research question*. A paper on colour pacing in horror games and a paper on
cutscene-versus-gameplay grading need different footage, different durations
and different groupings, even when they draw on the same analyzed titles.

So a study is declared explicitly and kept next to the data:

    studies/<name>/protocol.md   what you decided, and why (edit this)
    studies/<name>/study.json    machine-readable selection + parameters

Titles are assigned to studies with a `study` column in corpus.csv, which
accepts several tags separated by ';' — a title may serve more than one paper:

    folder,title,medium,genre,year,study
    Hades_longplay.mp4,Hades,Game,Action,2020,pacing;cutscenes

CLI
---
    python tools/study.py new  -d outputs -n pacing --question "..."
    python tools/study.py list -d outputs
    python tools/study.py check -d outputs -n pacing
"""
# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import core._bootstrap  # noqa: F401

import os
import sys
import json
import argparse
import datetime

import pandas as pd

from tools.corpus import load_corpus, discover_folders

STUDIES_DIRNAME = "studies"

PROTOCOL_TEMPLATE = """# Study protocol — {name}

*Created {date}. Fill this in **before** analyzing, and do not change it
afterwards without noting the change below. This file is the record of what you
decided and why; it is what makes the study auditable.*

## 1. Research question
{question}

## 2. Groups compared
- **Group A:** <e.g. Game — gameplay capture>
- **Group B:** <e.g. Film — theatrical release>
- Grouping variable in `corpus.csv`: `medium`

## 3. Inclusion criteria
- <e.g. released 2015-2025>
- <e.g. available at >=1080p, SDR only>
- <e.g. English-language release>

## 4. Exclusion criteria
- <e.g. remasters of pre-2015 titles>
- <e.g. HDR-only sources (colour not comparable)>
- <e.g. footage with permanent watermarks>

## 5. Sampling rule
- **What footage:** <e.g. gameplay only, no cutscenes / trailers only / full film>
- **How much per title:** <e.g. 21 minutes>
- **Where from:** <e.g. 3 x 7-minute segments at 25%, 50%, 75% of runtime>
- **Rationale:** <why this represents the work fairly for THIS question>

## 6. Analysis plan
- **Primary metrics:** <e.g. avg_C, mean_delta_e>
- **Secondary metrics:** <e.g. avg_L, scenes_per_minute>
- **Unit of inference:** title (per-title means)
- **Multiplicity:** Holm correction across the metric family
- **Target n:** <titles per group; note that n=12 detects only d>=1.14>

## 7. Deviations from protocol
*Record any change made after data collection started, with the date and reason.
An honest deviations list is far stronger than a protocol that looks perfect.*

- (none yet)
"""


def studies_dir(output_root):
    return os.path.join(output_root, STUDIES_DIRNAME)


def study_dir(output_root, name):
    return os.path.join(studies_dir(output_root), name)


def create_study(output_root, name, question="<state the question>",
                 groups=("Game", "Movie"), overwrite=False):
    d = study_dir(output_root, name)
    os.makedirs(d, exist_ok=True)
    proto = os.path.join(d, "protocol.md")
    meta = os.path.join(d, "study.json")

    if os.path.exists(proto) and not overwrite:
        print(f"Protocol already exists: {proto}")
    else:
        with open(proto, "w", encoding="utf-8") as f:
            f.write(PROTOCOL_TEMPLATE.format(
                name=name, question=question,
                date=datetime.date.today().isoformat()))
        print(f"Created {proto}")

    if not os.path.exists(meta) or overwrite:
        with open(meta, "w", encoding="utf-8") as f:
            json.dump({
                "name": name,
                "created": datetime.date.today().isoformat(),
                "question": question,
                "group_column": "medium",
                "groups": list(groups),
                "primary_metrics": ["avg_C", "mean_delta_e"],
                "notes": "Titles join this study via the 'study' column in corpus.csv "
                         "(semicolon-separated for multiple studies).",
            }, f, indent=2)
        print(f"Created {meta}")
    return d


def list_studies(output_root):
    root = studies_dir(output_root)
    if not os.path.isdir(root):
        print("No studies defined yet. Create one with:  study.py new -n <name>")
        return []
    names = sorted(n for n in os.listdir(root)
                   if os.path.isdir(os.path.join(root, n)))
    if not names:
        print("No studies defined yet.")
        return []

    corpus_path = os.path.join(output_root, "corpus.csv")
    counts = {}
    if os.path.exists(corpus_path):
        df = load_corpus(corpus_path)
        if "study" in df.columns:
            for _, row in df.iterrows():
                for tag in str(row.get("study", "")).split(";"):
                    tag = tag.strip()
                    if tag:
                        counts.setdefault(tag, []).append(row.get("medium", "?"))

    print(f"Studies in {root}:")
    for n in names:
        assigned = counts.get(n, [])
        by_group = {}
        for g in assigned:
            by_group[g] = by_group.get(g, 0) + 1
        detail = ", ".join(f"{k}={v}" for k, v in sorted(by_group.items())) or "no titles assigned"
        print(f"  - {n}: {len(assigned)} title(s) [{detail}]")
    return names


def filter_corpus_by_study(df, study_name):
    """Rows whose 'study' column contains the tag (semicolon-separated)."""
    if not study_name or "study" not in df.columns:
        return df
    mask = df["study"].fillna("").astype(str).apply(
        lambda s: study_name.strip() in [t.strip() for t in s.split(";") if t.strip()])
    return df[mask]


def check_study(output_root, name):
    d = study_dir(output_root, name)
    if not os.path.isdir(d):
        print(f"No such study: {name}. Create it with:  study.py new -n {name}")
        return 1
    corpus_path = os.path.join(output_root, "corpus.csv")
    if not os.path.exists(corpus_path):
        print(f"No corpus.csv in {output_root}. Run corpus init first.")
        return 1

    df = load_corpus(corpus_path)
    if "study" not in df.columns:
        print("corpus.csv has no 'study' column yet.\n"
              f"Add one and tag the titles for this study with '{name}'.")
        return 1

    sub = filter_corpus_by_study(df, name)
    analyzed = set(discover_folders(output_root))
    print(f"Study '{name}': {len(sub)} title(s) tagged.")
    if sub.empty:
        print(f"  Tag titles by putting '{name}' in the corpus.csv 'study' column.")
        return 1

    missing = sorted(set(sub["folder"]) - analyzed)
    if missing:
        print(f"  ! {len(missing)} tagged title(s) are not analyzed yet:")
        for m in missing[:10]:
            print(f"      {m}")

    by_group = sub["medium"].value_counts()
    print("  Titles per group:")
    ok = True
    for g, n in by_group.items():
        flag = "" if n >= 3 else "   <-- too few for inference (need >=3)"
        if n < 3:
            ok = False
        print(f"      {g}: {n}{flag}")
    proto = os.path.join(d, "protocol.md")
    text = open(proto, encoding="utf-8").read()
    placeholders = text.count("<e.g.") + text.count("<state the question>") + text.count("<titles per group")
    if placeholders:
        print(f"  ! protocol.md still has {placeholders} unfilled placeholder(s). "
              f"Decide the sampling rule BEFORE analyzing — that is the point of "
              f"the protocol.\n      {proto}")
        ok = False
    return 0 if ok and not missing else 1


if __name__ == "__main__":
    from core.utils import enable_utf8_console
    enable_utf8_console()

    ap = argparse.ArgumentParser(description="Manage per-article study protocols.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_new = sub.add_parser("new", help="Create a study protocol")
    p_new.add_argument("--dir", "-d", required=True, help="Outputs root")
    p_new.add_argument("--name", "-n", required=True, help="Short study name")
    p_new.add_argument("--question", "-q", default="<state the question>")
    p_new.add_argument("--overwrite", action="store_true")

    p_list = sub.add_parser("list", help="List studies and their title counts")
    p_list.add_argument("--dir", "-d", required=True)

    p_chk = sub.add_parser("check", help="Validate a study's title assignment")
    p_chk.add_argument("--dir", "-d", required=True)
    p_chk.add_argument("--name", "-n", required=True)

    args = ap.parse_args()
    if args.cmd == "new":
        create_study(args.dir, args.name, args.question, overwrite=args.overwrite)
        print("\nNext: add a 'study' column to corpus.csv and tag this study's "
              "titles, then run:  study.py check -d <dir> -n " + args.name)
        raise SystemExit(0)
    elif args.cmd == "list":
        list_studies(args.dir)
        raise SystemExit(0)
    else:
        raise SystemExit(check_study(args.dir, args.name))
