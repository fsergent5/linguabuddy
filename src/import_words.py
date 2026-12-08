"""
import_words.py -- turn a word list from Anki, Quizlet, Excel/Google Sheets or a text file
into data/my_words.csv for LinguaBuddy.

    python src/import_words.py quizlet_export.txt                 # Spanish first (default)
    python src/import_words.py my_words.tsv --english-first       # English in the first column
    python src/import_words.py list.csv --theme travel            # tag every word with a theme
    python src/import_words.py list.csv --replace                 # overwrite instead of append

Input: one word per line with two or more columns separated by a tab, comma or semicolon
(Spanish, English, optional example, optional theme). Duplicates (same Spanish word) are
skipped. Nothing is downloaded. Check the licence of any word list you import.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import userwords  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--english-first", action="store_true", help="first column is English, second is Spanish")
    ap.add_argument("--theme", default="", help="theme to put on rows that have none")
    ap.add_argument("--replace", action="store_true", help="overwrite data/my_words.csv instead of appending")
    ap.add_argument("--out", default=str(ROOT / "data/my_words.csv"))
    a = ap.parse_args()

    rows = userwords.parse(Path(a.file).read_text(encoding="utf-8-sig"))
    if a.english_first:
        for r in rows:
            r["es"], r["en"] = r["en"], r["es"]
    out = Path(a.out)
    existing = [] if a.replace or not out.exists() else userwords.parse(out.read_text(encoding="utf-8-sig"))
    seen = {userwords.plain(userwords.bare(r["es"])) for r in existing}
    added = 0
    for r in rows:
        key = userwords.plain(userwords.bare(r["es"]))
        if key in seen:
            continue
        seen.add(key)
        r["theme"] = r["theme"] or a.theme
        existing.append(r)
        added += 1
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["spanish", "english", "example", "theme"])
        for r in existing:
            w.writerow([r["es"], r["en"], r["example"], r["theme"]])
    print(f"read {len(rows)} rows, added {added} new, {len(existing)} total -> {out}")


if __name__ == "__main__":
    main()
