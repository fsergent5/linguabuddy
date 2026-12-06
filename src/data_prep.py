"""
data_prep.py

Turn the COWS-L2H corpus (UC Davis Corpus of Written Spanish, L2 and Heritage
speakers; Apache-2.0) into sentence-aligned (learner sentence, corrected
sentence) pairs, split into train / dev / test.

Usage:
    git clone --depth 1 https://github.com/ucdaviscl/cowsl2h.git /path/to/cowsl2h
    python src/data_prep.py --corpus /path/to/cowsl2h --out data/processed

Design notes
  * Only essays that have an instructor correction (column `corrected1`) are used.
  * The split is by STUDENT id (the `id` column), not by essay, so one student's
    writing never ends up in both train and test.
  * Essays are split into sentences and aligned one-to-one. Essays whose
    sentence counts differ are aligned with a monotonic greedy matcher; pairs
    that are too dissimilar are dropped (a correction that rewrote the whole
    sentence is not a useful single-sentence training example).
"""

import argparse
import csv
import difflib
import glob
import json
import random
import re
from collections import Counter
from pathlib import Path

csv.field_size_limit(10**9)

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
MIN_SIMILARITY = 0.5  # drop pairs whose character similarity is below this


INVISIBLE = re.compile("[﻿​‌‍⁠]")


def normalize(text: str) -> str:
    # Strip invisible characters (a BOM shows up in some corrections and would
    # otherwise be learned as a spurious "insert ﻿" edit).
    text = INVISIBLE.sub("", text or "")
    return re.sub(r"\s+", " ", text.strip())


def split_sentences(text: str) -> list[str]:
    text = normalize(text)
    if not text:
        return []
    return [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def align(src: list[str], tgt: list[str]) -> list[tuple[str, str]]:
    """Return aligned (src, tgt) sentence pairs."""
    if len(src) == len(tgt):
        pairs = list(zip(src, tgt))
    else:
        pairs, j = [], 0
        for s in src:
            best, best_j = 0.0, None
            for k in range(j, min(j + 3, len(tgt))):  # small forward window
                r = sim(s, tgt[k])
                if r > best:
                    best, best_j = r, k
            if best_j is not None and best >= MIN_SIMILARITY:
                pairs.append((s, tgt[best_j]))
                j = best_j + 1
    return [(s, t) for s, t in pairs if sim(s, t) >= MIN_SIMILARITY]


def load_essays(corpus_dir: str) -> list[dict]:
    essays = []
    for path in sorted(glob.glob(str(Path(corpus_dir) / "csv" / "*.csv"))):
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                corrected = (row.get("corrected1") or "").strip()
                essay = (row.get("essay") or "").strip()
                if not corrected or not essay:
                    continue
                essays.append(
                    {
                        "student": row.get("id", ""),
                        "prompt": row.get("prompt", ""),
                        "quarter": row.get("quarter", ""),
                        "course": row.get("course", ""),
                        "essay": essay,
                        "corrected": corrected,
                    }
                )
    return essays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="path to a clone of ucdaviscl/cowsl2h")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    essays = load_essays(args.corpus)
    students = sorted({e["student"] for e in essays})
    rng = random.Random(args.seed)
    rng.shuffle(students)
    n = len(students)
    split_of = {}
    for i, s in enumerate(students):
        split_of[s] = "train" if i < int(0.8 * n) else ("dev" if i < int(0.9 * n) else "test")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    buckets = {"train": [], "dev": [], "test": []}
    stats = Counter()
    for e in essays:
        pairs = align(split_sentences(e["essay"]), split_sentences(e["corrected"]))
        stats["essays"] += 1
        for s, t in pairs:
            buckets[split_of[e["student"]]].append(
                {"src": s, "tgt": t, "student": e["student"], "prompt": e["prompt"], "course": e["course"]}
            )

    summary = {"students": n, "essays_with_correction": stats["essays"], "seed": args.seed}
    for name, rows in buckets.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        changed = sum(1 for r in rows if r["src"] != r["tgt"])
        summary[name] = {"sentences": len(rows), "sentences_with_edits": changed}
    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
