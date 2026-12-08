"""
build_lexicon.py

Build the small corpus-derived lexicon used by the extra checkers (extras.py):

  * word counts from the instructors' CORRECTED training sentences, so the
    vocabulary reflects what instructors accepted rather than what students wrote;
  * noun gender evidence: how often each word follows a masculine article
    (el/un/los/unos) vs a feminine one (la/una/las/unas);
  * adjective evidence: how often each word follows "muy".

Only the TRAIN split is used, so dev/test numbers stay clean.

    python src/build_lexicon.py        # writes models/lexicon_stats.json
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from edits import tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MASC = {"el", "un", "los", "unos"}
FEM = {"la", "una", "las", "unas"}
MIN_COUNT = 2   # words seen fewer times in corrected text are dropped


def main():
    words, gender, muy = Counter(), defaultdict(lambda: [0, 0]), Counter()
    with open(ROOT / "data/processed/train.jsonl", encoding="utf-8") as f:
        for line in f:
            toks = [t.lower() for t in tokenize(json.loads(line)["tgt"])]
            for k, t in enumerate(toks):
                if not t.isalpha():
                    continue
                words[t] += 1
                if k and toks[k - 1] in MASC:
                    gender[t][0] += 1
                elif k and toks[k - 1] in FEM:
                    gender[t][1] += 1
                if k and toks[k - 1] == "muy":
                    muy[t] += 1
    out = {
        "words": {w: c for w, c in words.items() if c >= MIN_COUNT},
        "gender": {w: g for w, g in gender.items() if sum(g) >= 3},
        "after_muy": {w: c for w, c in muy.items() if c >= 2},
    }
    path = ROOT / "models/lexicon_stats.json"
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(out['words'])} words, {len(out['gender'])} nouns with gender evidence, "
          f"{len(out['after_muy'])} adjective-like words -> {path} ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
