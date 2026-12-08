"""
eval_extras.py -- how good are the extra checkers (extras.py)?

  1. Standalone precision of each checker's edits against the instructors' edits
     (an edit counts as correct only if it exactly matches a gold edit).
  2. Learned corrector alone vs learned + extras (edit-level P/R/F0.5, bootstrap CI).

    python src/eval_extras.py --split dev     # use dev while developing
    python src/eval_extras.py --split test    # final numbers (run once)
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))

from edits import (bootstrap_f05, get_edits, per_sentence_counts, render_like_source,  # noqa: E402
                   score_corpus, tokenize)
from extras import check_adjective_agreement, check_noun_agreement, check_spelling, check_verb_agreement, run_extras  # noqa: E402
from learned_corrector import load_jsonl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CHECKERS = {"spelling": check_spelling, "noun_agreement": check_noun_agreement,
            "adjective_agreement": check_adjective_agreement, "verb_agreement": check_verb_agreement}


def standalone(rows):
    res = {k: Counter() for k in CHECKERS}
    examples = {k: [] for k in CHECKERS}
    for r in rows:
        st = tokenize(r["src"])
        gold = set(get_edits(st, tokenize(r["tgt"])))
        for name, fn in CHECKERS.items():
            for e in fn(st):
                hit = (e["i"], e["i"] + 1, (e["new"],)) in gold
                res[name]["tp" if hit else "fp"] += 1
                if not hit and len(examples[name]) < 8:
                    examples[name].append(f'{e["old"]} -> {e["new"]}  | {r["src"][:70]}')
    out = {}
    for k, c in res.items():
        n = c["tp"] + c["fp"]
        out[k] = {"edits": n, "correct": c["tp"], "precision": round(c["tp"] / n, 3) if n else None,
                  "sample_wrong": examples[k]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--out", default=None, help="write JSON here")
    a = ap.parse_args()
    rows = load_jsonl(ROOT / f"data/processed/{a.split}.jsonl")
    srcs, refs = [r["src"] for r in rows], [r["tgt"] for r in rows]
    model = joblib.load(ROOT / "models/learned_corrector.joblib")

    result = {"split": a.split, "n_sentences": len(rows), "standalone": standalone(rows)}
    base = [model.correct(s) for s in srcs]
    plus = []
    for s in srcs:   # same order as the chatbot: verb endings, learned model, spelling + agreement
        t0, _ = run_extras(tokenize(s), spelling=False, agreement=False)
        h = model.correct(render_like_source(s, t0))
        t1, _ = run_extras(tokenize(h), verbs=False)
        plus.append(render_like_source(h, t1))
    for name, hyps in (("learned", base), ("learned_plus_extras", plus)):
        sc = score_corpus(srcs, hyps, refs)
        lo, hi = bootstrap_f05(per_sentence_counts(srcs, hyps, refs))
        result[name] = {**sc.as_dict(), "ci95": [lo, hi]}
    # paired bootstrap of the gain
    import numpy as np
    ca, cb = np.array(per_sentence_counts(srcs, base, refs), float), np.array(per_sentence_counts(srcs, plus, refs), float)
    rng, n, diffs = np.random.default_rng(0), len(rows), []
    def f05(t):
        tp, fp, fn = t
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        return 1.25 * p * r / (0.25 * p + r) if p + r else 0
    for _ in range(1000):
        ix = rng.integers(0, n, n)
        diffs.append(f05(cb[ix].sum(0)) - f05(ca[ix].sum(0)))
    result["paired_gain"] = {"mean": round(float(np.mean(diffs)), 4),
                             "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]}
    print(json.dumps({k: v for k, v in result.items() if k != "standalone"}, indent=1))
    for k, v in result["standalone"].items():
        print(f"\n{k}: {v['edits']} edits, precision {v['precision']}")
        for ex in v["sample_wrong"]:
            print("   x", ex)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
