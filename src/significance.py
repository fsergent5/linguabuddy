"""
significance.py -- paired bootstrap of the F0.5 difference between the learned
corrector and the lexicon baseline on the test set (resamples whole sentences,
so both systems are scored on identical resamples).
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edits import per_sentence_counts  # noqa: E402
from learned_corrector import load_jsonl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def f05(c):
    tp, fp, fn = c.sum(axis=0)
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    return 1.25 * p * r / (0.25 * p + r) if p + r else 0


def main(n_boot=2000):
    test = load_jsonl(ROOT / "data/processed/test.jsonl")
    srcs, refs = [r["src"] for r in test], [r["tgt"] for r in test]
    learned = joblib.load(ROOT / "models/learned_corrector.joblib")
    lexicon = joblib.load(ROOT / "models/lexicon_baseline.joblib")
    a = np.array(per_sentence_counts(srcs, [learned.correct(s) for s in srcs], refs), float)
    b = np.array(per_sentence_counts(srcs, [lexicon.correct(s) for s in srcs], refs), float)
    rng = np.random.default_rng(0)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        diffs.append(f05(a[i]) - f05(b[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    out = {"mean_diff": float(np.mean(diffs)), "ci95": [float(lo), float(hi)], "n_boot": n_boot}
    (ROOT / "results/paired_bootstrap_learned_vs_lexicon.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    main()
