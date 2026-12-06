"""
train.py -- train the LexiconBaseline and the LearnedCorrector on the training
split, tune the decision threshold on the dev split, and save both models.

    python src/train.py
"""

import argparse
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))

import learned_corrector as lc  # noqa: E402  (imported so pickles reference this module, not __main__)

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--out", default=str(ROOT / "models"))
    ap.add_argument("--max-train", type=int, default=0, help="limit training sentences (0 = all)")
    args = ap.parse_args()

    train = lc.load_jsonl(Path(args.data) / "train.jsonl")
    dev = lc.load_jsonl(Path(args.data) / "dev.jsonl")
    if args.max_train:
        train = train[: args.max_train]

    lex = lc.LexiconBaseline().fit(train)
    model = lc.LearnedCorrector().fit(train)
    thr, grid = model.tune_threshold(dev, grid=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6])
    print("dev threshold sweep:")
    for t, d in grid.items():
        print(f"  {t}: P={d['precision']:.3f} R={d['recall']:.3f} F0.5={d['f0.5']:.3f}")
    print("chosen threshold:", thr)

    Path(args.out).mkdir(exist_ok=True)
    joblib.dump(model, Path(args.out) / "learned_corrector.joblib", compress=3)
    joblib.dump(lex, Path(args.out) / "lexicon_baseline.joblib", compress=3)
    print("saved models to", args.out)


if __name__ == "__main__":
    main()
