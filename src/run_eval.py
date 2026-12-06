"""
run_eval.py

Evaluate every correction system on the held-out TEST split with the same
edit-level metric, and write results/results.json + results/results.md.

Systems
  no_op      : change nothing (the floor; its recall is 0 by definition)
  rules      : hand-written regex rules (rule_based_checker.correct_sentence)
  lexicon    : most frequent training correction per word (>50% of the time)
  learned    : the trained context-aware tagger (learned_corrector.py)
  llm        : zero-shot LLM, ONLY if results/llm_predictions.jsonl exists
               (create it with src/run_llm_baseline.py; needs an API key)

Usage:  python src/run_eval.py
"""

import json
import random
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))

from edits import (bootstrap_f05, get_edits, per_sentence_counts, score_corpus,  # noqa: E402
                   sentence_detection, tokenize)
from learned_corrector import LearnedCorrector, LexiconBaseline, load_jsonl  # noqa: E402,F401
from rule_based_checker import correct_sentence  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SUBSET_N = 500   # size of the fixed random test subset shared with the LLM baseline
SUBSET_SEED = 7


def edit_type_breakdown(srcs, hyps, refs):
    """Recall of gold edits by type (insert / delete / replace) for one system."""
    tot = {"insert": 0, "delete": 0, "replace": 0}
    hit = {"insert": 0, "delete": 0, "replace": 0}
    for s, h, r in zip(srcs, hyps, refs):
        st = tokenize(s)
        sys_e = set(get_edits(st, tokenize(h)))
        for e in set(get_edits(st, tokenize(r))):
            i1, i2, rep = e
            kind = "insert" if i1 == i2 else ("delete" if not rep else "replace")
            tot[kind] += 1
            hit[kind] += e in sys_e
    return {k: {"gold_edits": tot[k], "recovered": hit[k],
                "recall": round(hit[k] / tot[k], 4) if tot[k] else 0.0} for k in tot}


def main():
    test = load_jsonl(ROOT / "data/processed/test.jsonl")
    srcs = [r["src"] for r in test]
    refs = [r["tgt"] for r in test]

    learned = joblib.load(ROOT / "models/learned_corrector.joblib")
    lexicon = joblib.load(ROOT / "models/lexicon_baseline.joblib")

    print(f"test sentences: {len(test)}; learned threshold: {learned.threshold}")
    systems = {
        "no_op": list(srcs),
        "rules": [correct_sentence(s) for s in srcs],
        "lexicon": [lexicon.correct(s) for s in srcs],
        "learned": [learned.correct(s) for s in srcs],
    }

    subset_idx = sorted(random.Random(SUBSET_SEED).sample(range(len(test)), SUBSET_N))
    llm_path = ROOT / "results/llm_predictions.jsonl"
    llm_preds = {}
    if llm_path.exists():
        for line in open(llm_path, encoding="utf-8"):
            d = json.loads(line)
            llm_preds[d["idx"]] = d["hyp"]
        if all(i in llm_preds for i in subset_idx):
            systems["llm"] = [llm_preds.get(i, srcs[i]) for i in range(len(srcs))]
            print("LLM predictions found; including the LLM baseline on the 500-sentence subset.")

    results = {"n_test_sentences": len(test), "threshold": learned.threshold, "full_test": {}, "subset_500": {}}
    for name, hyps in systems.items():
        if name == "llm":
            continue  # LLM only has predictions for the subset
        results["full_test"][name] = {
            "all_edits": score_corpus(srcs, hyps, refs).as_dict(),
            "words_only": score_corpus(srcs, hyps, refs, words_only=True).as_dict(),
            "sentence_detection": sentence_detection(srcs, hyps, refs),
            "f0.5_95ci": bootstrap_f05(per_sentence_counts(srcs, hyps, refs)),
        }
    results["edit_type_recall_learned"] = edit_type_breakdown(srcs, systems["learned"], refs)

    sub_s = [srcs[i] for i in subset_idx]
    sub_r = [refs[i] for i in subset_idx]
    for name, hyps in systems.items():
        sub_h = [hyps[i] for i in subset_idx]
        results["subset_500"][name] = {
            "all_edits": score_corpus(sub_s, sub_h, sub_r).as_dict(),
            "words_only": score_corpus(sub_s, sub_h, sub_r, words_only=True).as_dict(),
        }
    results["subset_indices"] = subset_idx

    # a few qualitative examples where the learned model made a correct edit
    ex = []
    for s, h, r in zip(srcs, systems["learned"], refs):
        st = tokenize(s)
        good = set(get_edits(st, tokenize(h))) & set(get_edits(st, tokenize(r)))
        if good and len(tokenize(s)) < 18:
            ex.append({"source": s, "system": h, "reference": r})
        if len(ex) >= 12:
            break
    results["examples"] = ex

    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results/results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    def row(name, d):
        a, w = d["all_edits"], d["words_only"]
        return (f"| {name} | {a['precision']:.3f} | {a['recall']:.3f} | {a['f0.5']:.3f} "
                f"| {w['precision']:.3f} | {w['recall']:.3f} | {w['f0.5']:.3f} |")

    head = ("| System | P | R | F0.5 | P (words) | R (words) | F0.5 (words) |\n"
            "|---|---|---|---|---|---|---|")
    lines = [f"## Full test set ({len(test)} sentences)", head]
    lines += [row(n, d) for n, d in results["full_test"].items()]
    lines += ["", "F0.5 95% bootstrap CIs (1000 resamples of sentences): " + "; ".join(
        f"{n} [{d['f0.5_95ci'][0]:.3f}, {d['f0.5_95ci'][1]:.3f}]" for n, d in results["full_test"].items())]
    lines += ["", f"## Fixed random subset ({SUBSET_N} sentences; shared with the LLM baseline)", head]
    lines += [row(n, d) for n, d in results["subset_500"].items()]
    (ROOT / "results/results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nedit-type recall (learned):", json.dumps(results["edit_type_recall_learned"]))


if __name__ == "__main__":
    main()
