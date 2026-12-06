"""
error_analysis.py -- per-category precision/recall of the learned corrector on the test set.

Every gold edit and every system edit is classified with the same heuristic
categories the chatbot uses (accent, comma, personal 'a', pronoun drop, ...).
Writes results/error_analysis.json and prints a table.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chatbot import classify_edit  # noqa: E402
from edits import get_edits, tokenize  # noqa: E402
from learned_corrector import load_jsonl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def categorize(src_tokens, edit):
    i1, i2, rep = edit
    old, new = " ".join(src_tokens[i1:i2]), " ".join(rep)
    kind = "INSERT" if i1 == i2 else ("DELETE" if not rep else "REPLACE")
    return classify_edit(kind, old, new)


def main():
    model = joblib.load(ROOT / "models/learned_corrector.joblib")
    test = load_jsonl(ROOT / "data/processed/test.jsonl")
    gold_n, tp_n, sys_n = Counter(), Counter(), Counter()
    fp_examples = {}
    for r in test:
        st = tokenize(r["src"])
        hyp = model.correct(r["src"])
        sys_e = set(get_edits(st, tokenize(hyp)))
        gold_e = set(get_edits(st, tokenize(r["tgt"])))
        for e in gold_e:
            gold_n[categorize(st, e)] += 1
        for e in sys_e:
            c = categorize(st, e)
            sys_n[c] += 1
            if e in gold_e:
                tp_n[c] += 1
            else:
                fp_examples.setdefault(c, []).append(
                    f"{' '.join(st[e[0]:e[1]]) or '∅'} -> {' '.join(e[2]) or '∅'}")
    rows = {}
    for c in sorted(set(gold_n) | set(sys_n), key=lambda k: -gold_n[k]):
        rows[c] = {"gold": gold_n[c], "predicted": sys_n[c], "correct": tp_n[c],
                   "precision": round(tp_n[c] / sys_n[c], 3) if sys_n[c] else None,
                   "recall": round(tp_n[c] / gold_n[c], 3) if gold_n[c] else None,
                   "sample_false_positives": fp_examples.get(c, [])[:4]}
    (ROOT / "results/error_analysis.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{'category':16} {'gold':>6} {'pred':>6} {'ok':>5} {'P':>6} {'R':>6}")
    for c, d in rows.items():
        p = f"{d['precision']:.2f}" if d["precision"] is not None else "  -"
        rc = f"{d['recall']:.2f}" if d["recall"] is not None else "  -"
        print(f"{c:16} {d['gold']:6} {d['predicted']:6} {d['correct']:5} {p:>6} {rc:>6}")


if __name__ == "__main__":
    main()
