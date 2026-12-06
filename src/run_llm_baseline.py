"""
run_llm_baseline.py

Run the zero-shot LLM correction baseline on the fixed 500-sentence test subset
used by run_eval.py, writing results/llm_predictions.jsonl (resumable).

    export ANTHROPIC_API_KEY=...
    export LINGUABUDDY_MODEL=claude-haiku-5-5     # optional
    python src/run_llm_baseline.py
    python src/run_eval.py                         # now includes the 'llm' row

Cost: 500 short requests. Re-running skips sentences that are already done.
"""

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm import DEFAULT_MODEL, get_client, llm_correct  # noqa: E402
from learned_corrector import load_jsonl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SUBSET_N, SUBSET_SEED = 500, 7   # must match run_eval.py


def main():
    client = get_client()
    if client is None:
        raise SystemExit("Set ANTHROPIC_API_KEY (and `pip install anthropic`) to run the LLM baseline.")
    test = load_jsonl(ROOT / "data/processed/test.jsonl")
    idxs = sorted(random.Random(SUBSET_SEED).sample(range(len(test)), SUBSET_N))
    out_path = ROOT / "results/llm_predictions.jsonl"
    out_path.parent.mkdir(exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["idx"] for l in open(out_path, encoding="utf-8")}
    print(f"model={DEFAULT_MODEL}; {len(done)}/{len(idxs)} already done")
    with open(out_path, "a", encoding="utf-8") as fh:
        for n, i in enumerate(idxs):
            if i in done:
                continue
            try:
                hyp = llm_correct(client, test[i]["src"])
            except Exception as e:  # rate limit / transient error: back off and retry once
                time.sleep(5)
                hyp = llm_correct(client, test[i]["src"])
            fh.write(json.dumps({"idx": i, "hyp": hyp, "model": DEFAULT_MODEL}, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 50 == 0:
                print(f"{n}/{len(idxs)}")
    print("done ->", out_path)


if __name__ == "__main__":
    main()
