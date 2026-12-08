# LinguaBuddy

A Spanish-practice chatbot with data-mined grammar correction. You chat in Spanish;
LinguaBuddy corrects each message with a model trained on real instructor corrections
of learner essays (COWS-L2H), then replies and explains the corrections.

![demo](docs/figures/demo_screenshot.png)

## Results (held-out test set, 6,268 sentences from 97 unseen students)

Edit-level scoring (exact-match edits, F0.5 weights precision twice as much as recall).

| System | Precision | Recall | F0.5 | F0.5 95% CI |
|---|---|---|---|---|
| No-op (change nothing) | 0.000 | 0.000 | 0.000 | – |
| Hand-written regex rules | 0.557 | 0.017 | 0.074 | [0.063, 0.086] |
| Lexicon baseline (most frequent training edit) | 0.513 | 0.085 | 0.255 | [0.240, 0.270] |
| **Learned corrector (this project)** | 0.398 | 0.136 | **0.287** | [0.275, 0.300] |

The learned model beats the lexicon baseline by 0.032 F0.5 (paired bootstrap 95% CI
[0.020, 0.045]). Absolute scores are modest because the instructors made *holistic*
corrections (≈69% of sentences have edits, including word choice and style).
Details, per-category analysis and limitations are in the final report.

**Not run in this environment** (needs your own machine/keys): the zero-shot LLM baseline
(`src/run_llm_baseline.py`) and the LLM chat mode (`ANTHROPIC_API_KEY`). The LanguageTool
baseline from the original plan was *not* run (see "Deviations" in the report);
`src/languagetool_checker.py` is kept for anyone who can run it.

## Quick start

```bash
pip install -r requirements.txt

# 1. Get the corpus (Apache-2.0) and build train/dev/test splits (split by student)
git clone --depth 1 https://github.com/ucdaviscl/cowsl2h.git ../cowsl2h
python src/data_prep.py --corpus ../cowsl2h --out data/processed

# 2. Train (about 4 min on 2 CPU cores, no GPU) and evaluate
python src/train.py
python src/run_eval.py          # writes results/results.json + results.md
python src/error_analysis.py    # per-category precision/recall
python src/significance.py      # paired bootstrap learned vs lexicon
python src/build_lexicon.py     # corpus lexicon for the extra checkers (train split only)
python src/eval_extras.py --split test   # learned vs learned + extra checkers

# 3. Run the chatbot
python src/app.py               # http://127.0.0.1:5000  (offline mode)
ANTHROPIC_API_KEY=... python src/app.py   # LLM mode: natural replies + warm feedback

# 4. Optional: zero-shot LLM baseline on a fixed 500-sentence test subset
ANTHROPIC_API_KEY=... python src/run_llm_baseline.py && python src/run_eval.py

python -m pytest tests -q       # 60 tests
```

The trained model (`models/learned_corrector.joblib`, 8 MB) is committed, so the web demo
works right after `pip install` without retraining.

## How it works

1. **Data** (`data_prep.py`): 2,881 essays with instructor corrections → 60k aligned
   sentence pairs; split 80/10/10 *by student* so no student is in two splits.
2. **Model** (`learned_corrector.py`): each token is tagged KEEP / DELETE / REPLACE:x /
   APPEND:x. Candidate tags per token come from training data; a logistic-regression
   classifier on hashed context features scores them; the apply-threshold is tuned on dev.
3. **Evaluation** (`edits.py`): token-level edit extraction and exact-match edit
   Precision/Recall/F0.5, with bootstrap confidence intervals.
4. **Chatbot** (`chatbot.py`, `llm.py`, `app.py`): corrections from the model + rule fixes,
   edit explanations from templates, replies from an LLM when a key is set.

## Extra checkers (added after the main evaluation)

`src/extras.py` adds spelling, article/noun/adjective agreement and subject-verb person
agreement, using a lexicon mined from the *training* corrections (`build_lexicon.py`).
Verb endings run before the learned model (it would otherwise delete the pronoun and hide
"yo tiene"); the rest run after it.

| Test set (6,268 sentences) | P | R | F0.5 | 95% CI |
|---|---|---|---|---|
| Learned corrector | 0.398 | 0.136 | 0.287 | [0.275, 0.300] |
| + extra checkers | 0.401 | 0.173 | **0.318** | [0.305, 0.331] |

Paired bootstrap gain: +0.031, 95% CI [0.024, 0.038]. Standalone exact-match precision per
checker (test): spelling 0.37 (855 edits), nouns 0.48, adjectives 0.41, verbs 0.13 (16 edits).
These understate true precision because instructors corrected only some errors (e.g. a
correct "los montañas" -> "las montañas" is scored wrong when they changed something else),
and verb forms are often wrong only because the learner meant a past tense. The rules were
tuned on dev (two rounds) and then run once on test; results in `results/extras_test.json`.
Known weaknesses: the 12k-word vocabulary can flag rare real words, and verb agreement only
covers about 50 common present-tense verbs.

The extras also include about 90 hard-coded common beginner misspellings (missing h, b/v,
ll/y, ñ, joined words) and `src/vocab.py`, a hand-written list of ~100 intermediate (A2-B1)
words in 10 topics that the demo suggests in a "Words to try" panel based on what you wrote.

## Unfamiliar words

If a message contains a word the chatbot cannot place (not in the training vocabulary, no
close spelling match, not a name), the page asks *"Not sure about X? Tell me what it means in
English"*. The learner types the English word, `src/bilingual.py` (a hand-written list of
about 450 common words plus the vocabulary glosses) gives the Spanish spelling, and the
sentence is fixed (`/api/define`). English words typed inside a Spanish sentence ("un dog")
are translated automatically. Limits: the list is small, so many valid answers are not
found, and about one in five *correct* sentences from the dev set contains a rare real word
that triggers the (skippable) prompt.

## English translations

Every chatbot reply is shown in Spanish with an English translation underneath (offline
replies are written as Spanish/English pairs in `src/replies.py`; in LLM mode the model
returns a `reply_en` field). The **English: on/off** button hides or shows the translations.

## Teaching it what you want to learn

* **Ask it directly.** Type "what does estudiante mean?", "how do you say dog?" or
  "¿cómo se dice friend?" and it answers in Spanish and English (from the ~450-word list in
  `src/bilingual.py`). Messages written in English are not "corrected" as Spanish.
* **Add your own topics** by editing `data/custom_topics.json` (no code, no retraining, no
  restart; save the file and send a new message). Each topic has `keywords`, one or more
  Spanish/English `replies`, and optional `words` for the "Words to try" panel. The file ships
  with examples for ser vs. estar, preterite vs. imperfect and por vs. para. `goals` is a list
  of plain-English notes that is sent to the AI in LLM mode.
* **Add lots of vocabulary** with `data/my_words.csv` (about 1,650 intermediate words ship with
  it). One word per row: `spanish,english,example,theme` (nouns with their article, verbs as
  infinitives, example and theme optional). Save the file and send a message; no restart.
  Your words are used for translations ("how do you say…?"), the "Words to try" panel (name a
  theme in your message to get that theme's words) and the spelling checker.
* **Import a whole list** from Anki, Quizlet, Excel or Google Sheets (export as text/CSV/TSV,
  two columns): `python src/import_words.py export.txt --theme travel` (add
  `--english-first` if English is the first column, `--replace` to overwrite). Duplicates are
  skipped. The built-in lists live in `src/bilingual.py` and `src/vocab.py`.

## Web demo features

* **EN / ES feedback toggle**: explanations, category labels and study tips switch language
  (`/api/chat` accepts `"lang": "en" | "es"`; unknown values fall back to the default).
* **Progress panel**: counts your mistakes by category, shows the top five and a study tip
  for the most frequent one (`/api/meta` serves the bilingual labels and tips).
* **Saved history**: chat, language and progress persist across reloads in the browser's
  localStorage; **Clear** resets them. Nothing about a learner is stored on the server.
  Explanations already shown keep the language they were generated in.

## Repository layout

```
src/        replies, questions, custom_topics, userwords, import_words, bilingual, vocab, data_prep, edits, learned_corrector, train, run_eval, error_analysis,
            significance, chatbot, llm, run_llm_baseline, app, rule_based_checker,
            languagetool_checker (not run), evaluate (original placeholder)
tests/      60 tests (edits/scorer, LLM wrapper with a fake client, chatbot, Flask API)
models/     trained models        results/  metrics, training log (v1 = before the tagging fix)
data/       10 sample sentences (processed splits are regenerated, not committed)
docs/       figures
```

## Data and licence

Training data: UC Davis Corpus of Written Spanish, L2 and Heritage Speakers (COWS-L2H),
Apache-2.0, https://github.com/ucdaviscl/cowsl2h (Davidson et al., 2020). The corpus is
not redistributed here; `data_prep.py` rebuilds the splits from a clone.

## Honest limitations

* Recall is low (13.6% of instructor edits); it misses most insertions and word-choice
  edits, and cannot fix most ser/estar or agreement errors.
* Corpus is essays from students at one US university; results may not transfer.
* The corpus anonymisation tokens (`*FIRST_NAME*`, `*PLACE*`) cause some spurious edits.
* A bug in how sentence-start edits were tagged was found through test-set error analysis
  and fixed; v1 results are kept in `results/*_v1_*` for transparency.
