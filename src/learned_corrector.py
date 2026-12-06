"""
learned_corrector.py

Data-mined grammatical error corrector for Spanish learner text, trained on
the COWS-L2H instructor corrections. CPU-only (scikit-learn), no GPU needed.

Approach (tag-and-apply, in the spirit of GECToR but with a linear model):
  1. Every (learner, corrected) sentence pair is turned into token-level tags:
         KEEP | DELETE | REPLACE:<x> | APPEND:<x>   (insert <x> after this token)
     A sentinel token <s> at position 0 lets us insert at the sentence start.
  2. For each token we generate CANDIDATE tags:
        - tags seen in training for that exact token (e.g. 'mama' -> REPLACE:mamá)
        - a short list of globally frequent APPEND tags (',' 'a' 'la' 'de' ...)
  3. A logistic-regression classifier over hashed context features (the token,
     its neighbours, bigrams, suffix) scores each (token, candidate) pair.
  4. A candidate is applied when its probability exceeds a threshold that is
     tuned on the dev set to maximise F0.5 (precision-weighted, as in GEC).

Also provides LexiconBaseline: apply the most frequent training correction for
a word whenever that correction happened more than half the time.
"""

import difflib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

from edits import get_edits, render_like_source, score_corpus, tokenize

BOS = "<s>"
N_FEATURES = 2 ** 20
MIN_TAG_COUNT = 15        # a tag must occur this often in training to be learnable
N_GENERIC_APPEND = 25     # most frequent APPEND tags tried after every token
NEG_KEEP_RATE = 0.06      # fraction of negative (token, candidate) rows used in training
ALPHA = 2e-6              # L2 regularisation strength of the classifier


# ----------------------------------------------------------------------------
# sentence pair  <->  token tags
# ----------------------------------------------------------------------------
def pair_to_tags(src_tokens, tgt_tokens):
    """Return {position_in_[BOS]+src: set(tags)}; position 0 is the BOS sentinel."""
    tags = defaultdict(set)
    for i1, i2, rep in get_edits(src_tokens, tgt_tokens):
        if i1 == i2:                                   # pure insertion before src[i1]
            tags[i1].add("APPEND:" + " ".join(rep))   # BOS-shifted: index i1 == previous token
        elif not rep:                                  # deletion
            for k in range(i1, i2):
                tags[k + 1].add("DELETE")
        else:                                          # substitution
            if (i2 - i1) == len(rep):
                for k, r in zip(range(i1, i2), rep):
                    if src_tokens[k] != r:
                        tags[k + 1].add("REPLACE:" + r)
            else:
                # Unequal lengths (e.g. "Ella es" -> "Es"): split the span into
                # independent delete / replace / insert pieces by aligning the
                # lower-cased tokens. A pure case change at the start of a
                # sentence is NOT tagged: correct_tokens() re-capitalises the
                # first word automatically, so "delete the pronoun" is one
                # independent decision instead of two coupled ones.
                a = [t.lower() for t in src_tokens[i1:i2]]
                b = [t.lower() for t in rep]
                sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
                for tag, x1, x2, y1, y2 in sm.get_opcodes():
                    if tag == "equal":
                        for off in range(x2 - x1):
                            k = i1 + x1 + off
                            at_start = (i1 == 0 and y1 + off == 0)   # first word of the corrected sentence
                            if src_tokens[k] != rep[y1 + off] and not at_start:
                                tags[k + 1].add("REPLACE:" + rep[y1 + off])
                    elif tag == "delete":
                        for k in range(i1 + x1, i1 + x2):
                            tags[k + 1].add("DELETE")
                    elif tag == "insert":
                        tags[i1 + x1].add("APPEND:" + " ".join(rep[y1:y2]))
                    else:  # replace
                        if (x2 - x1) == (y2 - y1):
                            for off in range(x2 - x1):
                                tags[i1 + x1 + off + 1].add("REPLACE:" + rep[y1 + off])
                        else:
                            tags[i1 + x1 + 1].add("REPLACE:" + " ".join(rep[y1:y2]))
                            for k in range(i1 + x1 + 1, i1 + x2):
                                tags[k + 1].add("DELETE")
    return tags


def features(toks, i, cand):
    """Hashed-feature strings for token position i (in BOS-shifted list) and candidate tag."""
    g = lambda k: toks[k] if 0 <= k < len(toks) else "<e>"
    w, p1, p2, n1, n2 = toks[i], g(i - 1), g(i - 2), g(i + 1), g(i + 2)
    wl, p1l, n1l = w.lower(), p1.lower(), n1.lower()
    base = [
        f"w={wl}", f"w={w}", f"p1={p1l}", f"n1={n1l}", f"p2={p2.lower()}", f"n2={n2.lower()}",
        f"p1w={p1l}|{wl}", f"wn1={wl}|{n1l}", f"p1n1={p1l}|{n1l}",
        f"p2p1={p2.lower()}|{p1l}", f"n1n2={n1l}|{n2.lower()}",
        f"suf3={wl[-3:]}", f"suf2={wl[-2:]}", f"cap={w[:1].isupper()}",
        f"first={i <= 1}", f"len={min(len(wl), 8)}",
    ]
    return [cand + "#" + b for b in base] + [f"cand={cand}"]


def tokens_with_bos(sentence):
    return [BOS] + tokenize(sentence)


# ----------------------------------------------------------------------------
# lexicon baseline
# ----------------------------------------------------------------------------
class LexiconBaseline:
    """Apply the single most frequent training edit for a token when it is >50% likely."""

    def __init__(self):
        self.table = {}

    def fit(self, rows, min_count=5):
        total, edits = Counter(), defaultdict(Counter)
        for r in rows:
            toks = tokenize(r["src"])
            tags = pair_to_tags(toks, tokenize(r["tgt"]))
            for i, t in enumerate(toks):
                total[t] += 1
                for tag in tags.get(i + 1, ()):
                    if tag.startswith("REPLACE:") or tag == "DELETE":
                        edits[t][tag] += 1
        for t, c in edits.items():
            tag, n = c.most_common(1)[0]
            if n >= min_count and n / total[t] > 0.5:
                self.table[t] = tag
        return self

    def correct(self, sentence):
        toks = tokenize(sentence)
        out = []
        for t in toks:
            tag = self.table.get(t)
            if tag is None:
                out.append(t)
            elif tag == "DELETE":
                continue
            else:
                out.append(tag.split(":", 1)[1])
        # same sentence-initial capital rule as LearnedCorrector, so the baseline
        # is not handicapped by deleting a capitalised first word
        if out and toks and toks[0][:1].isupper() and out[0][:1].isalpha() and out[0][:1].islower():
            out[0] = out[0][:1].upper() + out[0][1:]
        return render_like_source(sentence, out) if out != toks else sentence


# ----------------------------------------------------------------------------
# learned corrector
# ----------------------------------------------------------------------------
class LearnedCorrector:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.hasher = FeatureHasher(n_features=N_FEATURES, input_type="string", alternate_sign=False)
        self.clf = None
        self.word_tags = {}        # exact token -> list of candidate tags
        self.generic_append = []   # frequent APPEND tags tried everywhere

    # -- candidates -----------------------------------------------------------
    def candidates(self, toks, i):
        c = list(self.word_tags.get(toks[i], ()))
        c.extend(self.generic_append)
        return c

    # -- training -------------------------------------------------------------
    def fit(self, rows, seed=13, verbose=True):
        rng = random.Random(seed)
        tagged = []
        counts = Counter()
        for r in rows:
            st, tt = tokenize(r["src"]), tokenize(r["tgt"])
            toks = [BOS] + st
            tags = pair_to_tags(st, tt)
            tagged.append((toks, tags))
            for pos, ts in tags.items():
                for t in ts:
                    counts[t] += 1
        keep_tags = {t for t, n in counts.items() if n >= MIN_TAG_COUNT}
        self.generic_append = [t for t, _ in counts.most_common() if t.startswith("APPEND:") and t in keep_tags][:N_GENERIC_APPEND]

        wt = defaultdict(Counter)
        for toks, tags in tagged:
            for pos, ts in tags.items():
                for t in ts:
                    if t in keep_tags and not t.startswith("APPEND:") and pos < len(toks):
                        wt[toks[pos]][t] += 1
        self.word_tags = {w: [t for t, n in c.items() if n >= 2] for w, c in wt.items()}
        self.word_tags = {w: ts for w, ts in self.word_tags.items() if ts}
        if verbose:
            print(f"learnable tags: {len(keep_tags)}; words with candidates: {len(self.word_tags)}")

        X, y = [], []
        for toks, tags in tagged:
            for i in range(len(toks)):
                gold = tags.get(i, set())
                for cand in self.candidates(toks, i):
                    pos = cand in gold
                    if pos or rng.random() < NEG_KEEP_RATE:
                        X.append(features(toks, i, cand))
                        y.append(1 if pos else 0)
        if verbose:
            print(f"training rows: {len(y)}  (positives: {sum(y)})")
        Xh = self.hasher.transform(X)
        self.clf = SGDClassifier(loss="log_loss", alpha=ALPHA, max_iter=25, tol=1e-4,
                                 random_state=seed, class_weight=None)
        self.clf.fit(Xh, np.array(y))
        return self

    # -- inference ------------------------------------------------------------
    def _predict_actions(self, toks):
        """Return list of (prob, position, tag) for every candidate above 0."""
        rows, meta = [], []
        for i in range(len(toks)):
            for cand in self.candidates(toks, i):
                rows.append(features(toks, i, cand))
                meta.append((i, cand))
        if not rows:
            return []
        probs = self.clf.predict_proba(self.hasher.transform(rows))[:, 1]
        # Negatives were down-sampled by NEG_KEEP_RATE during training, which
        # inflates the odds by 1/NEG_KEEP_RATE. Undo that so the probabilities
        # (and the threshold) are interpretable.
        probs = np.clip(probs, 1e-9, 1 - 1e-9)
        odds = probs / (1 - probs) * NEG_KEEP_RATE
        probs = odds / (1 + odds)
        return [(float(p), i, c) for p, (i, c) in zip(probs, meta)]

    def correct_tokens(self, sentence, threshold=None, cache=None):
        thr = self.threshold if threshold is None else threshold
        toks = tokens_with_bos(sentence)
        acts = cache if cache is not None else self._predict_actions(toks)
        main, app = {}, {}
        for p, i, tag in acts:
            if p < thr:
                continue
            slot = app if tag.startswith("APPEND:") else main
            if i not in slot or p > slot[i][0]:
                slot[i] = (p, tag)
        out, applied = [], []
        for i, t in enumerate(toks):
            if i > 0:
                if i in main and main[i][1] == "DELETE":
                    applied.append((i - 1, "DELETE", t, "", main[i][0]))
                elif i in main:
                    new = main[i][1].split(":", 1)[1]
                    out.append(new)
                    applied.append((i - 1, "REPLACE", t, new, main[i][0]))
                else:
                    out.append(t)
            if i in app:
                new = app[i][1].split(":", 1)[1]
                out.extend(new.split(" "))
                applied.append((i - 1, "INSERT", "", new, app[i][0]))
        # Keep the sentence-initial capital: if the original first word was
        # capitalised and a deletion/replacement left a lower-case word first.
        if applied and out and len(toks) > 1 and toks[1][:1].isupper() \
                and out[0][:1].isalpha() and out[0][:1].islower():
            out[0] = out[0][:1].upper() + out[0][1:]
        return out, applied

    def correct(self, sentence, threshold=None):
        out, applied = self.correct_tokens(sentence, threshold)
        return render_like_source(sentence, out) if applied else sentence

    def explain(self, sentence, threshold=None):
        """Corrected sentence plus a list of human-readable edits."""
        out, applied = self.correct_tokens(sentence, threshold)
        return render_like_source(sentence, out) if applied else sentence, applied

    # -- threshold tuning -----------------------------------------------------
    def tune_threshold(self, rows, grid=None, words_only=False):
        grid = grid or [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        srcs = [r["src"] for r in rows]
        refs = [r["tgt"] for r in rows]
        caches = [self._predict_actions(tokens_with_bos(s)) for s in srcs]
        best = (-1, None)
        results = {}
        for thr in grid:
            hyps = []
            for s, cache in zip(srcs, caches):
                out, applied = self.correct_tokens(s, thr, cache)
                hyps.append(render_like_source(s, out) if applied else s)
            sc = score_corpus(srcs, hyps, refs, words_only=words_only)
            results[thr] = sc.as_dict()
            if sc.f05 > best[0]:
                best = (sc.f05, thr)
        self.threshold = best[1]
        return best[1], results


# ----------------------------------------------------------------------------
def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]
