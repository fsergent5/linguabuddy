"""
edits.py

Token-level edit extraction and edit-level scoring (Precision / Recall / F0.5)
for grammatical error correction (GEC).

This is a self-contained re-implementation of the usual GEC evaluation idea
(compare the *edits* a system makes against the *edits* a human made) rather
than ERRANT itself, because ERRANT's Spanish support is not part of the
official release. An edit is (start, end, replacement_tokens) over the source
token sequence; a system edit is a true positive only if it exactly matches a
gold edit. F0.5 weights precision twice as much as recall, the convention in
GEC (a wrong "correction" is worse than a missed one).
"""

import difflib
import re
import unicodedata
from dataclasses import dataclass

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def detokenize(tokens: list[str]) -> str:
    """Join tokens with spaces, then tidy spacing around punctuation."""
    s = " ".join(tokens)
    s = re.sub(r"\s+([,.;:!?%)\]»])", r"\1", s)
    s = re.sub(r"([(\[«¿¡])\s+", r"\1", s)
    return s


_CLOSING = set(",.;:!?%)]}»…")
_OPENING = set("([{«¿¡")


def render_like_source(src_text: str, out_tokens: list[str]) -> str:
    """Render corrected tokens while preserving the learner's original spacing.

    Unchanged tokens keep their exact original whitespace; only inserted or
    replaced tokens get new spacing (a space before words, none before closing
    punctuation or after opening punctuation). This avoids the damage a plain
    " ".join does to apostrophes, hyphens, quotes and *placeholders*.
    """
    matches = list(TOKEN_RE.finditer(src_text))
    src_toks = [m.group() for m in matches]

    def gap_before(k):
        prev_end = matches[k - 1].end() if k else 0
        return src_text[prev_end:matches[k].start()]

    def new_gap(piece, tok):
        if not piece.strip() or piece[-1] in _OPENING or tok in _CLOSING:
            return ""
        return " "

    pieces = []
    sm = difflib.SequenceMatcher(None, src_toks, out_tokens, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        cur = "".join(pieces)
        if tag == "equal":
            for k in range(i1, i2):
                pieces.append(gap_before(k) + src_toks[k])
        elif tag in ("replace", "insert"):
            first_gap = gap_before(i1) if (tag == "replace" and i1 < len(src_toks)) else None
            for n, tok in enumerate(out_tokens[j1:j2]):
                cur = "".join(pieces)
                if n == 0 and first_gap is not None and tok not in _CLOSING:
                    gap = first_gap
                else:
                    gap = new_gap(cur, tok)
                pieces.append(gap + tok)
        # "delete": nothing is emitted; the next kept token carries its own gap
    out = "".join(pieces)
    lead = src_text[: matches[0].start()] if matches else ""
    trail = src_text[matches[-1].end():] if matches else ""
    return lead + out.strip() + trail


def _is_punct(tok: str) -> bool:
    return all(unicodedata.category(c).startswith("P") for c in tok)


def get_edits(src: list[str], tgt: list[str]) -> list[tuple[int, int, tuple[str, ...]]]:
    sm = difflib.SequenceMatcher(None, src, tgt, autojunk=False)
    return [
        (i1, i2, tuple(tgt[j1:j2]))
        for tag, i1, i2, j1, j2 in sm.get_opcodes()
        if tag != "equal"
    ]


def apply_edits(src: list[str], edits) -> list[str]:
    out, pos = [], 0
    for i1, i2, rep in sorted(edits):
        out.extend(src[pos:i1])
        out.extend(rep)
        pos = i2
    out.extend(src[pos:])
    return out


def _word_only(edits, src):
    """Keep only edits that touch at least one non-punctuation token."""
    keep = []
    for i1, i2, rep in edits:
        toks = list(src[i1:i2]) + list(rep)
        if any(not _is_punct(t) for t in toks):
            keep.append((i1, i2, rep))
    return keep


@dataclass
class Score:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self):
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self):
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f05(self):
        p, r = self.precision, self.recall
        return (1.25 * p * r) / (0.25 * p + r) if (p + r) else 0.0

    def as_dict(self):
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f0.5": round(self.f05, 4),
        }


def score_corpus(sources, hypotheses, references, words_only=False) -> Score:
    """Edit-level score of hypotheses vs references over parallel lists of sentences."""
    sc = Score()
    for s, h, r in zip(sources, hypotheses, references):
        st = tokenize(s)
        sys_e = set(get_edits(st, tokenize(h)))
        gold_e = set(get_edits(st, tokenize(r)))
        if words_only:
            sys_e = set(_word_only(sys_e, st))
            gold_e = set(_word_only(gold_e, st))
        sc.tp += len(sys_e & gold_e)
        sc.fp += len(sys_e - gold_e)
        sc.fn += len(gold_e - sys_e)
    return sc


def sentence_detection(sources, hypotheses, references) -> dict:
    """Sentence-level detection: did the system change a sentence that humans changed?"""
    tp = fp = fn = tn = 0
    for s, h, r in zip(sources, hypotheses, references):
        sys_changed = tokenize(s) != tokenize(h)
        gold_changed = tokenize(s) != tokenize(r)
        if sys_changed and gold_changed:
            tp += 1
        elif sys_changed:
            fp += 1
        elif gold_changed:
            fn += 1
        else:
            tn += 1
    p = tp / (tp + fp) if tp + fp else 0.0
    r_ = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(p, 4), "recall": round(r_, 4)}


def per_sentence_counts(sources, hypotheses, references):
    """(tp, fp, fn) for every sentence, for bootstrap resampling."""
    out = []
    for s, h, r in zip(sources, hypotheses, references):
        st = tokenize(s)
        sys_e = set(get_edits(st, tokenize(h)))
        gold_e = set(get_edits(st, tokenize(r)))
        out.append((len(sys_e & gold_e), len(sys_e - gold_e), len(gold_e - sys_e)))
    return out


def bootstrap_f05(counts, n_boot=1000, seed=0):
    """95% bootstrap CI for corpus-level F0.5, resampling sentences with replacement."""
    import numpy as np
    arr = np.array(counts, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(arr)
    vals = []
    for _ in range(n_boot):
        tp, fp, fn = arr[rng.integers(0, n, n)].sum(axis=0)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        vals.append((1.25 * p * r) / (0.25 * p + r) if p + r else 0.0)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)
