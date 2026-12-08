"""
userwords.py -- your own word list, loaded from data/my_words.csv (or $LINGUABUDDY_WORDS).

One word per row, columns:  spanish, english, example (optional), theme (optional)

    el éxito,success,Tuvo mucho éxito en su trabajo.,work
    lograr,to achieve,Quiero lograr mis metas.,verbs

Put articles on nouns ("el éxito"), write verbs as infinitives, and "to ..." in English for
verbs. A header row is optional. The file is re-read whenever it changes, so you can add
hundreds or thousands of words without touching any code. Use `python src/import_words.py`
to convert an Anki / Quizlet / spreadsheet export into this format.

The words feed three things: translations (bilingual.py), "Words to try" suggestions
(vocab.py), and the spelling checker (your words are never flagged as misspelled).
"""

import csv
import os
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_cache = {"path": None, "mtime": None, "data": None}
_ARTICLE = re.compile(r"^(el|la|los|las|un|una)\s+", re.I)


def normalize_en(s: str) -> str:
    """lowercase, trim, drop punctuation and a leading 'to ', 'the ', 'a ', 'an '."""
    s = re.sub(r"[^\w\s'-]", " ", s.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"^(to|the|a|an)\s+", "", s)


def plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


def bare(es: str) -> str:
    return _ARTICLE.sub("", es.strip())


def _path() -> Path:
    return Path(os.environ.get("LINGUABUDDY_WORDS") or ROOT / "data/my_words.csv")


def parse(text: str):
    """Rows from CSV/TSV/semicolon text -> list of dicts. Skips blanks and header."""
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if '"' in line:
            delim = ","                       # quoted CSV
        else:                                 # the separator that occurs most (tab wins ties)
            delim = max(["\t", ";", "|", ","], key=lambda d: (line.count(d), d == "\t"))
        row = [c.strip() for c in next(csv.reader([line], delimiter=delim))]
        if len(row) < 2 or not row[0] or not row[1]:
            continue
        if plain(row[0]) in ("spanish", "espanol") and plain(row[1]) == "english":
            continue
        rows.append({"es": row[0], "en": row[1],
                     "example": row[2] if len(row) > 2 else "",
                     "theme": row[3] if len(row) > 3 else ""})
    return rows


def load() -> dict:
    p = _path()
    empty = {"rows": [], "en2es": {}, "es2en": {}, "spanish": set(), "examples": {}, "themes": {}}
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return empty
    if _cache["path"] == str(p) and _cache["mtime"] == mtime:
        return _cache["data"]
    try:
        rows = parse(p.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError):
        rows = []
    d = {"rows": rows, "en2es": {}, "es2en": {}, "spanish": set(), "examples": {}, "themes": {}}
    for r in rows:
        for part in re.split(r"\s*[/;]\s*", r["en"]):
            key = normalize_en(re.sub(r"\(.*?\)", "", part))
            if key and r["es"] not in d["en2es"].setdefault(key, []):
                d["en2es"][key].append(r["es"])
        d["es2en"].setdefault(plain(bare(r["es"])), normalize_en(re.sub(r"\(.*?\)", "", r["en"].split("/")[0])))
        for w in re.findall(r"[a-záéíóúüñ]+", bare(r["es"]).lower()):
            d["spanish"].add(w)
        if r["example"]:
            d["examples"][plain(bare(r["es"]))] = r["example"]
        if r["theme"]:
            d["themes"].setdefault(plain(r["theme"]), {"name": r["theme"], "rows": []})["rows"].append(r)
    _cache.update(path=str(p), mtime=mtime, data=d)
    return d
