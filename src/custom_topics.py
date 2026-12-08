"""
custom_topics.py -- let the learner teach the chatbot what they want to practise.

Edit `data/custom_topics.json` (or point LINGUABUDDY_TOPICS at another file). No code
changes and no retraining; the file is re-read whenever it changes, so edits show up on
the next message. Each topic looks like:

    {
      "name": {"en": "Por vs. para", "es": "Por y para"},
      "keywords": ["por y para", "por o para"],
      "replies": [{"es": "…Spanish reply ending with a question…", "en": "…English translation…"}],
      "words": [{"es": "el propósito", "en": "purpose", "example": "El propósito es aprender."}]
    }

When a message contains one of the keywords (accents and capitals ignored) the chatbot
uses that topic's reply instead of its generic one, and the "Words to try" panel shows the
topic's words. "goals" (a list of plain-English strings) is passed to the LLM in LLM mode.
"""

import json
import os
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_cache = {"path": None, "mtime": None, "data": {"topics": [], "goals": []}}


def _plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


def _path() -> Path:
    return Path(os.environ.get("LINGUABUDDY_TOPICS") or ROOT / "data/custom_topics.json")


def load() -> dict:
    """Parsed file (cached until it changes). Bad or missing files give an empty config."""
    p = _path()
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return {"topics": [], "goals": []}
    if _cache["path"] != str(p) or _cache["mtime"] != mtime:
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            topics = []
            for t in raw.get("topics", []):
                kws = [_plain(k) for k in t.get("keywords", []) if isinstance(k, str) and k.strip()]
                if kws:
                    topics.append({**t, "_kws": kws})
            data = {"topics": topics, "goals": [g for g in raw.get("goals", []) if isinstance(g, str)]}
        except (ValueError, AttributeError, TypeError):
            data = {"topics": [], "goals": []}
        _cache.update(path=str(p), mtime=mtime, data=data)
    return _cache["data"]


def match(text: str):
    """First topic with a keyword in the text, or None."""
    plain = _plain(text)
    for t in load()["topics"]:
        if any(k in plain for k in t["_kws"]):
            return t
    return None


def reply_for(text: str):
    """(spanish, english) reply from the matching topic, or None."""
    t = match(text)
    replies = [r for r in (t or {}).get("replies", []) if isinstance(r, dict) and r.get("es")]
    if not replies:
        return None
    r = replies[sum(map(ord, text)) % len(replies)]
    return r["es"], r.get("en", "")


def goals() -> list:
    return load()["goals"]
