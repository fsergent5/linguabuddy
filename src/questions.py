"""
questions.py -- answer the learner's own questions ("what does estudiante mean?",
"how do you say dog?", "¿cómo se dice friend?") and spot messages written in English.

Answers come from the hand-written word list in bilingual.py, so they only cover its
~450 words. Unknown words get an honest "not in my list yet".
"""

import re
import unicodedata

import bilingual

ENGLISH_ONLY = set("""the is are was were be been am what does do did how you your i my me can could want like
say mean means in on at for with this that these those have has had will would where when why who which from
there here to of and it its not but or if so because please help tell about spanish word words translate
translation meaning good bad very much many some any thank thanks hello""".split())

# (regex over accent-stripped lowercase text, direction of the extracted term)
#   "es" = the term is Spanish -> give English;  "en" = the term is English -> give Spanish
PATTERNS = [
    (r"what (?:does|do) (.+?) mean", "es"),
    (r"what is the meaning of (.+)", "es"),
    (r"meaning of (.+)", "es"),
    (r"what is (.+?) in spanish", "en"),
    (r"what(?:'s| is) the spanish (?:word )?for (.+)", "en"),
    (r"how (?:do|would|can) (?:you|i) say (.+?)(?: in spanish)?", "en"),
    (r"how to say (.+?)(?: in spanish)?", "en"),
    (r"translate (.+?)(?: to| into| in)?(?: spanish)?", "en"),
    (r"que significa (.+)", "es"),
    (r"que quiere decir (.+)", "es"),
    (r"como se dice (.+?)(?: en espanol)?", "en"),
    (r"como se escribe (.+?)(?: en espanol)?", "en"),
]


def _plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


def _clean_term(t: str) -> str:
    return re.sub(r"[\"'“”«»¿?¡!.,;:]", "", t).strip()


def is_english(text: str) -> bool:
    """True if the message is mostly English (at least two English function words, or half the words)."""
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return False
    hits = sum(w in ENGLISH_ONLY for w in words)
    return hits >= 2 or (len(words) <= 3 and hits >= 1 and hits * 2 >= len(words))


def _es_to_en(term: str):
    gloss = bilingual.es_to_en(term)
    if gloss:
        return gloss
    plain = _plain(term)
    for en, lst in bilingual.EN2ES.items():                      # accent-insensitive
        if any(_plain(bilingual.bare(e)) == plain for e in lst):
            return en
    for suf in ("es", "s"):                                      # simple plurals
        if plain.endswith(suf) and len(plain) > 3:
            g = _es_to_en(plain[: -len(suf)])
            if g:
                return g
    return None


def answer(message: str):
    """(spanish, english) answer to a word question, or None if the message is not one."""
    plain = _plain(message).strip().rstrip("?!. ")
    for pattern, direction in PATTERNS:
        m = re.fullmatch(pattern, plain) or re.fullmatch(r".*?\b" + pattern, plain)
        if not m:
            continue
        term = re.sub(r"^(el|la|los|las|un|una)\s+", "", _clean_term(m.group(1)))
        if not term or len(term.split()) > 4:
            continue
        for d in (direction, "es" if direction == "en" else "en"):
            if d == "en":
                opts = bilingual.translate(term)
                if opts:
                    es_word, ex = opts[0], bilingual.example_for(opts[0])
                    es = f"«{term}» se dice «{es_word}» en español." + (f" Ejemplo: {ex}" if ex else "") + " ¿Puedes escribir una frase con esa palabra?"
                    en = f"“{term}” is “{es_word}” in Spanish." + (f" Example: {ex}" if ex else "") + " Can you write a sentence with that word?"
                    return es, en
            else:
                gloss = _es_to_en(term)
                if gloss:
                    es = f"«{term}» significa «{gloss}» en inglés. ¿Puedes usarla en una frase?"
                    en = f"“{term}” means “{gloss}” in English. Can you use it in a sentence?"
                    return es, en
        es = (f"Todavía no tengo «{term}» en mi lista. Prueba con otra palabra o consulta un diccionario "
              "como SpanishDict o la RAE. ¿Qué otra palabra quieres aprender?")
        en = (f"I don't have “{term}” in my list yet. Try another word or check a dictionary such as "
              "SpanishDict or the RAE. What other word would you like to learn?")
        return es, en
    return None


ENGLISH_MESSAGE = (
    "Eso está en inglés. ¡Intenta decirlo en español! Si no sabes una palabra, escríbela en inglés y te la traduzco. "
    "También puedes preguntarme: «¿cómo se dice dog?» o «what does estudiante mean?».",
    "That's in English. Try saying it in Spanish! If you don't know a word, write it in English and I'll translate it. "
    "You can also ask me: “¿cómo se dice dog?” or “what does estudiante mean?”.",
)
