"""
chatbot.py

LinguaBuddy: a Spanish conversation partner that checks each learner message for
grammar errors and answers with (a) a natural reply and (b) friendly feedback.

Pipeline for each message
  1. Split into sentences; correct each with the data-mined LearnedCorrector
     (trained on COWS-L2H instructor corrections) plus the deterministic rule fixes.
  2. Describe each edit (accent, personal 'a', subject pronoun, ser/estar ...).
  3. Reply + feedback text:
       * LLM mode (ANTHROPIC_API_KEY set): Claude writes the reply and rephrases
         the edit explanations warmly. It is told which edits were detected and
         must not invent others.
       * Offline mode (no key): template-based reply and explanations.
     The mode is always reported to the UI so it is never silently hidden.
"""

import re
import sys
import unicodedata
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))

import llm  # noqa: E402
from edits import get_edits, render_like_source, tokenize  # noqa: E402
from extras import run_extras  # noqa: E402
import bilingual  # noqa: E402
import custom_topics  # noqa: E402
import questions  # noqa: E402
from replies import offline_reply  # noqa: E402
import vocab  # noqa: E402
from extras import find_unknown, lexicon, match_case, MIN_SPELL_COUNT  # noqa: E402
from learned_corrector import LearnedCorrector  # noqa: E402,F401  (needed to unpickle)
from rule_based_checker import correct_sentence  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
PRONOUNS = {"yo", "tú", "tu", "él", "el", "ella", "nosotros", "nosotras", "ellos", "ellas", "usted", "ustedes"}
SER_ESTAR = {"es", "son", "soy", "eres", "somos", "está", "están", "estoy", "estás", "estamos"}
ARTICLES = {"el", "la", "los", "las", "un", "una", "unos", "unas"}


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def classify_edit(kind: str, old: str, new: str) -> str:
    o, n = old.lower(), new.lower()
    if kind == "INSERT":
        if n == ",":
            return "comma"
        if n == "a":
            return "personal_a"
        if n in ARTICLES:
            return "article_missing"
        if n in {"de", "en", "que", "se", "lo", "por", "para"}:
            return "word_missing"
        return "insert_other"
    if kind == "DELETE":
        if o in PRONOUNS:
            return "pronoun_drop"
        if o in ARTICLES:
            return "article_extra"
        if o == ",":
            return "comma_extra"
        return "delete_other"
    if _strip_accents(o) == _strip_accents(n) and o != n:
        return "accent"
    if o in ARTICLES and n in ARTICLES:
        return "agreement"
    if o in SER_ESTAR and n in SER_ESTAR:
        return "ser_estar"
    if o in {"para", "por", "en", "de", "a"} and n in {"para", "por", "en", "de", "a"}:
        return "preposition"
    return "replace_other"


TEMPLATES = {
    "en": {
        "comma": "A comma is usually needed here.",
        "personal_a": "Spanish uses the \"personal a\" before a person who is the direct object (e.g. \"veo a Ana\").",
        "article_missing": "Spanish usually needs the article \"{new}\" here.",
        "word_missing": "A word seems to be missing: \"{new}\".",
        "insert_other": "Your instructors would add \"{new}\" here.",
        "pronoun_drop": "Spanish usually drops subject pronouns like \"{old}\" because the verb ending already shows who is acting.",
        "article_extra": "The article \"{old}\" is usually not needed here.",
        "comma_extra": "This comma is usually not needed.",
        "delete_other": "\"{old}\" can usually be left out here.",
        "accent": "\"{old}\" needs an accent: \"{new}\".",
        "agreement": "Check agreement: \"{old}\" should be \"{new}\" to match the noun (gender and number).",
        "ser_estar": "Ser vs. estar: \"{new}\" fits better here (estar for states and locations, ser for identity and traits).",
        "preposition": "Preposition choice: \"{new}\" is more natural than \"{old}\" here.",
        "replace_other": "Instructors usually write \"{new}\" instead of \"{old}\" here.",
        "spelling": "\"{old}\" looks misspelled; did you mean \"{new}\"?",
        "verb_form": "The verb should match the subject: \"{new}\" instead of \"{old}\".",
        "english_word": "\"{old}\" is English. In Spanish: \"{new}\".",
    },
    "es": {
        "comma": "Aquí normalmente hace falta una coma.",
        "personal_a": "Se usa la \"a personal\" antes de una persona que es complemento directo (p. ej. \"veo a Ana\").",
        "article_missing": "Aquí normalmente se necesita el artículo \"{new}\".",
        "word_missing": "Parece que falta una palabra: \"{new}\".",
        "insert_other": "Aquí se añadiría \"{new}\".",
        "pronoun_drop": "En español se suele omitir el pronombre \"{old}\": la terminación del verbo ya indica quién actúa.",
        "article_extra": "Aquí normalmente no hace falta el artículo \"{old}\".",
        "comma_extra": "Esta coma normalmente no hace falta.",
        "delete_other": "Aquí se puede omitir \"{old}\".",
        "accent": "\"{old}\" lleva tilde: \"{new}\".",
        "agreement": "Revisa la concordancia: \"{old}\" debe ser \"{new}\".",
        "ser_estar": "Ser o estar: aquí es mejor \"{new}\" (estar para estados y lugares, ser para identidad y características).",
        "preposition": "Preposición: \"{new}\" suena más natural que \"{old}\" aquí.",
        "replace_other": "Normalmente se escribe \"{new}\" en lugar de \"{old}\".",
        "spelling": "\"{old}\" parece mal escrita; ¿quisiste decir \"{new}\"?",
        "verb_form": "El verbo debe concordar con el sujeto: \"{new}\" en lugar de \"{old}\".",
        "english_word": "\"{old}\" es inglés. En español: \"{new}\".",
    },
}

LANGS = ("en", "es")

# Short names for each edit category (used by the progress panel).
LABELS = {
    "en": {
        "accent": "Accents", "comma": "Commas", "comma_extra": "Extra commas",
        "personal_a": "Personal \"a\"", "pronoun_drop": "Subject pronouns",
        "ser_estar": "Ser vs. estar", "agreement": "Agreement",
        "article_missing": "Missing articles", "article_extra": "Extra articles",
        "preposition": "Prepositions", "word_missing": "Missing words",
        "insert_other": "Missing words", "delete_other": "Extra words",
        "replace_other": "Word choice", "spelling": "Spelling", "verb_form": "Verb endings",
        "english_word": "English words",
    },
    "es": {
        "accent": "Tildes", "comma": "Comas", "comma_extra": "Comas de más",
        "personal_a": "\"a\" personal", "pronoun_drop": "Pronombres sujeto",
        "ser_estar": "Ser y estar", "agreement": "Concordancia",
        "article_missing": "Artículos que faltan", "article_extra": "Artículos de más",
        "preposition": "Preposiciones", "word_missing": "Palabras que faltan",
        "insert_other": "Palabras que faltan", "delete_other": "Palabras de más",
        "replace_other": "Elección de palabras", "spelling": "Ortografía", "verb_form": "Terminaciones verbales",
        "english_word": "Palabras en inglés",
    },
}

# One-line study tip per category, shown for the learner's most frequent mistake.
TIPS = {
    "en": {
        "accent": "Words stressed on the last syllable take an accent when they end in a vowel, n or s (también, canción). Question words always do (qué, cómo).",
        "comma": "Put a comma before conjunctions like \"pero\" and after an introductory phrase (\"Ayer, fui al cine\").",
        "comma_extra": "Spanish uses fewer commas than English before \"y\" and \"o\" in a simple list.",
        "personal_a": "Use \"a\" before a specific person who receives the action: \"veo a Ana\", \"visito a mi abuela\".",
        "pronoun_drop": "The verb ending already shows who acts, so yo/tú/ella are mostly for emphasis.",
        "ser_estar": "Estar for states and locations (\"estoy cansado\", \"está en casa\"); ser for identity, traits and origin.",
        "agreement": "Articles and adjectives must match the noun in gender and number (\"la casa blanca\").",
        "article_missing": "Spanish often needs an article where English has none (\"la vida es corta\").",
        "article_extra": "Spanish drops the article before professions and after \"ser\" (\"es profesora\").",
        "preposition": "Prepositions rarely translate one-to-one; learn them with the verb (\"pensar en\", \"soñar con\").",
        "word_missing": "Check small connecting words such as \"que\", \"de\" and \"se\".",
        "insert_other": "Check small connecting words such as \"que\", \"de\" and \"se\".",
        "delete_other": "Try shorter sentences; extra words often come from translating word by word.",
        "replace_other": "Read the corrected wording aloud; these are usually vocabulary or style choices.",
        "spelling": "Check unfamiliar words in a dictionary and watch accents (alla vs. allá) and vowel endings (estoy, not estay).",
        "english_word": "When you don't know a word, ask for it: write it in English or tell me what it means and I'll give you the Spanish.",
        "verb_form": "The verb ending must match the subject: yo hablo, tú hablas, ella habla, nosotros hablamos, ellos hablan.",
    },
    "es": {
        "accent": "Las palabras agudas llevan tilde si terminan en vocal, n o s (también, canción). Las palabras interrogativas siempre (qué, cómo).",
        "comma": "Escribe coma antes de conjunciones como \"pero\" y después de una frase introductoria (\"Ayer, fui al cine\").",
        "comma_extra": "En español se usan menos comas que en inglés antes de \"y\" y \"o\" en una lista simple.",
        "personal_a": "Usa \"a\" antes de una persona concreta que recibe la acción: \"veo a Ana\", \"visito a mi abuela\".",
        "pronoun_drop": "La terminación del verbo ya indica quién actúa; yo/tú/ella se usan sobre todo para enfatizar.",
        "ser_estar": "Estar para estados y lugares (\"estoy cansado\", \"está en casa\"); ser para identidad, rasgos y origen.",
        "agreement": "Artículos y adjetivos concuerdan con el sustantivo en género y número (\"la casa blanca\").",
        "article_missing": "El español suele necesitar un artículo donde el inglés no lo usa (\"la vida es corta\").",
        "article_extra": "El español omite el artículo ante profesiones y después de \"ser\" (\"es profesora\").",
        "preposition": "Las preposiciones casi nunca se traducen palabra por palabra; apréndelas con el verbo (\"pensar en\", \"soñar con\").",
        "word_missing": "Revisa las palabras pequeñas de enlace como \"que\", \"de\" y \"se\".",
        "insert_other": "Revisa las palabras pequeñas de enlace como \"que\", \"de\" y \"se\".",
        "delete_other": "Prueba con frases más cortas; las palabras de más suelen venir de traducir palabra por palabra.",
        "replace_other": "Lee en voz alta la versión corregida; suelen ser elecciones de vocabulario o de estilo.",
        "spelling": "Consulta en un diccionario las palabras que no conozcas y cuida las tildes (alla / allá) y las vocales finales (estoy, no estay).",
        "english_word": "Cuando no sepas una palabra, pregúntala: escríbela en inglés o dime qué significa y te doy la palabra en español.",
        "verb_form": "La terminación del verbo debe coincidir con el sujeto: yo hablo, tú hablas, ella habla, nosotros hablamos, ellos hablan.",
    },
}

ENGLISH_NOTE = {"en": "This message is in English, so there was nothing to correct. Try saying it in Spanish!",
                "es": "Este mensaje está en inglés, así que no hay nada que corregir. ¡Intenta decirlo en español!"}
NO_CORRECTIONS = {"en": "No corrections needed. Great job!", "es": "¡Sin correcciones! Muy bien."}


def meta() -> dict:
    """Labels and tips for the UI's progress panel (both languages)."""
    return {"langs": list(LANGS), "labels": LABELS, "tips": TIPS, "no_corrections": NO_CORRECTIONS}


class LinguaBuddy:
    def __init__(self, model_path=None, use_llm=True, feedback_lang="en"):
        self.model = joblib.load(model_path or ROOT / "models/learned_corrector.joblib")
        self.client = llm.get_client() if use_llm else None
        self.feedback_lang = feedback_lang

    @property
    def mode(self) -> str:
        return "llm" if self.client else "offline"

    # -- correction ----------------------------------------------------------
    def check(self, text: str):
        """Return (corrected_text, [edit dicts]) for a multi-sentence message."""
        sentences = [s for s in SENT_SPLIT.split(text.strip()) if s]
        corrected, edits = [], []
        for s in sentences:
            # verb endings first: the learned model tends to delete the subject
            # pronoun, which would hide a "yo tiene" -> "tengo" mismatch
            pre_toks, pre_edits = run_extras(tokenize(s), spelling=False, agreement=False)
            if pre_edits:
                s = render_like_source(s, pre_toks)
                for e in pre_edits:
                    edits.append({"kind": "REPLACE", "old": e["old"], "new": e["new"],
                                  "category": e["category"], "prob": 1.0})
            fixed, applied = self.model.explain(s)
            for _, kind, old, new, prob in applied:
                edits.append({"kind": kind, "old": old, "new": new,
                              "category": classify_edit(kind, old, new), "prob": round(prob, 3)})
            # deterministic rule fixes on top of the learned edits; report them
            # as token-level edits so they can be explained like any other
            rule_fixed = correct_sentence(fixed)
            if rule_fixed != fixed:
                a, b = tokenize(fixed), tokenize(rule_fixed)
                for i1, i2, rep in get_edits(a, b):
                    old, new = " ".join(a[i1:i2]), " ".join(rep)
                    kind = "INSERT" if i1 == i2 else ("DELETE" if not rep else "REPLACE")
                    edits.append({"kind": kind, "old": old, "new": new,
                                  "category": classify_edit(kind, old, new), "prob": 1.0})
                fixed = rule_fixed
            # spelling, noun/adjective agreement and verb endings (extras.py)
            new_toks, extra = run_extras(tokenize(fixed), verbs=False)
            if extra:
                fixed = render_like_source(fixed, new_toks)
                for e in extra:
                    edits.append({"kind": "REPLACE", "old": e["old"], "new": e["new"],
                                  "category": e["category"], "prob": 1.0})
            # English words typed inside a Spanish sentence ("un dog") -> Spanish
            known = lexicon()["words"]
            etoks, changed = tokenize(fixed), []
            for k, t in enumerate(etoks):
                low = t.lower()
                if (t.isalpha() and len(t) >= 3 and known.get(low, 0) < (30 if len(etoks) == 1 else MIN_SPELL_COUNT)
                        and low not in bilingual.spanish_words()):
                    options = bilingual.translate(low)
                    if options and bilingual.bare(options[0]).lower() != low:
                        new = match_case(t, bilingual.bare(options[0]))
                        etoks[k] = new
                        changed.append((t, new))
            if changed:
                etoks, agree = run_extras(etoks, spelling=False, verbs=False)   # fix article/adjective around it
                fixed = render_like_source(fixed, etoks)
                for old, new in changed:
                    edits.append({"kind": "REPLACE", "old": old, "new": new, "category": "english_word", "prob": 1.0})
                for e in agree:
                    edits.append({"kind": "REPLACE", "old": e["old"], "new": e["new"],
                                  "category": e["category"], "prob": 1.0})
            corrected.append(fixed)
        return " ".join(corrected), edits

    # -- explanations ---------------------------------------------------------
    def describe(self, edit, lang=None) -> str:
        lang = lang or self.feedback_lang
        if edit["category"] == "rule":
            return f'"{edit["old"]}" → "{edit["new"]}"'
        tpl = TEMPLATES[lang].get(edit["category"], TEMPLATES[lang]["replace_other"])
        return tpl.format(old=edit["old"], new=edit["new"])

    # -- full turn --------------------------------------------------------------
    def respond(self, message: str, history=None, lang=None):
        """One chat turn. `lang` ("en" or "es") overrides the feedback language for this call."""
        history = history or []
        lang = lang if lang in LANGS else self.feedback_lang
        english = questions.is_english(message)
        word_question = questions.answer(message) is not None
        if english or word_question:      # do not "correct" English or the word being asked about
            corrected, edits = message.strip(), []
        else:
            corrected, edits = self.check(message)
        notes = [self.describe(e, lang) for e in edits]
        if english:
            notes = [ENGLISH_NOTE[lang]]
        result = None
        if self.client:
            lang_name = "English" if lang == "en" else "Spanish"
            result = llm.llm_chat(self.client, history, message, notes, lang_name, goals=custom_topics.goals())
        if result:
            reply, reply_en = result["reply"], result.get("reply_en", "")
            feedback, mode = result["feedback"], "llm"
        else:
            reply, reply_en = self._offline_reply(message, corrected)
            feedback = " ".join(notes) if notes else NO_CORRECTIONS[lang]
            mode = "offline"
        return {"reply": reply, "reply_en": reply_en, "feedback": feedback, "notes": notes, "corrected": corrected,
                "changed": corrected != message.strip(), "edits": edits, "mode": mode, "lang": lang,
                "vocab": vocab.suggest(message),
                "unknown": [] if (english or word_question) else find_unknown(tokenize(corrected))}

    def define(self, sentence: str, word: str, english: str) -> dict:
        """The learner says what an unfamiliar word means in English; give the Spanish
        spelling and the sentence with the word fixed."""
        options = bilingual.translate(english)
        if not options:
            return {"found": False, "word": word, "english": english.strip()}
        spanish = bilingual.bare(options[0])
        toks = tokenize(sentence)
        hit = False
        for k, t in enumerate(toks):
            if t.lower() == word.lower():
                toks[k], hit = match_case(t, spanish), True
        fixed = sentence
        if hit:
            toks, _ = run_extras(toks, spelling=False, verbs=False)      # article/adjective agreement
            fixed = render_like_source(sentence, toks)
        return {"found": True, "word": word, "english": english.strip(), "spanish": spanish,
                "display": options[0], "alternatives": [o for o in options[1:3]],
                "is_verb": bilingual.is_verb(english), "example": bilingual.example_for(options[0]),
                "corrected": fixed, "replaced": hit}

    @staticmethod
    def _offline_reply(message: str, corrected: str = None):
        """(Spanish, English) reply."""
        known = lexicon()["words"]
        return offline_reply(message, corrected,
                             lambda w: known.get(w.lower(), 0) >= MIN_SPELL_COUNT or w.lower() in bilingual.spanish_words(),
                             bilingual.es_to_en)
