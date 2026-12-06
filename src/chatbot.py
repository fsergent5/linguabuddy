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
from edits import get_edits, tokenize  # noqa: E402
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
        "agreement": "Check agreement: \"{old}\" should be \"{new}\" to match the noun.",
        "ser_estar": "Ser vs. estar: \"{new}\" fits better here (estar for states and locations, ser for identity and traits).",
        "preposition": "Preposition choice: \"{new}\" is more natural than \"{old}\" here.",
        "replace_other": "Instructors usually write \"{new}\" instead of \"{old}\" here.",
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
    },
}

OFFLINE_FOLLOWUPS = [
    (("famil", "mamá", "papá", "hermano", "hermana", "madre", "padre"),
     "¡Qué bien! Cuéntame más sobre tu familia. ¿Qué hacen juntos los fines de semana?"),
    (("comida", "comer", "cocin", "restaurante", "cena", "desayuno"),
     "¡Qué rico! ¿Cuál es tu comida favorita y quién la prepara?"),
    (("viaj", "vacacion", "playa", "ciudad", "país", "avión"),
     "¡Qué interesante! ¿A dónde te gustaría viajar el próximo año y por qué?"),
    (("trabaj", "oficina", "jefe", "empleo"),
     "Entiendo. ¿Qué es lo que más te gusta de tu trabajo?"),
    (("universidad", "clase", "estudi", "tarea", "examen"),
     "¡Muy bien! ¿Qué materia te gusta más y por qué?"),
    (("perro", "gato", "mascota", "animal"),
     "¡Me encantan los animales! ¿Cómo se llama tu mascota y cómo es?"),
    (("música", "canción", "película", "libro", "serie"),
     "¡Qué buen gusto! ¿Qué te gustaría recomendarme?"),
]
OFFLINE_DEFAULT = "¡Muy bien! Cuéntame más: ¿qué hiciste ayer y cómo te sentiste?"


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
    def respond(self, message: str, history=None):
        history = history or []
        corrected, edits = self.check(message)
        descriptions = [self.describe(e) for e in edits]
        result = None
        if self.client:
            lang_name = "English" if self.feedback_lang == "en" else "Spanish"
            result = llm.llm_chat(self.client, history, message, descriptions, lang_name)
        if result:
            reply, feedback, mode = result["reply"], result["feedback"], "llm"
        else:
            reply = self._offline_reply(message)
            if descriptions:
                feedback = " ".join(descriptions)
            else:
                feedback = "No corrections needed. Great job!" if self.feedback_lang == "en" else "¡Sin correcciones! Muy bien."
            mode = "offline"
        return {"reply": reply, "feedback": feedback, "corrected": corrected,
                "changed": corrected != message.strip(), "edits": edits, "mode": mode}

    @staticmethod
    def _offline_reply(message: str) -> str:
        low = message.lower()
        for keys, reply in OFFLINE_FOLLOWUPS:
            if any(k in low for k in keys):
                return reply
        return OFFLINE_DEFAULT
