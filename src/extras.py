"""
extras.py

Three extra checkers that run after the learned corrector in the chatbot:

  spelling         unknown word -> closest frequent known word (edit distance <= 1,
                   or <= 2 for long words), or the same word with its accent restored
  noun agreement   article/noun gender and number, and noun/adjective agreement,
                   using gender evidence mined from the training corpus
  verb agreement   subject pronoun + present-tense verb of the wrong person

Each checker returns edits as dicts {"i", "old", "new", "category"} over tokens.
The lexicon comes from build_lexicon.py (train split only).
"""

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LETTERS = "abcdefghijklmnopqrstuvwxyzáéíóúüñ"
MASC = {"el": "el", "un": "un", "los": "los", "unos": "unos"}
TO_FEM = {"el": "la", "un": "una", "los": "las", "unos": "unas"}
TO_MASC = {v: k for k, v in TO_FEM.items()}
PLURAL_DET = {"los", "las", "unos", "unas"}
SINGULAR_DET = {"el", "la", "un", "una"}
ALL_DET = PLURAL_DET | SINGULAR_DET
POSSESSIVE = {"mi", "tu", "su", "nuestro", "nuestra", "mis", "tus", "sus", "nuestros", "nuestras"}
COPULAS = {"es", "son", "está", "están", "era", "eran", "estaba", "estaban", "fue", "fueron"}
MIN_SPELL_COUNT = 3        # a word seen fewer times than this is "unknown"
MIN_CANDIDATE_COUNT = 30   # a suggestion must be at least this frequent
# Rare inflected verbs are the main gap in a 12k-word vocabulary, so words that
# look like verb forms are never flagged as misspellings.
VERB_LIKE = ("ar", "er", "ir", "ado", "ido", "ando", "iendo", "yendo", "aron", "ieron", "aban", "aba",
             "ían", "ía", "amos", "emos", "imos", "ando", "ado", "ada", "ido", "ida", "en", "an")


# The most common beginner misspellings (missing h, b/v and ll/y mix-ups, missing ñ,
# words written together, texting spellings). Checked before the lexicon-based
# speller, so they work even for words the training corpus never contained.
COMMON_MISSPELLINGS = {
    "ablar": "hablar", "ablo": "hablo", "abla": "habla", "ablamos": "hablamos", "ablan": "hablan",
    "ermano": "hermano", "ermana": "hermana", "ermanos": "hermanos", "ermanas": "hermanas",
    "ijo": "hijo", "ija": "hija", "ijos": "hijos", "ospital": "hospital", "otel": "hotel",
    "istoria": "historia", "onbre": "hombre", "ombre": "hombre",
    "bamos": "vamos",
    "bivir": "vivir", "bivo": "vivo", "bida": "vida", "biaje": "viaje", "biajar": "viajar",
    "nesesito": "necesito", "nesecito": "necesito", "nesesita": "necesita", "nesecita": "necesita",
    "porfavor": "por favor", "enserio": "en serio", "aveces": "a veces", "atravez": "a través",
    "sinembargo": "sin embargo", "tanbien": "también", "tambien": "también", "tambén": "también",
    "mui": "muy", "ke": "que", "kiero": "quiero", "espanol": "español", "espanola": "española",
    "manana": "mañana", "senor": "señor", "senora": "señora", "nino": "niño", "nina": "niña",
    "ninos": "niños", "ninas": "niñas", "pequeno": "pequeño", "pequena": "pequeña",
    "companero": "compañero", "companera": "compañera", "cumpleanos": "cumpleaños",
    "yamo": "llamo", "yamar": "llamar", "yama": "llama", "yamas": "llamas",
    "escribier": "escribir", "ecxelente": "excelente", "exelente": "excelente",
    "enpezar": "empezar", "enpiezo": "empiezo", "inbitar": "invitar",
    "inportante": "importante", 
    "bastente": "bastante", "bacaciones": "vacaciones", "bacación": "vacación",
    "familía": "familia", "restorante": "restaurante", "restaurant": "restaurante",
    "unibersidad": "universidad", "escuala": "escuela", "estudent": "estudiante",
    "telefono": "teléfono", "musica": "música", "numero": "número",
    "facil": "fácil", "dificil": "difícil", "rapido": "rápido", "ingles": "inglés",
    "pais": "país", "cafe": "café", "adios": "adiós", "ademas": "además", "despues": "después",
    "aqui": "aquí", "ahi": "ahí", "alli": "allí", "asi": "así", "lapiz": "lápiz",     "dias": "días",
}


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


@lru_cache(maxsize=1)
def lexicon():
    p = ROOT / "models/lexicon_stats.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    by_plain = {}
    for w, c in d["words"].items():
        by_plain.setdefault(strip_accents(w), []).append((c, w))
    return {"words": d["words"], "gender": d["gender"], "muy": d["after_muy"], "by_plain": by_plain}


def match_case(src, new):
    if src.isupper() and len(src) > 1:
        return new.upper()
    return new[:1].upper() + new[1:] if src[:1].isupper() else new


def _edits1(w):
    splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    out = {a + b[1:] for a, b in splits if b}
    out |= {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
    out |= {a + c + b[1:] for a, b in splits if b for c in LETTERS}
    out |= {a + c + b for a, b in splits for c in LETTERS}
    return out


_plain_cache = {"src": None, "map": {}}


def _accent_map():
    """accent-less form -> accented form, for the hand-written word lists and your own list."""
    src = _word_list_spanish()
    if _plain_cache["src"] is not src:
        m = {}
        for w in src:
            if strip_accents(w) != w:
                m.setdefault(strip_accents(w), w)
        _plain_cache.update(src=src, map=m)
    return _plain_cache["map"]


def suggest_spelling(word):
    """Best correction for an unknown lowercase word, or None (word lists first, then the corpus lexicon)."""
    own = _accent_map().get(word)
    return own if own and own != word else _suggest_from_corpus(word)


@lru_cache(maxsize=50000)
def _suggest_from_corpus(word):
    """Best correction for an unknown lowercase word, or None."""
    words = lexicon()["words"]
    # same letters, different accents (e.g. alla -> allá, rapido -> rápido)
    same = [(c, w) for c, w in lexicon()["by_plain"].get(strip_accents(word), []) if w != word]
    same = [x for x in same if x[0] >= MIN_CANDIDATE_COUNT]
    if same:
        return max(same)[1]
    cands = {w for w in _edits1(word) if words.get(w, 0) >= MIN_CANDIDATE_COUNT}
    return max(cands, key=lambda w: words[w]) if cands else None


def _word_list_spanish():
    """Spanish words from the hand-written lists and your own word list: never 'misspelled'."""
    import bilingual
    return bilingual.spanish_words()


def check_spelling(tokens):
    words = lexicon()["words"]
    out = []
    for i, t in enumerate(tokens):
        low = t.lower()
        if low in COMMON_MISSPELLINGS and t.isalpha():
            out.append({"i": i, "old": t, "new": match_case(t, COMMON_MISSPELLINGS[low]), "category": "spelling"})
            continue
        if (not t.isalpha() or len(t) < 4 or words.get(low, 0) >= MIN_SPELL_COUNT
                or low in _word_list_spanish()):
            continue
        if t[:1].isupper() and i > 0:      # probably a name
            continue
        if low.endswith(VERB_LIKE):
            continue
        new = suggest_spelling(low)
        if new:
            out.append({"i": i, "old": t, "new": match_case(t, new), "category": "spelling"})
    return out


_FILLER = re.compile(r"^(e+h+m*|h+m+|u+m+|a+h+|o+h+|a+y+|j+a+[ja]*|j+e+[je]*|l+o+l+|o+k+|x+d+)$")


def find_unknown(tokens, limit=1):
    """Words the chatbot cannot place: not in the vocabulary, no close spelling suggestion,
    not a name, not verb-like. The chatbot asks the learner what such a word means."""
    words = lexicon()["words"]
    seen, out = set(), []
    for i, t in enumerate(tokens):
        low = t.lower()
        if (not t.isalpha() or len(t) < 3 or low in seen or words.get(low, 0) >= MIN_SPELL_COUNT
                or low in _word_list_spanish()
                or low in COMMON_MISSPELLINGS or low.endswith(VERB_LIKE) or (t[:1].isupper() and i > 0)):
            continue
        if _FILLER.match(low) or re.search(r"(.)\1{2,}", low):    # "ehhh", "jajaja", "holaaa"
            continue
        if suggest_spelling(low):
            continue
        seen.add(low)
        out.append(t)
        if len(out) >= limit:
            break
    return out


# --------------------------------------------------------------- noun agreement
def _gender(noun):
    g = lexicon()["gender"].get(noun)
    if not g:
        return None
    tot = g[0] + g[1]
    if g[0] >= 0.9 * tot:
        return "m"
    if g[1] >= 0.9 * tot:
        return "f"
    return None


def _singular(w):
    """Singular form of a plural-looking word if that form is known, else None."""
    words = lexicon()["words"]
    for suf in ("es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 2 and words.get(w[: -len(suf)], 0) >= 3:
            return w[: -len(suf)]
    return None


def _split_number(noun):
    """(base, is_plural): use the singular form when the word looks like a plural of a known noun."""
    sing = _singular(noun)
    if sing and _gender(sing):
        return sing, True
    return noun, False


def _plural(w):
    words = lexicon()["words"]
    for cand in (w + "s", w + "es"):
        if words.get(cand, 0) >= 3:
            return cand
    return None


def check_noun_agreement(tokens):
    out = []
    n = len(tokens)
    for i in range(n - 1):
        det, noun = tokens[i].lower(), tokens[i + 1].lower()
        if det not in ALL_DET or not noun.isalpha():
            continue
        plural_det = det in PLURAL_DET
        base, noun_plural = _split_number(noun)             # e.g. "casas" -> ("casa", True)
        g = _gender(base)
        if g is None:
            continue
        new_noun = noun
        if plural_det and not noun_plural:
            new_noun = _plural(noun)
            if not new_noun:
                continue
        elif not plural_det and noun_plural:
            new_noun = base
        want_det = det
        if g == "f" and det in TO_FEM:
            want_det = TO_FEM[det]
        elif g == "m" and det in TO_MASC:
            want_det = TO_MASC[det]
        if want_det != det:
            out.append({"i": i, "old": tokens[i], "new": match_case(tokens[i], want_det), "category": "agreement"})
        if new_noun != noun:
            out.append({"i": i + 1, "old": tokens[i + 1], "new": match_case(tokens[i + 1], new_noun),
                        "category": "agreement"})
    return out


def _adj_form(adj, gender, plural):
    """Re-inflect an -o/-a adjective for the given gender/number, or None."""
    words, stem = lexicon()["words"], None
    for suf in ("os", "as", "o", "a"):
        if adj.endswith(suf):
            stem = adj[: -len(suf)]
            break
    if stem is None or len(stem) < 3 or stem + "o" not in words:
        # gender-invariant adjective (grande, difícil): only number can disagree
        sing = _singular(adj)
        base = sing if sing and lexicon()["muy"].get(sing, 0) >= 2 else adj
        new = (_plural(base) or base) if plural else base
        return new if words.get(new, 0) >= 3 else None
    new = stem + ("a" if gender == "f" else "o") + ("s" if plural else "")
    return new if words.get(new, 0) >= 3 else None


def check_adjective_agreement(tokens):
    """det/possessive + noun [+ copula] [+ muy] + adjective: make the adjective agree."""
    lex = lexicon()
    out = []
    for i in range(1, len(tokens) - 1):
        noun = tokens[i].lower()
        if tokens[i - 1].lower() not in ALL_DET | POSSESSIVE or not noun.isalpha():
            continue
        base, plural = _split_number(noun)
        g = _gender(base)
        if g is None or (g == "m" and base.endswith("a")) or (g == "f" and base.endswith("o")):
            continue          # irregular gender (el agua, la mano): leave adjectives alone
        j = i + 1
        if tokens[j].lower() in COPULAS:
            j += 1
        if j < len(tokens) and tokens[j].lower() == "muy":
            j += 1
        if j >= len(tokens):
            continue
        adj = tokens[j].lower()
        if not adj.isalpha() or len(adj) < 4 or (lex["muy"].get(adj, 0) < 2 and not (j == i + 1 and adj[-1] in "oa")):
            continue
        if j == i + 1 and lex["muy"].get(adj, 0) < 2:
            continue
        new = _adj_form(adj, g, plural)
        if new and new != adj:
            out.append({"i": j, "old": tokens[j], "new": match_case(tokens[j], new), "category": "agreement"})
    return out


# --------------------------------------------------------------- verb agreement
# present tense: yo, tú, él/ella/usted, nosotros, ellos/ellas/ustedes
IRREGULAR = {
    "ser": ("soy", "eres", "es", "somos", "son"),
    "estar": ("estoy", "estás", "está", "estamos", "están"),
    "tener": ("tengo", "tienes", "tiene", "tenemos", "tienen"),
    "ir": ("voy", "vas", "va", "vamos", "van"),
    "hacer": ("hago", "haces", "hace", "hacemos", "hacen"),
    "querer": ("quiero", "quieres", "quiere", "queremos", "quieren"),
    "poder": ("puedo", "puedes", "puede", "podemos", "pueden"),
    "ver": ("veo", "ves", "ve", "vemos", "ven"),
    "decir": ("digo", "dices", "dice", "decimos", "dicen"),
    "venir": ("vengo", "vienes", "viene", "venimos", "vienen"),
    "jugar": ("juego", "juegas", "juega", "jugamos", "juegan"),
    "saber": ("sé", "sabes", "sabe", "sabemos", "saben"),
    "dar": ("doy", "das", "da", "damos", "dan"),
    "pensar": ("pienso", "piensas", "piensa", "pensamos", "piensan"),
    "preferir": ("prefiero", "prefieres", "prefiere", "preferimos", "prefieren"),
    "dormir": ("duermo", "duermes", "duerme", "dormimos", "duermen"),
    "volver": ("vuelvo", "vuelves", "vuelve", "volvemos", "vuelven"),
    "empezar": ("empiezo", "empiezas", "empieza", "empezamos", "empiezan"),
}
REGULAR = {
    "ar": ("o", "as", "a", "amos", "an"),
    "er": ("o", "es", "e", "emos", "en"),
    "ir": ("o", "es", "e", "imos", "en"),
}
REGULAR_VERBS = {
    "ar": "hablar trabajar estudiar comprar cocinar bailar cantar caminar tomar necesitar mirar usar viajar "
          "escuchar limpiar visitar practicar llevar buscar ayudar cambiar terminar llegar",
    "er": "comer beber leer aprender correr vender comprender",
    "ir": "vivir escribir abrir recibir compartir subir",
}
PRONOUN_PERSON = {"yo": 0, "tú": 1, "él": 2, "ella": 2, "usted": 2, "nosotros": 3, "nosotras": 3,
                  "ellos": 4, "ellas": 4, "ustedes": 4}


@lru_cache(maxsize=1)
def _verb_forms():
    verbs = dict(IRREGULAR)
    for kind, names in REGULAR_VERBS.items():
        for inf in names.split():
            verbs[inf] = tuple(inf[:-2] + s for s in REGULAR[kind])
    form_to = {}                       # surface form -> {(verb, person)}
    for v, forms in verbs.items():
        for p, f in enumerate(forms):
            form_to.setdefault(f, set()).add((v, p))
    return verbs, form_to


def check_verb_agreement(tokens):
    verbs, form_to = _verb_forms()
    out = []
    for i, t in enumerate(tokens[:-1]):
        person = PRONOUN_PERSON.get(t.lower())
        if person is None:
            continue
        if i > 0 and tokens[i - 1].lower() in {"y", "e", "o", "u", ",", "con", "entre", "para", "por", "a"}:
            continue          # compound subject or object position
        j = i + 1
        if tokens[j].lower() == "no" and j + 1 < len(tokens):
            j += 1
        low = tokens[j].lower()
        owners = form_to.get(low)
        if not owners or any(p == person for _, p in owners):
            continue
        verb = sorted(v for v, _ in owners)[0]
        if len({v for v, _ in owners}) > 1:      # ambiguous surface form: leave alone
            continue
        out.append({"i": j, "old": tokens[j], "new": match_case(tokens[j], verbs[verb][person]),
                    "category": "verb_form"})
    return out


def run_extras(tokens, spelling=True, agreement=True, verbs=True):
    """Apply all enabled checkers; return (new_tokens, edits). Earlier edits win on conflict."""
    toks, edits = list(tokens), []
    for enabled, fn in ((spelling, check_spelling), (verbs, check_verb_agreement),
                        (agreement, check_noun_agreement), (agreement, check_adjective_agreement)):
        if not enabled:
            continue
        for e in fn(toks):
            if toks[e["i"]] == e["old"]:
                toks[e["i"]] = e["new"]
                edits.append(e)
    return toks, edits
