import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from edits import tokenize  # noqa: E402
from extras import (check_adjective_agreement, check_noun_agreement, check_spelling,  # noqa: E402
                    check_verb_agreement, run_extras)

pytestmark = pytest.mark.skipif(
    not (Path(__file__).resolve().parent.parent / "models/lexicon_stats.json").exists(),
    reason="run src/build_lexicon.py first")


def fix(s, **kw):
    toks, edits = run_extras(tokenize(s), **kw)
    return " ".join(toks), [e["category"] for e in edits]


def test_misspelling_and_accent_restoration():
    assert check_spelling(tokenize("estay"))[0]["new"] == "estoy"
    assert check_spelling(tokenize("bien alla"))[0]["new"] == "allá"


def test_known_words_names_and_verb_forms_are_left_alone():
    assert check_spelling(tokenize("Hablo con María en la casa.")) == []
    assert check_spelling(tokenize("Los estudiantes contaron historias.")) == []


def test_article_noun_gender_and_number():
    assert fix("El casa es grande.")[0].startswith("La casa")
    assert fix("Los casas son grandes.")[0].startswith("Las casas")
    assert fix("La casas es bonita.")[0].startswith("La casa")
    assert check_noun_agreement(tokenize("El agua es fría.")) == []      # irregular gender is not flagged


def test_adjective_agreement():
    assert "alta" in fix("La mujer es alto.")[0]
    assert "interesantes" in fix("Las clases son muy interesante.")[0]
    assert check_adjective_agreement(tokenize("El agua es fría.")) == []


def test_verb_person_agreement():
    assert fix("Yo tiene un perro.")[0].startswith("Yo tengo")
    assert fix("Nosotros vive en Miami.")[0].startswith("Nosotros vivimos")
    assert fix("Ellos no habla español.")[0].startswith("Ellos no hablan")
    assert check_verb_agreement(tokenize("Mis padres y yo tomamos café.")) == []   # compound subject
    assert check_verb_agreement(tokenize("Ella tiene un perro.")) == []


def test_correct_sentences_are_unchanged():
    for s in ["Yo tengo un perro.", "Las niñas son muy simpáticas.", "El libro es interesante."]:
        assert fix(s)[1] == []


def test_chatbot_runs_verb_fix_before_pronoun_drop():
    from chatbot import LinguaBuddy
    r = LinguaBuddy(use_llm=False).respond("Yo tiene un perro.", lang="en")
    assert r["corrected"] == "Tengo un perro."
    assert {"verb_form", "pronoun_drop"} <= {e["category"] for e in r["edits"]}


def test_common_beginner_misspellings():
    assert fix("Yo ablo espanol con mi ermano.")[0] == "Yo hablo español con mi hermano ."
    assert "Por favor" in fix("Porfavor, nesesito ayuda.")[0]
    assert fix("Yo bivo en Miami.")[0].startswith("Yo vivo")
    assert fix("Hablo español con mi hermano.")[1] == []
