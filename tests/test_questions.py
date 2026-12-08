import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import custom_topics  # noqa: E402
import questions  # noqa: E402
from chatbot import LinguaBuddy  # noqa: E402


@pytest.fixture(scope="module")
def bot():
    return LinguaBuddy(use_llm=False)


def test_word_questions_both_directions():
    es, en = questions.answer("what does estudiante mean")
    assert "student" in es and "student" in en
    es, en = questions.answer("How do you say dog?")
    assert "perro" in es and "perro" in en
    assert "house" in questions.answer("¿Qué significa la casa?")[0]
    assert "amigo" in questions.answer("¿Cómo se dice friend?")[0]
    assert "Todavía no tengo" in questions.answer("what does blorfx mean")[0]
    assert questions.answer("Mi familia es grande.") is None


def test_english_detection():
    assert questions.is_english("what does estudiante mean")
    assert questions.is_english("I like dogs")
    assert not questions.is_english("Yo soy muy cansado.")
    assert not questions.is_english("Me gusta mi casa")


def test_english_messages_are_not_corrected_as_spanish(bot):
    r = bot.respond("what does estudiante mean")
    assert r["corrected"] == "what does estudiante mean" and not r["edits"] and not r["changed"]
    assert "student" in r["reply"] and "student" in r["reply_en"]
    assert "English" in r["feedback"]
    assert "inglés" in bot.respond("I like dogs")["reply"]


def test_word_being_asked_about_is_not_spell_corrected(bot):
    assert bot.respond("¿Qué significa pariente?")["corrected"] == "¿Qué significa pariente?"
    assert bot.respond("Mi pariente vive en Miami.")["corrected"] == "Mi pariente vive en Miami."


def test_custom_topics_file(tmp_path, monkeypatch):
    f = tmp_path / "topics.json"
    f.write_text(json.dumps({
        "goals": ["practice food vocabulary"],
        "topics": [{"name": {"en": "Dinner", "es": "Cena"}, "keywords": ["Subjuntivo"],
                    "replies": [{"es": "Espero que aprendas el subjuntivo. ¿Qué esperas tú?", "en": "I hope you learn the subjunctive. What do you hope?"}],
                    "words": [{"es": "ojalá", "en": "I hope", "example": "Ojalá llueva."}]}]}), encoding="utf-8")
    monkeypatch.setenv("LINGUABUDDY_TOPICS", str(f))
    assert custom_topics.goals() == ["practice food vocabulary"]
    import vocab
    from replies import offline_reply
    assert "subjuntivo" in offline_reply("Quiero estudiar el subjuntivo", None, lambda w: True)[0]
    v = vocab.suggest("quiero estudiar el SUBJUNTIVO")
    assert v["theme"] == "custom" and v["words"][0]["es"] == "ojalá"
    f.write_text("not json", encoding="utf-8")            # a broken file must not crash the bot
    import os, time
    os.utime(f, (time.time() + 5, time.time() + 5))
    assert custom_topics.match("subjuntivo") is None
