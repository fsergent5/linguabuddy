import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import bilingual  # noqa: E402
import questions  # noqa: E402
import userwords  # noqa: E402
import vocab  # noqa: E402
from extras import check_spelling  # noqa: E402


def test_shipped_word_list_loads():
    d = userwords.load()
    assert len(d["rows"]) > 1000
    assert "lograr" in bilingual.translate("to achieve")
    assert bilingual.es_to_en("éxito") == "success"


def test_parse_handles_tsv_semicolons_headers_and_comments():
    rows = userwords.parse("spanish\tenglish\n# comment\nel libro\tbook\nla casa;house;Mi casa es grande.;home\n\nsolo")
    assert [r["es"] for r in rows] == ["el libro", "la casa"]
    assert rows[1]["example"].startswith("Mi casa") and rows[1]["theme"] == "home"


def test_user_words_feed_translation_questions_spelling_and_suggestions(tmp_path, monkeypatch):
    f = tmp_path / "w.csv"
    f.write_text("spanish,english,example,theme\nel zorrillo,skunk,El zorrillo huele mal.,animals\nla jirafa,giraffe,,animals\n", encoding="utf-8")
    monkeypatch.setenv("LINGUABUDDY_WORDS", str(f))
    assert bilingual.translate("the skunk") == ["el zorrillo"]
    assert "zorrillo" in questions.answer("how do you say skunk")[0]
    assert "skunk" in questions.answer("¿qué significa zorrillo?")[0]
    assert bilingual.example_for("el zorrillo").startswith("El zorrillo")
    assert check_spelling(["Vi", "un", "zorrillo", "ayer"]) == []     # your words are never "misspelled"
    v = vocab.suggest("Quiero hablar de animals")
    assert v["theme"] == "mine" and {w["es"] for w in v["words"]} == {"el zorrillo", "la jirafa"}


def test_import_tool(tmp_path):
    import import_words
    src = tmp_path / "in.txt"
    src.write_text("dog\tel perro\ncat\tel gato\ndog\tel perro\n", encoding="utf-8")
    out = tmp_path / "out.csv"
    sys.argv = ["import_words", str(src), "--english-first", "--theme", "pets", "--out", str(out)]
    import_words.main()
    rows = userwords.parse(out.read_text(encoding="utf-8"))
    assert [(r["es"], r["en"], r["theme"]) for r in rows] == [("el perro", "dog", "pets"), ("el gato", "cat", "pets")]


def test_accents_are_restored_for_words_from_the_word_lists():
    from chatbot import LinguaBuddy
    bot = LinguaBuddy(use_llm=False)
    assert bot.respond("Vi un tiburon en la playa.")["corrected"] == "Vi un tiburón en la playa."
    assert bot.respond("Mi abogado vive aqui.")["corrected"] == "Mi abogado vive aquí."


def test_spanish_words_that_look_like_english_are_not_translated():
    from chatbot import LinguaBuddy
    bot = LinguaBuddy(use_llm=False)
    assert "red" in bot.respond("La red es lenta hoy.")["corrected"]       # Spanish "red" (network), not English "red"
    assert "once" in bot.respond("Tengo once años.")["corrected"]
