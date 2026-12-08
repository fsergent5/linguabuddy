"""Chatbot + Flask API tests (offline mode; need the trained model in models/)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

pytestmark = pytest.mark.skipif(not (ROOT / "models/learned_corrector.joblib").exists(),
                                reason="run `python src/train.py` first")

from chatbot import LinguaBuddy, classify_edit  # noqa: E402


@pytest.fixture(scope="module")
def bot():
    return LinguaBuddy(use_llm=False)


def test_offline_mode_reported(bot):
    assert bot.mode == "offline"


def test_accent_and_ser_estar_are_fixed_and_explained(bot):
    r = bot.respond("Mi hermano es en la cocina y yo tambien.")
    assert r["corrected"] == "Mi hermano está en la cocina y yo también."
    cats = {e["category"] for e in r["edits"]}
    assert {"accent", "ser_estar"} <= cats
    assert r["changed"] and r["mode"] == "offline"


def test_pronoun_drop_is_a_single_clear_edit(bot):
    r = bot.respond("Yo quiero visitar a mi abuela.")
    drops = [e for e in r["edits"] if e["category"] == "pronoun_drop"]
    assert len(drops) == 1 and drops[0]["old"] == "Yo"
    assert "drops subject pronouns" in r["feedback"]


def test_correct_sentence_is_left_alone(bot):
    r = bot.respond("Hola, me llamo Ana y tengo veinte años.")
    assert r["changed"] is False and r["corrected"] == "Hola, me llamo Ana y tengo veinte años."
    assert "No corrections needed" in r["feedback"]


def test_offline_reply_follows_topic(bot):
    assert "familia" in bot.respond("Mi familia es muy grande.")["reply"]


def test_classify_edit_categories():
    assert classify_edit("REPLACE", "mama", "mamá") == "accent"
    assert classify_edit("INSERT", "", ",") == "comma"
    assert classify_edit("INSERT", "", "a") == "personal_a"
    assert classify_edit("REPLACE", "es", "está") == "ser_estar"
    assert classify_edit("DELETE", "ella", "") == "pronoun_drop"


def test_api_endpoints():
    import app as app_module
    client = app_module.app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/api/status").get_json()["mode"] in {"offline", "llm"}
    assert client.post("/api/chat", json={"message": "   "}).status_code == 400
    r = client.post("/api/chat", json={"message": "Mi mama es amable.", "history": "garbage"})
    assert r.status_code == 200
    d = r.get_json()
    assert d["corrected"] == "Mi mamá es amable." and d["reply"]


def test_feedback_language_toggle(bot):
    en = bot.respond("Mi mama es amable.", lang="en")
    es = bot.respond("Mi mama es amable.", lang="es")
    assert en["lang"] == "en" and es["lang"] == "es"
    assert en["corrected"] == es["corrected"]
    assert en["feedback"] != es["feedback"]
    assert en["notes"] and es["notes"]
    assert bot.respond("Mi mamá es amable.", lang="es")["feedback"].startswith("¡Sin correcciones")


def test_invalid_lang_falls_back_to_default(bot):
    assert bot.respond("Mi mama es amable.", lang="fr")["lang"] == bot.feedback_lang


def test_meta_covers_every_category_in_both_languages():
    from chatbot import LANGS, meta
    m = meta()
    assert set(m["langs"]) == set(LANGS)
    for lang in LANGS:
        assert set(m["labels"][lang]) == set(m["tips"][lang])
        assert m["no_corrections"][lang]
    assert set(m["labels"]["en"]) == set(m["labels"]["es"])


def test_api_meta_and_lang():
    import app as app_module
    client = app_module.app.test_client()
    assert "labels" in client.get("/api/meta").get_json()
    r = client.post("/api/chat", json={"message": "Mi mama es amable.", "lang": "es"})
    assert r.get_json()["lang"] == "es" and r.get_json()["edits"]
    r = client.post("/api/chat", json={"message": "Mi mama es amable.", "lang": 5})
    assert r.status_code == 200


def test_vocab_suggestions_follow_topic_and_skip_used_words():
    import vocab
    v = vocab.suggest("Mi familia es grande y mi madre cocina.")
    assert v["theme"] == "family" and len(v["words"]) == 4
    assert all({"es", "en", "example"} <= set(w) for w in v["words"])
    used = vocab.suggest("Me gusta el pariente y el sobrino y la suegra y crecer")
    assert not {"el pariente", "el sobrino", "la suegra"} & {w["es"] for w in used["words"][:4]}
    assert vocab.suggest("hola")["theme"] in ("general", "mine")   # "mine" when data/my_words.csv exists


def test_vocab_in_chat_and_api():
    import app as app_module
    c = app_module.app.test_client()
    d = c.post("/api/chat", json={"message": "Me gusta viajar en vacaciones."}).get_json()
    assert d["vocab"]["theme"] == "travel" and d["vocab"]["words"]
    assert c.get("/api/vocab").get_json()["words"]
    assert c.get("/api/vocab?q=la comida").get_json()["theme"] == "food"


def test_english_word_in_sentence_is_translated(bot):
    r = bot.respond("Yo tengo un dog grande.")
    assert "perro" in r["corrected"] and "english_word" in {e["category"] for e in r["edits"]}
    assert "amigo" in bot.respond("Voy a la tienda con mi friend.")["corrected"]


def test_unfamiliar_word_prompt_and_define(bot):
    r = bot.respond("Mi blorf es muy bonito.")
    assert r["unknown"] == ["blorf"]
    d = bot.define(r["corrected"], "blorf", "the dog")
    assert d["found"] and d["spanish"] == "perro" and d["corrected"] == "Mi perro es muy bonito."
    assert not bot.define("Mi blorf.", "blorf", "qwertyzzz")["found"]
    assert bot.define("Un blorf.", "blorf", "to eat")["is_verb"]


def test_known_words_do_not_trigger_the_prompt(bot):
    assert bot.respond("Mi madre trabaja en una escuela.")["unknown"] == []


def test_api_define():
    import app as app_module
    c = app_module.app.test_client()
    d = c.post("/api/define", json={"sentence": "Mi blorf es grande.", "word": "blorf", "english": "cat"}).get_json()
    assert d["found"] and d["corrected"] == "Mi gato es grande."
    assert c.post("/api/define", json={"sentence": "x"}).status_code == 400


def test_offline_reply_responds_to_what_was_written(bot):
    r = lambda m: bot.respond(m)["reply"]
    assert "frase completa" in r("ehhh") and "frase completa" in r("hmm")
    assert "Hola" in r("hola") and "Hasta luego" in r("adiós") and "De nada" in r("gracias")
    assert "cansado" in r("Estoy muy cansado.")
    assert "familia" in r("Mi familia es grande.")
    assert "gracias" in r("Hola, ¿cómo estás?").lower()
    # the fallback echoes the learner's own words instead of a canned question
    assert "parque" in r("Quiero caminar por el parque central.")
    assert r("Quiero caminar por el parque central.") != r("ehhh")


def test_every_offline_reply_has_an_english_translation(bot):
    for m in ["ehhh", "hola", "gracias", "adiós", "Estoy muy cansado.", "Mi familia es grande.",
              "Ayer fui al parque.", "¿Cómo te llamas?", "Quiero caminar por el parque central."]:
        r = bot.respond(m)
        assert r["reply"] and r["reply_en"] and r["reply_en"] != r["reply"], m
    assert "tired" in bot.respond("Estoy muy cansado.")["reply_en"]


def test_api_returns_reply_en():
    import app as app_module
    d = app_module.app.test_client().post("/api/chat", json={"message": "Mi familia es grande."}).get_json()
    assert d["reply_en"].startswith("How nice")


def test_filler_does_not_trigger_unfamiliar_word_prompt(bot):
    for m in ["ehhh", "hmm", "jajaja", "holaaa"]:
        assert bot.respond(m)["unknown"] == [], m
    assert bot.respond("Mi blorf es grande.")["unknown"] == ["blorf"]
