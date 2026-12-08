"""Tests for the LLM wrapper that need no API key (a fake client is used)."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import llm  # noqa: E402


class FakeClient:
    def __init__(self, text):
        self._text = text
        self.messages = SimpleNamespace(create=self._create)
        self.calls = []

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(content=[SimpleNamespace(text=self._text)])


def test_parse_chat_json_handles_extra_text():
    out = llm.parse_chat_json('Claro: {"reply": "¡Hola!", "reply_en": "Hi!", "feedback": "Bien."} gracias')
    assert out == {"reply": "¡Hola!", "reply_en": "Hi!", "feedback": "Bien."}
    assert llm.parse_chat_json('{"reply": "Hola"}')["reply_en"] == ""


def test_parse_chat_json_rejects_garbage():
    assert llm.parse_chat_json("no json here") is None
    assert llm.parse_chat_json('{"feedback": "x"}') is None


def test_llm_correct_uses_system_prompt_and_strips_quotes():
    c = FakeClient('"Mi mamá es amable."')
    assert llm.llm_correct(c, "Mi mama es amable.") == "Mi mamá es amable."
    assert "grammar corrector" in c.calls[0]["system"]


def test_llm_chat_includes_detected_edits_and_history():
    c = FakeClient('{"reply": "¿Y tu papá?", "feedback": "Accent on mamá."}')
    out = llm.llm_chat(c, [{"user": "Hola", "reply": "¡Hola!"}], "Mi mama es amable.", ['"mama" needs an accent'])
    assert out["reply"] == "¿Y tu papá?"
    sent = c.calls[0]["messages"]
    assert sent[0]["content"] == "Hola" and "mama" in sent[-1]["content"]


def test_llm_chat_returns_none_on_api_error():
    class Boom:
        messages = SimpleNamespace(create=lambda **kw: (_ for _ in ()).throw(RuntimeError("down")))
    assert llm.llm_chat(Boom(), [], "Hola", []) is None


def test_get_client_none_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert llm.get_client() is None
