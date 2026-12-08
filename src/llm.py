"""
llm.py

Thin wrapper around the Anthropic API used for (a) the zero-shot correction
baseline and (b) the conversational layer of the chatbot.

Set ANTHROPIC_API_KEY in your environment to enable it. Choose a model with
LINGUABUDDY_MODEL (default: claude-haiku-5-5, the cheapest current model; swap in
claude-sonnet-5-5 for higher quality).

Nothing in this module runs at import time, and every function degrades
gracefully (returns None) when no key / SDK is available so the rest of the
project still works offline.
"""

import json
import os
import re

DEFAULT_MODEL = os.environ.get("LINGUABUDDY_MODEL", "claude-haiku-5-5")

CORRECT_SYSTEM = (
    "You are a careful Spanish grammar corrector for language learners. "
    "Fix ONLY errors of grammar, spelling, accents, agreement, ser/estar, prepositions, "
    "and punctuation. Do not rephrase or improve style, and keep the learner's meaning "
    "and vocabulary. If the sentence is already correct, return it unchanged. "
    "Reply with the corrected sentence only, no quotes and no explanation."
)

CHAT_SYSTEM = (
    "You are LinguaBuddy, a friendly Spanish conversation partner for learners. "
    "You are given the learner's last message and a list of grammar edits already "
    "detected by a separate correction model. Respond with a JSON object with three "
    "string fields:\n"
    '  "reply": a short, natural reply in simple Spanish (1-3 sentences) that continues '
    "the conversation and ends with a question;\n"
    '  "reply_en": a natural English translation of "reply" (learners read it to check '
    "their understanding);\n"
    '  "feedback": a warm, concise explanation (in {feedback_lang}) of the detected '
    "edits, one or two sentences each, naming the rule (e.g. accents, personal 'a', "
    "ser vs estar, agreement). If no edits were detected, praise the message briefly.\n"
    "Only explain the edits you are given; do not invent others. Output JSON only."
)


def get_client():
    """Return an Anthropic client, or None if no key / SDK is available."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    return anthropic.Anthropic()


def _text_of(response) -> str:
    return "".join(getattr(b, "text", "") for b in response.content).strip()


def llm_correct(client, sentence: str, model: str = DEFAULT_MODEL) -> str:
    """Zero-shot correction of one sentence."""
    resp = client.messages.create(
        model=model, max_tokens=300, temperature=0,
        system=CORRECT_SYSTEM,
        messages=[{"role": "user", "content": sentence}],
    )
    out = _text_of(resp).strip().strip('"')
    return out or sentence


def parse_chat_json(text: str):
    """Extract {"reply","reply_en","feedback"} from a model response; None if it cannot be parsed."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or "reply" not in data:
        return None
    return {"reply": str(data["reply"]), "reply_en": str(data.get("reply_en", "")),
            "feedback": str(data.get("feedback", ""))}


def llm_chat(client, history, user_message, edit_descriptions, feedback_lang="English",
             model: str = DEFAULT_MODEL, goals=None):
    """Return {"reply","reply_en","feedback"} or None on any failure."""
    msgs = []
    for turn in history[-6:]:
        msgs.append({"role": "user", "content": turn["user"]})
        msgs.append({"role": "assistant", "content": turn["reply"]})
    edits_txt = "\n".join(f"- {d}" for d in edit_descriptions) or "(none)"
    msgs.append({"role": "user",
                 "content": f"Learner message: {user_message}\n\nDetected edits:\n{edits_txt}"})
    try:
        resp = client.messages.create(
            model=model, max_tokens=500, temperature=0.7,
            system=CHAT_SYSTEM.format(feedback_lang=feedback_lang) + (
                "\nThe learner wants to practice: " + " ".join(goals) +
                " Steer the conversation toward these goals when it fits." if goals else ""),
            messages=msgs,
        )
    except Exception:
        return None
    return parse_chat_json(_text_of(resp))
