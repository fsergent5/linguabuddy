"""
replies.py -- offline (no API key) chatbot replies that respond to what the learner wrote.

Every reply is a (spanish, english) pair: the English translation is shown under the
Spanish so the chatbot works as a learning tool.

Rules, first match wins:
  1. filler / gibberish ("ehhh", "hmm", "asdf")  -> ask for a full sentence
  2. greeting, goodbye, thanks, "I don't know"   -> matching social reply
  2b. a topic from data/custom_topics.json         -> the learner's own reply
  3. the learner asked the bot a question        -> short answer, then a question back
  4. "estoy / me siento + adjective"             -> echo the feeling and ask why
  5. a recognised topic (family, food, travel...) -> topic question
  6. anything else                                -> echo the corrected sentence and ask for more

LLM mode (ANTHROPIC_API_KEY) replaces all of this with model-written replies.
"""

import re
import unicodedata

import custom_topics
import questions

FILLER = re.compile(r"^(e+h+m*|h+m+|u+m+|a+h+|o+h+|a+y+|j+a+[ja]*|j+e+[je]*|l+o+l+|o+k+|n+o+|s+i+|x+d+)$")
FEELING = re.compile(r"\b(?:estoy|estás|esta|está|me siento|se siente|nos sentimos|estamos)\s+((?:muy|un poco|tan|bastante)\s+)?([a-záéíóúñ]{4,})")
QUESTION_WORDS = ("qué", "que", "cómo", "como", "dónde", "donde", "cuándo", "cuando", "por qué", "quién", "quien", "cuál", "cual")

TOPICS = [
    (("famil", "mamá", "papá", "hermano", "hermana", "madre", "padre", "abuel", "hijo", "hija", "esposo", "esposa", "novio", "novia"),
     "¡Qué bien! Cuéntame más sobre tu familia. ¿Qué hacen juntos los fines de semana?",
     "How nice! Tell me more about your family. What do you do together on weekends?"),
    (("comida", "comer", "cocin", "restaurante", "cena", "desayuno", "almuerzo", "pizza", "pollo", "taco"),
     "¡Qué rico! ¿Cuál es tu comida favorita y quién la prepara?",
     "Yum! What is your favorite food and who makes it?"),
    (("viaj", "vacacion", "playa", "avión", "aeropuerto", "hotel", "turista"),
     "¡Qué interesante! ¿A dónde te gustaría viajar el próximo año y por qué?",
     "How interesting! Where would you like to travel next year, and why?"),
    (("trabaj", "oficina", "jefe", "empleo", "compañero de trabajo"),
     "Entiendo. ¿Qué es lo que más te gusta de tu trabajo?",
     "I see. What do you like most about your job?"),
    (("universidad", "clase", "estudi", "tarea", "examen", "escuela", "profesor"),
     "¡Muy bien! ¿Qué materia te gusta más y por qué?",
     "Very good! Which subject do you like most, and why?"),
    (("perro", "gato", "mascota", "animal", "pájaro", "caballo"),
     "¡Me encantan los animales! ¿Cómo se llama tu mascota y cómo es?",
     "I love animals! What is your pet's name and what is it like?"),
    (("música", "canción", "película", "libro", "serie", "videojuego", "deporte", "fútbol", "bailar", "cantar"),
     "¡Qué buen gusto! ¿Qué te gustaría recomendarme?",
     "Great taste! What would you recommend to me?"),
    (("casa", "apartamento", "cuarto", "vecino", "barrio", "vivo en", "vivir"),
     "¡Qué bien! ¿Cómo es tu casa o tu barrio? ¿Qué es lo que más te gusta?",
     "Nice! What is your home or neighborhood like? What do you like most about it?"),
    (("clima", "lluvia", "llueve", "sol", "frío", "calor", "nieve", "tormenta"),
     "El clima cambia mucho. ¿Qué tiempo hace hoy donde vives y qué te gusta hacer cuando hace ese clima?",
     "The weather changes a lot. What is the weather like today where you live, and what do you like to do in that weather?"),
    (("médico", "doctor", "enfermo", "enferma", "hospital", "dolor", "gripe", "salud"),
     "Espero que te mejores pronto. ¿Qué haces normalmente para cuidar tu salud?",
     "I hope you feel better soon. What do you usually do to take care of your health?"),
    (("dinero", "tienda", "comprar", "ropa", "mercado", "precio"),
     "¿Te gusta ir de compras? ¿Qué compraste o qué quieres comprar?",
     "Do you like shopping? What did you buy, or what do you want to buy?"),
]

FALLBACKS = [
    ("Entiendo: «{s}». ¿Puedes contarme un poco más? Por ejemplo, ¿cuándo, dónde o con quién?",
     "I see: “{s}”. Can you tell me a little more? For example, when, where or with whom?"),
    ("Dices «{s}». ¿Qué pasó después? Intenta escribir dos frases.",
     "You say “{s}”. What happened next? Try to write two sentences."),
    ("«{s}»… Interesante. ¿Por qué piensas eso? Cuéntame más.",
     "“{s}”… Interesting. Why do you think that? Tell me more."),
]

NOT_UNDERSTOOD = (
    "No te entendí bien. ¿Puedes escribir una frase completa en español? "
    "Por ejemplo: «Hoy me siento…» o «Me gusta…». Si no sabes una palabra, escríbela en inglés.",
    "I didn't quite understand. Can you write a full sentence in Spanish? "
    "For example: “Hoy me siento…” (Today I feel…) or “Me gusta…” (I like…). "
    "If you don't know a word, write it in English.",
)


def _plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


def _words(text: str):
    return re.findall(r"[a-záéíóúüñ]+", text.lower())


def _snippet(text: str, n: int = 70) -> str:
    text = text.strip().rstrip(".!?…¡¿ ")
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


def offline_reply(message: str, corrected: str = None, known_words=None, gloss=None):
    """Return (spanish_reply, english_reply).

    `corrected` is the corrected message; `known_words(word) -> bool` says if a word is
    Spanish; `gloss(spanish_word) -> english or None` is used to translate feelings.
    """
    corrected = (corrected or message).strip()
    low = corrected.lower()
    words = _words(message)
    plain_words = [_plain(w) for w in words]
    joined = " ".join(plain_words)

    # 0. word questions: "what does X mean?" / "how do you say X?" (English or Spanish)
    asked = questions.answer(message)
    if asked:
        return asked

    # 0b. the whole message is English
    if questions.is_english(message):
        return questions.ENGLISH_MESSAGE

    # 1. filler or gibberish
    real = [w for w in words if len(w) >= 2 and not FILLER.match(_plain(w))]
    recognised = [w for w in _words(corrected) if known_words and known_words(w)]
    if not words or not real or (known_words and not recognised and len(words) <= 2):
        return NOT_UNDERSTOOD

    # 2. social replies
    if re.search(r"como estas|que tal|como te va", joined):
        hello = re.search(r"\b(hola|buenos dias|buenas tardes|buenas noches|buenas)\b", joined)
        return (("¡Hola! " if hello else "") + "¡Muy bien, gracias por preguntar! ¿Y tú, cómo estás hoy? ¿Qué hiciste?",
                ("Hi! " if hello else "") + "Very well, thanks for asking! And you, how are you today? What did you do?")
    if re.search(r"\b(hola|buenos dias|buenas tardes|buenas noches|buenas|hey|saludos)\b", joined) and len(words) <= 4:
        return ("¡Hola! Me alegra practicar contigo. ¿Cómo estás hoy y qué quieres practicar?",
                "Hi! I'm glad to practice with you. How are you today and what do you want to practice?")
    if re.search(r"\b(adios|chao|chau|hasta luego|hasta manana|nos vemos)\b", joined):
        return ("¡Hasta luego! Fue un placer practicar contigo. ¡Sigue así!",
                "See you later! It was a pleasure practicing with you. Keep it up!")
    if re.search(r"\b(gracias|muchas gracias)\b", joined):
        return ("¡De nada! ¿Quieres seguir practicando? Cuéntame algo más.",
                "You're welcome! Do you want to keep practicing? Tell me something else.")
    if re.search(r"\bno (se|entiendo|comprendo)\b|\bayuda\b", joined) and len(words) <= 6:
        return ("No hay problema. Si no sabes una palabra, escríbela en inglés y te digo cómo se escribe en español. "
                "¿De qué te gustaría hablar: tu familia, la comida, un viaje…?",
                "No problem. If you don't know a word, write it in English and I'll tell you how to spell it in Spanish. "
                "What would you like to talk about: your family, food, a trip…?")

    # 2b. a topic the learner added in data/custom_topics.json
    custom = custom_topics.reply_for(message)
    if custom:
        return custom[0], custom[1]

    # 3. the learner asked the bot something
    if "?" in message or "¿" in message:
        if re.search(r"como te llamas|cual es tu nombre|quien eres", joined):
            return ("Me llamo LinguaBuddy y soy tu compañero para practicar español. ¿Y tú, cómo te llamas?",
                    "My name is LinguaBuddy and I'm your partner for practicing Spanish. And you, what's your name?")
        if re.search(r"que significa|como se dice|como se escribe", joined):
            return ("Escribe la palabra en inglés en el recuadro que aparece debajo de tu mensaje "
                    "y te digo cómo se escribe en español. ¿Qué palabra buscas?",
                    "Type the word in English in the box that appears under your message and I'll tell you "
                    "how to spell it in Spanish. Which word are you looking for?")
        return ("¡Buena pregunta! Prefiero escucharte a ti para que practiques. Cuéntame: ¿qué hiciste hoy?",
                "Good question! I'd rather listen to you so you can practice. Tell me: what did you do today?")

    # 3b. talking about the past
    if re.search(r"\b(ayer|anoche|anteayer|la semana pasada|el fin de semana pasado|el ano pasado)\b", joined):
        return ("Gracias por contarme. ¿Con quién estabas y qué fue lo mejor de ese momento?",
                "Thanks for telling me. Who were you with and what was the best part?")

    # 4. feelings
    m = FEELING.search(low)
    if m and not any(k in low for k in ("cocin", "viaj")):
        feeling = ((m.group(1) or "") + m.group(2)).strip()
        en = gloss(m.group(2)) if gloss else None
        en_feeling = ((m.group(1) or "").strip() and ("very " if "muy" in (m.group(1) or "") else "")) + (en or f"“{m.group(2)}”")
        return (f"Entiendo, estás {feeling}. ¿Por qué te sientes así? ¿Qué pasó hoy?",
                f"I see, you are {en_feeling}. Why do you feel that way? What happened today?")

    # 5. topics
    plain_low = _plain(low)
    for keys, es, en in TOPICS:
        if any(_plain(k) in plain_low for k in keys):
            return es, en

    # 6a. a single word the bot knows: say what it means and ask for a sentence
    if gloss and 1 <= len(words) <= 2:
        meaning = gloss(corrected.strip(" .!?¿¡"))
        if meaning:
            w = corrected.strip(" .!?¿¡")
            return (f"«{w}» significa «{meaning}». ¡Buena palabra! Ahora escribe una frase completa con «{w}».",
                    f"“{w}” means “{meaning}”. Good word! Now write a full sentence using “{w}”.")

    # 6. echo
    es, en = FALLBACKS[sum(map(ord, message)) % len(FALLBACKS)]
    return es.format(s=_snippet(corrected)), en.format(s=_snippet(corrected))
