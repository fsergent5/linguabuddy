"""
replies.py -- offline (no API key) chatbot replies that respond to what the learner wrote.

Rules, first match wins:
  1. filler / gibberish ("ehhh", "hmm", "asdf")  -> ask for a full sentence
  2. greeting, goodbye, thanks, "I don't know"   -> matching social reply
  3. the learner asked the bot a question        -> short answer, then a question back
  4. "estoy / me siento + adjective"             -> echo the feeling and ask why
  5. a recognised topic (family, food, travel...) -> topic question
  6. anything else                                -> echo the corrected sentence and ask for more

LLM mode (ANTHROPIC_API_KEY) replaces all of this with model-written replies.
"""

import re
import unicodedata

FILLER = re.compile(r"^(e+h+m*|h+m+|u+m+|a+h+|o+h+|a+y+|j+a+[ja]*|j+e+[je]*|l+o+l+|o+k+|n+o+|s+i+|x+d+)$")
FEELING = re.compile(r"\b(?:estoy|estás|esta|está|me siento|se siente|nos sentimos|estamos)\s+((?:muy|un poco|tan|bastante)\s+)?([a-záéíóúñ]{4,})")
QUESTION_WORDS = ("qué", "que", "cómo", "como", "dónde", "donde", "cuándo", "cuando", "por qué", "quién", "quien", "cuál", "cual")

TOPICS = [
    (("famil", "mamá", "papá", "hermano", "hermana", "madre", "padre", "abuel", "hijo", "hija", "esposo", "esposa", "novio", "novia"),
     "¡Qué bien! Cuéntame más sobre tu familia. ¿Qué hacen juntos los fines de semana?"),
    (("comida", "comer", "cocin", "restaurante", "cena", "desayuno", "almuerzo", "pizza", "pollo", "taco"),
     "¡Qué rico! ¿Cuál es tu comida favorita y quién la prepara?"),
    (("viaj", "vacacion", "playa", "avión", "aeropuerto", "hotel", "turista"),
     "¡Qué interesante! ¿A dónde te gustaría viajar el próximo año y por qué?"),
    (("trabaj", "oficina", "jefe", "empleo", "compañero de trabajo"),
     "Entiendo. ¿Qué es lo que más te gusta de tu trabajo?"),
    (("universidad", "clase", "estudi", "tarea", "examen", "escuela", "profesor"),
     "¡Muy bien! ¿Qué materia te gusta más y por qué?"),
    (("perro", "gato", "mascota", "animal", "pájaro", "caballo"),
     "¡Me encantan los animales! ¿Cómo se llama tu mascota y cómo es?"),
    (("música", "canción", "película", "libro", "serie", "videojuego", "deporte", "fútbol", "bailar", "cantar"),
     "¡Qué buen gusto! ¿Qué te gustaría recomendarme?"),
    (("casa", "apartamento", "cuarto", "vecino", "barrio", "vivo en", "vivir"),
     "¡Qué bien! ¿Cómo es tu casa o tu barrio? ¿Qué es lo que más te gusta?"),
    (("clima", "lluvia", "llueve", "sol", "frío", "calor", "nieve", "tormenta"),
     "El clima cambia mucho. ¿Qué tiempo hace hoy donde vives y qué te gusta hacer cuando hace ese clima?"),
    (("médico", "doctor", "enfermo", "enferma", "hospital", "dolor", "gripe", "salud"),
     "Espero que te mejores pronto. ¿Qué haces normalmente para cuidar tu salud?"),
    (("dinero", "tienda", "comprar", "ropa", "mercado", "precio"),
     "¿Te gusta ir de compras? ¿Qué compraste o qué quieres comprar?"),
]

FALLBACKS = [
    "Entiendo: «{s}». ¿Puedes contarme un poco más? Por ejemplo, ¿cuándo, dónde o con quién?",
    "Dices «{s}». ¿Qué pasó después? Intenta escribir dos frases.",
    "«{s}»… Interesante. ¿Por qué piensas eso? Cuéntame más.",
]


def _plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


def _words(text: str):
    return re.findall(r"[a-záéíóúüñ]+", text.lower())


def plain_low_all(plain_words):
    return " ".join(plain_words)


def _snippet(text: str, n: int = 70) -> str:
    text = text.strip().rstrip(".!?…¡¿ ")
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


def offline_reply(message: str, corrected: str = None, known_words=None) -> str:
    """`corrected` is the corrected message; `known_words(word) -> bool` says if a word is Spanish."""
    corrected = (corrected or message).strip()
    low = corrected.lower()
    words = _words(message)
    plain_words = [_plain(w) for w in words]

    # 1. filler or gibberish
    real = [w for w in words if len(w) >= 2 and not FILLER.match(_plain(w))]
    recognised = [w for w in _words(corrected) if known_words and known_words(w)]
    if not words or not real or (known_words and not recognised and len(words) <= 2):
        return ("No te entendí bien. ¿Puedes escribir una frase completa en español? "
                "Por ejemplo: «Hoy me siento…» o «Me gusta…». Si no sabes una palabra, escríbela en inglés.")

    # 2. social replies
    joined = " ".join(plain_words)
    if re.search(r"como estas|que tal|como te va", joined):
        hello = "¡Hola! " if re.search(r"\b(hola|buenos dias|buenas tardes|buenas noches|buenas)\b", joined) else ""
        return hello + "¡Muy bien, gracias por preguntar! ¿Y tú, cómo estás hoy? ¿Qué hiciste?"
    if re.search(r"\b(hola|buenos dias|buenas tardes|buenas noches|buenas|hey|saludos)\b", " ".join(plain_words)) and len(words) <= 4:
        return "¡Hola! Me alegra practicar contigo. ¿Cómo estás hoy y qué quieres practicar?"
    if re.search(r"\b(adios|chao|chau|hasta luego|hasta manana|nos vemos)\b", " ".join(plain_words)):
        return "¡Hasta luego! Fue un placer practicar contigo. ¡Sigue así!"
    if re.search(r"\b(gracias|muchas gracias)\b", " ".join(plain_words)):
        return "¡De nada! ¿Quieres seguir practicando? Cuéntame algo más."
    if re.search(r"\bno (se|entiendo|comprendo)\b|\bayuda\b", " ".join(plain_words)) and len(words) <= 6:
        return ("No hay problema. Si no sabes una palabra, escríbela en inglés y te digo cómo se escribe en español. "
                "¿De qué te gustaría hablar: tu familia, la comida, un viaje…?")

    # 3. the learner asked the bot something
    if "?" in message or "¿" in message:
        plain = " ".join(plain_words)
        if re.search(r"como estas|que tal|como te va", plain):
            return "¡Muy bien, gracias por preguntar! ¿Y tú, cómo estás hoy? ¿Qué hiciste?"
        if re.search(r"como te llamas|cual es tu nombre|quien eres", plain):
            return "Me llamo LinguaBuddy y soy tu compañero para practicar español. ¿Y tú, cómo te llamas?"
        if re.search(r"que significa|como se dice|como se escribe", plain):
            return ("Escribe la palabra en inglés en el recuadro que aparece debajo de tu mensaje "
                    "y te digo cómo se escribe en español. ¿Qué palabra buscas?")
        return "¡Buena pregunta! Prefiero escucharte a ti para que practiques. Cuéntame: ¿qué hiciste hoy?"

    # 3b. talking about the past
    if re.search(r"\b(ayer|anoche|anteayer|la semana pasada|el fin de semana pasado|el ano pasado)\b", plain_low_all(plain_words)):
        return "Gracias por contarme. ¿Con quién estabas y qué fue lo mejor de ese momento?"

    # 4. feelings
    m = FEELING.search(low)
    if m and not any(k in low for k in ("cocin", "viaj")):
        feeling = ((m.group(1) or "") + m.group(2)).strip()
        return f"Entiendo, estás {feeling}. ¿Por qué te sientes así? ¿Qué pasó hoy?"

    # 5. topics
    plain_low = _plain(low)
    for keys, reply in TOPICS:
        if any(_plain(k) in plain_low for k in keys):
            return reply

    # 6. echo
    return FALLBACKS[sum(map(ord, message)) % len(FALLBACKS)].format(s=_snippet(corrected))
