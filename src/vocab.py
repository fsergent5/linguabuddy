"""
vocab.py -- a small intermediate-level (roughly A2-B1) Spanish vocabulary for the chatbot.

Each theme has trigger words (basic words a learner is likely to type) and a few
intermediate words that go with that topic. After every message the chatbot suggests
words from the theme the learner seems to be talking about, so practice moves beyond
beginner vocabulary. With no recognisable topic it falls back to useful linking words.

The list is hand-written (about 100 words), not mined from the corpus.
"""

import datetime
import unicodedata

import custom_topics
import userwords

# (spanish, english, example sentence)
THEMES = {
    "family": {
        "label": {"en": "Family", "es": "Familia"},
        "triggers": "familia madre padre mama papa padres hermano hermana abuelo abuela hijo hija tio tia primo prima",
        "words": [
            ("el pariente", "relative", "Todos mis parientes viven en la misma ciudad."),
            ("el sobrino", "nephew", "Mi sobrino empieza la escuela este año."),
            ("la suegra", "mother-in-law", "Mi suegra cocina muy bien."),
            ("el cuñado", "brother-in-law", "Mi cuñado trabaja en un banco."),
            ("crecer", "to grow up / to grow", "Crecí en un pueblo pequeño."),
            ("la infancia", "childhood", "Tengo buenos recuerdos de mi infancia."),
            ("cuidar", "to take care of", "Mi hermana cuida a nuestros abuelos."),
            ("parecerse a", "to look like", "Me parezco mucho a mi padre."),
        ],
    },
    "food": {
        "label": {"en": "Food", "es": "Comida"},
        "triggers": "comida comer cocinar restaurante desayuno cena almuerzo pizza pollo pan cafe cerveza hambre delicioso",
        "words": [
            ("la receta", "recipe", "Esta receta es de mi abuela."),
            ("probar", "to taste / to try", "¿Quieres probar la sopa?"),
            ("picante", "spicy", "No me gusta la comida muy picante."),
            ("hornear", "to bake", "Voy a hornear un pastel mañana."),
            ("sabroso", "tasty", "El pollo estaba muy sabroso."),
            ("la merienda", "snack", "De merienda comemos fruta."),
            ("el ingrediente", "ingredient", "¿Qué ingredientes lleva la paella?"),
            ("pedir", "to order / to ask for", "Voy a pedir el pescado."),
        ],
    },
    "travel": {
        "label": {"en": "Travel", "es": "Viajes"},
        "triggers": "viaje viajar vacaciones avion aeropuerto hotel playa turista pais visitar",
        "words": [
            ("el equipaje", "luggage", "Perdieron mi equipaje en el aeropuerto."),
            ("el boleto", "ticket", "Compré el boleto por internet."),
            ("la aduana", "customs", "Pasamos la aduana sin problemas."),
            ("alojarse", "to stay (at a hotel)", "Nos alojamos en un hotel cerca del mar."),
            ("recorrer", "to tour / to travel around", "Quiero recorrer toda España."),
            ("el destino", "destination", "Mi destino favorito es México."),
            ("el recuerdo", "souvenir / memory", "Compré un recuerdo para mi madre."),
            ("aprovechar", "to make the most of", "Hay que aprovechar las vacaciones."),
        ],
    },
    "work_school": {
        "label": {"en": "Work and school", "es": "Trabajo y estudios"},
        "triggers": "trabajo trabajar escuela universidad clase estudiar profesor tarea examen jefe oficina empleo",
        "words": [
            ("la entrevista", "interview", "Mañana tengo una entrevista de trabajo."),
            ("el horario", "schedule", "Mi horario es muy flexible."),
            ("aprobar", "to pass (an exam)", "Estudié mucho para aprobar el examen."),
            ("suspender", "to fail (Spain)", "No quiero suspender la clase."),
            ("el sueldo", "salary", "Quiero un trabajo con buen sueldo."),
            ("la reunión", "meeting", "La reunión empieza a las diez."),
            ("esforzarse", "to make an effort", "Me esfuerzo mucho en clase."),
            ("la matrícula", "enrollment / tuition", "La matrícula cuesta mucho."),
        ],
    },
    "health": {
        "label": {"en": "Health", "es": "Salud"},
        "triggers": "salud medico doctor enfermo enferma hospital dolor gripe ejercicio",
        "words": [
            ("el resfriado", "cold", "Tengo un resfriado y me duele la garganta."),
            ("el dolor", "pain", "Siento un dolor de cabeza."),
            ("recuperarse", "to recover", "Me recuperé en una semana."),
            ("la cita", "appointment", "Tengo una cita con el médico."),
            ("la fiebre", "fever", "El niño tiene fiebre."),
            ("descansar", "to rest", "El doctor me dijo que descansara."),
            ("mejorar", "to get better / to improve", "Espero mejorar pronto."),
            ("la herida", "wound / injury", "La herida ya está curada."),
        ],
    },
    "home": {
        "label": {"en": "Home and neighborhood", "es": "Casa y barrio"},
        "triggers": "casa apartamento vivir cuarto cocina vecino barrio",
        "words": [
            ("el barrio", "neighborhood", "Vivo en un barrio tranquilo."),
            ("alquilar", "to rent", "Quiero alquilar un apartamento."),
            ("el alquiler", "rent (payment)", "El alquiler sube cada año."),
            ("mudarse", "to move (house)", "Nos mudamos a otra ciudad."),
            ("el vecino", "neighbor", "Mi vecino toca la guitarra."),
            ("amueblado", "furnished", "El piso está amueblado."),
            ("la mudanza", "the move", "La mudanza fue muy cansada."),
            ("el piso", "apartment (Spain) / floor", "Mi piso está en el tercer piso."),
        ],
    },
    "feelings": {
        "label": {"en": "Feelings", "es": "Sentimientos"},
        "triggers": "feliz triste contento enojado nervioso sentir siento emocionado miedo amor",
        "words": [
            ("alegrarse", "to be glad", "Me alegro de verte."),
            ("preocuparse", "to worry", "No te preocupes por el examen."),
            ("orgulloso", "proud", "Estoy orgulloso de mi hermano."),
            ("avergonzado", "embarrassed", "Me sentí avergonzado."),
            ("asustado", "scared", "Estaba asustada por la tormenta."),
            ("agradecido", "grateful", "Estoy muy agradecido por tu ayuda."),
            ("extrañar", "to miss (someone)", "Extraño a mi familia."),
            ("estresado", "stressed", "Estoy estresado por los exámenes."),
        ],
    },
    "shopping": {
        "label": {"en": "Shopping and money", "es": "Compras y dinero"},
        "triggers": "tienda comprar dinero ropa mercado precio centro supermercado",
        "words": [
            ("la oferta", "sale / deal", "Hay una oferta en zapatos."),
            ("gastar", "to spend", "Gasté demasiado dinero ayer."),
            ("ahorrar", "to save (money)", "Quiero ahorrar para un viaje."),
            ("el recibo", "receipt", "Guarda el recibo por si acaso."),
            ("devolver", "to return (an item)", "Quiero devolver esta camisa."),
            ("regatear", "to haggle", "En el mercado se puede regatear."),
            ("probarse", "to try on", "¿Puedo probarme estos pantalones?"),
            ("el centro comercial", "mall", "Fuimos al centro comercial."),
        ],
    },
    "weather": {
        "label": {"en": "Weather and nature", "es": "Clima y naturaleza"},
        "triggers": "clima lluvia llueve sol frio calor nieve tiempo tormenta montana",
        "words": [
            ("el paisaje", "landscape", "El paisaje de la montaña es precioso."),
            ("la tormenta", "storm", "Hubo una tormenta anoche."),
            ("soleado", "sunny", "Hoy está soleado."),
            ("nublado", "cloudy", "El cielo está nublado."),
            ("húmedo", "humid / damp", "El clima es muy húmedo en la costa."),
            ("el bosque", "forest", "Caminamos por el bosque."),
            ("el pronóstico", "forecast", "Según el pronóstico, mañana lloverá."),
            ("la sequía", "drought", "La sequía afecta a los agricultores."),
        ],
    },
    "technology": {
        "label": {"en": "Technology", "es": "Tecnología"},
        "triggers": "computadora telefono celular internet correo videojuego redes ordenador",
        "words": [
            ("descargar", "to download", "Descargué una aplicación nueva."),
            ("la contraseña", "password", "Olvidé mi contraseña."),
            ("el enlace", "link", "Te mando el enlace por correo."),
            ("la pantalla", "screen", "La pantalla del móvil está rota."),
            ("cargar", "to charge", "Necesito cargar el celular."),
            ("las redes sociales", "social media", "Uso las redes sociales todos los días."),
            ("la aplicación", "app", "Esta aplicación es muy útil."),
            ("navegar", "to browse / to sail", "Me gusta navegar por internet."),
        ],
    },
    "free_time": {
        "label": {"en": "Free time", "es": "Tiempo libre"},
        "triggers": "musica pelicula jugar deporte futbol leer bailar cantar pasatiempo",
        "words": [
            ("el pasatiempo", "hobby", "Mi pasatiempo favorito es leer."),
            ("soler", "to usually do", "Suelo correr por las mañanas."),
            ("quedar con", "to meet up with", "Quedé con mis amigos para cenar."),
            ("el partido", "match / game", "Vimos el partido en casa."),
            ("aburrirse", "to get bored", "Me aburro cuando llueve."),
            ("disfrutar", "to enjoy", "Disfruto mucho de la música."),
            ("apuntarse", "to sign up", "Me apunté a clases de baile."),
            ("la afición", "interest / fans", "Mi afición es la fotografía."),
        ],
    },
}

GENERAL = {
    "label": {"en": "Useful linking words", "es": "Palabras de enlace"},
    "words": [
        ("sin embargo", "however", "Quería ir; sin embargo, estaba cansado."),
        ("por eso", "that's why", "Llovía, por eso nos quedamos en casa."),
        ("a pesar de", "despite", "A pesar de la lluvia, salimos."),
        ("en cambio", "on the other hand", "Yo soy callado; mi hermano, en cambio, habla mucho."),
        ("además", "besides / also", "Además, me gusta mucho la comida."),
        ("mientras", "while", "Leo mientras desayuno."),
        ("aunque", "although", "Voy a la playa aunque haga frío."),
        ("de repente", "suddenly", "De repente, empezó a llover."),
    ],
}


def _plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


def _tokens(text: str) -> set:
    cleaned = "".join(c if c.isalpha() else " " for c in _plain(text))
    return set(cleaned.split())


_TRIGGERS = {name: set(t["triggers"].split()) for name, t in THEMES.items()}


def detect_theme(message: str):
    """Theme whose trigger words appear most in the message, or None."""
    toks = _tokens(message)
    scores = {name: len(toks & trig) for name, trig in _TRIGGERS.items()}
    best = max(scores, key=lambda n: (scores[n], -list(THEMES).index(n)))
    return best if scores[best] else None


def suggest(message: str = "", n: int = 4, today=None) -> dict:
    """Up to n words for the message's topic, skipping words already used.

    Which words are shown rotates with the message text, so repeating a topic
    shows new words. Returns {"theme", "label", "words": [{es, en, example}]}.
    """
    own = custom_topics.match(message)
    own_words = [(w["es"], w.get("en", ""), w.get("example", "")) for w in (own or {}).get("words", [])
                 if isinstance(w, dict) and w.get("es")]
    if own_words:
        name = own.get("name") or {}
        theme, block = "custom", {"label": {"en": name.get("en", "My topic"), "es": name.get("es", name.get("en", "Mi tema"))},
                                  "words": own_words}
    else:
        theme = detect_theme(message)
        block = THEMES[theme] if theme else GENERAL
        mine = userwords.load()
        plain_msg = _plain(message)
        named = [t for k, t in mine["themes"].items() if k and k in plain_msg]
        if named or (theme is None and mine["rows"]):      # your own words
            rows = named[0]["rows"] if named else mine["rows"]
            label = named[0]["name"] if named else None
            theme = "mine"
            block = {"label": {"en": label or "My words", "es": label or "Mis palabras"},
                     "words": [(r["es"], r["en"], r["example"]) for r in rows]}
    used = _tokens(message)
    pool = [w for w in block["words"] if not set(_plain(w[0]).split()) <= used]
    if theme in (None, "mine") and not message.strip():
        seed = (today or datetime.date.today()).toordinal()   # word set of the day
    else:
        seed = sum(map(ord, message))
    start = seed % len(pool) if pool else 0
    pool = pool[start:] + pool[:start]
    return {"theme": theme or "general", "label": block["label"],
            "words": [{"es": es, "en": en, "example": ex} for es, en, ex in pool[:n]]}
