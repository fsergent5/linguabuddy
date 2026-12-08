"""
bilingual.py -- a small hand-written English -> Spanish word list (about 450 common words)
plus the glosses of the vocabulary in vocab.py.

Used when a learner types a word the chatbot does not recognise: the chatbot asks what the
word means in English, looks the English word up here and gives the correct Spanish
spelling. English words typed directly in a Spanish sentence ("un dog") are translated too.

It is a teaching aid, not a dictionary: no inflection, one or two Spanish words per entry.
"""

import re

import userwords
import vocab

# english | spanish   (nouns carry their article, verbs are infinitives)
_DATA = """
dog|el perro;cat|el gato;bird|el pájaro;fish|el pez;horse|el caballo;cow|la vaca;pig|el cerdo;rabbit|el conejo
mouse|el ratón;bear|el oso;lion|el león;monkey|el mono;chicken|el pollo;duck|el pato;turtle|la tortuga
snake|la serpiente;wolf|el lobo;elephant|el elefante;butterfly|la mariposa;spider|la araña
bread|el pan;cheese|el queso;milk|la leche;water|el agua;apple|la manzana;banana|el plátano;orange|la naranja
rice|el arroz;beans|los frijoles;meat|la carne;egg|el huevo;salad|la ensalada;soup|la sopa;sugar|el azúcar
salt|la sal;butter|la mantequilla;cake|el pastel;cookie|la galleta;juice|el jugo;coffee|el café;tea|el té
beer|la cerveza;wine|el vino;potato|la papa;tomato|el tomate;onion|la cebolla;vegetable|la verdura
fruit|la fruta;breakfast|el desayuno;lunch|el almuerzo;dinner|la cena
mother|la madre;father|el padre;brother|el hermano;sister|la hermana;son|el hijo;daughter|la hija
grandmother|la abuela;grandfather|el abuelo;uncle|el tío;aunt|la tía;cousin|el primo;friend|el amigo
boy|el niño;girl|la niña;man|el hombre;woman|la mujer;baby|el bebé;teacher|el profesor
student|el estudiante;doctor|el médico;neighbor|el vecino;husband|el esposo;wife|la esposa
boyfriend|el novio;girlfriend|la novia;child|el niño;children|los niños;parents|los padres
head|la cabeza;hand|la mano;foot|el pie;eye|el ojo;mouth|la boca;nose|la nariz;ear|la oreja;arm|el brazo
leg|la pierna;heart|el corazón;hair|el pelo;face|la cara;back|la espalda;stomach|el estómago
tooth|el diente;finger|el dedo
house|la casa;kitchen|la cocina;bedroom|el dormitorio;bathroom|el baño;door|la puerta;window|la ventana
table|la mesa;chair|la silla;bed|la cama;floor|el suelo;roof|el techo;garden|el jardín;key|la llave
wall|la pared;street|la calle;car|el carro;book|el libro;pencil|el lápiz;paper|el papel;bag|la bolsa
phone|el teléfono;computer|la computadora;television|la televisión;clock|el reloj;money|el dinero
ticket|el boleto;gift|el regalo;room|el cuarto;apartment|el apartamento
shirt|la camisa;pants|los pantalones;shoes|los zapatos;dress|el vestido;hat|el sombrero
jacket|la chaqueta;socks|los calcetines;coat|el abrigo
school|la escuela;store|la tienda;shop|la tienda;city|la ciudad;town|el pueblo;country|el país
beach|la playa;mountain|la montaña;river|el río;forest|el bosque;park|el parque;church|la iglesia
hospital|el hospital;airport|el aeropuerto;restaurant|el restaurante;library|la biblioteca;bank|el banco
market|el mercado;office|la oficina
day|el día;night|la noche;week|la semana;month|el mes;year|el año;morning|la mañana;afternoon|la tarde
today|hoy;tomorrow|mañana;yesterday|ayer;now|ahora;always|siempre;never|nunca;sometimes|a veces
early|temprano;late|tarde;soon|pronto
red|rojo;blue|azul;green|verde;yellow|amarillo;black|negro;white|blanco;brown|marrón;pink|rosado
purple|morado;gray|gris
big|grande;small|pequeño;tall|alto;short|bajo;old|viejo;new|nuevo;young|joven;happy|feliz;sad|triste
tired|cansado;angry|enojado;beautiful|hermoso;ugly|feo;easy|fácil;difficult|difícil;hot|caliente
cold|frío;good|bueno;bad|malo;fast|rápido;slow|lento;expensive|caro;cheap|barato;funny|divertido
boring|aburrido;hard|duro;soft|suave;clean|limpio;dirty|sucio;rich|rico;poor|pobre;strong|fuerte
weak|débil;important|importante;interesting|interesante;famous|famoso;favorite|favorito
nice|simpático;busy|ocupado;sick|enfermo;full|lleno;empty|vacío;free|libre;pretty|bonito
to eat|comer;to drink|beber;to sleep|dormir;to run|correr;to walk|caminar;to read|leer;to write|escribir
to speak|hablar;to listen|escuchar;to watch|mirar;to see|ver;to buy|comprar;to sell|vender
to work|trabajar;to study|estudiar;to learn|aprender;to teach|enseñar;to play|jugar;to sing|cantar
to dance|bailar;to cook|cocinar;to live|vivir;to love|amar;to like|gustar;to want|querer
to need|necesitar;to have|tener;to go|ir;to come|venir;to give|dar;to take|tomar;to find|encontrar
to look for|buscar;to wait|esperar;to help|ayudar;to open|abrir;to close|cerrar;to begin|empezar
to start|empezar;to finish|terminar;to travel|viajar;to swim|nadar;to drive|manejar;to call|llamar
to ask|preguntar;to answer|responder;to think|pensar;to know|saber;to remember|recordar
to forget|olvidar;to understand|entender;to say|decir;to wear|llevar;to wash|lavar;to clean|limpiar
to fall|caer;to win|ganar;to lose|perder;to pay|pagar;to send|enviar;to bring|traer;to leave|salir
to arrive|llegar;to return|volver;to cry|llorar;to laugh|reírse;to smile|sonreír;to jump|saltar
to fly|volar;to meet|conocer;to visit|visitar;to use|usar;to try|intentar
thing|la cosa;people|la gente;problem|el problema;question|la pregunta;answer|la respuesta;idea|la idea
name|el nombre;word|la palabra;language|el idioma;music|la música;movie|la película;game|el juego
party|la fiesta;work|el trabajo;job|el empleo;life|la vida;love|el amor;time|el tiempo;weather|el clima
rain|la lluvia;snow|la nieve;sun|el sol;moon|la luna;sky|el cielo;tree|el árbol;flower|la flor;sea|el mar
light|la luz;noise|el ruido;news|las noticias;story|la historia;trip|el viaje;vacation|las vacaciones
birthday|el cumpleaños;but|pero;with|con;without|sin;very|muy;little|poco;also|también;only|solo
together|juntos;again|otra vez;here|aquí;there|allí;where|dónde;when|cuándo;why|por qué;how|cómo
what|qué;who|quién;which|cuál;maybe|quizás;because|porque;however|sin embargo;between|entre
ball|la pelota;gun|la pistola;song|la canción;picture|la foto;team|el equipo;price|el precio;shoe|el zapato
box|la caja;cup|la taza;glass|el vaso;plate|el plato;knife|el cuchillo;fork|el tenedor;spoon|la cuchara
bottle|la botella;bus|el autobús;train|el tren;plane|el avión;bicycle|la bicicleta;boat|el barco
building|el edificio;bridge|el puente;road|el camino;village|el pueblo;island|la isla;lake|el lago
"""

_ARTICLE = re.compile(r"^(el|la|los|las)\s+")


normalize_en = userwords.normalize_en


def bare(es: str) -> str:
    """Spanish entry without its article ('el perro' -> 'perro')."""
    return _ARTICLE.sub("", es)


def _build():
    en2es, is_verb = {}, set()
    for chunk in _DATA.replace("\n", ";").split(";"):
        if "|" not in chunk:
            continue
        en, es = (x.strip() for x in chunk.split("|", 1))
        key = normalize_en(en)
        if en.startswith("to "):
            is_verb.add(key)
        en2es.setdefault(key, [])
        if es not in en2es[key]:
            en2es[key].append(es)
    # glosses from the vocabulary lists (lower priority)
    for theme in list(vocab.THEMES.values()) + [vocab.GENERAL]:
        for es, en, _ in theme["words"]:
            for part in en.split("/"):
                key = normalize_en(re.sub(r"\(.*?\)", "", part))
                if key and es not in en2es.setdefault(key, []):
                    en2es[key].append(es)
    return en2es, is_verb


EN2ES, VERB_KEYS = _build()
SPANISH_WORDS = {w for lst in EN2ES.values() for es in lst for w in bare(es).lower().split()}


def translate(english: str):
    """Spanish entries (with article) for an English word or phrase; [] if unknown."""
    key = normalize_en(english)
    mine = userwords.load()["en2es"]
    for k in [key] + [key[: -len(suf)] for suf in ("es", "s") if key.endswith(suf)]:
        found = list(mine.get(k, [])) + [e for e in EN2ES.get(k, []) if e not in mine.get(k, [])]
        if found:
            return found
    return []


def is_verb(english: str) -> bool:
    key = normalize_en(english)
    return key in VERB_KEYS or any(
        r["en"].lower().startswith("to ") and normalize_en(r["en"].split("/")[0]) == key
        for r in userwords.load()["rows"])


def example_for(spanish: str):
    """Example sentence from your word list or vocab.py, if the word is there."""
    ex = userwords.load()["examples"].get(userwords.plain(bare(spanish)))
    if ex:
        return ex
    for theme in list(vocab.THEMES.values()) + [vocab.GENERAL]:
        for es, _, ex in theme["words"]:
            if es == spanish or bare(es) == bare(spanish):
                return ex
    return None


def es_to_en(spanish: str):
    """English gloss for a Spanish word (your list first, then the built-in one), or None.
    Accent-insensitive; also tries simple plurals (estudiantes -> estudiante)."""
    target = userwords.plain(bare(spanish)).strip()
    mine = userwords.load()["es2en"]
    for t in [target] + [target[: -len(suf)] for suf in ("es", "s") if target.endswith(suf) and len(target) > 3]:
        if t in mine:
            return mine[t]
        for en, lst in EN2ES.items():
            if any(userwords.plain(bare(e)) == t for e in lst):
                return en
    return None


_union = {"src": None, "words": None}


def spanish_words() -> set:
    """Every Spanish word the chatbot knows from its hand-written lists and your word list."""
    mine = userwords.load()["spanish"]
    if not mine:
        return SPANISH_WORDS
    if _union["src"] is not mine:
        _union.update(src=mine, words=SPANISH_WORDS | mine)
    return _union["words"]
