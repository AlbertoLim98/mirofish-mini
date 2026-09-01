"""
MiroFish Mini — App web (Streamlit) che unisce in un'unica pagina:

    1. FASE 2: estrazione di entità/relazioni da un testo incollato dall'utente
       (stesso identico prompt/schema JSON di graph_extractor.py).
    2. FASE 3: generazione automatica delle Persona a partire dalle entità di
       tipo "persona" trovate nel grafo (stessa logica di persona_generator.py).
    3. FASE 4+5: simulazione multi-agente sincrona, a round, con feed
       "raccomandato" e MEMORIA SEMANTICA (embedding + similarità coseno,
       stessa logica di agent_memoria.py) — invece che su SQLite, qui i dati
       vivono nella "sessione" di Streamlit (st.session_state), più adatto
       a una demo web che non a un programma da riga di comando.

Concetti NUOVI di Streamlit che trovi in questo file (spiegati anche nei
commenti dove compaiono la prima volta):

    - st.session_state: un dizionario Python speciale che Streamlit
      mantiene "vivo" tra un'interazione e l'altra della stessa sessione
      utente (es. un click su un bottone). Senza di esso, ogni volta che
      l'utente clicca qualcosa Streamlit RIESEGUE l'intero file da capo a
      fondo, e perderesti tutto quello che avevi calcolato prima (grafo,
      persona, feed...).
    - @st.cache_resource: un "decoratore" (una riga con @ sopra una
      funzione) che dice a Streamlit "esegui questa funzione la PRIMA
      volta, poi tienti il risultato in memoria e non rieseguirla più,
      anche se l'utente clicca altri bottoni". Lo usiamo per il modello di
      embeddings, che è lento da caricare (scarica ~470 MB la prima volta).
    - st.spinner("testo"): mostra una rotellina di caricamento con un
      messaggio, finché il blocco di codice dentro "with" non finisce.
    - st.secrets: il modo "ufficiale" con cui Streamlit Community Cloud ti
      fa leggere le chiavi segrete (API key) quando l'app è online, al
      posto delle variabili d'ambiente/.env che usi in locale.

IMPORTANTE per il deploy: le chiavi API NON vanno mai scritte qui dentro.
In locale usa un file .env (come hai sempre fatto). Online, le inserisci
nel pannello "Secrets" di Streamlit Community Cloud, con la stessa sintassi
di un file .toml:

    LLM_API_KEY = "sk-or-v1-..."
    LLM_BASE_URL = "https://openrouter.ai/api/v1"
    LLM_MODEL_NAME = "nome/del-modello"
"""

import os
import json
import random
import asyncio
from dataclasses import dataclass, field

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import streamlit as st
from openai import AsyncOpenAI
from fastembed import TextEmbedding
from dotenv import load_dotenv

load_dotenv()  # in locale, legge il tuo file .env (come sempre)


# ---------------------------------------------------------------------------
# 0. Configurazione: legge le chiavi da st.secrets (online) o da .env (locale)
# ---------------------------------------------------------------------------
def get_config(key: str, default: str | None = None) -> str | None:
    """
    Prova prima a leggere da st.secrets (funziona solo quando l'app è
    deployata su Streamlit Cloud, o se hai un file .streamlit/secrets.toml
    anche in locale). Se non esiste, ripiega su os.environ (il tuo .env
    normale). Così lo stesso identico file funziona sia sul tuo PC sia online,
    senza bisogno di modificarlo.
    """
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


def build_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=get_config("LLM_API_KEY", "sk-placeholder"),
        base_url=get_config("LLM_BASE_URL", "https://api.openai.com/v1"),
    )


MODEL = get_config("LLM_MODEL_NAME", "gpt-4o-mini")


# ---------------------------------------------------------------------------
# 1. Persona (identica alle fasi precedenti)
# ---------------------------------------------------------------------------
@dataclass
class Persona:
    name: str
    bio: str
    traits: list[str]
    opinion_bias: str
    influence_level: str  # "basso" / "medio" / "alto"

    def system_prompt(self) -> str:
        return (
            f"Sei {self.name}. Biografia: {self.bio}\n"
            f"Tratti caratteriali: {', '.join(self.traits)}.\n"
            f"Orientamento/bias di opinione: {self.opinion_bias}.\n"
            f"Livello di influenza sociale: {self.influence_level}.\n\n"
            "Regole di comportamento:\n"
            "- Rispondi SEMPRE nei panni di questo personaggio, mai come assistente AI.\n"
            "- Il tuo stile deve essere coerente con i tratti caratteriali sopra.\n"
            "- Le tue opinioni possono evolvere nel tempo in base a ciò che accade, "
            "ma non cambiano bruscamente senza motivo."
        )


def _testo_risposta(response) -> str | None:
    """
    Estrae in modo sicuro il testo generato dal modello.

    Normalmente ci si aspetta che `response.choices[0].message.content`
    esista sempre, ma a volte un provider (soprattutto sui modelli
    gratuiti, quando sono sovraccarichi o hanno un problema momentaneo)
    restituisce una risposta HTTP 200 "valida" per la libreria openai, ma
    con `choices` vuoto o assente, invece di un vero errore. In quel caso
    `response.choices[0]` farebbe crashare l'app con un TypeError.

    Questa funzione restituisce il testo se c'è, oppure None se la
    risposta non ha il formato atteso — così il chiamante può trattarlo
    come un fallimento "normale" (stesso trattamento di una chiamata LLM
    fallita) invece di far crashare l'intera app.
    """
    if response is None or not getattr(response, "choices", None):
        return None
    messaggio = getattr(response.choices[0], "message", None)
    if messaggio is None:
        return None
    return messaggio.content


def _strip_code_fences(text: str) -> str:
    """Toglie ```json ... ``` se l'LLM lo aggiunge nonostante le istruzioni."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        righe = cleaned.split("\n")
        righe = righe[1:]
        if righe and righe[-1].strip().startswith("```"):
            righe = righe[:-1]
        cleaned = "\n".join(righe)
    return cleaned.strip()


# ---------------------------------------------------------------------------
# 2. FASE 2 — Estrazione entità/relazioni (stesso prompt di graph_extractor.py)
# ---------------------------------------------------------------------------
EXTRACTION_SYSTEM_PROMPT = """Sei un motore di estrazione di informazioni.
Il tuo unico compito è leggere un testo e restituire un oggetto JSON con
entità e relazioni trovate nel testo. Non aggiungere MAI testo fuori dal
JSON: niente introduzioni, niente markdown, niente ```json, solo il JSON puro.

Schema esatto da rispettare:
{
  "entities": [
    {"id": "e1", "name": "Nome Entità", "type": "persona|organizzazione|luogo|concetto", "description": "breve descrizione, max 1 frase"}
  ],
  "relations": [
    {"source": "e1", "target": "e2", "type": "verbo o breve frase che descrive il legame", "description": "breve contesto, max 1 frase"}
  ]
}

Regole:
- Gli "id" nelle relations devono corrispondere esattamente a un "id" presente in entities.
- Se un'entità compare più volte nel testo, creala una sola volta.
- Se non trovi relazioni chiare, restituisci comunque le entities e una lista "relations" vuota.
- Non inventare informazioni che non sono nel testo.
"""


async def extract_entities_relations(text: str, client: AsyncOpenAI, model: str) -> dict:
    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"Testo da analizzare:\n\n{text}"},
            ],
            temperature=0.2,
        )
    except Exception as e:
        st.error(f"Chiamata LLM fallita durante l'estrazione: {e}")
        return {"entities": [], "relations": []}

    raw = _testo_risposta(response)
    if raw is None:
        st.warning(
            "Il modello ha restituito una risposta vuota o incompleta durante l'estrazione "
            "(capita quando il provider gratuito è sovraccarico o ha esaurito la quota): riprova tra poco."
        )
        return {"entities": [], "relations": []}

    cleaned = _strip_code_fences(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        st.warning(f"La risposta dell'LLM non era JSON valido ({e}). Risposta grezza qui sotto:")
        st.code(raw)
        return {"entities": [], "relations": []}


def build_graph(data: dict) -> nx.DiGraph:
    G = nx.DiGraph()
    for entita in data.get("entities", []):
        G.add_node(
            entita["id"],
            name=entita.get("name", entita["id"]),
            type=entita.get("type", "sconosciuto"),
            description=entita.get("description", ""),
        )
    for relazione in data.get("relations", []):
        source, target = relazione.get("source"), relazione.get("target")
        if source not in G.nodes or target not in G.nodes:
            continue
        G.add_edge(
            source, target,
            type=relazione.get("type", "collegato a"),
            description=relazione.get("description", ""),
        )
    return G


def disegna_grafo(G: nx.DiGraph):
    """Restituisce una figura matplotlib pronta per st.pyplot()."""
    fig, ax = plt.subplots(figsize=(8, 6))
    pos = nx.spring_layout(G, seed=42)
    labels = {n: d.get("name", n) for n, d in G.nodes(data=True)}
    colori_tipo = {
        "persona": "#8ecae6", "organizzazione": "#ffb703",
        "luogo": "#90be6d", "concetto": "#f4a261",
    }
    node_colors = [colori_tipo.get(d.get("type"), "#cccccc") for _, d in G.nodes(data=True)]
    nx.draw(
        G, pos, ax=ax, labels=labels, with_labels=True,
        node_color=node_colors, node_size=1600, font_size=8,
        arrows=True, arrowsize=12,
    )
    edge_labels = {(u, v): d.get("type", "") for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. FASE 3 — Generazione Persona dal grafo (stessa logica di persona_generator.py)
# ---------------------------------------------------------------------------
PERSONA_SYSTEM_PROMPT = """Sei un generatore di personaggi (Persona) per una simulazione social.
Riceverai la descrizione di un'entità estratta da un testo, insieme alle sue
relazioni con altre entità. Il tuo compito è restituire SOLO un oggetto JSON
(niente testo fuori dal JSON, niente markdown, niente ```) con questa forma:

{
  "bio": "biografia breve e plausibile del personaggio, max 2 frasi",
  "traits": ["tratto1", "tratto2", "tratto3"],
  "opinion_bias": "orientamento di opinione plausibile in una frase"
}

Regole:
- Inventa dettagli plausibili SOLO se coerenti con la descrizione e le relazioni fornite.
- I "traits" devono essere aggettivi o brevi espressioni di carattere (es. "scettico", "impulsivo").
- Non includere influence_level: viene calcolato separatamente, non deve comparire nel JSON.
"""


def compute_influence_levels(G: nx.DiGraph, person_ids: list[str]) -> dict[str, str]:
    if len(person_ids) < 3:
        return {pid: "medio" for pid in person_ids}
    gradi = [(pid, G.degree(pid)) for pid in person_ids]
    gradi.sort(key=lambda coppia: coppia[1], reverse=True)
    n = len(gradi)
    primo_terzo, secondo_terzo = n // 3, 2 * n // 3
    livelli = {}
    for indice, (pid, _grado) in enumerate(gradi):
        livelli[pid] = "alto" if indice < primo_terzo else ("medio" if indice < secondo_terzo else "basso")
    return livelli


def describe_entity_context(G: nx.DiGraph, node_id: str) -> str:
    dati_nodo = G.nodes[node_id]
    nome = dati_nodo.get("name", node_id)
    righe = [
        f"Entità: {nome} ({dati_nodo.get('type', 'sconosciuto')})",
        f"Descrizione dal testo originale: {dati_nodo.get('description', '(nessuna descrizione)')}",
        "Relazioni in cui è coinvolta:",
    ]
    n_fisse = len(righe)
    for source, target, dati_arco in G.out_edges(node_id, data=True):
        righe.append(f"- {nome} --[{dati_arco.get('type', '?')}]--> {G.nodes[target].get('name', target)}")
    for source, target, dati_arco in G.in_edges(node_id, data=True):
        righe.append(f"- {G.nodes[source].get('name', source)} --[{dati_arco.get('type', '?')}]--> {nome}")
    if len(righe) == n_fisse:
        righe.append("(nessuna relazione trovata nel grafo)")
    return "\n".join(righe)


async def generate_persona_traits(contesto: str, client: AsyncOpenAI, model: str) -> dict:
    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": PERSONA_SYSTEM_PROMPT},
                {"role": "user", "content": contesto},
            ],
            temperature=0.7,
        )
    except Exception as e:
        st.warning(f"Chiamata LLM fallita per un'entità: {e}")
        return {"bio": "(non generata)", "traits": ["sconosciuto"], "opinion_bias": "(non determinato)"}

    raw = _testo_risposta(response)
    if raw is None:
        st.warning(
            "Il modello ha restituito una risposta vuota per un'entità "
            "(capita quando il provider gratuito è sovraccarico o ha esaurito la quota)."
        )
        return {"bio": "(non generata)", "traits": ["sconosciuto"], "opinion_bias": "(non determinato)"}

    cleaned = _strip_code_fences(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"bio": "(non generata correttamente)", "traits": ["sconosciuto"], "opinion_bias": "(non determinato)"}


async def generate_personas_from_graph(G: nx.DiGraph, client: AsyncOpenAI, model: str) -> list[Persona]:
    person_ids = [n for n, d in G.nodes(data=True) if d.get("type") == "persona"]
    if not person_ids:
        return []
    livelli = compute_influence_levels(G, person_ids)

    # asyncio.gather: come nella Fase 5, lanciamo TUTTE le chiamate per
    # generare le persona in parallelo, invece che una alla volta.
    async def genera_una(pid: str) -> Persona:
        nome = G.nodes[pid].get("name", pid)
        contesto = describe_entity_context(G, pid)
        tratti = await generate_persona_traits(contesto, client, model)
        return Persona(
            name=nome,
            bio=tratti.get("bio", ""),
            traits=tratti.get("traits", []),
            opinion_bias=tratti.get("opinion_bias", ""),
            influence_level=livelli[pid],
        )

    personas = await asyncio.gather(*(genera_una(pid) for pid in person_ids))
    return list(personas)


# ---------------------------------------------------------------------------
# 4. Modello di embeddings — caricato UNA sola volta con @st.cache_resource
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Carico il modello di embeddings (la prima volta scarica ~470 MB)...")
def load_embedder() -> TextEmbedding:
    return TextEmbedding(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


# ---------------------------------------------------------------------------
# 5. Memoria semantica — stessa logica di agent_memoria.py, ma i dati vivono
#    in st.session_state invece che in SQLite (più semplice per una demo web)
# ---------------------------------------------------------------------------
class MemoriaSemantica:
    def __init__(self, nome_agente: str, embedder: TextEmbedding):
        self.nome_agente = nome_agente
        self.embedder = embedder
        st.session_state.setdefault("memorie", {})
        st.session_state["memorie"].setdefault(nome_agente, [])

    def _embed(self, testo: str) -> list[float]:
        return list(self.embedder.embed([testo]))[0].tolist()

    def aggiungi(self, round_n: int, evento: str, azione: str):
        vettore = self._embed(f"{evento} {azione}")
        st.session_state["memorie"][self.nome_agente].append({
            "round": round_n, "evento": evento, "azione": azione, "embedding": vettore,
        })

    @staticmethod
    def _similarita_coseno(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def rilevanti(self, contesto_attuale: str, n: int = 3) -> str:
        entries = st.session_state["memorie"][self.nome_agente]
        if not entries:
            return "(nessun ricordo precedente)"
        vettore_contesto = np.array(self._embed(contesto_attuale))
        con_punteggio = []
        for e in entries:
            v = np.array(e["embedding"])
            sim = self._similarita_coseno(vettore_contesto, v)
            con_punteggio.append((sim, e))
        con_punteggio.sort(key=lambda x: x[0], reverse=True)
        migliori = con_punteggio[:n]
        return "\n".join(
            f"- Round {e['round']} (rilevanza {sim:.2f}): successo '{e['evento']}' -> tu hai fatto: {e['azione']}"
            for sim, e in migliori
        )


# ---------------------------------------------------------------------------
# 6. Feed — funzioni semplici su st.session_state["feed"] (lista di dict)
# ---------------------------------------------------------------------------
def feed_aggiungi_post(autore: str, contenuto: str, round_n: int, parent_id: int | None = None) -> dict:
    nuovo_id = len(st.session_state["feed"]) + 1
    post = {
        "id": nuovo_id, "author": autore, "content": contenuto,
        "round_created": round_n, "parent_id": parent_id, "liked_by": [],
    }
    st.session_state["feed"].append(post)
    return post


def feed_get_post(post_id) -> dict | None:
    for p in st.session_state["feed"]:
        if p["id"] == post_id:
            return p
    return None


def feed_add_like(post_id, liker: str) -> bool:
    post = feed_get_post(post_id)
    if post is None or post["author"] == liker or liker in post["liked_by"]:
        return False
    post["liked_by"].append(liker)
    return True


def feed_get_recommended(for_agent_name: str, personas_by_name: dict[str, Persona], n: int = 4) -> list[dict]:
    candidati = [p for p in st.session_state["feed"] if p["author"] != for_agent_name]
    if not candidati:
        return []
    peso_influenza = {"basso": 1, "medio": 2, "alto": 3}
    prossimo_id = len(st.session_state["feed"]) + 1

    def score(post: dict) -> float:
        n_like = len(post["liked_by"])
        infl = peso_influenza.get(personas_by_name[post["author"]].influence_level, 1)
        recency = 1.0 / (1 + (prossimo_id - post["id"]))
        return n_like * 2 + infl * 1.5 + recency * 5

    return sorted(candidati, key=score, reverse=True)[:n]


def format_feed_for_prompt(posts: list[dict]) -> str:
    if not posts:
        return "(il feed è ancora vuoto, sei tra i primi a scrivere)"
    righe = []
    for p in posts:
        tag = f"[commento a #{p['parent_id']}]" if p["parent_id"] is not None else "[post]"
        righe.append(f"#{p['id']} {tag} {p['author']}: \"{p['content']}\" ({len(p['liked_by'])} like)")
    return "\n".join(righe)


# ---------------------------------------------------------------------------
# 7. Prompt di scelta azione (identico alle fasi precedenti)
# ---------------------------------------------------------------------------
ACTION_SCHEMA_PROMPT = """Devi decidere COSA FARE in questo round, scegliendo UNA sola
di queste 4 azioni possibili:

- "posta": scrivi un nuovo post originale (una tua opinione/reazione).
- "commenta": rispondi a un post specifico del feed qui sotto.
- "like": metti like a un post specifico del feed qui sotto, senza scrivere nulla.
- "niente": non fai nulla in questo round.

Rispondi SOLO con un oggetto JSON, senza markdown e senza testo fuori dal JSON,
in questo schema esatto:

{
  "action": "posta" | "commenta" | "like" | "niente",
  "content": "testo del post o del commento (stringa vuota se action è 'like' o 'niente')",
  "target_post_id": numero dell'id del post a cui ti riferisci (null se action è 'posta' o 'niente')
}

Regole:
- Se scegli "commenta" o "like", "target_post_id" DEVE essere l'id di un post
  realmente presente nel feed mostrato.
- Se non c'è nessun post nel feed a cui vale la pena reagire, scegli "posta" o "niente".
- Il testo di "content" deve essere breve, come un vero post social (max 2-3 frasi).
"""


# ---------------------------------------------------------------------------
# 8. L'agente della simulazione
# ---------------------------------------------------------------------------
class Agente:
    def __init__(self, persona: Persona, client: AsyncOpenAI, model: str, embedder: TextEmbedding):
        self.persona = persona
        self.memoria = MemoriaSemantica(persona.name, embedder)
        self.client = client
        self.model = model

    async def decidi_azione(self, round_n: int, evento_esterno: str | None, feed_visibile: str) -> tuple[dict, str]:
        parte_evento = (
            f"È successo questo evento esterno: \"{evento_esterno}\"\n\n"
            if evento_esterno else
            "Non c'è nessun evento esterno in questo round: guarda solo il feed.\n\n"
        )
        contesto_per_ricerca = f"{evento_esterno or ''} {feed_visibile}".strip()
        ricordi_rilevanti = self.memoria.rilevanti(contesto_per_ricerca, n=3)

        user_prompt = (
            f"Contesto dei tuoi ricordi più rilevanti per la situazione attuale "
            f"(non necessariamente i più recenti):\n{ricordi_rilevanti}\n\n"
            f"{parte_evento}"
            f"Ecco il feed che ti viene mostrato in questo round (round {round_n}):\n"
            f"{feed_visibile}\n\n"
            f"{ACTION_SCHEMA_PROMPT}"
        )

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.persona.system_prompt()},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.9,
            )
        except Exception as e:
            return {"action": "niente", "content": "", "target_post_id": None}, f"(errore LLM: {e})"

        raw = _testo_risposta(response)
        if raw is None:
            return (
                {"action": "niente", "content": "", "target_post_id": None},
                "(risposta del modello vuota o incompleta: provider gratuito probabilmente sovraccarico)",
            )

        cleaned = _strip_code_fences(raw)
        try:
            decisione = json.loads(cleaned)
        except json.JSONDecodeError:
            decisione = {"action": "niente", "content": "", "target_post_id": None}

        decisione.setdefault("action", "niente")
        decisione.setdefault("content", "")
        decisione.setdefault("target_post_id", None)
        return decisione, ricordi_rilevanti


def applica_decisione(agente: Agente, decisione: dict, round_n: int) -> str:
    azione = decisione.get("action")
    nome = agente.persona.name

    if azione == "posta":
        contenuto = decisione.get("content") or "(post vuoto)"
        post = feed_aggiungi_post(autore=nome, contenuto=contenuto, round_n=round_n)
        return f"ha pubblicato il post #{post['id']}: \"{contenuto}\""

    if azione == "commenta":
        target_id = decisione.get("target_post_id")
        target = feed_get_post(target_id) if target_id is not None else None
        if target is None:
            return "voleva commentare ma l'id del post target non era valido -> non ha fatto nulla"
        contenuto = decisione.get("content") or "(commento vuoto)"
        commento = feed_aggiungi_post(autore=nome, contenuto=contenuto, round_n=round_n, parent_id=target["id"])
        return f"ha commentato il post #{target['id']} di {target['author']} con il commento #{commento['id']}: \"{contenuto}\""

    if azione == "like":
        target_id = decisione.get("target_post_id")
        ok = feed_add_like(target_id, nome) if target_id is not None else False
        if ok:
            target = feed_get_post(target_id)
            return f"ha messo like al post #{target['id']} di {target['author']}"
        return "voleva mettere like ma il post target non era valido o già likato -> non ha fatto nulla"

    return "non ha fatto nulla in questo round"


async def esegui_simulazione(agenti: list[Agente], evento_round1: str | None, n_rounds: int):
    personas_by_name = {a.persona.name: a.persona for a in agenti}
    st.session_state["log_rounds"] = []

    for round_n in range(1, n_rounds + 1):
        evento = evento_round1 if round_n == 1 else None
        ordine = list(agenti)
        random.shuffle(ordine)

        async def decidi_uno(agente: Agente):
            raccomandati = feed_get_recommended(agente.persona.name, personas_by_name, n=4)
            feed_testo = format_feed_for_prompt(raccomandati)
            decisione, ricordi = await agente.decidi_azione(round_n, evento, feed_testo)
            return agente, decisione, ricordi, feed_testo

        risultati = await asyncio.gather(*(decidi_uno(a) for a in ordine))

        round_log = {"round": round_n, "evento": evento, "decisioni": []}
        for agente, decisione, ricordi, feed_testo in risultati:
            descrizione = applica_decisione(agente, decisione, round_n)
            agente.memoria.aggiungi(round_n=round_n, evento=evento or "(nessun evento)", azione=descrizione)
            round_log["decisioni"].append({
                "agente": agente.persona.name,
                "ricordi_usati": ricordi,
                "feed_visto": feed_testo,
                "decisione": decisione,
                "risultato": descrizione,
            })
        st.session_state["log_rounds"].append(round_log)


async def testa_connessione(client: AsyncOpenAI, model: str) -> str:
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Rispondi con una sola parola: OK"}],
        max_tokens=5,
    )
    return response.choices[0].message.content.strip()


# ===========================================================================
# 9. INTERFACCIA STREAMLIT
# ===========================================================================
st.set_page_config(page_title="MiroFish Mini — Simulazione Multi-Agente", layout="wide")
st.title("🐟 MiroFish Mini")
st.caption(
    "Prototipo didattico: da un testo a una simulazione social multi-agente "
    "con memoria semantica (embedding + similarità coseno)."
)

client = build_client()

# Inizializziamo le chiavi di session_state che useremo, se non esistono già.
# `setdefault` funziona come su un dict normale: se la chiave manca la crea
# col valore indicato, altrimenti non tocca quella già presente (così non
# perdiamo il lavoro fatto ai click precedenti).
st.session_state.setdefault("feed", [])
st.session_state.setdefault("memorie", {})
st.session_state.setdefault("log_rounds", [])

with st.sidebar:
    st.subheader("⚙️ Configurazione")
    st.write(f"Modello: `{MODEL}`")
    st.write(f"Base URL: `{get_config('LLM_BASE_URL', '(non impostato)')}`")
    if st.button("Testa connessione LLM"):
        with st.spinner("Chiamo il modello..."):
            try:
                risposta = asyncio.run(testa_connessione(client, MODEL))
                st.success(f"Connessione OK. Risposta: {risposta}")
            except Exception as e:
                st.error(f"Connessione fallita: {e}")
    st.divider()
    if st.button("🔄 Reset completo (grafo, persona, simulazione)"):
        for chiave in ["graph", "graph_data", "personas", "feed", "memorie", "log_rounds"]:
            st.session_state.pop(chiave, None)
        st.rerun()


# --- SEZIONE 1: estrazione entità/relazioni -------------------------------
st.header("1️⃣ Estrai entità e relazioni da un testo")
testo_input = st.text_area(
    "Incolla qui l'articolo o il testo da analizzare",
    height=220,
    placeholder="Incolla qui il testo dell'articolo...",
)

if st.button("Estrai entità e relazioni", type="primary"):
    if not testo_input.strip():
        st.warning("Incolla prima un testo da analizzare.")
    else:
        with st.spinner("Chiamata all'LLM per estrarre entità e relazioni..."):
            data = asyncio.run(extract_entities_relations(testo_input, client, MODEL))
        G = build_graph(data)
        st.session_state["graph"] = G
        st.session_state["graph_data"] = data
        # Puliamo eventuali persona/simulazione precedenti: cambiando testo
        # cambia anche il grafo da cui dipendono.
        for chiave in ["personas", "feed", "memorie", "log_rounds"]:
            st.session_state.pop(chiave, None)
        st.session_state["feed"] = []
        st.session_state["memorie"] = {}
        st.session_state["log_rounds"] = []
        st.success(f"Grafo costruito: {G.number_of_nodes()} nodi, {G.number_of_edges()} archi.")

if "graph" in st.session_state:
    G = st.session_state["graph"]
    data = st.session_state["graph_data"]
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Entità trovate")
        st.dataframe(
            [{"nome": e.get("name"), "tipo": e.get("type"), "descrizione": e.get("description")}
             for e in data.get("entities", [])],
            use_container_width=True,
        )
        st.subheader("Relazioni trovate")
        st.dataframe(data.get("relations", []), use_container_width=True)
    with col2:
        st.subheader("Grafo")
        st.pyplot(disegna_grafo(G))


# --- SEZIONE 2: generazione persona ----------------------------------------
if "graph" in st.session_state:
    st.header("2️⃣ Genera le Persona degli agenti")
    n_persone_nel_grafo = sum(1 for _, d in st.session_state["graph"].nodes(data=True) if d.get("type") == "persona")
    st.caption(f"Entità di tipo 'persona' trovate nel grafo: {n_persone_nel_grafo}")

    if n_persone_nel_grafo == 0:
        st.info("Nessuna entità di tipo 'persona' nel testo: prova un articolo che nomini persone/personaggi.")
    else:
        if st.button("Genera Persona dagli agenti", type="primary"):
            with st.spinner("Genero bio, tratti e bias per ogni persona..."):
                personas = asyncio.run(
                    generate_personas_from_graph(st.session_state["graph"], client, MODEL)
                )
            st.session_state["personas"] = personas
            st.session_state["feed"] = []
            st.session_state["memorie"] = {}
            st.session_state["log_rounds"] = []

if "personas" in st.session_state and st.session_state["personas"]:
    st.subheader("Agenti generati")
    cols = st.columns(min(3, len(st.session_state["personas"])))
    for i, p in enumerate(st.session_state["personas"]):
        with cols[i % len(cols)]:
            with st.container(border=True):
                st.markdown(f"**{p.name}** · influenza: `{p.influence_level}`")
                st.write(p.bio)
                st.caption("Tratti: " + ", ".join(p.traits))
                st.caption(f"Bias: {p.opinion_bias}")


# --- SEZIONE 3: simulazione --------------------------------------------------
if "personas" in st.session_state and len(st.session_state["personas"]) >= 2:
    st.header("3️⃣ Avvia la simulazione")

    default_evento = (testo_input.strip()[:200] + "...") if testo_input.strip() else ""
    evento_iniziale = st.text_area(
        "Evento che fa partire la discussione nel round 1",
        value=default_evento,
        height=100,
    )
    n_rounds = st.slider("Numero di round", min_value=1, max_value=8, value=4)

    if st.button("▶️ Avvia simulazione", type="primary"):
        embedder = load_embedder()
        # IMPORTANTE: azzeriamo feed e memorie PRIMA di creare gli agenti.
        # Se lo facessimo dopo, cancelleremmo anche le voci vuote che
        # Agente() crea per ogni persona dentro MemoriaSemantica.__init__,
        # e la simulazione andrebbe in errore (KeyError) al primo tentativo
        # di leggere la memoria di un agente.
        st.session_state["feed"] = []
        st.session_state["memorie"] = {}
        agenti = [
            Agente(persona=p, client=client, model=MODEL, embedder=embedder)
            for p in st.session_state["personas"]
        ]
        with st.spinner(f"Eseguo {n_rounds} round di simulazione..."):
            asyncio.run(esegui_simulazione(agenti, evento_iniziale, n_rounds))
        st.success("Simulazione completata.")
elif "personas" in st.session_state:
    st.info("Servono almeno 2 Persona per avviare una simulazione.")


# --- SEZIONE 4: risultati ----------------------------------------------------
if st.session_state.get("feed"):
    st.header("4️⃣ Feed generato")
    for post in st.session_state["feed"]:
        with st.chat_message(post["author"]):
            tag = f"↳ commento al post #{post['parent_id']}" if post["parent_id"] is not None else "post originale"
            st.markdown(f"**{post['author']}** · round {post['round_created']} · _{tag}_")
            st.write(post["content"])
            st.caption(f"❤️ {len(post['liked_by'])} like")

if st.session_state.get("log_rounds"):
    st.header("🧠 Come ha usato la memoria semantica ogni agente")
    st.caption(
        "Per ogni round e ogni agente, ecco i ricordi recuperati per RILEVANZA "
        "(similarità coseno con la situazione attuale), non solo per data — "
        "questo è il cuore della 'memoria semantica'."
    )
    for round_log in st.session_state["log_rounds"]:
        with st.expander(f"Round {round_log['round']}" + (f" — evento: {round_log['evento'][:60]}..." if round_log["evento"] else "")):
            for d in round_log["decisioni"]:
                st.markdown(f"**{d['agente']}** → azione: `{d['decisione'].get('action')}`")
                st.text(f"Ricordi rilevanti usati:\n{d['ricordi_usati']}")
                st.caption(d["risultato"])
                st.divider()
