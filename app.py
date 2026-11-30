"""AskJack — app Streamlit.   Lancement : streamlit run app.py  (depuis la racine du repo)

Prod  : mode / debug lus dans config.yaml (ASKJACK_MODE / ASKJACK_DEBUG absents) -> pas de panneau debug.
Local : ASKJACK_DEBUG=true dans .env -> panneau debug dans la sidebar
        (on/off, mode recrut/candidat, top_k, LLM, journal des questions téléchargeable).
"""
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
import re

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")                         # local ; absent sur Streamlit Cloud

st.set_page_config(page_title="AskJack", page_icon="💬", layout="centered")

# Streamlit Cloud : les secrets -> variables d'environnement (MISTRAL_API_KEY, HF_TOKEN...)
try:
    for key, val in st.secrets.items():
        if isinstance(val, (str, int, float, bool)):
            os.environ.setdefault(key, str(val))
except Exception:                                  # pas de secrets.toml en local : normal
    pass

from src import rag, journal  # noqa: E402  (après la mise en place de l'environnement)


# ------------------------------------------------------------------ ressources (chargées une fois)
@st.cache_resource
def load_resources():
    cfg = rag.load_config(ROOT)
    return cfg, rag.load_vectorstore(cfg, ROOT)


@st.cache_resource
def load_llm(model: str):
    return rag.get_llm(CFG, model)


CFG, VS = load_resources()


@st.cache_resource
def corpus_stats():
    metas = [VS.docstore.search(i).metadata for i in VS.index_to_docstore_id.values()]
    return len({m["source_path"] for m in metas}), len(metas)


N_FILES, N_CHUNKS = corpus_stats()
DEBUG_ALLOWED = CFG["app"]["debug"]                # décidé côté serveur uniquement
MAX_Q = CFG["app"].get("max_questions_per_session", 20)
DEFAULT_MODEL = CFG["models"]["llm"]

# ------------------------------------------------------------------ état de session
ss = st.session_state
ss.setdefault("history", [])                       # [{"question", "res"}]
ss.setdefault("log", [])                           # 1 ligne de métriques par question
ss.setdefault("n_questions", 0)
ss.setdefault("session_id", uuid.uuid4())          # anonyme : regroupe les questions d'une visite (journal Neon)
ss.setdefault("started_at", datetime.now(timezone.utc))
ss.setdefault("src", st.query_params.get("src"))   # origine : lien taggé ?src=cv / linkedin / cand-xxx…
ss.setdefault("pending", None)                     # question exemple cliquée
ss.setdefault("draft", None)                       # exemple « ... » à compléter avant envoi
ss.setdefault("scroll", False)                     # repositionner la vue sur la dernière réponse
ss.setdefault("debug_on", DEBUG_ALLOWED)
ss.setdefault("mode", CFG["app"]["mode"])
ss.setdefault("top_k", CFG["retrieval"]["top_k"])
ss.setdefault("model", DEFAULT_MODEL)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.metric("Questions", f"{ss.n_questions} / {MAX_Q}")

    if DEBUG_ALLOWED:
        st.divider()
        st.subheader("🛠️ Debug")
        ss.debug_on = st.toggle("Afficher le debug", value=ss.debug_on)
        ss.mode = st.radio("Mode", rag.MODES, index=rag.MODES.index(ss.mode), horizontal=True)
        ss.top_k = st.slider("top_k", 5, 30, ss.top_k)
        models = rag.llm_choices(CFG)
        ss.model = st.selectbox("LLM (génération)", models, index=models.index(ss.model))
        st.caption(f"Routeur : {DEFAULT_MODEL}")

        if st.button("🗑️ Nouvelle conversation"):
            ss.history, ss.n_questions, ss.session_id = [], 0, uuid.uuid4()
            ss.started_at = datetime.now(timezone.utc)
            st.rerun()

        if ss.log:
            st.divider()
            st.subheader("📊 Journal")
            df_log = pd.DataFrame(ss.log)
            st.dataframe(df_log, height=220)
            st.download_button("⬇️ Télécharger CSV", df_log.to_csv(index=False, sep=";").encode("utf-8-sig"),
                               file_name=f"askjack_log_{datetime.now():%Y%m%d_%H%M}.csv", mime="text/csv")

DEBUG = DEBUG_ALLOWED and ss.debug_on
MODE = ss.mode if DEBUG_ALLOWED else CFG["app"]["mode"]

with st.sidebar:                                   # après le panneau debug -> valeurs à jour
    st.caption(
        f"Modèle : {ss.model if DEBUG_ALLOWED else DEFAULT_MODEL}  \n"
        f"top_k : {ss.top_k if DEBUG_ALLOWED else CFG['retrieval']['top_k']}  \n"
        f"max_tokens : {CFG['models']['max_tokens']}  \n"
        f"Corpus : {N_FILES} fichiers · {N_CHUNKS} chunks \n\n"
        f"[Jacob's Portfolio on GitHub](https://github.com/jackobess)"
    )

# ------------------------------------------------------------------ en-tête
ui = rag.ui_texts(CFG, MODE)
# st.title(ui.get("title", "AskJack"))
st.markdown(f"<h1 style='text-align: center'>{ui.get('title', 'AskJack')}</h1>", unsafe_allow_html=True)
#if ui.get("subtitle"):
#    st.caption(ui["subtitle"])
if ui.get("subtitle"):
    sub = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", ui["subtitle"])
    st.markdown(f"<p style='text-align: center; opacity: 0.7; font-size: 0.9rem'>{sub}</p>",
                unsafe_allow_html=True)    
if ui.get("description"):
    st.write(ui["description"])

if ui.get("examples") and not ss.history:
    cols = st.columns(len(ui["examples"]))
    for col, ex in zip(cols, ui["examples"]):
        if col.button(ex):
            if ex.rstrip().endswith(("...", "…")):  # exemple à compléter -> zone de saisie, pas d'envoi
                ss.draft = ex
            else:
                ss.pending = ex


# ------------------------------------------------------------------ affichage d'un échange
def source_label(s: dict) -> str:
    proj = f"P{s['project_id']}" if s.get("project_id") is not None else "Général"
    return f"{proj} · {s['label']} · {Path(s['source_path']).name}"


MSG_LABELS = {"system": "Système", "human": "Utilisateur"}


def show_messages(messages: list):
    for msg in messages:
        st.write(f"**{MSG_LABELS.get(msg.type, msg.type)}** · {len(msg.content)} car.")
        st.code(msg.content, language=None, wrap_lines=True)


def show_debug(res: dict):
    m = res.get("metrics") or {}
    with st.expander("🛠️ Debug"):
        t_sum, t_router, t_prompt = st.tabs(["Résumé", "Routeur (get_intent)", "Prompt final"])

        with t_sum:
            st.write(f"**Type de réponse :** {res.get('response_type')} · **mode :** {res['mode']}")
            st.write("**Filtres :**", res.get("filters"))
            if res.get("forced_skipped"):
                st.write("**Forcés écartés (taille) :**", res["forced_skipped"])
            st.write("**Métriques :**")
            st.dataframe(pd.DataFrame([m]), hide_index=True)
            if res["sources"]:
                st.write("**Chunks :**")
                st.caption(f"Ligne SOURCES brute : {res.get('sources_line')!r} → rangs cités : "
                           f"{res.get('sources_cited')}")
                st.dataframe(pd.DataFrame(res["sources"])[["rank", "cited", "origin", "distance", "doc_type",
                                                           "project_id", "chunk_id"]],
                             hide_index=True)

        with t_router:
            router = res.get("router")
            if not router:
                st.caption("Routeur non appelé (filtres explicites ou use_router: false).")
            else:
                st.caption(f"{m.get('router_s')} s · {m.get('router_in')} tokens in / {m.get('router_out')} out")
                show_messages(router["messages"])
                st.write("**Réponse brute**")
                st.code(router["raw"] or "— aucune (appel en échec)", language="json", wrap_lines=True)
                st.write("**Intent retenu** (après nettoyage)")
                st.json({k: v for k, v in (res.get("intent") or {}).items() if k != "usage"})

        with t_prompt:
            if not res["messages"]:
                st.caption("Pas de génération : réponse toute faite.")
            else:
                st.caption(f"{m.get('model')} · {m.get('gen_s')} s · {m.get('gen_in')} tokens in / "
                           f"{m.get('gen_out')} out · finish_reason : {m.get('finish_reason')}")
                show_messages(res["messages"])
            if res.get("thinking"):
                st.write("**Raisonnement du modèle**")
                st.code(res["thinking"], language=None, wrap_lines=True)


def show_exchange(question: str, res: dict):
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        st.markdown(res["answer"])
        if res.get("response_type") == "rag" and res["sources"]:
            cited = res.get("sources_cited")                # None = ligne SOURCES absente -> tout le contexte
            shown = res["sources"] if cited is None else [s for s in res["sources"] if s.get("cited")]
            if shown:                                       # [] = le modèle n'a utilisé aucune source
                with st.expander("📚 Sources"):
                    if cited is None:
                        st.caption("Sources du contexte (non filtrées)")
                    for lbl in dict.fromkeys(source_label(s) for s in shown):
                        st.write("-", lbl)
        if DEBUG:
            show_debug(res)


for item in ss.history:
    show_exchange(item["question"], item["res"])


def scroll_to_last_exchange(nonce: int):
    """Ramène la vue sur la dernière question/réponse (le nonce force la ré-exécution du script)."""
    components.html(f"""<script>
      // nonce {nonce}
      setTimeout(() => {{
        const msgs = window.parent.document.querySelectorAll('[data-testid="stChatMessage"]');
        if (msgs.length >= 2) msgs[msgs.length - 2].scrollIntoView({{behavior: "auto", block: "start"}});
      }}, 1200);   // après le rendu Streamlit (sinon écrasé)
    </script>""", height=0)


if ss.scroll:
    scroll_to_last_exchange(ss.n_questions)
    ss.scroll = False

# ------------------------------------------------------------------ saisie
limit_reached = ss.n_questions >= MAX_Q

if ss.draft is not None and not limit_reached:     # exemple « ... » : à compléter puis envoyer
    with st.form("draft_form"):
        draft_text = st.text_area("Complétez la question :" if MODE == "recrut" else "Complète la question :",
                                  value=ss.draft, height=200)
        c_send, c_cancel = st.columns(2)
        send = c_send.form_submit_button("Envoyer")
        cancel = c_cancel.form_submit_button("Annuler")
    if send and draft_text.strip():
        ss.pending, ss.draft = draft_text.strip(), None
    elif cancel:
        ss.draft = None
        st.rerun()

typed = st.chat_input("Votre question…" if MODE == "recrut" else "Ta question ou une annonce…",
                      disabled=limit_reached)
if limit_reached:
    st.info(f"Limite de {MAX_Q} questions atteinte pour cette session. Merci de votre visite !")

via_example = not typed and ss.pending is not None   # bouton exemple (envoyé tel quel ou complété)
question = typed or ss.pending
ss.pending = None


def client_session() -> dict:
    """Infos de la visite pour le journal, relues à chaque question (st.context peut être vide au 1er run)."""
    try:
        ctx = st.context
        return journal.client_info(ctx.headers, getattr(ctx, "ip_address", None), getattr(ctx, "locale", None),
                                   getattr(ctx, "timezone", None), ss.src, ss.started_at)
    except Exception:
        return {"started_at": ss.started_at, "src": ss.src}


if question and not limit_reached:
    ss.n_questions += 1
    t0 = time.perf_counter()
    try:
        with st.spinner("AskJack réfléchit…"):
            res = rag.ask(question, CFG, VS, load_llm(ss.model if DEBUG_ALLOWED else DEFAULT_MODEL),
                          mode=MODE, k=ss.top_k if DEBUG_ALLOWED else None,
                          router_llm=load_llm(DEFAULT_MODEL))
    except Exception as e:
        res = {"answer": "⚠️ Une erreur est survenue, merci de réessayer dans un instant.",
               "response_type": "error", "mode": MODE, "intent": None, "filters": None,
               "forced_skipped": [], "sources": [], "messages": [],
               "metrics": {"error": repr(e), "total_s": round(time.perf_counter() - t0, 3)}}

    ss.history.append({"question": question, "res": res})
    ss.log.append({"horodatage": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "mode": MODE,
                   "question": question, "response_type": res.get("response_type"),
                   "intent": (res.get("intent") or {}).get("intent"), **res["metrics"]})
    if journal.enabled():                            # Neon, si DATABASE_URL défini
        journal.log_question(ss.session_id, DEBUG_ALLOWED, MODE, question, res, session=client_session(),
                             question_no=ss.n_questions, via_example=via_example)
    ss.scroll = True
    st.rerun()
