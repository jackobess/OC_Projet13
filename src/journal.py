"""AskJack — journal persistant des questions dans Neon (PostgreSQL), table askjack_log.

Actif seulement si DATABASE_URL est défini (.env en local, secrets sur Streamlit Cloud).
L'insertion part dans un thread : la réponse n'attend pas Neon (réveil du compute ~1 s après inactivité).
Une erreur de journal est écrite dans les logs et n'interrompt jamais l'app.
Infos client déduites localement (User-Agent, fuseau, langue) : aucun appel à un service externe.
"""
import ipaddress
import os
import re
import sys
import threading
from pathlib import Path

try:
    import psycopg
    from psycopg.types.json import Jsonb
except ImportError:                                # psycopg absent -> journal désactivé, l'app tourne quand même
    psycopg = None
    if os.getenv("DATABASE_URL"):
        print("[journal] psycopg non installé : journal désactivé", file=sys.stderr)

try:                                               # fuseau -> pays (pytz est installé avec pandas)
    import pytz
    _TZ_COUNTRY = {tz: cc for cc, tzs in pytz.country_timezones.items() for tz in tzs}
except Exception:
    _TZ_COUNTRY = {}

SQL = """
INSERT INTO askjack_log (session_id, started_at, src, device, browser, os, locale, timezone, country,
                         ip_address, question_no, via_example, debug, mode, question, answer,
                         response_type, intent, model, sources, total_s, tot_in, tot_out, error, metrics)
VALUES (%(session_id)s, %(started_at)s, %(src)s, %(device)s, %(browser)s, %(os)s, %(locale)s, %(timezone)s,
        %(country)s, %(ip_address)s, %(question_no)s, %(via_example)s, %(debug)s, %(mode)s, %(question)s,
        %(answer)s, %(response_type)s, %(intent)s, %(model)s, %(sources)s, %(total_s)s, %(tot_in)s,
        %(tot_out)s, %(error)s, %(metrics)s)
"""
SESSION_KEYS = ("started_at", "src", "device", "browser", "os", "locale", "timezone", "country", "ip_address")


# ================================================================ infos client
BOT_RE = re.compile(r"bot|crawl|spider|slurp|headless|preview|python|curl|wget", re.I)
BROWSERS = [("Edge", r"Edg/"), ("Opera", r"OPR/|Opera"), ("Samsung", r"SamsungBrowser"),      # ordre important :
            ("Firefox", r"Firefox/|FxiOS"), ("Chrome", r"Chrome/|CriOS"), ("Safari", r"Version/.*Safari/")]
OSES = [("iOS", r"iPhone|iPad|iPod"), ("Android", r"Android"), ("Windows", r"Windows"),    # Chrome contient
        ("ChromeOS", r"CrOS"), ("macOS", r"Mac OS X|Macintosh"), ("Linux", r"Linux")]       # « Safari », etc.


def parse_user_agent(ua: str | None) -> tuple[str | None, str | None, str | None]:
    """(device, browser, os) — device = mobile | tablet | desktop | bot."""
    if not ua:
        return None, None, None
    if BOT_RE.search(ua):
        device = "bot"
    elif re.search(r"iPad|Tablet", ua) or ("Android" in ua and "Mobile" not in ua):
        device = "tablet"
    elif re.search(r"Mobi|iPhone|iPod", ua):
        device = "mobile"
    else:
        device = "desktop"
    first = lambda pairs: next((name for name, rx in pairs if re.search(rx, ua)), "autre")
    return device, first(BROWSERS), first(OSES)


def client_ip(headers, ip):
    """1re IP de X-Forwarded-For (vrai client derrière un proxy), sinon st.context.ip_address ; None si invalide."""
    fwd = (headers.get("X-Forwarded-For") or "").split(",")[0] if headers else ""
    for cand in (fwd, ip):
        try:
            if cand:
                return ipaddress.ip_address(str(cand).strip())
        except ValueError:
            continue
    return None


def country_from(tz: str | None, locale: str | None) -> str | None:
    """Pays du fuseau du navigateur (Europe/Paris -> FR), à défaut région de la langue (fr-FR -> FR)."""
    if tz and tz in _TZ_COUNTRY:
        return _TZ_COUNTRY[tz]
    m = re.search(r"[-_]([A-Za-z]{2})$", locale or "")
    return m.group(1).upper() if m else None


def client_info(headers, ip, locale, tz, src, started_at) -> dict:
    """Colonnes « session » du journal, à partir des valeurs brutes de st.context."""
    device, browser, os_ = parse_user_agent(headers.get("User-Agent") if headers else None)
    return {"started_at": started_at, "src": str(src)[:60] if src else None,
            "device": device, "browser": browser, "os": os_, "locale": locale, "timezone": tz,
            "country": country_from(tz, locale), "ip_address": client_ip(headers, ip)}


# ================================================================ écriture
def enabled() -> bool:
    return psycopg is not None and bool(os.getenv("DATABASE_URL"))


def _insert(row: dict) -> None:
    try:
        with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=10) as conn:   # commit à la sortie
            conn.execute(SQL, row)
    except Exception as e:
        print(f"[journal] insertion échouée : {e!r}", file=sys.stderr)


def log_question(session_id, debug: bool, mode: str, question: str, res: dict,
                 session: dict | None = None, question_no: int | None = None, via_example: bool = False) -> None:
    """1 ligne par question. sources = fichiers cités par le modèle ;
    [] = « aucune », NULL = pas de filtrage (ligne SOURCES absente, réponse toute faite, erreur)."""
    if not enabled():
        return
    try:
        _start(session_id, debug, mode, question, res, session or {}, question_no, via_example)
    except Exception as e:                         # même la préparation de la ligne ne doit rien casser
        print(f"[journal] ligne non préparée : {e!r}", file=sys.stderr)


def _start(session_id, debug, mode, question, res, session, question_no, via_example) -> None:
    m = res.get("metrics") or {}
    cited = res.get("sources_cited")
    files = None
    if cited is not None:
        files = list(dict.fromkeys(Path(s["source_path"]).name
                                   for s in res.get("sources") or [] if s.get("cited")))
    row = {
        "session_id": session_id,
        **{k: session.get(k) for k in SESSION_KEYS},
        "question_no": question_no,
        "via_example": bool(via_example),
        "debug": debug,
        "mode": mode,
        "question": question,
        "answer": res.get("answer"),
        "response_type": res.get("response_type"),
        "intent": (res.get("intent") or {}).get("intent"),
        "model": m.get("model"),
        "sources": files,
        "total_s": m.get("total_s"),
        "tot_in": m.get("tot_in"),
        "tot_out": m.get("tot_out"),
        "error": m.get("error"),
        "metrics": Jsonb(m),                       # toutes les métriques, même celles ajoutées plus tard
    }
    threading.Thread(target=_insert, args=(row,), daemon=True).start()
