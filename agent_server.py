import asyncio
import json
import os
import re
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import json as _json
import re as _re
from collections import deque
from difflib import SequenceMatcher
import html
import re as _regex

import httpx
import xml.etree.ElementTree as ET
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import warehouse

# Optional embedding + FAISS for semantic search
def _load_embeddings():
    global _FAISS_INDEX, _FAISS_META, _EMB_MODEL
    if not ENABLE_EMBEDDINGS:
        return
    if _FAISS_INDEX is not None and _FAISS_META is not None and _EMB_MODEL is not None:
        return
    if not (FAISS_INDEX_PATH.exists() and FAISS_META_PATH.exists()):
        logger.warning("FAISS index or meta not found; skipping embeddings")
        return
    try:
        import faiss  # type: ignore
        from sentence_transformers import SentenceTransformer  # type: ignore

        _FAISS_INDEX = faiss.read_index(str(FAISS_INDEX_PATH))
        _FAISS_META = json.loads(FAISS_META_PATH.read_text(encoding="utf-8"))
        _EMB_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info("Loaded FAISS index with %s vectors", _FAISS_INDEX.ntotal)
    except Exception:
        logger.exception("Failed to load FAISS index; disabling embeddings")
        _FAISS_INDEX = None
        _FAISS_META = None
        _EMB_MODEL = None
from content_fetcher import (
    extract_urls,
    fetch_discord_channel,
    fetch_github_repos,
    fetch_blog_site,
    fetch_twitter_content,
    fetch_url_content,
    USER_AGENT,
)

BASE_DIR = Path(__file__).parent
UI_DIR = BASE_DIR / "ui"
CONFIG_PATH = Path(os.getenv("AGENT_CONFIG_PATH", BASE_DIR / "config.json"))
SOURCES_PATH = Path(os.getenv("AGENT_SOURCES_PATH", BASE_DIR / "sources.json"))
SYSTEM_PROMPT_PATH = Path(
    os.getenv("AGENT_SYSTEM_PROMPT_PATH", BASE_DIR / "system_prompt.md")
)
CACHE_PATH = Path(os.getenv("AGENT_CACHE_PATH", BASE_DIR / "cache.json"))
ENV_PATH = Path(os.getenv("AGENT_ENV_PATH", BASE_DIR / ".env"))
CACHE_READY = False
DATA_DIR = Path(os.getenv("AGENT_DATA_DIR", BASE_DIR / "data"))
CORPUS_PATH = Path(os.getenv("AGENT_CORPUS_PATH", DATA_DIR / "corpus.jsonl"))
_CORPUS_CACHE: Dict[str, Any] = {"mtime": None, "entries": None}
_FAISS_INDEX = None
_FAISS_META = None
_EMB_MODEL = None

# Recent memory for novelty/anti-repeat
RECENT_RESPONSES = deque(maxlen=5)
RECENT_USED_IDX = deque(maxlen=100)
GREET_VARIANTS = [
    "I’m ready—what topic or source (repo/blog/tweets) should I analyze?",
    "Tell me the topic or source you want me to dig into (repo/blog/tweets).",
    "What do you want analyzed? Mention a repo, blog, or tweets.",
]
GREET_COUNTER = 0
CORPUS_TABLE: List[Dict[str, Any]] = []
SESSION_USED_IDS: set = set()
TAG_RE = re.compile(r"<[^>]+>")
BAD_CONTENT_MARKERS = [
    "scriptloadfailure",
    "button[type=submit]",
    "html,body{height",
    "placeholder svg",
]


def _looks_malformed(text: str) -> bool:
    if not isinstance(text, str):
        return True
    lower = text.lower()
    return any(m in lower for m in BAD_CONTENT_MARKERS)


def _fallback_summary(evidence_lines: List[str]) -> str:
    """Construct a simple summary from evidence when the model response is empty or filtered."""
    bullets = []
    for line in evidence_lines[:5]:
        frag = line.split(":", 1)[-1].strip()
        if not frag:
            continue
        bullets.append(f"- {frag[:200]}")
    if not bullets:
        return "Summary: No additional details available."
    return "Summary:\n" + "\n".join(bullets)


def _sanitize_for_twitter(text: str) -> str:
    """Strip links/markdown, remove bullets, and enforce 100-230 chars."""
    if not isinstance(text, str):
        return ""
    # Remove markdown links and plain URLs
    text = _regex.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = _regex.sub(r"https?://\S+", "", text)
    # Remove bullets/asterisks
    text = text.replace("*", " ").replace("•", " ").replace(" -", " ")
    # Collapse whitespace
    text = " ".join(text.split())
    # Split into sentences and keep up to 3 short ones
    sentences = _regex.split(r"(?<=[.!?])\s+", text)
    clean = []
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(s) > 230:
            s = s[:230].rstrip() + "…"
        clean.append(s)
        if len(clean) >= 3:
            break
    final = "\n".join(clean)
    if len(final) < 100 and clean:
        # If too short, join first two sentences if available
        final = " ".join(clean[:2]).strip()
    return final[:230]


def _clean_snippet(text: str, title: str, src: str) -> str:
    """Lightly clean evidence snippets to avoid noisy schema/links."""
    if not isinstance(text, str):
        return title
    # Skip obvious binary garble
    if any(ch in text for ch in ["�", "\x89PNG", "\xff\xd8", "\x00\x00\x00"]):
        return title or "Blog post"
    if src == "blog" and ("@context" in text or text.strip().startswith("{") or text.count("{") > 2):
        # Strip common JSON/schema noise but keep some content
        cleaned = text
        cleaned = _regex.sub(r"[{}\[\]\"]", " ", cleaned)
        cleaned = _regex.sub(
            r"\b(@context|@type|publisher|name|url|logo|image|author|person|organization|article|content|images)\b",
            " ",
            cleaned,
            flags=_regex.IGNORECASE,
        )
        cleaned = _regex.sub(r"https?://\S+", " ", cleaned)
        cleaned = " ".join(cleaned.split())
        if len(cleaned) < 50:
            return title or "Blog post"
        return cleaned[:400]
    # Strip markdown links and URLs
    text = _regex.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = _regex.sub(r"https?://\S+", "", text)
    text = " ".join(text.split())
    if len(text) < 20:
        return title or text
    return text[:400]


def _extract_meta_description(html_text: str) -> str:
    """Extract <meta name="description" content="..."> from HTML if present."""
    if not isinstance(html_text, str):
        return ""
    m = _regex.search(r'<meta\\s+name=["\\\']description["\\\']\\s+content=["\\\']([^"\\\']+)["\\\']', html_text, flags=_regex.IGNORECASE)
    if m:
        return m.group(1).strip()
    return ""
DISABLE_LIVE_FETCH = os.getenv("AGENT_DISABLE_LIVE_FETCH", "1").lower() in ("1", "true", "yes", "on")
SKIP_CONTEXT = False  # always include context (corpus/cache)
# Context controls
CONTEXT_MAX_CHARS = int(os.getenv("AGENT_CONTEXT_MAX_CHARS", "40000"))
CONTEXT_TOP_K = int(os.getenv("AGENT_CONTEXT_TOP_K", "50"))
WEIGHT_KEYWORD = float(os.getenv("AGENT_SELECT_KEYWORD_WEIGHT", "2.0"))
WEIGHT_RECENCY = float(os.getenv("AGENT_SELECT_RECENCY_WEIGHT", "1.0"))
ENABLE_EMBEDDINGS = os.getenv("ENABLE_EMBEDDINGS", "0").lower() in ("1", "true", "yes", "on")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
FAISS_INDEX_PATH = Path(os.getenv("FAISS_INDEX_PATH", DATA_DIR / "faiss.index"))
FAISS_META_PATH = Path(os.getenv("FAISS_META_PATH", DATA_DIR / "faiss_meta.json"))
CONTEXT_MODE = os.getenv("AGENT_CONTEXT_MODE", "auto")  # auto|full|summary
logger = logging.getLogger("agent_server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Simple structured log helper
def log_event(event: str, **kwargs):
    try:
        payload = {"event": event, **kwargs}
        logger.info(json.dumps(payload))
    except Exception:
        logger.info(f"{event} {kwargs}")


def load_config() -> Dict[str, Any]:
    defaults = {
        "model": os.getenv("AGENT_MODEL_NAME", "Qwen/Qwen3-1.7B"),
        "upstream_url": os.getenv(
            "PARALLAX_CHAT_ENDPOINT", "http://localhost:3001/v1/chat/completions"
        ),
        "port": int(os.getenv("PORT", "3005")),
        "ui": {
            "title": "Workspace Agent",
            "subtitle": "Parallax-backed chat UI (model configurable)",
        },
        "sources": {
            "fixed_urls": [],
            "discord": {"token_env": "DISCORD_TOKEN", "channels": []},
            "github": {
                "token_env": "GITHUB_TOKEN",
                "org": None,
                "user": None,
                "include": [],
                "exclude": [],
                "limit": 50,
            },
            "blogs": [],
        },
    }
    # Base config
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            defaults.update({k: v for k, v in data.items() if v is not None})
            if isinstance(data.get("ui"), dict):
                defaults["ui"].update(data["ui"])
            if isinstance(data.get("sources"), dict):
                defaults["sources"].update(
                    {k: v for k, v in data["sources"].items() if v is not None}
                )
        except Exception:
            pass
    # Optional sources override file
    if SOURCES_PATH.exists():
        try:
            with open(SOURCES_PATH, "r", encoding="utf-8") as f:
                sources_data = json.load(f)
            if isinstance(sources_data, dict):
                defaults["sources"].update(
                    {k: v for k, v in sources_data.items() if v is not None}
                )
        except Exception:
            pass
    return defaults


def load_system_prompt() -> str:
    if SYSTEM_PROMPT_PATH.exists():
        try:
            return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    return ""


def load_env_file():
    """Load simple KEY=VALUE lines from .env into os.environ (no external deps)."""
    if not ENV_PATH.exists():
        return
    try:
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


def load_cache() -> Dict[str, Any]:
    if CACHE_PATH.exists():
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(data: Dict[str, Any]) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        # best effort; ignore cache write failures
        pass


def truncate(text: str, limit: int) -> str:
    if not isinstance(text, str):
        return ""
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


def build_context_summary(data: Dict[str, Any]) -> str:
    parts: List[str] = []

    repos = (data.get("github") or {}).get("repos") or []
    if repos:
        repo_lines = []
        for repo in repos[:8]:
            name = repo.get("name")
            desc = repo.get("description") or ""
            stars = repo.get("stargazers_count")
            pushed = repo.get("pushed_at")
            meta = []
            if stars is not None:
                meta.append(f"★{stars}")
            if pushed:
                meta.append(f"updated {pushed}")
            line = f"- {name}: {truncate(desc, 140)}"
            if meta:
                line += f" ({', '.join(meta)})"
            repo_lines.append(line)
        parts.append("GitHub (cached):\n" + "\n".join(repo_lines))

    blogs = data.get("blogs") or []
    if blogs:
        blog_lines = []
        for blog in blogs:
            if not isinstance(blog, dict):
                continue
            for art in (blog.get("articles") or []):
                title = art.get("title") or ""
                snip = truncate(art.get("snippet") or "", 280)
                blog_lines.append(f"- {title}: {snip}")
        if blog_lines:
            parts.append("Blogs (cached, all articles):\n" + "\n".join(blog_lines))

    discord_entries = data.get("discord") or []
    discord_msgs = []
    for entry in discord_entries:
        for msg in entry.get("messages", []) or []:
            author = msg.get("author") or "user"
            content = truncate(msg.get("content") or "", 200)
            if content:
                discord_msgs.append(f"- {author}: {content}")
    if discord_msgs:
        parts.append("Discord (recent):\n" + "\n".join(discord_msgs[-6:]))

    twitter_corpus = data.get("twitter_corpus") or ""
    if twitter_corpus:
        snippets = twitter_corpus.split("\n---\n")
        selected = [truncate(s.strip(), 200) for s in snippets[:4] if s.strip()]
        if selected:
            parts.append("Twitter (recent links):\n" + "\n".join(f"- {s}" for s in selected))

    return "\n\n".join(parts).strip()


THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def clean_content(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return THINK_RE.sub("", text).strip()


def _normalize_cached_sources(cache: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce on-disk cache into the same shape as fetch_sources_internal returns."""
    result: Dict[str, Any] = {
        "urls": [],
        "discord": [],
        "github": {},
        "blogs": [],
        "twitter_corpus": "",
        "twitter_count": 0,
        "twitter_bot": {},
    }
    if not isinstance(cache, dict):
        return result

    gh = cache.get("github")
    if isinstance(gh, dict):
        data = gh.get("data")
        if isinstance(data, dict):
            result["github"] = data

    blogs = cache.get("blogs")
    if isinstance(blogs, dict):
        for entry in blogs.values():
            data = entry.get("data") if isinstance(entry, dict) else entry
            if isinstance(data, dict):
                result["blogs"].append(data)

    tw_bot = cache.get("twitter_bot")
    if isinstance(tw_bot, dict):
        result["twitter_bot"] = {"entries": tw_bot.get("entries") or []}

    return result


def _load_corpus_entries() -> List[Dict[str, Any]]:
    """Load corpus.jsonl if present with simple mtime cache."""
    if not CORPUS_PATH.exists():
        return []
    mtime = CORPUS_PATH.stat().st_mtime
    if _CORPUS_CACHE.get("mtime") == mtime:
        return _CORPUS_CACHE.get("entries") or []
    entries: List[Dict[str, Any]] = []
    try:
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except Exception:
                    continue
        _CORPUS_CACHE["mtime"] = mtime
        _CORPUS_CACHE["entries"] = entries
    except Exception:
        return []
    return entries


def _load_corpus_table() -> List[Dict[str, Any]]:
    """Build an in-memory table with summary/full fields and usage counters."""
    global CORPUS_TABLE
    if CORPUS_TABLE:
        return CORPUS_TABLE
    raw = _load_corpus_entries()
    table: List[Dict[str, Any]] = []
    for idx, e in enumerate(raw):
        src = (e.get("source") or "").lower()
        content = e.get("content") or ""
        if not isinstance(content, str):
            continue
        title = e.get("title") or e.get("repo") or e.get("path") or src
        url = e.get("url")
        fetched_at = e.get("fetched_at")
        type_ = e.get("type") or ""
        row = {
            "id": idx,
            "source": src,
            "title": title,
            "url": url,
            "content_full": content if "full" in type_ or "summary" not in type_ else "",
            "content_summary": content if "summary" in type_ else "",
            "tags": [],
            "fetched_at": fetched_at,
            "used_count": 0,
            "type": type_,
        }
        # If no summary/full split, mirror into both for convenience
        if not row["content_full"]:
            row["content_full"] = content
        if not row["content_summary"]:
            row["content_summary"] = content[:400]
        table.append(row)
    CORPUS_TABLE = table
    try:
        warehouse.init_db()
        warehouse.upsert_sources(CORPUS_TABLE)
        warehouse.generate_facts_for_sources()
    except Exception:
        logger.warning("Failed to upsert corpus into warehouse", exc_info=True)
    return CORPUS_TABLE


def log_corpus_health():
    """Log corpus counts and obvious gaps (empty or malformed content)."""
    table = _load_corpus_table()
    if not table:
        logger.info("Corpus: empty (no entries)")
        return
    by_source: Dict[str, int] = {}
    empty = 0
    for row in table:
        src = row.get("source") or "unknown"
        by_source[src] = by_source.get(src, 0) + 1
        txt = row.get("content_summary") or row.get("content_full") or ""
        if not isinstance(txt, str) or len(txt.strip()) < 20 or _looks_malformed(txt):
            empty += 1
    try:
        wh_counts = warehouse.counts()
    except Exception:
        wh_counts = {}
    logger.info(
        f"Corpus: {len(table)} entries; by_source={by_source}; empty_or_malformed={empty}; warehouse={wh_counts}"
    )


async def _fetch_url_text(url: str, max_len: int = 4000) -> str:
    """Best-effort fetch of a URL for missing content."""
    if not url:
        return ""
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=None)) as client:
            resp = await client.get(url, headers={"User-Agent": USER_AGENT})
            if resp.status_code >= 400:
                return ""
            raw = resp.text or ""
            raw = _regex.sub(r"<(script|style)[^>]*?>.*?</\\1>", " ", raw, flags=_regex.IGNORECASE | _regex.DOTALL)
            text = TAG_RE.sub(" ", raw)
            text = html.unescape(text)
            text = " ".join(text.split())
            return text[:max_len]
    except Exception:
        return ""


async def _hydrate_blog_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """If a blog row contains only schema/low-value text, fetch the full page and replace content."""
    src = (row.get("source") or "").lower()
    if src != "blog":
        return row
    content = row.get("content_summary") or row.get("content_full") or ""
    url = row.get("url") or ""
    looks_schema = isinstance(content, str) and (
        "@context" in content or content.strip().startswith("{") or content.count("{") > 2
    )
    if (looks_schema or len(str(content)) < 120) and url:
        fetched = await _fetch_url_text(url, max_len=6000)
        if fetched and len(fetched.strip()) > 120:
            row["content_full"] = fetched
            row["content_summary"] = fetched[:500]
    return row


async def _fetch_latest_blogs(limit: int = 3) -> List[Dict[str, Any]]:  # pragma: no cover - network
    """Fetch latest blogs from RSS as a fallback when corpus has only schema/tag pages."""
    rss_url = "https://blog.gensyn.ai/rss/"
    out: List[Dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=None)) as client:
            resp = await client.get(rss_url, headers={"User-Agent": USER_AGENT})
            if resp.status_code >= 400:
                return out
            root = ET.fromstring(resp.text)
            items = root.findall(".//item") or []
            for item in items[:limit]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                desc = (item.findtext("description") or "").strip()
                meta_desc = ""
                stripped = ""
                if link:
                    try:
                        resp_page = await client.get(link, headers={"User-Agent": USER_AGENT})
                        if resp_page.status_code < 400:
                            raw_html = resp_page.text or ""
                            meta_desc = _extract_meta_description(raw_html)
                            raw_html = _regex.sub(r"<(script|style)[^>]*?>.*?</\\1>", " ", raw_html, flags=_regex.IGNORECASE | _regex.DOTALL)
                            stripped = TAG_RE.sub(" ", raw_html)
                            stripped = html.unescape(" ".join(stripped.split()))
                    except Exception:
                        meta_desc = ""
                        stripped = ""
                text_raw = meta_desc or stripped or desc or title
                text = _clean_snippet(text_raw, title, "blog")
                if "@context" in text:
                    text = title
                out.append(
                    {
                        "text": f"{title}: {text}",
                        "src": "blog",
                        "idx": None,
                        "url": link,
                        "row": {"title": title, "url": link, "content_summary": text, "source": "blog"},
                    }
                )
    except Exception:
        return out
    return out

def _embedding_top_k(query: str, entries: List[Dict[str, Any]], k: int = 20) -> Dict[int, float]:
    """Return mapping of corpus idx -> score using FAISS semantic similarity."""
    if not ENABLE_EMBEDDINGS or _FAISS_INDEX is None or _EMB_MODEL is None:
        return {}
    try:
        import faiss  # type: ignore

        vec = _EMB_MODEL.encode(query).astype("float32")
        faiss.normalize_L2(vec.reshape(1, -1))
        scores, idxs = _FAISS_INDEX.search(vec.reshape(1, -1), k)
        id_map = _FAISS_META.get("ids") if isinstance(_FAISS_META, dict) else None
        out = {}
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            corpus_idx = id_map[idx] if id_map and idx < len(id_map) else idx
            out[corpus_idx] = float(score)
        return out
    except Exception:
        logger.exception("Embedding search failed; ignoring embeddings for this query")
        return {}


def _select_corpus(entries: List[Dict[str, Any]], keywords: List[str], max_chars: int) -> str:
    """Hybrid selector: keyword + recency scoring with source-aware caps, returns text blob."""
    entries_scored = _select_entries(entries, keywords, max_chars)
    return "\n\n".join([e["text"] for e in entries_scored])


    def _select_entries(entries: List[Dict[str, Any]], keywords: List[str], max_chars: int) -> List[Dict[str, Any]]:
        """Hybrid selector returning structured entries with scoring; uses embeddings if enabled."""
        if not entries:
            return []

    def _ts(e: Dict[str, Any]) -> float:
        ts = e.get("fetched_at")
        if not ts:
            return 0.0
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
        except Exception:
            return 0.0

    def _kw_score(text: str, terms: List[str]) -> float:
        if not terms:
            return 0.0
        hay = text.lower()
        hits = sum(1 for t in terms if t and t in hay)
        return hits / max(1, len(terms))

    kws = [k.lower() for k in keywords if k]
    include_twitter = any(k in {"tweet", "tweets", "twitter", "x", "x.com"} for k in kws)
    blog_focus = any(k in {"blog", "blogs", "article", "articles"} for k in kws)

    emb_scores: Dict[int, float] = {}
    if ENABLE_EMBEDDINGS:
        _load_embeddings()
        emb_scores = _embedding_top_k(" ".join(kws) or "".join(kws), entries, k=CONTEXT_TOP_K)

    scored: List[Dict[str, Any]] = []
    now_ts = datetime.utcnow().timestamp()

    for idx, entry in enumerate(entries):
        src = (entry.get("source") or "").lower()
        if src not in {"twitter", "blog", "github", "discord", "url"}:
            continue
        content = entry.get("content") or ""
        # Skip empty or placeholder/malformed content
        if not isinstance(content, str) or len(content.strip()) < 20 or _looks_malformed(content):
            continue
        title = entry.get("title") or entry.get("repo") or entry.get("path") or src
        url = entry.get("url") or ""
        url_hint = f" [{url}]" if url else ""
        text = f"{title}{url_hint}: {content}".strip()
        if not text:
            continue

        kw_s = _kw_score(f"{title} {content} {url}", kws)
        rec_ts = _ts(entry)
        rec_s = 0.0
        if rec_ts:
            diff = max(1.0, now_ts - rec_ts)
            rec_s = 1.0 / (diff ** 0.5)

        emb_s = emb_scores.get(idx, 0.0)

        score = WEIGHT_KEYWORD * kw_s + WEIGHT_RECENCY * rec_s
        if emb_s:
            score += emb_s
        if src == "twitter" and rec_s > 0:
            score *= 1.1

        if kws and kw_s == 0 and not emb_s:
            if not (include_twitter and src == "twitter"):
                continue

        scored.append({"score": score, "src": src, "text": text, "url": url, "title": title, "idx": idx})

    scored.sort(key=lambda x: x["score"], reverse=True)
    scored = scored[:CONTEXT_TOP_K]

    caps = {"twitter": 200, "blog": 200, "github": 200, "discord": 100, "url": 50}
    order = ["twitter", "blog", "github", "discord", "url"]
    if blog_focus:
        order = ["blog", "twitter", "github", "discord", "url"]
    per_entry_limit = 40000  # avoid one huge entry blocking others

    selected: List[Dict[str, Any]] = []
    total = 0
    taken_per_src: Dict[str, int] = {k: 0 for k in caps}

    recent_idx_set = set(RECENT_USED_IDX)
    preferred = [x for x in scored if x["idx"] not in recent_idx_set]
    fallback = [x for x in scored if x["idx"] in recent_idx_set]
    scored_ordered = preferred + fallback

    for src in order:
        cap = caps.get(src, 3)
        for item in (x for x in scored_ordered if x["src"] == src):
            if taken_per_src[src] >= cap:
                continue
            text = item["text"]
            if len(text) > per_entry_limit:
                text = text[:per_entry_limit]
            if total + len(text) > max_chars:
                break
            out = dict(item)
            out["text"] = text
            selected.append(out)
            total += len(text)
            taken_per_src[src] += 1
        if total >= max_chars:
            break

    return selected


async def _select_from_table(query: str, max_chars: int, caps: Optional[Dict[str, int]] = None, hydrate_missing: bool = False, prefer_unused: bool = False) -> List[Dict[str, Any]]:
    """Table-aware selector: keyword+recency+embeddings, prefer low used_count, per-source caps."""
    table = _load_corpus_table()
    if not table:
        return []
    # Add facts-first: pull concise facts from warehouse to enrich retrieval
    facts = []
    try:
        facts = warehouse.query_facts(query, limit=30)
    except Exception:
        facts = []

    q_lower = query.lower()
    kws = [k.lower() for k in q_lower.split() if k]
    include_twitter = any(k in {"tweet", "tweets", "twitter", "x", "x.com"} for k in kws)
    blog_focus = any(k in {"blog", "blogs", "article", "articles"} for k in kws)
    emb_scores = _embedding_top_k(query, table, k=CONTEXT_TOP_K) if ENABLE_EMBEDDINGS else {}
    now_ts = datetime.utcnow().timestamp()

    # If explicitly asking for the latest/last blog, prefer live RSS fallback; else use hydrated corpus
    if "last blog" in q_lower or "latest blog" in q_lower:
        # Try RSS first to avoid schema/image-only entries
        if not DISABLE_LIVE_FETCH:
            fallback_rss = await _fetch_latest_blogs(limit=5)
            if fallback_rss:
                return [
                    {
                        "text": b.get("text"),
                        "src": "blog",
                        "idx": b.get("idx"),
                        "url": b.get("url"),
                        "row": b.get("row") or {},
                    }
                    for b in fallback_rss
                    if b.get("text")
                ]
        blogs = []
        for r in table:
            if (r.get("source") or "").lower() != "blog":
                continue
            # Skip tag/sitemap/author URLs which tend to be schema-only
            url_val = r.get("url") or ""
            if any(seg in url_val for seg in ["/tag/", "/author/", "/sitemap"]):
                continue
            if url_val.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")):
                continue
            r = await _hydrate_blog_row(r)
            raw = r.get("content_summary") or r.get("content_full") or ""
            clean = _clean_snippet(raw, r.get("title") or "", "blog")
            if len(clean) < 80:
                continue
            blogs.append({"row": r, "score": 0.0, "text": f"{r.get('title')} [{r.get('url')}]: {clean}"})
        blogs_sorted = sorted(
            blogs,
            key=lambda x: (x["row"].get("fetched_at") or "", x["row"].get("id") or 0),
            reverse=True,
        )
        return [
            {"text": b["text"], "src": "blog", "idx": b["row"].get("id"), "url": b["row"].get("url"), "row": b["row"]}
            for b in blogs_sorted[:5]
        ]

    scored: List[Dict[str, Any]] = []
    for row in table:
        src = row.get("source")
        if src not in {"twitter", "blog", "github"}:
            continue
        url = row.get("url") or ""
        if src == "blog":
            try:
                row = await _hydrate_blog_row(row)
            except Exception:
                pass
        content = (
            row.get("content_summary")
            or row.get("content_full")
            or row.get("content")
            or ""
        )
        if _looks_malformed(content):
            continue
        if src == "blog" and len(str(content)) < 80:
            continue
        if (not isinstance(content, str) or len(content.strip()) < 20) and hydrate_missing and url:
            # Attempt to fetch if we only have a link
            content = await _fetch_url_text(url, max_len=2000)
            if content:
                row["content_full"] = content
                row["content_summary"] = content[:400]
        if not isinstance(content, str) or len(content.strip()) < 20:
            continue
        title = row.get("title") or src
        text = f"{title} [{url}]: {content}"

        kw_s = 0.0
        if kws:
            hay = f"{title} {content} {url}".lower()
            hits = sum(1 for t in kws if t in hay)
            kw_s = hits / max(1, len(kws))
        rec_s = 0.0
        fetched = row.get("fetched_at")
        if fetched:
            try:
                ts = datetime.fromisoformat(fetched.replace("Z", "+00:00")).timestamp()
                diff = max(1.0, now_ts - ts)
                rec_s = 1.0 / (diff ** 0.5)
            except Exception:
                pass
        emb_s = emb_scores.get(row["id"], 0.0)
        score = WEIGHT_KEYWORD * kw_s + WEIGHT_RECENCY * rec_s + emb_s
        if src == "twitter" and rec_s > 0:
            score *= 1.1
        if kws and kw_s == 0 and emb_s == 0:
            if not (include_twitter and src == "twitter"):
                continue
        scored.append({"row": row, "score": score, "text": text})

    # Sort by relevance first, then prefer lower used_count
    scored.sort(key=lambda x: (-x["score"], x["row"].get("used_count", 0)))

    # If no scored entries and query mentions blog, fallback to most recent blogs
    if not scored and "blog" in query.lower():
        fallback = sorted(
            [r for r in table if r.get("source") == "blog"],
            key=lambda r: r.get("fetched_at") or "",
            reverse=True,
        )[:caps.get("blog", 5) if caps else 5]
        for r in fallback:
            scored.append({"row": r, "score": 0.1, "text": f"{r.get('title')} [{r.get('url')}]: {r.get('content_summary') or r.get('content_full')}"})
    caps = caps or {"twitter": 100, "blog": 50, "github": 50}
    order = ["twitter", "blog", "github"]
    if blog_focus:
        order = ["blog", "twitter", "github"]
    if NO_CONTEXT_CAPS:
        caps = {k: 10000 for k in caps}  # effectively no cap per source
    per_entry_limit = 4000
    selected: List[Dict[str, Any]] = []
    total = 0
    taken_per_src = {k: 0 for k in caps}
    recent_set = set(RECENT_USED_IDX)
    for src in order:
        cap = caps.get(src, 5)
        pool = [x for x in scored if x["row"]["source"] == src]
        if prefer_unused:
            pool = [x for x in pool if x["row"]["id"] not in recent_set] + [x for x in pool if x["row"]["id"] in recent_set]
        for item in pool:
            if taken_per_src[src] >= cap:
                continue
            text = item["text"]
            if len(text) > per_entry_limit:
                text = text[:per_entry_limit]
            if total + len(text) > max_chars:
                break
            out = {
                "text": text,
                "src": src,
                "idx": item["row"].get("id"),
                "url": item["row"].get("url"),
                "row": item["row"],
            }
            selected.append(out)
            total += len(text)
            taken_per_src[src] += 1
        if total >= max_chars:
            break
    return selected


load_env_file()
CONFIG = load_config()
UPSTREAM_URL = CONFIG["upstream_url"]
MODEL_NAME = CONFIG["model"]
PORT = CONFIG["port"]
SYSTEM_PROMPT = load_system_prompt()
DEFAULT_UPSTREAM_TIMEOUT = float(os.getenv("AGENT_UPSTREAM_TIMEOUT", "120.0"))


# Helpers for LLM calls and JSON parsing
async def _call_llm(messages: List[Dict[str, Any]], timeout: Optional[float] = None) -> Dict[str, Any]:
    """Call upstream chat completion and return parsed JSON body."""
    payload = {"messages": messages, "stream": False}
    if MODEL_NAME and MODEL_NAME.lower() != "default":
        payload["model"] = MODEL_NAME
    read_timeout = timeout if timeout is not None else DEFAULT_UPSTREAM_TIMEOUT
    timeout_conf = httpx.Timeout(connect=10.0, read=read_timeout, write=20.0, pool=None)
    try:
        async with httpx.AsyncClient(timeout=timeout_conf) as client:
            resp = await client.post(UPSTREAM_URL, json=payload)
    except httpx.TimeoutException:
        return {"error": "Upstream timeout", "status": 504}
    except Exception as exc:
        return {"error": f"Upstream request failed: {exc}"}

    try:
        return resp.json()
    except Exception:
        return {"raw": resp.text, "status": resp.status_code, "status_code": resp.status_code}


def _extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort parse of JSON from model text (handles <think> etc.)."""
    if not isinstance(text, str):
        return None
    # Strip <think> blocks
    cleaned = THINK_RE.sub("", text)
    try:
        return _json.loads(cleaned)
    except Exception:
        pass
    # Fallback: find first { ... }
    m = _re.search(r"\{.*\}", cleaned, _re.DOTALL)
    if not m:
        return None
    try:
        return _json.loads(m.group(0))
    except Exception:
        return None

app = FastAPI(title="Parallax Agent UI", version="0.1.0")


@app.post("/api/chat")
async def chat_endpoint(request: Request):
    """Auto-fetch context, inject into prompt, and proxy to the Parallax chat endpoint (non-streaming, cleaned)."""
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    # -------- Mode selection: fast | light | full --------
    user_messages = payload.get("messages") or []
    user_texts = [m.get("content", "") for m in user_messages if isinstance(m, dict) and m.get("role") == "user"]
    user_question = user_texts[-1] if user_texts else ""
    word_count = len(user_question.split())

    greet_words = {"hi", "hello", "hey", "yo", "sup", "hola"}
    is_greet = user_question.lower().strip() in {"how are you", "how r u"} or any(
        w in greet_words for w in user_question.lower().split()
    )

    mode = PIPELINE_MODE
    if mode == "auto":
        if is_greet and word_count <= 3:
            mode = "fast"
        elif word_count <= 12:
            mode = "light"
        else:
            mode = "full"

    # Load corpus once (table-backed)
    _load_corpus_table()

    # FAST path: short greet/vague, no retrieval
    if mode == "fast":
        global GREET_COUNTER
        reply = GREET_VARIANTS[GREET_COUNTER % len(GREET_VARIANTS)]
        GREET_COUNTER += 1
        return JSONResponse({"content": reply, "model": MODEL_NAME})

    # LIGHT path: single-pass select + synth
    if mode == "light":
        prefer_unused = "tweet" in user_question.lower() or "twitter" in user_question.lower()
        entries = await _select_from_table(
            user_question,
            CONTEXT_MAX_CHARS,
            caps={"twitter": 45, "blog": 50, "github": 50},
            hydrate_missing=True,
            prefer_unused=prefer_unused,
        )
        # Facts-first: prepend concise facts to evidence
        fact_lines = []
        try:
            facts = warehouse.query_facts(user_question, limit=8)
            for f in facts:
                fact_lines.append(f"Fact:{f.get('kind')} {f.get('text')}")
        except Exception:
            facts = []
        if not entries:
            # Fallback: retry with wider caps and without prefer_unused to avoid empty evidence
            entries = await _select_from_table(
                user_question,
                CONTEXT_MAX_CHARS,
                caps={"twitter": 12, "blog": 10, "github": 10},
                hydrate_missing=True,
                prefer_unused=False,
            )
        recent_set = set(RECENT_USED_IDX)
        filtered = [e for e in entries if e.get("idx") not in recent_set]
        if not filtered:
            filtered = entries  # fallback to avoid empty evidence
        entries = filtered[:5]  # keep small, avoid repeats
        if "blog" in user_question.lower():
            blog_only = [e for e in entries if (e.get("src") or (e.get("row") or {}).get("source")) == "blog"]
            if blog_only:
                # Sort by fetched_at desc if available
                blog_only_sorted = sorted(
                    blog_only,
                    key=lambda x: (x.get("row") or {}).get("fetched_at") or "",
                    reverse=True,
                )
                entries = blog_only_sorted[:10]

        evidence_lines = fact_lines[:8]
        for e in entries:
            row = e.get("row") or {}
            src = e.get("src") or row.get("source")
            idx = e.get("idx") or row.get("id")
            raw_text = e.get("text") or row.get("content_summary") or row.get("content_full") or ""
            text = _clean_snippet(raw_text, row.get("title") or "", src)
            evidence_lines.append(f"Source={src} ID={idx}: {text}")

        if evidence_lines:
            synth_prompt: List[Dict[str, Any]] = []
            if SYSTEM_PROMPT:
                synth_prompt.append({"role": "system", "content": SYSTEM_PROMPT})
            synth_prompt.append(
                {
                    "role": "system",
                    "content": "Use the evidence to answer. Do NOT include citations or source tags in the final answer. If there is no evidence at all, say 'Insufficient evidence' and name the gap. If any evidence exists, do NOT say 'Insufficient evidence'—summarize with what you have. Note gaps only if they block the answer, do not lead with them, and do not repeat the phrase 'Insufficient evidence' when evidence is present. Prefer structured output: Summary; Key Insights as bullets; Optional Technical Example if relevant.",
                }
            )
            if "tweet" in user_question.lower() or "twitter" in user_question.lower():
                synth_prompt.append(
                    {
                        "role": "system",
                        "content": "Create 2-3 original tweets (each 100-230 characters) based on the evidence. Do not copy text. Do not include links inside the tweet text; if a link is necessary, add a single link at the end.",
                    }
                )
            if "blog" in user_question.lower():
                synth_prompt.append(
                    {
                        "role": "system",
                        "content": "Prioritize blog posts: surface article titles and key takeaways; ignore GitHub/code unless directly relevant.",
                    }
                )
            synth_prompt.append({"role": "user", "content": f"Question: {user_question}\nEvidence:\n" + "\n".join(evidence_lines)})
            synth_resp = await _call_llm(synth_prompt, timeout=DEFAULT_UPSTREAM_TIMEOUT)
            log_event("light_synth", prompt=synth_prompt, resp=synth_resp)
            synth_text = clean_content(
                (synth_resp.get("choices") or [{}])[0].get("message", {}).get("content")
                or (synth_resp.get("choices") or [{}])[0].get("messages", {}).get("content", "")
                or ""
            )
            if evidence_lines and "insufficient evidence" in synth_text.lower():
                synth_text = "\n".join(
                    [ln for ln in synth_text.splitlines() if "insufficient evidence" not in ln.lower()]
                ).strip()
                if not synth_text:
                    synth_text = _fallback_summary(evidence_lines)
            if "tweet" in user_question.lower() or "twitter" in user_question.lower():
                synth_text = _sanitize_for_twitter(synth_text)
            RECENT_RESPONSES.append(synth_text)
            for e in entries:
                RECENT_USED_IDX.append(e.get("idx"))
            return JSONResponse({"content": synth_text, "model": synth_resp.get("model")})
        else:
            log_event("light_empty", query=user_question, reason="no evidence lines after selection")

    # -------- FULL: Planner → Retriever → Reader → Synthesizer pipeline --------

    # 1) Planner
    planner_prompt = [
        {"role": "system", "content": "You are a planner. Given the user question, propose up to 3 retrieval steps. JSON only: {\"steps\":[{\"id\":1,\"query\":\"...\",\"source\":\"twitter|blog|github|all\"}]}"}, 
        {"role": "user", "content": user_question or ""},
    ]
    planner_resp = await _call_llm(planner_prompt, timeout=min(45.0, DEFAULT_UPSTREAM_TIMEOUT))
    log_event("planner_call", prompt=planner_prompt, resp=planner_resp)
    planner_text = clean_content(
        (planner_resp.get("choices") or [{}])[0].get("message", {}).get("content")
        or (planner_resp.get("choices") or [{}])[0].get("messages", {}).get("content", "")
        or ""
    )
    plan_obj = _extract_json_obj(planner_text) or {}
    steps = plan_obj.get("steps") or []
    if not steps:
        steps = [{"id": 1, "query": user_question, "source": "all"}]

    # 2) Retriever (limit for reader to avoid huge prompts)
    selected_entries: List[Dict[str, Any]] = []
    seen_idx: set = set()
    for step in steps[:3]:
        q = step.get("query") or user_question
        prefer_unused = "tweet" in q.lower() or "twitter" in q.lower()
        entries = await _select_from_table(q, CONTEXT_MAX_CHARS, caps={"twitter": 15, "blog": 10, "github": 10}, hydrate_missing=True, prefer_unused=prefer_unused)
        for e in entries[:20]:  # cap per step to avoid bloat while widening coverage
            if e["idx"] in seen_idx:
                continue
            seen_idx.add(e["idx"])
            selected_entries.append(e)
    log_event("retriever_selected", count=len(selected_entries))

    # 3) Reader
    reader_lines = []
    for e in selected_entries:
        reader_lines.append(f"[id:{e.get('idx')} src:{e.get('src')}] {e.get('text')}")
    reader_prompt = [
        {"role": "system", "content": "You are a reader. Summarize each item in <=200 chars. JSON only: {\"evidence\":[{\"id\":...,\"text\":\"...\"}]}. If insufficient, set need_more=true."},
        {"role": "user", "content": f"Question: {user_question}\nItems:\n" + "\n".join(reader_lines)},
    ]
    reader_resp = await _call_llm(reader_prompt, timeout=DEFAULT_UPSTREAM_TIMEOUT)
    log_event("reader_call", prompt=reader_prompt, resp=reader_resp)
    reader_text = clean_content(
        (reader_resp.get("choices") or [{}])[0].get("message", {}).get("content")
        or (reader_resp.get("choices") or [{}])[0].get("messages", {}).get("content", "")
        or ""
    )
    reader_obj = _extract_json_obj(reader_text) or {}
    evidence = reader_obj.get("evidence") or []
    need_more = bool(reader_obj.get("need_more"))

    # If need_more, attempt to pull more tweets/blogs via paging endpoints (best-effort), capped
    if need_more:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=None)) as client:
                extra = await client.get("http://localhost:3005/api/tweets", params={"query": user_question, "limit": 20})
                extra_json = extra.json()
                for item in extra_json.get("items", [])[:5]:
                    evidence.append({"id": item.get("id"), "text": item.get("content", "")[:200], "src": "twitter"})
        except Exception:
            pass

    # 4) Synthesizer
    evidence_lines = []
    for ev in evidence[:20]:  # cap evidence lines
        ev_id = ev.get("id")
        ev_txt = ev.get("text") or ""
        ev_src = ev.get("src") or ""
        ev_txt = _clean_snippet(ev_txt, "", ev_src)
        evidence_lines.append(f"[{ev_src}:{ev_id}] {ev_txt}")

    synth_prompt: List[Dict[str, Any]] = []
    if SYSTEM_PROMPT:
        synth_prompt.append({"role": "system", "content": SYSTEM_PROMPT})
    synth_prompt.append(
        {
            "role": "system",
            "content": "Use the evidence to answer. Do NOT include citations or source tags in the final answer. If there is no evidence at all, say 'Insufficient evidence' and name the gap. If any evidence exists, do NOT say 'Insufficient evidence'—summarize with what you have. Note gaps only if they block the answer, do not lead with them, and do not repeat the phrase 'Insufficient evidence' when evidence is present. Prefer structured output: Summary; Key Insights as bullets; Optional Technical Example if relevant.",
        }
    )
    if "tweet" in user_question.lower() or "twitter" in user_question.lower():
        synth_prompt.append(
            {
                "role": "system",
                "content": "Create 2-3 original tweets (each 100-230 characters) based on the evidence. Do not copy text. Do not include links inside the tweet text; if a link is necessary, add a single link at the end.",
            }
        )
    if "blog" in user_question.lower():
        synth_prompt.append(
            {
                "role": "system",
                "content": "Prioritize blog posts: surface article titles and key takeaways; ignore GitHub/code unless directly relevant.",
            }
        )
    synth_prompt.append({"role": "user", "content": f"Question: {user_question}\nEvidence:\n" + "\n".join(evidence_lines)})

    synth_resp = await _call_llm(synth_prompt, timeout=max(DEFAULT_UPSTREAM_TIMEOUT, 90.0))
    log_event("synth_call", prompt=synth_prompt, resp=synth_resp)
    synth_text = clean_content(
        (synth_resp.get("choices") or [{}])[0].get("message", {}).get("content")
        or (synth_resp.get("choices") or [{}])[0].get("messages", {}).get("content", "")
        or ""
    )
    if evidence_lines and "insufficient evidence" in synth_text.lower():
        synth_text = "\n".join(
            [ln for ln in synth_text.splitlines() if "insufficient evidence" not in ln.lower()]
        ).strip()
        if not synth_text:
            synth_text = _fallback_summary(evidence_lines)
    if "tweet" in user_question.lower() or "twitter" in user_question.lower():
        synth_text = _sanitize_for_twitter(synth_text)

    def _sim(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio()
    if any(_sim(synth_text, r) > 0.9 for r in RECENT_RESPONSES):
        synth_text = "Rephrased: " + synth_text
    RECENT_RESPONSES.append(synth_text)
    for ev in evidence:
        if "id" in ev:
            RECENT_USED_IDX.append(ev["id"])

    return JSONResponse({"content": synth_text, "model": synth_resp.get("model")})


@app.get("/api/config")
async def get_config():
    return {
        "model": MODEL_NAME,
        "upstream_url": UPSTREAM_URL,
        "ui": CONFIG.get("ui", {}),
        "port": PORT,
        "sources": CONFIG.get("sources", {}),
        "cache_ready": CACHE_READY,
    }


@app.get("/favicon.ico")
async def favicon():
    """Return an empty favicon to avoid 404 noise in logs."""
    return Response(status_code=204, media_type="image/x-icon")


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_NAME, "upstream": UPSTREAM_URL}


@app.get("/")
async def serve_index():
    return FileResponse(UI_DIR / "index.html", media_type="text/html")


@app.get("/api/corpus/status")
async def corpus_status():
    entries = _load_corpus_entries()
    counts: Dict[str, int] = {}
    for e in entries:
        t = (e.get("type") or "unknown").lower()
        counts[t] = counts.get(t, 0) + 1
    info = {
        "path": str(CORPUS_PATH),
        "exists": CORPUS_PATH.exists(),
        "entries": len(entries),
        "counts": counts,
    }
    try:
        if CORPUS_PATH.exists():
            info["modified_at"] = datetime.fromtimestamp(CORPUS_PATH.stat().st_mtime).isoformat()
    except Exception:
        pass
    return info


def _search_corpus(source: str, query: Optional[str], offset: int, limit: int) -> List[Dict[str, Any]]:
    """Return a window of corpus entries for a given source with simple text match."""
    entries = _load_corpus_entries()
    source = (source or "").lower()
    q = (query or "").lower().strip()
    filtered: List[Dict[str, Any]] = []
    for idx, e in enumerate(entries):
        if (e.get("source") or "").lower() != source:
            continue
        if q:
            hay = f"{e.get('title','')} {e.get('content','')} {e.get('url','')}".lower()
            if q not in hay:
                continue
        filtered.append({"id": idx, **e})
    return filtered[offset : offset + limit]


@app.get("/api/tweets")
async def api_tweets(query: Optional[str] = None, offset: int = 0, limit: int = 50):
    """Return tweet corpus entries (paged)."""
    _load_corpus_table()
    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    filtered = [
        r for r in CORPUS_TABLE
        if r.get("source") == "twitter"
        and not _looks_malformed(r.get("content_full",""))
        and (not query or query.lower() in (r.get("title","")+r.get("content_full","")).lower())
    ]
    slice_rows = filtered[offset:offset+limit]
    return {"count": len(slice_rows), "items": slice_rows}


@app.get("/api/blogs")
async def api_blogs(query: Optional[str] = None, offset: int = 0, limit: int = 50):
    """Return blog corpus entries (paged)."""
    _load_corpus_table()
    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    filtered = [
        r for r in CORPUS_TABLE
        if r.get("source") == "blog"
        and not _looks_malformed(r.get("content_full",""))
        and (not query or query.lower() in (r.get("title","")+r.get("content_full","")).lower())
    ]
    slice_rows = filtered[offset:offset+limit]
    return {"count": len(slice_rows), "items": slice_rows}


@app.get("/api/github")
async def api_github(query: Optional[str] = None, offset: int = 0, limit: int = 50):
    """Return GitHub corpus entries (paged)."""
    _load_corpus_table()
    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    filtered = [
        r for r in CORPUS_TABLE
        if r.get("source") == "github"
        and not _looks_malformed(r.get("content_full",""))
        and (not query or query.lower() in (r.get("title","")+r.get("content_full","")).lower())
    ]
    slice_rows = filtered[offset:offset+limit]
    return {"count": len(slice_rows), "items": slice_rows}


async def fetch_sources_internal(body: Dict[str, Any]) -> Dict[str, Any]:
    """Core fetch logic for URLs, Discord, GitHub, blogs, Twitter."""
    sources_cfg = CONFIG.get("sources", {}) or {}

    # Respect explicit overrides (even empty lists/dicts)
    fixed_urls = body["urls"] if "urls" in body else sources_cfg.get("fixed_urls", [])

    discord_config = sources_cfg.get("discord", {}) or {}
    discord_channels = (
        body["discord_channels"]
        if "discord_channels" in body
        else discord_config.get("channels", [])
    )
    token_env = discord_config.get("token_env", "DISCORD_TOKEN")
    discord_token = os.getenv(token_env)

    github_cfg = sources_cfg.get("github", {}) or {}
    if "github" in body:
        github_body = body.get("github") or {}
        github_org = github_body.get("org")
        github_user = github_body.get("user")
        github_include = github_body.get("include", [])
        github_exclude = github_body.get("exclude", [])
        github_limit = int(github_body.get("limit", github_cfg.get("limit", 50)))
        github_token_env = github_body.get("token_env", github_cfg.get("token_env", "GITHUB_TOKEN"))
    else:
        github_org = github_cfg.get("org")
        github_user = github_cfg.get("user")
        github_include = github_cfg.get("include", [])
        github_exclude = github_cfg.get("exclude", [])
        github_limit = int(github_cfg.get("limit", 50))
        github_token_env = github_cfg.get("token_env", "GITHUB_TOKEN")
    github_token = os.getenv(github_token_env)

    blog_cfg = sources_cfg.get("blogs", []) or []
    if "blogs" in body:
        blogs = body.get("blogs") or []
    else:
        blogs = blog_cfg

    refresh_all = bool(body.get("refresh", False))
    refresh_github = bool(body.get("refresh_github", refresh_all))
    refresh_blogs = bool(body.get("refresh_blogs", refresh_all))

    cache = load_cache()

    limit_default = int(body.get("limit", 50))
    since_hours_default = int(body.get("since_hours", 24))

    results: Dict[str, Any] = {
        "urls": [],
        "discord": [],
        "github": {},
        "blogs": [],
        "twitter_corpus": "",
        "twitter_count": 0,
    }

    async with httpx.AsyncClient(timeout=httpx.Timeout(20.0, read=None)) as client:
        for url in fixed_urls:
            results["urls"].append(await fetch_url_content(client, url))

        for channel in discord_channels:
            channel_id = str(channel.get("id")) if isinstance(channel, dict) else str(channel)
            if not channel_id:
                continue

            limit = min(
                int(channel.get("limit", limit_default)) if isinstance(channel, dict) else limit_default,
                100,
            )
            since_hours = int(channel.get("since_hours", since_hours_default)) if isinstance(channel, dict) else since_hours_default

            if not discord_token:
                results["discord"].append(
                    {
                        "channel_id": channel_id,
                        "error": f"Missing Discord token in env {token_env}",
                    }
                )
                continue

            results["discord"].append(
                await fetch_discord_channel(
                    client,
                    discord_token,
                    channel_id=channel_id,
                    limit=limit,
                    since_hours=since_hours,
                )
            )

        cache_updated = False

        if github_org or github_user:
            cached_meta = (cache.get("github") or {}).get("meta") if not refresh_github else None
            if (
                cached_meta
                and cached_meta.get("org") == github_org
                and cached_meta.get("user") == github_user
                and cached_meta.get("include") == github_include
                and cached_meta.get("exclude") == github_exclude
                and cached_meta.get("limit") == github_limit
            ):
                results["github"] = cache.get("github", {}).get("data", {})
            else:
                github_data = await fetch_github_repos(
                    client,
                    org=github_org,
                    user=github_user,
                    include=github_include,
                    exclude=github_exclude,
                    limit=github_limit,
                    token=github_token,
                )
                results["github"] = github_data
                cache["github"] = {
                    "meta": {
                        "org": github_org,
                        "user": github_user,
                        "include": github_include,
                        "exclude": github_exclude,
                        "limit": github_limit,
                    },
                    "data": github_data,
                    "cached_at": datetime.utcnow().isoformat() + "Z",
                }
                cache_updated = True

        for blog in blogs:
            if isinstance(blog, dict) and blog.get("url"):
                blog_url = blog.get("url")
                blog_limit_raw = blog.get("limit", None)
                if blog_limit_raw is None:
                    blog_limit = None  # no cap unless explicitly set
                else:
                    blog_limit_val = int(blog_limit_raw)
                    blog_limit = None if blog_limit_val <= 0 else blog_limit_val
                cache_key = f"blog::{blog_url}::{blog_limit or 'all'}"
                cached_blog = (cache.get("blogs") or {}).get(cache_key) if not refresh_blogs else None

                if cached_blog:
                    results["blogs"].append(cached_blog.get("data"))
                else:
                    blog_data = await fetch_blog_site(
                        client,
                        blog_url,
                        limit=blog_limit,
                    )
                    results["blogs"].append(blog_data)
                    if "blogs" not in cache:
                        cache["blogs"] = {}
                    cache["blogs"][cache_key] = {
                        "data": blog_data,
                        "cached_at": datetime.utcnow().isoformat() + "Z",
                    }
                    cache_updated = True

        # Follow Twitter/X links found in Discord messages (aggregate only).
        twitter_links = set()
        for entry in results["discord"]:
            for msg in entry.get("messages", []) or []:
                for url in extract_urls(msg.get("content", "")):
                    if "twitter.com" in url or "x.com" in url or "t.co/" in url:
                        twitter_links.add(url)
                for att in msg.get("attachments", []) or []:
                    url = att.get("url")
                    if url and ("twitter.com" in url or "x.com" in url or "t.co/" in url):
                        twitter_links.add(url)
                for emb in msg.get("embeds", []) or []:
                    url = emb.get("url")
                    if url and ("twitter.com" in url or "x.com" in url or "t.co/" in url):
                        twitter_links.add(url)

        twitter_snippets = []
        for tw_url in twitter_links:
            twitter_snippets.append(await fetch_twitter_content(client, tw_url))

        combined = []
        for item in twitter_snippets:
            snippet = item.get("snippet")
            title = item.get("title")
            if snippet:
                combined.append(f"{title + ': ' if title else ''}{snippet}")
        if combined:
            results["twitter_corpus"] = "\n---\n".join(combined)
            results["twitter_count"] = len(twitter_links)

    if cache_updated:
        save_cache(cache)

    return results


@app.post("/api/fetch")
async def fetch_sources(request: Request):
    """Fetch fixed URLs and/or Discord channel messages for grounding content."""
    if DISABLE_LIVE_FETCH:
        return JSONResponse(
            {"error": "Live fetch disabled. Use corpus/cache or enable by setting AGENT_DISABLE_LIVE_FETCH=0."},
            status_code=400,
        )
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    try:
        results = await fetch_sources_internal(body)
    except Exception as exc:
        return JSONResponse({"error": f"Fetch failed: {exc}"}, status_code=500)

    return JSONResponse(results)


@app.post("/api/refresh")
async def refresh_sources(request: Request):
    """Force-refresh sources and update cache without blocking chat requests."""
    if DISABLE_LIVE_FETCH:
        return JSONResponse(
            {"error": "Live fetch disabled. Use corpus/cache or enable by setting AGENT_DISABLE_LIVE_FETCH=0."},
            status_code=400,
        )
    try:
        body = await request.json()
    except Exception:
        body = {}

    body = body or {}
    body["refresh"] = True
    try:
        results = await fetch_sources_internal(body)
        global CACHE_READY
        CACHE_READY = True
    except Exception as exc:
        return JSONResponse({"error": f"Refresh failed: {exc}"}, status_code=500)

    return JSONResponse({"status": "ok", "results": results})


async def _prefetch_cache():
    global CACHE_READY
    if DISABLE_LIVE_FETCH:
        CACHE_READY = False
        logger.info("Prefetch skipped (live fetch disabled); cache_ready=False")
        return
    try:
        logger.info("Prefetch starting (refreshing sources into cache)...")
        await fetch_sources_internal({"refresh": True})
        CACHE_READY = True
        logger.info("Prefetch completed; cache_ready=True")
    except Exception:
        CACHE_READY = False
        logger.exception("Prefetch failed; cache_ready=False")


@app.on_event("startup")
async def startup_prefetch():
    # Prefetch is optional; when live fetch is disabled we skip it.
    await _prefetch_cache()
    # Log corpus status for visibility
    try:
        log_corpus_health()
    except Exception:
        logger.warning("Failed to log corpus health", exc_info=True)


# Serve static assets (CSS/JS)
app.mount("/assets", StaticFiles(directory=UI_DIR / "assets"), name="assets")


if __name__ == "__main__":
    uvicorn.run(
        "agent_server:app",
        host="0.0.0.0",
        port=PORT,
        log_level="info",
        reload=False,
    )
PIPELINE_MODE = os.getenv("AGENT_PIPELINE_MODE", "auto")  # auto|light|full
NO_CONTEXT_CAPS = os.getenv("AGENT_NO_CONTEXT_CAPS", "0").lower() in ("1", "true", "yes", "on")
