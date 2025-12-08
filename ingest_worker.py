import asyncio
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Simple heuristic summarizer for long texts
def simple_summarize(text: str, max_chars: int = 400) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    # Prefer the first paragraph; if too short, take first max_chars
    para = text.split("\n\n", 1)[0].strip()
    if 100 < len(para) <= max_chars:
        return para
    return text[:max_chars].rstrip() + "..."

import httpx

from content_fetcher import (
    extract_urls,
    fetch_blog_site,
    fetch_discord_channel,
    fetch_github_repos,
    fetch_twitter_content,
    fetch_url_content,
)

# Paths and config
BASE_DIR = Path(__file__).parent
DATA_DIR = Path(os.getenv("AGENT_DATA_DIR", BASE_DIR / "data"))
CORPUS_PATH = Path(os.getenv("AGENT_CORPUS_PATH", DATA_DIR / "corpus.jsonl"))
RAW_DIR = Path(os.getenv("AGENT_RAW_DIR", DATA_DIR / "raw"))
CONFIG_PATH = Path(os.getenv("AGENT_CONFIG_PATH", BASE_DIR / "config.json"))
ENV_PATH = Path(os.getenv("AGENT_ENV_PATH", BASE_DIR / ".env"))
CACHE_PATH = Path(os.getenv("AGENT_CACHE_PATH", BASE_DIR / "cache.json"))
INTERVAL_SECONDS = int(os.getenv("WORKER_INTERVAL_SECONDS", "1800"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("ingest_worker")


def load_env_file():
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
        logger.warning("Failed to load .env", exc_info=True)


def load_config() -> Dict[str, Any]:
    defaults = {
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
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data.get("sources"), dict):
                defaults["sources"].update(
                    {k: v for k, v in data["sources"].items() if v is not None}
                )
        except Exception:
            logger.warning("Failed to load config.json", exc_info=True)
    return defaults


def _truncate(text: str, limit: int) -> str:
    if not isinstance(text, str):
        return ""
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


def _resolve_token(raw: Optional[str]) -> Optional[str]:
    """Use env var name if provided; if not found and the raw string looks like a token, return it."""
    if not raw:
        return None
    env_val = os.getenv(raw)
    if env_val:
        return env_val
    # Fallback: treat the provided string as a token if it is long enough
    if len(raw) > 20:
        return raw
    return None


def load_cached_twitter_entries() -> List[Dict[str, Any]]:
    """Read twitter_bot entries from agent cache (populated by /api/twitter-links)."""
    if not CACHE_PATH.exists():
        return []
    try:
        data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        entries = (data.get("twitter_bot") or {}).get("entries") or []
        if isinstance(entries, list):
            return entries
    except Exception:
        logger.warning("Failed to read cached twitter entries", exc_info=True)
    return []


async def gather_sources(cfg: Dict[str, Any]) -> Dict[str, Any]:
    sources_cfg = cfg.get("sources", {}) or {}
    fixed_urls = sources_cfg.get("fixed_urls", []) or []

    discord_config = sources_cfg.get("discord", {}) or {}
    discord_channels = discord_config.get("channels", []) or []
    token_env = discord_config.get("token_env", "DISCORD_TOKEN")
    discord_token = _resolve_token(token_env)

    github_cfg = sources_cfg.get("github", {}) or {}
    github_org = github_cfg.get("org")
    github_user = github_cfg.get("user")
    github_include = github_cfg.get("include", [])
    github_exclude = github_cfg.get("exclude", [])
    github_limit = int(github_cfg.get("limit", 50))
    github_token_env = github_cfg.get("token_env", "GITHUB_TOKEN")
    github_token = _resolve_token(github_token_env)

    blogs = sources_cfg.get("blogs", []) or []
    twitter_links_cfg = sources_cfg.get("twitter_links", []) or []

    limit_default = 50
    since_hours_default = 24

    results: Dict[str, Any] = {
        "urls": [],
        "discord": [],
        "github": {},
        "blogs": [],
        "twitter": [],
    }

    # Phase 1: URLs/Discord/Twitter (shared client)
    async with httpx.AsyncClient(timeout=httpx.Timeout(20.0, read=None)) as client:
        for url in fixed_urls:
            results["urls"].append(await fetch_url_content(client, url))

        twitter_links = set()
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
                    {"channel_id": channel_id, "error": f"Missing Discord token in env {token_env}"}
                )
                continue
            entry = await fetch_discord_channel(
                client,
                discord_token,
                channel_id=channel_id,
                limit=limit,
                since_hours=since_hours,
            )
            results["discord"].append(entry)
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

        twitter_results = []
        combined_tw_links = list(twitter_links) + list(twitter_links_cfg)
        for tw_url in combined_tw_links:
            twitter_results.append(await fetch_twitter_content(client, tw_url))
        cached_tw = load_cached_twitter_entries()
        for entry in cached_tw:
            twitter_results.append(
                {
                    "url": entry.get("url"),
                    "title": entry.get("title"),
                    "snippet": entry.get("snippet"),
                    "status": entry.get("status"),
                    "error": entry.get("error"),
                }
            )
        results["twitter"] = twitter_results

    # Phase 2: GitHub + Blogs (separate client to avoid reuse-after-close issues)
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=None)) as client:
        if github_org or github_user:
            results["github"] = await fetch_github_repos(
                client,
                org=github_org,
                user=github_user,
                include=github_include,
                exclude=github_exclude,
                limit=github_limit,
                token=github_token,
            )

        for blog in blogs:
            if isinstance(blog, dict) and blog.get("url"):
                blog_url = blog.get("url")
                blog_limit_raw = blog.get("limit", None)
                if blog_limit_raw is None:
                    blog_limit = None
                else:
                    blog_limit_val = int(blog_limit_raw)
                    blog_limit = None if blog_limit_val <= 0 else blog_limit_val
                blog_data = await fetch_blog_site(client, blog_url, limit=blog_limit, max_len=16000)
                results["blogs"].append(blog_data)

    return results


def build_corpus_entries(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    now = datetime.utcnow().isoformat() + "Z"

    def add_dual(source: str, type_prefix: str, url: str, title: str, content: str):
        """Add summary_* and full_* entries for long content; always add full."""
        full_id = f"{type_prefix}:{len(entries)}"
        # Summary when long
        if isinstance(content, str) and len(content) > 2000:
            summary = simple_summarize(content, max_chars=400)
            entries.append(
                {
                    "fetched_at": now,
                    "source": source,
                    "type": f"{type_prefix}_summary",
                    "url": url,
                    "title": title,
                    "content": summary,
                    "full_id": full_id,
                }
            )
        # Always full
        entries.append(
            {
                "fetched_at": now,
                "source": source,
                "type": f"{type_prefix}_full",
                "url": url,
                "title": title,
                "content": content,
                "full_id": full_id,
            }
        )

    def add_entry(**kwargs):
        payload = {"fetched_at": now, **kwargs}
        entries.append(payload)

    # GitHub
    gh = data.get("github") or {}
    for repo in gh.get("repos", []) or []:
        repo_name = repo.get("name")
        repo_url = repo.get("html_url")
        desc = repo.get("description")
        if desc:
            add_dual(
                source="github",
                type_prefix="github_meta",
                url=repo_url,
                title=f"{repo_name} repo summary",
                content=desc,
            )
        readme = repo.get("readme") or {}
        if readme.get("content"):
            add_dual(
                source="github",
                type_prefix="github_readme",
                url=repo_url,
                title=f"{repo_name} README",
                content=readme.get("content"),
            )
        for doc in repo.get("docs", []) or []:
            if doc.get("content"):
                add_dual(
                    source="github",
                    type_prefix="github_doc",
                    url=repo_url,
                    title=f"{repo_name}:{doc.get('path')}",
                    content=doc.get("content"),
                )
        for file in repo.get("files", []) or []:
            if file.get("content"):
                add_dual(
                    source="github",
                    type_prefix="github_file",
                    url=repo_url,
                    title=f"{repo_name}:{file.get('path')}",
                    content=file.get("content"),
                )

    # Blogs
    for blog in data.get("blogs", []) or []:
        for article in blog.get("articles", []) or []:
            add_dual(
                source="blog",
                type_prefix="blog_article",
                url=article.get("url") or blog.get("url"),
                title=article.get("title"),
                content=article.get("snippet"),
            )

    # Discord messages
    for entry in data.get("discord", []) or []:
        channel_id = entry.get("channel_id")
        for msg in entry.get("messages", []) or []:
            add_entry(
                source="discord",
                type="discord_message",
                url=None,
                title=f"discord:{channel_id}:{msg.get('id')}",
                content=msg.get("content"),
                author=msg.get("author"),
            )

    # Twitter
    for tw in data.get("twitter", []) or []:
        snippet = tw.get("snippet")
        if not snippet and tw.get("error"):
            snippet = tw.get("error")
        if not snippet:
            status = tw.get("status")
            snippet = f"(status {status})" if status else None
        if not snippet:
            continue
        add_dual(
            source="twitter",
            type_prefix="twitter_link",
            url=tw.get("url"),
            title=tw.get("title"),
            content=snippet,
        )

    # Fixed URLs
    for url_entry in data.get("urls", []) or []:
        add_entry(
            source="url",
            type="url_content",
            url=url_entry.get("url"),
            title=url_entry.get("title"),
            content=url_entry.get("snippet"),
        )

    return entries


def write_corpus(entries: List[Dict[str, Any]]):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = CORPUS_PATH.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    tmp_path.replace(CORPUS_PATH)
    logger.info("Wrote corpus entries: %s", len(entries))


def summarize_counts(entries: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for e in entries:
        t = e.get("type") or "unknown"
        counts[t] = counts.get(t, 0) + 1
    return counts


async def run_once():
    cfg = load_config()
    logger.info("Starting fetch cycle")
    data = await gather_sources(cfg)
    entries = build_corpus_entries(data)
    write_corpus(entries)
    counts = summarize_counts(entries)
    logger.info("Counts per type: %s", counts)


async def main():
    load_env_file()
    while True:
        start = time.time()
        try:
            await run_once()
        except Exception:
            logger.exception("Ingest cycle failed")
        elapsed = time.time() - start
        sleep_for = max(10, INTERVAL_SECONDS - int(elapsed))
        logger.info("Sleeping for %s seconds", sleep_for)
        await asyncio.sleep(sleep_for)


if __name__ == "__main__":
    asyncio.run(main())
