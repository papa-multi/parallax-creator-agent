import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
import xml.etree.ElementTree as ET

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
NITTER_BASE_URL = os.getenv("NITTER_BASE_URL", "https://nitter.net").rstrip("/")
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
DEFAULT_GH_ACCEPT = "application/vnd.github+json"
URL_RE = re.compile(r"https?://\S+")
META_DESC_RE = re.compile(
    r'<meta[^>]+(?:property|name)=["\']og:description["\'][^>]*content=["\'](.*?)["\']',
    re.IGNORECASE | re.DOTALL,
)
META_TITLE_RE = re.compile(
    r'<meta[^>]+(?:property|name)=["\']og:title["\'][^>]*content=["\'](.*?)["\']',
    re.IGNORECASE | re.DOTALL,
)
META_NAME_DESC_RE = re.compile(
    r'<meta[^>]+name=["\']description["\'][^>]*content=["\'](.*?)["\']',
    re.IGNORECASE | re.DOTALL,
)
HREF_RE = re.compile(r'href=["\'](.*?)["\']', re.IGNORECASE)
RSS_ITEM_RE = re.compile(
    r"<item>.*?<title><!\[CDATA\[(.*?)\]\]></title>.*?<link>(.*?)</link>.*?(?:<description><!\[CDATA\[(.*?)\]\]></description>)?",
    re.IGNORECASE | re.DOTALL,
)
SITEMAP_LOC_RE = re.compile(r"<loc>(.*?)</loc>", re.IGNORECASE | re.DOTALL)
GH_RAW_ACCEPT = "application/vnd.github.raw"
ALLOW_FILE_EXTS = (
    ".md",
    ".mdx",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".go",
    ".rs",
    ".java",
    ".cs",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".sh",
    ".bash",
)


FULL_TEXT_LIMIT = 16000


def _strip_html(text: str) -> str:
    """Remove HTML tags and collapse whitespace."""
    return " ".join(TAG_RE.sub(" ", text).split())


async def fetch_url_content(
    client: httpx.AsyncClient, url: str, max_len: int = 2000
) -> Dict[str, Any]:
    """Fetch a URL and return a lightweight summary."""
    try:
        resp = await client.get(url, headers={"User-Agent": USER_AGENT})
    except Exception as exc:
        return {"url": url, "error": str(exc)}

    if resp.status_code >= 400:
        return {
            "url": url,
            "status": resp.status_code,
            "error": resp.text[:500],
        }

    raw = resp.text
    title: Optional[str] = None
    match = TITLE_RE.search(raw)
    if match:
        title = match.group(1).strip()

    snippet = _strip_html(raw)
    if len(snippet) > max_len:
        snippet = snippet[:max_len] + "..."

    return {"url": url, "title": title, "snippet": snippet}


def extract_urls(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    return URL_RE.findall(text)


async def fetch_twitter_content(
    client: httpx.AsyncClient, url: str, max_len: int = 800
) -> Dict[str, Any]:
    """Fetch a Twitter/X link (best effort, without API). Tries Nitter first, then falls back."""

    def _extract_meta(html: str) -> Dict[str, Optional[str]]:
        title = None
        desc = None
        m = META_TITLE_RE.search(html)
        if m:
            title = _strip_html(m.group(1))
        m = META_DESC_RE.search(html)
        if m:
            desc = _strip_html(m.group(1))
        if not desc:
            m = META_NAME_DESC_RE.search(html)
            if m:
                desc = _strip_html(m.group(1))
        if not desc:
            desc = _strip_html(html)[:max_len]
        if desc and len(desc) > max_len:
            desc = desc[:max_len] + "..."
        return {"title": title, "desc": desc}

    def _build_nitter_url(target: str) -> Optional[str]:
        if not NITTER_BASE_URL:
            return None
        try:
            parsed = urlparse(target)
            if not parsed.path:
                return None
            path = parsed.path if parsed.path.startswith("/") else "/" + parsed.path
            query = f"?{parsed.query}" if parsed.query else ""
            return f"{NITTER_BASE_URL}{path}{query}"
        except Exception:
            return None

    resolved_url = url
    base_headers = {"User-Agent": USER_AGENT}
    initial_resp = None

    # Resolve redirects (e.g., t.co) to get the final URL
    try:
        initial_resp = await client.get(url, headers=base_headers, follow_redirects=True)
        resolved_url = str(initial_resp.url)
    except Exception:
        initial_resp = None

    def _fallback_snippet(html: str) -> str:
        if not html:
            return ""
        return _strip_html(html)[:max_len]

    async def _jina_fallback(target: str) -> Optional[Dict[str, Any]]:
        """Use jina AI text mirror to pull readable HTML/markdown."""
        try:
            resp = await client.get(f"https://r.jina.ai/{target}", headers=base_headers, follow_redirects=True)
        except Exception:
            return None
        if resp.status_code >= 400:
            return None
        text = resp.text or ""
        snippet = _strip_html(text)[:max_len]
        if not snippet:
            return None
        return {
            "url": resolved_url,
            "title": None,
            "snippet": snippet if len(snippet) <= max_len else snippet[:max_len] + "...",
            "status": resp.status_code,
            "source": "jina",
        }

    # Try Nitter first for cleaner HTML
    nitter_url = _build_nitter_url(resolved_url)
    if nitter_url:
        try:
            n_resp = await client.get(nitter_url, headers=base_headers, follow_redirects=True)
        except Exception:
            n_resp = None
        if n_resp and n_resp.status_code < 400:
            html = n_resp.text or ""
            meta = _extract_meta(html)
            snippet = meta["desc"] or _fallback_snippet(html)
            if not snippet:
                jina_resp = await _jina_fallback(resolved_url)
                if jina_resp:
                    return jina_resp
                snippet = f"(no text; status {n_resp.status_code})"
            result = {
                "url": resolved_url,
                "title": meta["title"],
                "snippet": snippet,
                "source": "nitter",
                "status": n_resp.status_code,
            }
            return result

    # Fallback to the original response if available
    if initial_resp:
        if initial_resp.status_code >= 400:
            return {"url": resolved_url, "status": initial_resp.status_code, "error": initial_resp.text[:300]}
        html = initial_resp.text or ""
        meta = _extract_meta(html)
        snippet = meta["desc"] or _fallback_snippet(html)
        if not snippet:
            jina_resp = await _jina_fallback(resolved_url)
            if jina_resp:
                return jina_resp
            snippet = f"(no text; status {initial_resp.status_code})"
        return {
            "url": resolved_url,
            "title": meta["title"],
            "snippet": snippet,
            "status": initial_resp.status_code,
            "source": "direct",
        }

    try:
        resp = await client.get(url, headers=base_headers, follow_redirects=True)
    except Exception as exc:
        return {"url": url, "error": str(exc)}

    if resp.status_code >= 400:
        return {"url": url, "status": resp.status_code, "error": resp.text[:300]}

    html = resp.text or ""
    meta = _extract_meta(html)
    snippet = meta["desc"] or _fallback_snippet(html)
    if not snippet:
        jina_resp = await _jina_fallback(resolved_url)
        if jina_resp:
            return jina_resp
        snippet = f"(no text; status {resp.status_code})"
    return {
        "url": url,
        "title": meta["title"],
        "snippet": snippet,
        "status": resp.status_code,
        "source": "direct",
    }


async def fetch_blog_site(
    client: httpx.AsyncClient, base_url: str, limit: Optional[int] = None, max_len: int = 8000
) -> Dict[str, Any]:
    """
    Best-effort fetch of a blog homepage/landing page:
    - Prefer RSS; otherwise use sitemap(s); otherwise scrape homepage links
    - Fetch up to `limit` article pages (or all if limit is None/<=0) and return title/snippet
    """
    target_host = base_url.split("//", 1)[-1].split("/")[0]
    # None or <=0 means no explicit cap; still guard against runaway with a high ceiling
    cap = None if not limit or limit <= 0 else limit
    max_links = 200  # safety guard

    # First, try RSS feed for more reliable article extraction
    rss_url = base_url.rstrip("/") + "/rss/"
    try:
        rss_resp = await client.get(rss_url, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
        rss_articles: List[Dict[str, Any]] = []
        if rss_resp.status_code == 200 and "<item>" in rss_resp.text.lower():
            try:
                root = ET.fromstring(rss_resp.text)
                items = root.findall(".//item")
                for item in items:
                    title = _strip_html((item.findtext("title") or "").strip(" \n\t\r"))
                    link = (item.findtext("link") or "").strip()
                    desc = _strip_html((item.findtext("description") or "").strip())
                    if link:
                        rss_articles.append(
                            {"url": link, "title": title or None, "snippet": truncate(desc, max_len)}
                        )
                    if limit and limit > 0 and len(rss_articles) >= limit:
                        break
            except Exception:
                for m in RSS_ITEM_RE.finditer(rss_resp.text or ""):
                    title = _strip_html(m.group(1) or "")
                    link = (m.group(2) or "").strip()
                    desc = _strip_html(m.group(3) or "")
                    if link:
                        rss_articles.append(
                            {"url": link, "title": title or None, "snippet": truncate(desc, max_len)}
                        )
                    if limit and limit > 0 and len(rss_articles) >= limit:
                        break
        if rss_articles:
            return {"url": base_url, "articles": rss_articles}
    except Exception:
        pass

    # Next, try sitemap(s) to enumerate all posts
    try:
        sitemap_urls = await _fetch_sitemap_urls(client, base_url, target_host, cap or 500)
        if sitemap_urls:
            articles: List[Dict[str, Any]] = []
            for url in sitemap_urls:
                if cap and len(articles) >= cap:
                    break
                art = await fetch_url_content(client, url, max_len=max_len)
                articles.append(art)
                if not cap and len(articles) >= max_links:
                    break
            if articles:
                return {"url": base_url, "articles": articles}
    except Exception:
        pass

    # Fallback: basic homepage scrape
    try:
        root = await client.get(base_url, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    except Exception as exc:
        return {"url": base_url, "error": str(exc)}

    if root.status_code >= 400:
        return {"url": base_url, "status": root.status_code, "error": root.text[:300]}

    root_html = root.text or ""
    links: List[str] = []
    for href in HREF_RE.findall(root_html):
        if href.startswith("http"):
            if target_host not in href:
                continue
            full = href
        elif href.startswith("/"):
            full = base_url.rstrip("/") + href
        else:
            continue
        # Skip obvious non-article assets
        lower_full = full.lower()
        if any(
            token in lower_full
            for token in [
                ".css",
                ".js",
                ".png",
                ".jpg",
                ".jpeg",
                ".gif",
                ".svg",
                "content/images",
                "assets/",
                "public/",
                "webmentions",
                "cards.min.css",
            ]
        ):
            continue
        # Prefer article-like paths
        if lower_full.count("/") < 4:
            # Likely homepage or high-level; keep but de-prioritize by adding later
            pass
        if full not in links:
            links.append(full)
        if cap and len(links) >= cap:
            break
        if not cap and len(links) >= max_links:
            break

    seen = set()
    articles: List[Dict[str, Any]] = []
    for link in links:
        if cap and len(articles) >= cap:
            break
        if link in seen:
            continue
        seen.add(link)
        art = await fetch_url_content(client, link, max_len=max_len)
        articles.append(art)
        if not cap and len(articles) >= max_links:
            break

    return {"url": base_url, "articles": articles}


def _compile_patterns(patterns: Optional[List[str]]) -> List[re.Pattern]:
    compiled: List[re.Pattern] = []
    if not patterns:
        return compiled
    for pat in patterns:
        try:
            compiled.append(re.compile(pat))
        except re.error:
            continue
    return compiled


def _same_host(url: str, target_host: str) -> bool:
    try:
        return urlparse(url).netloc == target_host
    except Exception:
        return False


async def _fetch_sitemap_urls(
    client: httpx.AsyncClient, base_url: str, target_host: str, cap: Optional[int]
) -> List[str]:
    """Best-effort sitemap crawler to enumerate article URLs."""
    sitemap_candidates = [
        base_url.rstrip("/") + "/sitemap.xml",
        base_url.rstrip("/") + "/sitemap_index.xml",
        base_url.rstrip("/") + "/sitemap-posts.xml",
    ]
    found_urls: List[str] = []
    seen_sitemaps = set()

    async def _gather_from_sitemap(url: str):
        if url in seen_sitemaps:
            return
        seen_sitemaps.add(url)
        try:
            resp = await client.get(url, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
        except Exception:
            return
        if resp.status_code >= 400:
            return
        try:
            root = ET.fromstring(resp.text)
        except Exception:
            # Fallback regex when XML parsing fails
            for loc in SITEMAP_LOC_RE.findall(resp.text or ""):
                loc = loc.strip()
                if loc and _same_host(loc, target_host) and loc not in found_urls:
                    found_urls.append(loc)
                    if cap and len(found_urls) >= cap:
                        return
            return

        tag = root.tag.lower()
        # sitemapindex: recurse into child sitemaps
        if tag.endswith("sitemapindex"):
            for sm in root.findall(".//{*}loc"):
                loc = (sm.text or "").strip()
                if not loc:
                    continue
                await _gather_from_sitemap(loc)
                if cap and len(found_urls) >= cap:
                    return
        # urlset: collect URLs
        elif tag.endswith("urlset"):
            for loc_el in root.findall(".//{*}loc"):
                loc = (loc_el.text or "").strip()
                if not loc:
                    continue
                if _same_host(loc, target_host) and loc not in found_urls:
                    found_urls.append(loc)
                    if cap and len(found_urls) >= cap:
                        return

    for sm_url in sitemap_candidates:
        await _gather_from_sitemap(sm_url)
        if cap and len(found_urls) >= cap:
            break

    return found_urls


def _match_filters(name: str, include: List[re.Pattern], exclude: List[re.Pattern]) -> bool:
    if include and not any(p.search(name) for p in include):
        return False
    if exclude and any(p.search(name) for p in exclude):
        return False
    return True


def _truncate(text: str, limit: int = FULL_TEXT_LIMIT) -> str:
    if not isinstance(text, str):
        return ""
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


async def _fetch_repo_readme(client: httpx.AsyncClient, full_name: str, token: Optional[str]) -> Dict[str, Any]:
    """Fetch README via GitHub API (raw), best effort."""
    headers = {"User-Agent": USER_AGENT, "Accept": GH_RAW_ACCEPT}
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    url = f"https://api.github.com/repos/{full_name}/readme"
    try:
        resp = await client.get(url, headers=headers)
    except Exception as exc:
        return {"path": "README.md", "error": str(exc)}
    if resp.status_code >= 400:
        return {"path": "README.md", "status": resp.status_code, "error": resp.text[:300]}
    return {"path": "README.md", "content": _truncate(resp.text, FULL_TEXT_LIMIT)}


async def _fetch_repo_docs(
    client: httpx.AsyncClient, full_name: str, token: Optional[str], max_files: int = 20
) -> List[Dict[str, Any]]:
    """Fetch up to max_files markdown docs from /docs (best effort, raw content)."""
    headers = {"User-Agent": USER_AGENT, "Accept": DEFAULT_GH_ACCEPT}
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    url = f"https://api.github.com/repos/{full_name}/contents/docs"
    try:
        resp = await client.get(url, headers=headers)
    except Exception:
        return []
    if resp.status_code >= 400:
        return []
    docs = []
    for entry in resp.json():
        if entry.get("type") != "file":
            continue
        name = entry.get("name", "")
        if not name.lower().endswith((".md", ".mdx")):
            continue
        download_url = entry.get("download_url")
        if not download_url:
            continue
        try:
            raw_resp = await client.get(
                download_url,
                headers={"User-Agent": USER_AGENT, "Accept": GH_RAW_ACCEPT, **({} if not token else {"Authorization": f"Bearer {token.strip()}"})},
            )
            if raw_resp.status_code < 400:
                docs.append({"path": f"docs/{name}", "content": _truncate(raw_resp.text, FULL_TEXT_LIMIT)})
        except Exception:
            continue
        if len(docs) >= max_files:
            break
    return docs


def _allow_file(name: str) -> bool:
    lower = name.lower()
    return lower.endswith(ALLOW_FILE_EXTS)


async def _fetch_repo_files(
    client: httpx.AsyncClient,
    full_name: str,
    token: Optional[str],
    allow_dirs: Optional[List[str]] = None,
    max_files: int = 200,
    max_size: int = 262144,
    max_depth: int = 4,
) -> List[Dict[str, Any]]:
    """Best-effort fetch of code/config/docs across the repo (bounded by max_files/max_depth)."""
    if allow_dirs is None:
        allow_dirs = []
    headers = {"User-Agent": USER_AGENT, "Accept": DEFAULT_GH_ACCEPT}
    raw_headers = {"User-Agent": USER_AGENT, "Accept": GH_RAW_ACCEPT}
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
        raw_headers["Authorization"] = f"Bearer {token.strip()}"

    files: List[Dict[str, Any]] = []

    # Depth-first traversal with bounds
    stack: List[tuple[str, int]] = [("", 0)]
    while stack and len(files) < max_files:
        dir_path, depth = stack.pop()
        if depth > max_depth:
            continue
        url = (
            f"https://api.github.com/repos/{full_name}/contents/{dir_path}"
            if dir_path
            else f"https://api.github.com/repos/{full_name}/contents"
        )
        try:
            resp = await client.get(url, headers=headers)
        except Exception:
            continue
        if resp.status_code >= 400:
            continue
        try:
            entries = resp.json()
        except Exception:
            continue
        for entry in entries:
            if len(files) >= max_files:
                break
            e_type = entry.get("type")
            name = entry.get("name", "")
            path = entry.get("path", name)
            if e_type == "dir":
                # Respect allow_dirs if provided; otherwise traverse everything up to max_depth
                if allow_dirs and depth == 0 and allow_dirs and name not in allow_dirs:
                    continue
                if depth < max_depth:
                    stack.append((path, depth + 1))
                continue
            if e_type != "file":
                continue
            size = entry.get("size", 0) or 0
            if size and size > max_size:
                continue
            if not _allow_file(name):
                continue
            download_url = entry.get("download_url")
            if not download_url:
                continue
            try:
                raw_resp = await client.get(download_url, headers=raw_headers)
            except Exception:
                continue
            if raw_resp.status_code >= 400:
                continue
            files.append({"path": path, "content": _truncate(raw_resp.text, FULL_TEXT_LIMIT)})
    return files


async def fetch_github_repos(
    client: httpx.AsyncClient,
    org: Optional[str] = None,
    user: Optional[str] = None,
    include: Optional[List[str]] = None,
    exclude: Optional[List[str]] = None,
    limit: int = 100,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Fetch public repositories for an org or user with optional filters and best-effort key content."""
    if not org and not user:
        return {"error": "org or user required"}

    headers = {"User-Agent": USER_AGENT, "Accept": DEFAULT_GH_ACCEPT}
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"

    base = f"https://api.github.com/orgs/{org}/repos" if org else f"https://api.github.com/users/{user}/repos"
    params = {"per_page": min(max(limit, 1), 100), "type": "public", "sort": "pushed"}

    try:
        resp = await client.get(base, headers=headers, params=params)
    except Exception as exc:
        return {"org": org, "user": user, "error": str(exc)}

    if resp.status_code >= 400:
        return {
            "org": org,
            "user": user,
            "status": resp.status_code,
            "error": resp.text[:500],
        }

    include_re = _compile_patterns(include)
    exclude_re = _compile_patterns(exclude)

    repos: List[Dict[str, Any]] = []
    for repo in resp.json():
        name = repo.get("name", "")
        if not _match_filters(name, include_re, exclude_re):
            continue
        repos.append(
            {
                "name": name,
                "full_name": repo.get("full_name"),
                "html_url": repo.get("html_url"),
                "description": repo.get("description"),
                "pushed_at": repo.get("pushed_at"),
                "stargazers_count": repo.get("stargazers_count"),
                "archived": repo.get("archived"),
                "topics": repo.get("topics", []),
            }
        )
        if len(repos) >= limit:
            break

    # Best-effort content fetch (README + a few docs) per repo
    for repo in repos:
        full_name = repo.get("full_name")
        if not full_name:
            continue
        repo["readme"] = await _fetch_repo_readme(client, full_name, token)
        repo["docs"] = await _fetch_repo_docs(client, full_name, token, max_files=20)
        repo["files"] = await _fetch_repo_files(
            client, full_name, token, allow_dirs=None, max_files=200, max_size=262144, max_depth=4
        )

    return {"org": org, "user": user, "repos": repos}


DISCORD_API_BASE = "https://discord.com/api/v10"


def _prepare_discord_token(token: str) -> str:
    token = token.strip()
    return token if token.lower().startswith("bot ") else f"Bot {token}"


def _parse_discord_timestamp(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        return None


async def fetch_discord_channel(
    client: httpx.AsyncClient,
    token: str,
    channel_id: str,
    limit: int = 50,
    since_hours: int = 24,
) -> Dict[str, Any]:
    """Fetch recent messages from a Discord channel."""
    headers = {
        "Authorization": _prepare_discord_token(token),
        "User-Agent": USER_AGENT,
    }
    params = {"limit": min(max(limit, 1), 100)}

    try:
        resp = await client.get(
            f"{DISCORD_API_BASE}/channels/{channel_id}/messages",
            headers=headers,
            params=params,
        )
    except Exception as exc:
        return {"channel_id": channel_id, "error": str(exc)}

    if resp.status_code >= 400:
        return {
            "channel_id": channel_id,
            "status": resp.status_code,
            "error": resp.text[:500],
        }

    data: List[Dict[str, Any]] = resp.json()
    cutoff: Optional[datetime] = None
    if since_hours:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=since_hours)

    messages: List[Dict[str, Any]] = []
    for msg in data:
        ts = msg.get("timestamp")
        dt = _parse_discord_timestamp(ts)
        if cutoff and dt and dt < cutoff:
            continue
        messages.append(
            {
                "id": msg.get("id"),
                "author": msg.get("author", {}).get("username"),
                "timestamp": ts,
                "content": msg.get("content", ""),
                "attachments": [
                    {"url": att.get("url")}
                    for att in msg.get("attachments", [])
                    if att.get("url")
                ],
                "embeds": [
                    {
                        "title": emb.get("title"),
                        "description": emb.get("description"),
                        "url": emb.get("url"),
                    }
                    for emb in msg.get("embeds", [])
                ],
                "url": f"https://discord.com/channels/@me/{channel_id}/{msg.get('id')}"
                if msg.get("id")
                else None,
            }
        )

    return {"channel_id": channel_id, "messages": messages}
