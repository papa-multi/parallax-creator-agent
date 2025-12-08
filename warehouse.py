import json
import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

DB_PATH = Path("data/warehouse.db")


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sources (
            id INTEGER PRIMARY KEY,
            source TEXT,
            type TEXT,
            title TEXT,
            url TEXT,
            fetched_at TEXT,
            content_full TEXT,
            content_summary TEXT,
            meta_json TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id INTEGER,
            kind TEXT,
            text TEXT,
            tags TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            UNIQUE(source_id, kind, text)
        )
        """
    )
    conn.commit()
    conn.close()


def _normalize_entry(entry: Dict) -> Dict:
    return {
        "id": entry.get("id"),
        "source": entry.get("source"),
        "type": entry.get("type") or "",
        "title": entry.get("title") or entry.get("repo") or entry.get("path") or entry.get("source"),
        "url": entry.get("url"),
        "fetched_at": entry.get("fetched_at"),
        "content_full": entry.get("content_full") or entry.get("content") or "",
        "content_summary": entry.get("content_summary") or entry.get("content") or "",
        "meta_json": json.dumps(entry.get("meta") or {}, ensure_ascii=False),
    }


def upsert_sources(entries: Iterable[Dict]):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    for entry in entries:
        row = _normalize_entry(entry)
        cur.execute(
            """
            INSERT INTO sources (id, source, type, title, url, fetched_at, content_full, content_summary, meta_json)
            VALUES (:id, :source, :type, :title, :url, :fetched_at, :content_full, :content_summary, :meta_json)
            ON CONFLICT(id) DO UPDATE SET
                source=excluded.source,
                type=excluded.type,
                title=excluded.title,
                url=excluded.url,
                fetched_at=excluded.fetched_at,
                content_full=excluded.content_full,
                content_summary=excluded.content_summary,
                meta_json=excluded.meta_json
            """,
            row,
        )
    conn.commit()
    conn.close()


def _fact_from_source(source_row: Dict) -> Optional[Tuple[str, str]]:
    """Return (kind, text) for a simple summary fact."""
    text = source_row.get("content_summary") or source_row.get("content_full") or ""
    if not isinstance(text, str) or len(text.strip()) < 40:
        return None
    kind = "summary"
    # Truncate to keep it concise
    return kind, text.strip()[:600]


def generate_facts_for_sources(source_ids: Optional[List[int]] = None):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    if source_ids:
        placeholders = ",".join("?" for _ in source_ids)
        cur.execute(f"SELECT * FROM sources WHERE id IN ({placeholders})", source_ids)
    else:
        cur.execute("SELECT * FROM sources")
    rows = cur.fetchall()
    cols = [c[0] for c in cur.description]
    for row in rows:
        src = dict(zip(cols, row))
        fact = _fact_from_source(src)
        if not fact:
            continue
        kind, text = fact
        cur.execute(
            """
            INSERT OR IGNORE INTO facts (source_id, kind, text, tags)
            VALUES (?, ?, ?, ?)
            """,
            (src["id"], kind, text, src.get("source") or ""),
        )
    conn.commit()
    conn.close()


def query_facts(query: str, limit: int = 20) -> List[Dict]:
    """Simple keyword LIKE search over facts; for now no embeddings here."""
    q = f"%{query.lower()}%"
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT f.id, f.source_id, f.kind, f.text, s.source, s.title, s.url
        FROM facts f
        JOIN sources s ON s.id = f.source_id
        WHERE lower(f.text) LIKE ?
        ORDER BY f.id DESC
        LIMIT ?
        """,
        (q, limit),
    )
    rows = cur.fetchall()
    cols = [c[0] for c in cur.description]
    conn.close()
    return [dict(zip(cols, r)) for r in rows]


def counts() -> Dict[str, int]:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT source, COUNT(*) FROM sources GROUP BY source")
    src_counts = {row[0]: row[1] for row in cur.fetchall()}
    cur.execute("SELECT COUNT(*) FROM facts")
    fact_total = cur.fetchone()[0]
    conn.close()
    return {"sources": src_counts, "facts": fact_total}
