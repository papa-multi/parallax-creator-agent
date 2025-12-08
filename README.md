# Qwen3-4B Agent (Parallax-backed) — Run Book

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#)
[![Status](https://img.shields.io/badge/build-manual-lightgrey.svg)](#)
[![License](https://img.shields.io/badge/license-TBD-orange.svg)](#license)

A FastAPI agent and browser UI on port `3005` that forwards chat requests to a Parallax model on `3001` and answers with a retrieval pipeline (tweets, blogs, GitHub, optional embeddings/FAISS).

This document is written for someone who has never seen the repo. Follow the steps in order.

## Quick Start (TL;DR)
```bash
cd qwen3-4b-agent
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python ingest_worker.py          # build corpus (optional but recommended)
python agent_server.py           # serve UI on :3005 (requires Parallax on :3001)
open http://localhost:3005
```

## 1) Prerequisites
- Python 3.10+
- `pip` (or `uv`/`pipx`)
- Parallax running a model and listening on `http://localhost:3001/v1/chat/completions`
- Optional: Node 18+ and pnpm if you want to rebuild the UI bundle (not required to run)

## 2) Set up the environment
```bash
cd qwen3-4b-agent
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```
If you plan to use embeddings (FAISS), also install:
```bash
pip install faiss-cpu sentence-transformers numpy
```

## 3) Configure secrets and sources
- Copy `sources.example.json` to `sources.json` and edit:
  - `github.token_env`: name of an env var holding a GitHub token (or put the token string here, but environment variables are safer).
  - `discord.token_env`: env var for a Discord bot token if you ingest Discord links.
  - `twitter_links`: seed tweet URLs to ingest.
  - `blogs` and `fixed_urls`: add sites to crawl.
- Set environment variables (best placed in `.env`):
  - `PARALLAX_CHAT_ENDPOINT` (alias `AGENT_UPSTREAM_URL`): Parallax chat endpoint.
  - `AGENT_DISABLE_LIVE_FETCH` (default `1`): set to `0` to allow on-demand fetch/hydration.
  - `GITHUB_TOKEN`, `DISCORD_TOKEN`, etc., matching the `*_env` keys you configured.
  - `AGENT_MODEL_NAME`: name passed to Parallax (default `Qwen/Qwen3-1.7B`).
- `PORT` (default `3005`).

### .env and configuration
- `.env` (not checked in) is where you put secrets and runtime overrides. Typical keys:
  - `GITHUB_TOKEN`, `DISCORD_TOKEN`, any `*_env` keys referenced in `sources.json`.
  - `PARALLAX_CHAT_ENDPOINT` / `AGENT_UPSTREAM_URL`, `AGENT_MODEL_NAME`, `PORT`.
  - `AGENT_DISABLE_LIVE_FETCH` (0 to hydrate links), `ENABLE_EMBEDDINGS` (1 to use FAISS).
  - `AGENT_CONTEXT_MAX_CHARS`, `AGENT_CONTEXT_TOP_K`, caps per source (tuning).
- `sources.json` (copy from `sources.example.json`):
  - `twitter_links`: list of tweet URLs to seed; the worker will fetch and hydrate them.
  - `blogs`: list of blog base URLs; the worker pulls RSS/sitemap to ingest posts automatically.
  - `github`: org/user/include/exclude/limit, plus `token_env` pointing to your GitHub token env var.
  - `discord`: channels + token env var if you ingest Discord links.

## 4) Build or refresh the corpus (recommended)
The agent reads from `data/corpus.jsonl`.
```bash
. .venv/bin/activate
export AGENT_DISABLE_LIVE_FETCH=0   # allow hydration of links (tweets/blogs)
python ingest_worker.py             # pulls GitHub/blog/Discord/Twitter into data/corpus.jsonl (keep running to stay fresh)
python build_faiss.py               # builds data/faiss.index + faiss_meta.json (if embeddings installed)
export ENABLE_EMBEDDINGS=1          # enable FAISS retrieval in the server
```
You can keep `ingest_worker.py` running (tmux/systemd) to keep the corpus fresh. Control cadence with `WORKER_INTERVAL_SECONDS` (default 1800s).

## 5) Run Parallax (upstream model)
Example:
```bash
parallax run -m Qwen/Qwen3-8B --host 0.0.0.0 --port 3001
```
Any Parallax-served model is fine; ensure the endpoint matches `PARALLAX_CHAT_ENDPOINT`.

## 6) Start the agent server and UI
```bash
. .venv/bin/activate
export ENABLE_EMBEDDINGS=1            # optional
export AGENT_DISABLE_LIVE_FETCH=0     # optional, enables live URL fetch/hydration
python agent_server.py
```
Open `http://localhost:3005` for the UI. API endpoint: `POST /api/chat` with OpenAI-style messages.

## 7) Demo screenshot
Replace with your own once captured:
```
![UI screenshot](ui/screenshot.png)
```

## 8) How to make the agent better (tuning knobs)
- Retrieval depth/size:
  - `AGENT_CONTEXT_MAX_CHARS` (default 40000): lower to reduce latency/timeouts; raise (20k–40k) for more evidence.
  - `AGENT_CONTEXT_TOP_K` (default 50): how many top hits to consider.
  - Per-source caps (light/full): tweets/blog/github are higher by default; bump further if your corpus is tweet-heavy.
  - `AGENT_NO_CONTEXT_CAPS=1`: remove per-source caps (twitter/blog/github).
  - `AGENT_SELECT_KEYWORD_WEIGHT`, `AGENT_SELECT_RECENCY_WEIGHT`: balance relevance vs. freshness.
  - `AGENT_CONTEXT_MODE` (`auto|full|summary`): prefer summaries vs. full text.
- Pipeline shape:
  - `AGENT_PIPELINE_MODE` (`auto|light|full`): force lighter or full planner/reader/synth chain.
- Upstream robustness:
  - `AGENT_UPSTREAM_TIMEOUT` (default 120s): raise if long generations/timeouts; lower to fail fast.
  - `PARALLAX_DEFAULT_MAX_TOKENS` (Parallax side): raise to let the model generate longer.
- Embeddings:
  - Install FAISS + sentence-transformers, run `build_faiss.py`, set `ENABLE_EMBEDDINGS=1`.
  - A simple warehouse (SQLite) stores sources and precomputed facts; embeddings are still used for semantic search.
- Live fetch:
  - Set `AGENT_DISABLE_LIVE_FETCH=0` to allow on-demand hydration of missing blog/GitHub content; keep it `1` for offline-only.
  - Keep `ingest_worker.py` running so tweets/blogs stay hydrated; empty rows are logged at startup.
- Cache and sources:
  - `AGENT_CACHE_PATH` (default `cache.json`): persists Twitter link ingest; clear if stale.
  - `AGENT_CORPUS_PATH` (default `data/corpus.jsonl`): point to another corpus if desired.
- UI token budget:
  - `VITE_MAX_TOKENS` in the frontend (if rebuilding) controls the UI max tokens (default 4096).
- Performance:
  - Run uvicorn with workers: `uvicorn agent_server:app --host 0.0.0.0 --port 3005 --workers 2`.
  - Keep corpus small and focused; adjust ingest limits (`github.limit`, `blogs.limit`, Discord channel limits).

## 9) Optional components
- Discord bot ingestion: configure `discord_bot.py` with a bot token, or rely on `ingest_worker.py` with Discord channels configured in `sources.json`.
- Refresh worker: `refresh_worker.py` can be scheduled to keep content fresh.
- Frontend rebuild (optional): install Node 18+ and pnpm, then run `pnpm install && pnpm build` in `ui/`; the built assets live in `ui/dist/` (served by FastAPI).

## 10) File/Dir map
- `agent_server.py` — FastAPI app + retrieval/generation pipeline.
- `ingest_worker.py` — pulls sources into `data/corpus.jsonl`.
- `build_faiss.py` — builds FAISS index for embeddings.
- `content_fetcher.py` — helpers for GitHub/blog/Discord/Twitter fetching.
- `data/` — corpus, FAISS index, raw pulls.
- `cache.json` — cached Twitter link content.
- `config.json` / `sources.json` — runtime and source configuration.
- `system_prompt.md` — system prompt used in synthesis.
- `ui/` — static UI (served from `http://localhost:3005`).
- `warehouse.py` — SQLite-backed store for sources + precomputed facts (auto-filled on startup).

## 11) Health, logs, troubleshooting
- Logs: `agent_server.log` captures planner/reader/synth events and errors.
- Corpus status: `curl http://localhost:3005/api/corpus/status`.
- If you see upstream timeouts/500s: raise `AGENT_UPSTREAM_TIMEOUT`, lower `AGENT_CONTEXT_MAX_CHARS`, or reduce ingest size.
- If answers repeat: the agent tracks recent responses and used IDs; re-run with fresh corpus or lower `AGENT_CONTEXT_TOP_K`.
- If embeddings are ignored: ensure `ENABLE_EMBEDDINGS=1` and `data/faiss.index` exists.

## 12) Links
- Issues: [GitHub Issues](../../issues)
- Wiki/Docs: [GitHub Wiki](../../wiki)

## 13) License
No license file is present yet. Please add a `LICENSE` file and update the badge above to reflect the chosen license.

## 14) Security reminders
- Do not check secrets (GitHub/Discord/Twitter tokens) into `config.json` or VCS. Use environment variables and `.env` (ignored by git).
- Rotate tokens if you ever ran with plaintext tokens in configs.
