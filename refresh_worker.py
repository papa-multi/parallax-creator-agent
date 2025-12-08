"""
Lightweight background worker to keep the agent cache warm without blocking the UI.

What it does:
- Periodically calls the agent's /api/refresh endpoint to fetch GitHub/blog/Twitter data.
- Runs on the server side so the UI can serve chats with `use_cache=true` and skip refresh.

Env vars:
- WORKER_INTERVAL_SECONDS (default: 1800)   # how often to refresh
- AGENT_BASE_URL (default: http://localhost:3005)
- WORKER_LOG (default: stdout)
"""

import os
import sys
import time
from datetime import datetime

import httpx


def log(msg: str) -> None:
    ts = datetime.utcnow().isoformat() + "Z"
    print(f"[{ts}] {msg}", flush=True)


def main():
    base_url = os.getenv("AGENT_BASE_URL", "http://localhost:3005").rstrip("/")
    interval = int(os.getenv("WORKER_INTERVAL_SECONDS", "1800"))
    refresh_url = f"{base_url}/api/refresh"

    log(f"Starting refresh worker -> {refresh_url} every {interval}s")

    while True:
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(refresh_url, json={})
            if resp.status_code >= 400:
                log(f"Refresh failed ({resp.status_code}): {resp.text[:200]}")
            else:
                log("Refresh ok")
        except Exception as exc:
            log(f"Refresh error: {exc}")
        time.sleep(interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
