"""Web search / fetch tools backed by the self-hosted search service
(Oracle VM, reached through an SSH tunnel).

Env:
    WEBSEARCH_URL   base URL of the service (default http://localhost:8001)
"""
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

WEBSEARCH_URL = os.environ.get("WEBSEARCH_URL", "http://localhost:8001").rstrip("/")
SEARCH_TIMEOUT = 60
FETCH_TIMEOUT = 30
RETRY_DELAY = 2

# Diagnostics of the most recent web_search call. The agent reads this
# right after calling web_search and logs it into the trace.
LAST_SEARCH_META: dict = {}


def _error_text(r: requests.Response) -> str:
    try:
        body = r.json()
        return str(body.get("error") or body)[:300]
    except ValueError:
        return (r.text or f"http_{r.status_code}")[:300]


def check_health() -> tuple[bool, str]:
    """Call GET /health/deep once. Returns (ok, message)."""
    try:
        r = requests.get(f"{WEBSEARCH_URL}/health/deep", timeout=SEARCH_TIMEOUT)
    except requests.RequestException as e:
        return False, (f"Search service unreachable at {WEBSEARCH_URL}: "
                       f"{type(e).__name__}: {e}. Is the SSH tunnel up?")
    if r.status_code != 200:
        return False, f"Search service unhealthy (HTTP {r.status_code}): {_error_text(r)}"
    try:
        return True, f"Search service OK: {r.json()}"
    except ValueError:
        return True, "Search service OK"


def web_search(query: str, max_results: int = 5) -> str:
    """Search the web and return ranked results with page excerpts.
    Use SHORT keyword queries (2-5 words), not full sentences.
    """
    global LAST_SEARCH_META
    LAST_SEARCH_META = {"query": query, "status": None, "reason": None, "total": None}

    last_err = ""
    data = None
    for attempt in range(2):
        try:
            r = requests.post(
                f"{WEBSEARCH_URL}/search",
                json={"query": query, "max_results": max_results},
                timeout=SEARCH_TIMEOUT,
            )
            if r.status_code == 200:
                data = r.json()
                break
            # 503 = engines/SearXNG down, 500 = crash. Same handling.
            last_err = f"http_{r.status_code}: {_error_text(r)}"
            try:
                diag = r.json().get("diagnostics") or {}
                LAST_SEARCH_META.update(status=diag.get("status", "failed"),
                                        reason=diag.get("reason", last_err))
            except ValueError:
                LAST_SEARCH_META.update(status="failed", reason=last_err)
        except (requests.RequestException, ValueError) as e:
            last_err = f"{type(e).__name__}: {e}"
            LAST_SEARCH_META.update(status="failed", reason=last_err)
        if attempt == 0:
            time.sleep(RETRY_DELAY)

    if data is None:
        return f"search unavailable: {last_err}"

    diag = data.get("diagnostics") or {}
    timings = data.get("timings") or {}
    status = diag.get("status", "ok")
    reason = diag.get("reason", "")
    LAST_SEARCH_META.update(status=status, reason=reason, total=timings.get("total"))

    items = data.get("results") or []
    if not items:
        msg = "No results found."
        if reason:
            msg += f" [{status}: {reason}]"
        return msg

    blocks = []
    for i, it in enumerate(items, 1):
        tag = "page excerpt" if it.get("fetched") else "snippet"
        blocks.append(
            f"[{i}] {it.get('title', '')}\n"
            f"URL: {it.get('url', '')}\n"
            f"Text ({tag}): {it.get('text', '')}"
        )
    out = "\n\n".join(blocks)
    if status == "degraded":
        out += f"\n\n[degraded: {reason}]"
    return out


def fetch_webpage(url: str) -> str:
    """Fetch a webpage and return clean Markdown text."""
    try:
        r = requests.post(f"{WEBSEARCH_URL}/fetch", json={"url": url}, timeout=FETCH_TIMEOUT)
    except requests.RequestException as e:
        return f"Fetch failed: {type(e).__name__}: {e}"

    if r.status_code == 200:
        try:
            return r.json()["text"]
        except (ValueError, KeyError, TypeError) as e:
            return f"Fetch failed: bad response ({type(e).__name__})"
    # 502 -> {"url", "error": timeout | http_<code> | captcha | too_short | error}
    return f"Fetch failed: {_error_text(r)}"