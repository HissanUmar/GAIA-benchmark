import requests

WEBSEARCH_URL = "http://localhost:8001"

def web_search(query: str, max_results: int = 5) -> str:
    """Search the web and return ranked text snippets.
    Use SHORT keyword queries (2-5 words), not full sentences.
    """
    try:
        r = requests.post(
            f"{WEBSEARCH_URL}/search",
            json={"query": query, "max_results": max_results},
            timeout=30,
        )
        r.raise_for_status()
        items = r.json().get("results", [])
        if not items:
            return "No results found."
        return "\n\n".join(
            f"Title: {it['title']}\nURL: {it['url']}\nSnippet: {it['text']}"
            for it in items
        )
    except Exception as e:
        return f"Search failed: {e}"


def fetch_webpage(url: str) -> str:
    """Fetch a webpage and return clean Markdown text."""
    try:
        r = requests.post(f"{WEBSEARCH_URL}/fetch", json={"url": url}, timeout=30)
        r.raise_for_status()
        return r.json().get("text") or "Fetch failed: no content extracted."
    except Exception as e:
        return f"Fetch failed: {e}"