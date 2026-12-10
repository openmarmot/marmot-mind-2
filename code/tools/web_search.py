import json
from urllib.parse import urlencode

import requests

from sandbox import SandboxError

_WEB_SEARCH_TIMEOUT = 15

_WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web. Returns titles, snippets, and URLs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {
                    "type": "integer",
                    "description": "Number of results (1-10, default 5)",
                },
            },
            "required": ["query"],
        },
    },
}


def _format_results(query: str, data: dict) -> str:
    results = (data.get("web") or {}).get("results") or []
    if not results:
        return f"No results for: {query}"
    parts = [f"Query: {query}", f"Results ({len(results)}):"]
    for i, item in enumerate(results, 1):
        title = (item.get("title") or "(no title)").strip()
        url = (item.get("url") or "").strip()
        desc = (item.get("description") or "").strip()
        block = f"{i}. {title}"
        if desc:
            block += f"\n   {desc}"
        extras = item.get("extra_snippets") or []
        if isinstance(extras, list):
            for snippet in extras:
                text = (snippet or "").strip() if isinstance(snippet, str) else ""
                if text and text != desc:
                    block += f"\n   {text}"
        if url:
            block += f"\n   {url}"
        parts.append(block)
    return "\n\n".join(parts)


def execute_web_search(ctx, query: str, max_results: int = 5) -> str:
    api_key = ctx.brave_api_key if ctx else None
    if not api_key:
        return "Error: web search not configured (set brave_api_key in mind config)"
    q = (query or "").strip()
    if not q:
        return "Error: empty query"
    try:
        n = max(1, min(int(max_results), 10))
    except (TypeError, ValueError):
        n = 5
    headers = {
        "Accept": "application/json",
        "X-Subscription-Token": api_key,
    }
    sandbox = getattr(ctx, "sandbox", None) if ctx else None
    try:
        if sandbox is not None:
            mind = getattr(ctx, "mind_name", "") or ""
            if not mind:
                return "Error: sandbox has no mind to search from"
            url = "https://api.search.brave.com/res/v1/web/search?" + urlencode({"q": q, "count": str(n)})
            status, _ctype, body = sandbox.http_get(
                mind,
                (ctx.tool_calls_dir if ctx else None) or ".",
                url,
                headers=headers,
                limit=2_000_000,
                timeout=_WEB_SEARCH_TIMEOUT,
            )
            text = body.decode("utf-8", "replace")
            if status != 200:
                detail = text[:500]
                return f"Error: Brave Search HTTP {status}" + (f" — {detail}" if detail else "")
            return _format_results(q, json.loads(text))
        r = requests.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers=headers,
            params={"q": q, "count": n},
            timeout=_WEB_SEARCH_TIMEOUT,
        )
        if r.status_code != 200:
            detail = (r.text or "")[:500]
            return f"Error: Brave Search HTTP {r.status_code}" + (f" — {detail}" if detail else "")
        return _format_results(q, r.json())
    except SandboxError as e:
        return f"Error: {e}"
    except requests.Timeout:
        return f"Error: timed out after {_WEB_SEARCH_TIMEOUT}s"
    except Exception as e:
        return f"Error: {str(e)}"
