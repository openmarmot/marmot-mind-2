"""Read this mind's own chat. There is no shared room."""

import json

from transcript import render_for_model

_READ_CHAT_TOOL = {
    "type": "function",
    "function": {
        "name": "read_chat",
        "description": (
            "Read earlier messages in this chat. "
            "before_id pages older than that id. Each message is timestamped. "
            "The latest page also includes the oldest human message when that "
            "message is no longer on the page."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "before_id": {
                    "type": "integer",
                    "description": "Return messages older than this id. Omit for the latest page.",
                },
                "limit": {
                    "type": "integer",
                    "description": "How many messages (default 40, max 80).",
                },
            },
        },
    },
}

_SEARCH_CHAT_TOOL = {
    "type": "function",
    "function": {
        "name": "search_chat",
        "description": "Find messages in this chat whose text contains a phrase. Case-insensitive.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Phrase to find in message text."},
                "limit": {
                    "type": "integer",
                    "description": "How many hits (default 20, max 40).",
                },
            },
            "required": ["query"],
        },
    },
}


def _limit(value, default: int, cap: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, min(cap, n))


def _format(messages: list, human_name: str) -> str:
    if not messages:
        return "(no messages)"
    lines = []
    for m in messages:
        prefix = f"#{m['id']} " if m.get("id") is not None else ""
        lines.append(prefix + render_for_model(m, human_name))
    return "\n\n".join(lines)


def _human_name(ctx) -> str:
    # The display name is passed in on the context when the loop starts.
    name = getattr(ctx, "human_name", None) if ctx else None
    return (name or "Human").strip() or "Human"


def execute_read_chat(ctx, before_id=None, limit=None) -> str:
    store = getattr(ctx, "store", None) if ctx else None
    if store is None:
        return json.dumps({"status": "error", "message": "chat unavailable"})
    if isinstance(before_id, bool):
        return json.dumps({"status": "error", "message": "before_id must be an integer"})
    try:
        before = int(before_id) if before_id not in (None, "") else None
    except (TypeError, ValueError):
        return json.dumps({"status": "error", "message": "before_id must be an integer"})
    messages = store.messages_before(before, _limit(limit, 40, 80))
    name = _human_name(ctx)
    if before is None:
        anchor = store.oldest_message("human")
        if anchor and not any(int(m["id"]) == int(anchor["id"]) for m in messages):
            opening = _format([anchor], name)
            page = _format(messages, name)
            return (
                "Opening message from the human. It is older than this page:\n\n"
                + opening
                + "\n\nLatest page:\n\n"
                + page
            )
    return _format(messages, name)


def execute_search_chat(ctx, query: str, limit=None) -> str:
    store = getattr(ctx, "store", None) if ctx else None
    if store is None:
        return json.dumps({"status": "error", "message": "chat unavailable"})
    q = (query or "").strip()
    if not q:
        return json.dumps({"status": "error", "message": "empty query"})
    messages = store.search_messages(q, _limit(limit, 20, 40))
    if not messages:
        return f"No messages contain: {q}"
    return _format(messages, _human_name(ctx))
