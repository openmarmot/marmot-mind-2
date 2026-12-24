"""Mind-to-mind mail tools. Delivery stays in the harness, not the container."""

import json

from mind_mail import messaging_enabled


def _error(message: str, **extra) -> str:
    payload = {"status": "error", "message": message}
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _manager(ctx):
    store = getattr(ctx, "store", None) if ctx else None
    manager = getattr(ctx, "manager", None) if ctx else None
    if manager is None and store is not None:
        manager = getattr(store, "manager", None)
    return manager


_LIST_MINDS_TOOL = {
    "type": "function",
    "function": {
        "name": "list_minds",
        "description": (
            "List other minds you can message. Each row has username, loop_running, "
            "and current focus. A firewalled mind is omitted. If your own messaging "
            "is disabled, the list is empty. Group-only messaging lists only minds "
            "in the same sidebar group."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}


def execute_list_minds(ctx) -> str:
    manager = _manager(ctx)
    store = getattr(ctx, "store", None) if ctx else None
    if manager is None or store is None:
        return _error("mind mail is unavailable")
    result = manager.list_reachable_minds(store.username)
    payload = {"status": "ok", "minds": result.get("minds") or []}
    if result.get("note"):
        payload["note"] = result["note"]
    return json.dumps(payload, ensure_ascii=False)


_SEND_MIND_MESSAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "send_mind_message",
        "description": (
            "Send a message to another mind. Delivery is fire-and-forget into that "
            "mind's inbox, which is separate from the human chat. wake defaults to "
            "true: the other mind is woken early only when its loop is running, it "
            "is not already thinking, and its next scheduled wake is more than 5 "
            "minutes away. file_paths is a workspace path, or a list of paths, "
            "copied into a host-managed transfer the recipient can save later. "
            "Pass thread_id to continue an earlier exchange."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "description": "Username of the other mind.",
                },
                "message": {
                    "type": "string",
                    "description": "Text to send. May be empty when files are attached.",
                },
                "wake": {
                    "type": "boolean",
                    "description": "Whether to try waking the recipient. Default true.",
                },
                "thread_id": {
                    "type": "string",
                    "description": "Existing thread to continue. Omit to start a new one.",
                },
                "file_paths": {
                    "description": (
                        "Optional workspace path, or list of paths, to attach. "
                        "Relative paths are under /workspace."
                    ),
                    "anyOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                },
            },
            "required": ["to", "message"],
        },
    },
}


def execute_send_mind_message(ctx, args: dict) -> str:
    manager = _manager(ctx)
    store = getattr(ctx, "store", None) if ctx else None
    if manager is None or store is None:
        return _error("mind mail is unavailable")
    if not isinstance(args, dict):
        return _error("arguments must be an object")
    to = args.get("to")
    if not isinstance(to, str) or not to.strip():
        return _error("to is required")
    message = args.get("message")
    if message is None:
        message = ""
    if not isinstance(message, str):
        return _error("message must be text")
    wake = args.get("wake", True)
    if wake is None:
        wake = True
    if not isinstance(wake, bool):
        return _error("wake must be true or false")
    thread_id = args.get("thread_id")
    if thread_id is not None and not isinstance(thread_id, str):
        return _error("thread_id must be text")
    result = manager.send_mind_message(
        store.username,
        to,
        message,
        wake=wake,
        thread_id=thread_id,
        file_paths=args.get("file_paths"),
        ctx=ctx,
    )
    return json.dumps(result, ensure_ascii=False)


_READ_MIND_MESSAGES_TOOL = {
    "type": "function",
    "function": {
        "name": "read_mind_messages",
        "description": (
            "Read recent mind-to-mind history, incoming and outgoing. "
            "Filter with with_mind or thread_id. This is not the human chat; "
            "use read_chat for that."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "with_mind": {
                    "type": "string",
                    "description": "Only messages with this other mind.",
                },
                "thread_id": {
                    "type": "string",
                    "description": "Only messages in this thread.",
                },
                "limit": {
                    "type": "integer",
                    "description": "How many recent messages to return. Default 20.",
                },
            },
        },
    },
}


def execute_read_mind_messages(ctx, args: dict) -> str:
    store = getattr(ctx, "store", None) if ctx else None
    if store is None:
        return _error("mind mail is unavailable")
    if not messaging_enabled(store):
        return json.dumps({
            "status": "ok",
            "messages": [],
            "note": "mind-to-mind messaging is disabled for this mind",
        }, ensure_ascii=False)
    if not isinstance(args, dict):
        args = {}
    with_mind = args.get("with_mind")
    if with_mind is not None and not isinstance(with_mind, str):
        return _error("with_mind must be text")
    thread_id = args.get("thread_id")
    if thread_id is not None and not isinstance(thread_id, str):
        return _error("thread_id must be text")
    limit = args.get("limit", 20)
    try:
        limit_n = 20 if limit is None or limit == "" else int(limit)
    except (TypeError, ValueError):
        return _error("limit must be an integer")
    rows = store.list_mind_messages(
        with_mind=with_mind,
        thread_id=thread_id,
        limit=limit_n,
    )
    public = []
    for msg in rows:
        public.append({
            "message_id": msg["id"],
            "direction": msg["direction"],
            "peer": msg["peer"],
            "sender": msg["sender"],
            "recipient": msg["recipient"],
            "thread_id": msg["thread_id"],
            "text": msg["text"],
            "attachments": [
                {
                    "filename": att.get("filename"),
                    "bytes": att.get("bytes"),
                }
                for att in (msg.get("attachments") or [])
            ],
            "wake": msg["wake"],
            "created_at": msg["created_at"],
            "read_at": msg["read_at"],
        })
    return json.dumps({"status": "ok", "messages": public}, ensure_ascii=False)


_SAVE_MIND_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "save_mind_file",
        "description": (
            "Copy an attachment from an incoming mind message into your workspace. "
            "message_id is the inbox id from the tick prompt or read_mind_messages. "
            "The default destination is /workspace/inbox/<sender>/<filename>. "
            "dest_path is a workspace path if you want it somewhere else."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "message_id": {
                    "type": "integer",
                    "description": "Incoming mind message id.",
                },
                "filename": {
                    "type": "string",
                    "description": "Attachment filename from that message.",
                },
                "dest_path": {
                    "type": "string",
                    "description": (
                        "Optional workspace destination. Relative paths are under "
                        "/workspace. Default /workspace/inbox/<sender>/<filename>."
                    ),
                },
            },
            "required": ["message_id", "filename"],
        },
    },
}


def execute_save_mind_file(ctx, args: dict) -> str:
    manager = _manager(ctx)
    store = getattr(ctx, "store", None) if ctx else None
    if manager is None or store is None:
        return _error("mind mail is unavailable")
    if not isinstance(args, dict):
        return _error("arguments must be an object")
    filename = args.get("filename")
    if not isinstance(filename, str) or not filename.strip():
        return _error("filename is required")
    dest = args.get("dest_path")
    if dest is not None and not isinstance(dest, str):
        return _error("dest_path must be text")
    result = manager.save_mind_file(
        store.username,
        args.get("message_id"),
        filename,
        dest_path=dest,
        ctx=ctx,
    )
    return json.dumps(result, ensure_ascii=False)
