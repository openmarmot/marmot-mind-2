"""Fit a think-loop prompt into a configured context window.

Token counts are a conservative estimate (no model tokenizer). Images count as
vision tokens, not as the length of their base64. When the prompt is over the
window, older tool results are shortened and older chat is dropped so a reply
still fits.
"""

import json

# Leave at least this much of the window for the reply, when the window is large.
_REPLY_FLOOR = 1024
# One generation stops here even when the window has more room. Matches the
# TensorFold server default, and bounds how long a runaway reply holds a slot.
_REPLY_CAP = 32768
# A vision part is expensive, but nothing like its base64 text.
_IMAGE_TOKENS = 1200


def estimate_tokens(text: str) -> int:
    """Overestimate tokens so we shrink before the server rejects the prompt."""
    if not text:
        return 0
    other = 0
    ascii_n = 0
    for ch in text:
        if ord(ch) < 128:
            ascii_n += 1
        else:
            other += 1
    return (ascii_n + 2) // 3 + other


def _content_tokens(content) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return estimate_tokens(content)
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                total += _IMAGE_TOKENS
            elif isinstance(part, dict):
                total += estimate_tokens(part.get("text") or "")
            else:
                total += estimate_tokens(str(part))
        return total
    return estimate_tokens(json.dumps(content, ensure_ascii=False))


def _args_text(raw) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    try:
        return json.dumps(raw, ensure_ascii=False)
    except Exception:
        return str(raw)


def estimate_message(msg: dict) -> int:
    total = 4 + _content_tokens(msg.get("content"))
    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        if not isinstance(fn, dict):
            continue
        total += 8
        total += estimate_tokens(fn.get("name") or "")
        total += estimate_tokens(_args_text(fn.get("arguments")))
    return total


def estimate_messages(messages: list, tools=None) -> int:
    total = sum(estimate_message(m) for m in messages)
    if tools:
        total += estimate_tokens(json.dumps(tools, ensure_ascii=False))
    return total


def reply_room(max_context: int) -> int:
    """Tokens held back so the reply is not squeezed to nothing."""
    if max_context <= 2:
        return 1
    return min(_REPLY_FLOOR, max_context // 4)


def reply_budget(max_context: int, used_tokens: int) -> int:
    """Reply tokens that still fit when the server counts the prompt higher.

    The estimate here runs short of the rendered chat (template and tokenizer).
    Servers reject the call when prompt tokens plus max_tokens exceed the
    window, so the request gives back a fifth of the estimate. The result is
    also capped, because a normal reply stops on its own and a runaway one
    should not hold a slot for the rest of the window.
    """
    room = max(1, int(max_context) - int(used_tokens))
    slack = max(2048, int(used_tokens) // 5)
    if slack >= room:
        slack = room // 5
    return min(_REPLY_CAP, max(1, room - slack))


def _oneline(content, limit: int = 160) -> str:
    if isinstance(content, list):
        texts = []
        images = 0
        for part in content:
            if not isinstance(part, dict):
                texts.append(str(part))
            elif part.get("type") == "image_url":
                images += 1
            elif part.get("text"):
                texts.append(part["text"])
        text = " ".join(texts)
        if images:
            text += f" [{images} image(s)]"
    else:
        text = "" if content is None else str(content)
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text or "(empty)"


def _has_image(msg: dict) -> bool:
    content = msg.get("content")
    return isinstance(content, list) and any(
        isinstance(p, dict) and p.get("type") == "image_url" for p in content
    )


def _strip_images(msg: dict) -> bool:
    content = msg.get("content")
    if not isinstance(content, list) or not _has_image(msg):
        return False
    kept = [p for p in content if not (isinstance(p, dict) and p.get("type") == "image_url")]
    kept.append({"type": "text", "text": "[image cleared to fit context]"})
    msg["content"] = kept
    return True


def _groups(messages: list) -> tuple[list, list]:
    """Split leading system prompt from conversation and tool-call rounds."""
    head_end = 0
    while head_end < len(messages) and messages[head_end].get("role") == "system":
        head_end += 1
    head = messages[:head_end]
    rest = messages[head_end:]
    groups = []
    i = 0
    while i < len(rest):
        msg = rest[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            j = i + 1
            while j < len(rest) and rest[j].get("role") == "tool":
                j += 1
            groups.append(rest[i:j])
            i = j
        else:
            groups.append([msg])
            i += 1
    return head, groups


def _summarize_group(group: list) -> str:
    lines = []
    for msg in group:
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                if not isinstance(fn, dict):
                    continue
                name = fn.get("name") or "tool"
                args = " ".join(_args_text(fn.get("arguments")).split())[:80]
                lines.append(f"- {name}({args})" if args else f"- {name}")
            if msg.get("content") and not msg.get("tool_calls"):
                lines.append("- assistant: " + _oneline(msg.get("content")))
        elif role == "tool":
            lines.append("  result: " + _oneline(msg.get("content")))
        else:
            lines.append(f"- {role or 'message'}: " + _oneline(msg.get("content")))
    text = "\n".join(lines)
    if len(text) > 600:
        text = text[:599] + "…"
    return text


def _clip(text: str, limit: int) -> str:
    note = "\n…[truncated to fit context]"
    if estimate_tokens(text) <= limit:
        return text
    if limit <= estimate_tokens(note):
        return note.strip()
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid] + note) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + note


def _shrink_context_text(text: str, limit: int) -> tuple[str, str | None]:
    """Drop oldest chat blocks, then clip, until the text fits."""
    if estimate_tokens(text) <= limit:
        return text, None
    marker = "--- Recent chat room messages ---"
    if marker not in text:
        return _clip(text, limit), "prompt clipped to fit context"
    head, rest = text.split(marker, 1)
    # rest is "\n" + chat blocks + optional newer sections
    suffix = ""
    new_marker = "--- NEW messages since last loop ---"
    if new_marker in rest:
        rest, suffix = rest.split(new_marker, 1)
        suffix = new_marker + suffix
    chunks = []
    trailing = []
    for part in rest.split("\n\n"):
        stripped = part.lstrip("\n")
        if stripped.startswith("#") and not trailing:
            chunks.append(stripped)
        elif stripped.strip():
            trailing.append(part.strip("\n"))
    if trailing:
        extra = "\n\n".join(trailing)
        suffix = (extra + "\n\n" + suffix) if suffix else extra

    omitted = 0
    def assembled(note: str) -> str:
        body = head + marker + "\n"
        if note:
            body += note + "\n\n"
        if chunks:
            body += "\n\n".join(chunks)
        if suffix:
            body += "\n\n" + suffix
        return body

    while chunks and estimate_tokens(assembled("")) > limit:
        chunks.pop(0)
        omitted += 1
    note = f"Older chat omitted ({omitted} messages) to fit the context window." if omitted else ""
    text_out = assembled(note)
    if estimate_tokens(text_out) <= limit:
        return text_out, (f"omitted {omitted} older chat messages" if omitted else None)
    clipped = _clip(text_out, limit)
    return clipped, "prompt clipped to fit context"


def _assemble(head: list, groups: list, summary: str | None) -> list:
    out = list(head)
    if summary:
        out.append({
            "role": "user",
            "content": (
                "Earlier rounds in this loop were summarized to fit the context window:\n"
                + summary
            ),
        })
    for group in groups:
        out.extend(group)
    return out


def fit_messages(messages: list, max_context: int, tools=None) -> tuple[list, list[str]]:
    """Return messages that fit in the window, plus notes describing what changed.

    The list and message dicts may be updated in place. Tool-call groups stay
    paired so the chat request stays valid.
    """
    max_context = int(max_context)
    if max_context <= 0:
        return messages, []
    floor = reply_room(max_context)
    tool_tokens = estimate_tokens(json.dumps(tools, ensure_ascii=False)) if tools else 0
    limit = max(1, max_context - floor - tool_tokens)
    notes = []

    def over() -> bool:
        return estimate_messages(messages) > limit

    if not over():
        return messages, notes

    head, groups = _groups(messages)
    # Keep the newest image; clear older ones.
    image_msgs = [m for g in groups for m in g if _has_image(m)]
    for msg in image_msgs[:-1]:
        if _strip_images(msg):
            notes.append("cleared older images")
    messages = _assemble(head, groups, None)
    if not over():
        return messages, _dedupe(notes)

    # Shorten tool results from the oldest rounds, leaving the latest round intact.
    shortened = 0
    for group in groups[:-1] if len(groups) > 1 else []:
        for msg in group:
            if msg.get("role") != "tool":
                continue
            brief = "[shortened to fit context] " + _oneline(msg.get("content"))
            if estimate_tokens(brief) >= _content_tokens(msg.get("content")):
                continue
            msg["content"] = brief
            shortened += 1
        messages = _assemble(head, groups, None)
        if not over():
            break
    if shortened:
        notes.append(f"shortened {shortened} old tool results")
    if not over():
        return messages, _dedupe(notes)

    # Drop whole older rounds into one summary, stopping as soon as it fits.
    dropped = []
    while len(groups) > 1 and over():
        dropped.append(_summarize_group(groups.pop(0)))
        messages = _assemble(head, groups, "\n".join(dropped))
    if dropped:
        notes.append(f"summarized {len(dropped)} earlier tool rounds")
    if not over():
        return messages, _dedupe(notes)

    # The context block itself is too big: drop oldest chat, then clip.
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, str) or "--- Recent chat room messages ---" not in content:
            continue
        room = limit - (estimate_messages(messages) - _content_tokens(content))
        shrunk, note = _shrink_context_text(content, max(1, room))
        msg["content"] = shrunk
        if note:
            notes.append(note)
        break
    if not over():
        return messages, _dedupe(notes)

    # Strip any remaining images before clipping text or touching the system prompt.
    for msg in messages:
        if msg.get("role") != "system" and _strip_images(msg):
            notes.append("cleared remaining images")
    if not over():
        return messages, _dedupe(notes)

    # Last resort: clip non-system text first, and only touch the system prompt
    # if the system prompt itself still exceeds the remaining window.
    for include_system in (False, True):
        guard = 0
        while over() and guard < 20:
            guard += 1
            slot, target_len = _longest_text_slot(messages, include_system=include_system)
            if slot is None or target_len < 40:
                break
            target, part_idx, text = slot
            room = limit - (estimate_messages(messages) - estimate_tokens(text))
            clipped = _clip(text, max(1, room))
            if clipped == text:
                break
            if part_idx is None:
                target["content"] = clipped
            else:
                target["content"][part_idx] = {**target["content"][part_idx], "text": clipped}
            notes.append("clipped prompt text to fit context")
        if not over():
            break
    return messages, _dedupe(notes)


def _longest_text_slot(messages: list, *, include_system: bool):
    best = None
    best_len = 0
    for msg in messages:
        if not include_system and msg.get("role") == "system":
            continue
        content = msg.get("content")
        if isinstance(content, str) and len(content) > best_len:
            best = (msg, None, content)
            best_len = len(content)
        elif isinstance(content, list):
            for idx, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") != "image_url":
                    text = part.get("text")
                    if isinstance(text, str) and len(text) > best_len:
                        best = (msg, idx, text)
                        best_len = len(text)
    return best, best_len


def _dedupe(notes: list[str]) -> list[str]:
    out = []
    for note in notes:
        if note and note not in out:
            out.append(note)
    return out
