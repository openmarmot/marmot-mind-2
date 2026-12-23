"""Turn a mind's own chat into a normal user/assistant transcript.

The model sees timestamps on every message. A scheduled wake with nothing new
from the human is a single [runtime] line, not a fake person.
"""

import base64
import os

from clock import format_local, utcnow
from images import prepare_for_model
from sandbox import path_for_mind


def place_unseen_last(transcript: list, unseen_ids: set) -> list:
    """Put human messages the mind has not answered after everything else.

    A message that arrives during a tick keeps a lower id than the reply
    that tick posts. Id order would then end on that reply, and the next
    tick would look already answered. Those messages have to be the last
    turns so the mind still replies to them.
    """
    unseen_ids = {int(i) for i in (unseen_ids or set())}
    if not unseen_ids:
        return list(transcript or [])
    answered = []
    pending = []
    for msg in transcript or []:
        if int(msg["id"]) in unseen_ids and msg.get("author") != "mind":
            pending.append(msg)
        else:
            answered.append(msg)
    return answered + pending


# Human lines that have left the chat window. Kept whole. A cut line was
# how a bearer token lost its last characters and still looked usable.
_HUMAN_NOTE_CHARS = 16_000


def kept_human_note(messages: list, human_name: str, budget: int = _HUMAN_NOTE_CHARS) -> str:
    """Human messages that are no longer in the transcript, uncut.

    The oldest message is taken first. Later ones fill what remains, newest
    first. A message that does not fit is left out, not shortened.
    """
    messages = list(messages or [])
    if not messages or budget <= 0:
        return ""
    ordered = [messages[0]] + list(reversed(messages[1:]))
    chosen = []
    used = 0
    skipped = 0
    seen = set()
    for msg in ordered:
        mid = int(msg["id"])
        if mid in seen:
            continue
        seen.add(mid)
        text = render_for_model(msg, human_name)
        extra = len(text) + (2 if chosen else 0)
        if used + extra > budget:
            skipped += 1
            continue
        chosen.append((mid, text))
        used += extra
    if not chosen:
        return ""
    chosen.sort()
    body = "\n\n".join(text for _, text in chosen)
    if skipped:
        body += (
            "\n\nOther messages from the human did not fit here. "
            "search_chat or read_chat can page them."
        )
    return body


def choose_transcript(recent: list, unseen_human: list, limit: int = 48) -> tuple[list, bool]:
    """Merge recent messages with unseen human ones, oldest first.

    Newer messages win when the window is short. Unseen human messages are
    kept ahead of older chatter, and if there are more of those than `limit`,
    the newest of them stay.
    """
    by_id = {}
    for src in (recent or [], unseen_human or []):
        for m in src:
            by_id[int(m["id"])] = m
    ordered = [by_id[i] for i in sorted(by_id)]
    if len(ordered) <= limit:
        return ordered, False
    unseen_ids = {int(m["id"]) for m in (unseen_human or [])}
    chosen = []
    for m in reversed(ordered):
        if int(m["id"]) in unseen_ids:
            chosen.append(m)
    for m in reversed(ordered):
        if int(m["id"]) not in unseen_ids:
            if len(chosen) >= limit:
                break
            chosen.append(m)
    if len(chosen) > limit:
        chosen = [m for m in chosen if int(m["id"]) in unseen_ids][:limit]
    chosen.sort(key=lambda m: int(m["id"]))
    return chosen, True


def render_for_model(msg: dict, human_name: str) -> str:
    """One timestamped message, plus a path for each attachment."""
    when = format_local(msg.get("created_at") or "")
    head = f"[{when}]" if when else "[time unknown]"
    if msg.get("author") == "human":
        head += f" {human_name}:"
    lines = [head]
    text = (msg.get("text") or "").strip()
    attachments = msg.get("attachments") or []
    if text:
        lines.append(text)
    elif not attachments:
        lines.append("(empty)")
    for att in attachments:
        if not isinstance(att, dict):
            continue
        kind = "image" if att.get("kind") == "image" else "file"
        name = att.get("name") or kind
        path = path_for_mind(att.get("path") or "")
        lines.append(f"[attached {kind} {name}: {path}]")
    return "\n".join(lines)


def message_to_llm(msg: dict, *, vision: bool, human_name: str) -> dict:
    body = render_for_model(msg, human_name)
    role = "assistant" if msg.get("author") == "mind" else "user"
    if role != "user" or not vision:
        return {"role": role, "content": body}
    images = _image_parts(msg)
    if not images:
        return {"role": "user", "content": body}
    return {"role": "user", "content": [{"type": "text", "text": body}, *images]}


ARRIVING_HUMAN_NOTE = (
    "[runtime] The human sent a message while you were in this loop. "
    "Keep going with what you were doing, and answer them before the loop ends."
)


def arriving_human_messages(msgs: list, *, human_name: str) -> list:
    """User turns for chat lines that landed after this loop started.

    The note comes first so the mind keeps the work it is in the middle of.
    The chat lines follow in the same shape as the transcript, images included.
    """
    if not msgs:
        return []
    turns = [{"role": "user", "content": ARRIVING_HUMAN_NOTE}]
    for msg in msgs:
        turns.append(message_to_llm(msg, vision=True, human_name=human_name))
    return turns


def runtime_wake_line(reason: str, now=None) -> str:
    why = (reason or "Scheduled wake").strip().rstrip(".")
    stamp = format_local(now or utcnow())
    return (
        f"[runtime {stamp}] {why}. "
        "The human has not sent a new message. This line is the clock, not a person."
    )


def build_llm_messages(
    *,
    system_prompt: str,
    notes: str,
    transcript: list,
    unseen_ids: set,
    human_name: str,
    wake_line: str | None,
    status: str | None = None,
    mind_inbox: str | None = None,
) -> list:
    """System notes stay in front. The clock and other per-tick lines go after the chat.

    An unseen human message stays last, so a new message is still the turn to answer.
    The status line sits just before it. A scheduled wake line stays at the very end.
    Mind-to-mind inbox text sits after the human chat and before the status line,
    so it is never mixed into the human transcript.
    """
    system = (system_prompt or "").strip()
    extra = (notes or "").strip()
    if extra:
        system = f"{system}\n\n{extra}" if system else extra
    out = [{"role": "system", "content": system}]
    unseen_ids = {int(i) for i in (unseen_ids or set())}
    ordered = place_unseen_last(transcript, unseen_ids)
    split = len(ordered)
    while split > 0:
        msg = ordered[split - 1]
        if int(msg["id"]) in unseen_ids and msg.get("author") != "mind":
            split -= 1
            continue
        break
    for msg in ordered[:split]:
        out.append(message_to_llm(msg, vision=False, human_name=human_name))
    if (mind_inbox or "").strip():
        out.append({"role": "user", "content": mind_inbox.strip()})
    if (status or "").strip():
        out.append({"role": "user", "content": status.strip()})
    for msg in ordered[split:]:
        out.append(message_to_llm(msg, vision=True, human_name=human_name))
    if wake_line:
        out.append({"role": "user", "content": wake_line})
    return out


def _image_parts(msg: dict) -> list:
    parts = []
    for att in msg.get("attachments") or []:
        if not isinstance(att, dict) or att.get("kind") != "image":
            continue
        path = att.get("path") or ""
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path, "rb") as f:
                data = f.read()
            data, mime = prepare_for_model(data)
        except Exception:
            continue
        url = "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts
