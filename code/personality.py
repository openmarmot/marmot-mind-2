#!/usr/bin/env python3
"""Optional note a mind writes for itself. Empty until it sets one.

A reflection is offered on the clock, in the per-tick status, not by rewriting
the note. An existing note is left in place until the mind replaces it.
Reflection never schedules the next wake. A wake filed in order to reflect
is refused, so the reason cannot come back as why the next loop started.
"""

import re
from datetime import datetime, timedelta

from clock import format_local, parse_instant, utcnow

# Long enough that a mind waking every half hour is not asked daily-or-more.
REFLECTION_INTERVAL = timedelta(hours=24)
_HISTORY_KEEP = 12
# A wake whose reason is the reflection itself. The next loop would then
# start because of reflection and could schedule another one.
_REFLECTION_WAKE_RE = re.compile(
    r"\b(reflection|update_personality|personality note|note to yourself|"
    r"note about (?:myself|yourself)|my personality|who i am)\b"
    r"|\breflect\w*\b.{0,40}\b(note|personality|myself|yourself|tendency|tendencies)\b"
    r"|\b(note|personality|myself|yourself|tendency|tendencies)\b.{0,40}\breflect\w*\b",
    re.IGNORECASE,
)
REFLECTION_WAKE_ERROR = (
    "Not scheduled. Reflection does not get a wake. "
    "Schedule the wake for the work you were already doing, "
    "and do not mention reflection in the reason."
)


def wake_reason_is_reflection(reason) -> bool:
    """True when this wake exists so the mind can reflect."""
    if not isinstance(reason, str):
        return False
    return bool(_REFLECTION_WAKE_RE.search(reason))


def personality_note(personality) -> str:
    """The mind's own note, or empty when unset."""
    if isinstance(personality, str):
        return personality.strip()
    return ""


def personality_prompt_block(personality) -> str:
    note = personality_note(personality)
    if not note:
        return ""
    return f"Note to yourself:\n  {note}"


def anchor_reflection(store, now: datetime | None = None) -> None:
    """Start the wait for a mind that has never been asked.

    The first loop after this exists writes the anchor and does not reflect.
    Nothing else in the mind's state is touched.
    """
    if store.get_state("last_reflection_at"):
        return
    now = now or utcnow()
    store.set_state("last_reflection_at", now.isoformat())


def reflection_due(last_at, now: datetime | None = None) -> bool:
    """True when a full interval has passed since the last ask."""
    then = parse_instant(last_at) if last_at else None
    if then is None:
        return False
    now = now or utcnow()
    return now - then >= REFLECTION_INTERVAL


def next_reflection_at(last_at) -> str | None:
    then = parse_instant(last_at) if last_at else None
    if then is None:
        return None
    return (then + REFLECTION_INTERVAL).isoformat()


_REFLECTION_WAKE_RULE = (
    "Do not change your next wake because of this. plan_next_wake is for "
    "the work you were already doing. Do not schedule a wake in order to "
    "reflect, and do not put this into the wake reason, focus, goals, or "
    "next steps."
)


def reflection_status(store) -> str:
    """One private ask. It does not tell the mind to invent a new self."""
    note = personality_note(store.get_state("personality"))
    if note:
        updated = store.get_state("personality_updated_at")
        when = format_local(updated) if updated else ""
        if when:
            age = f"It was last replaced {when}."
        else:
            age = (
                "It has no recorded edit time, and it stays as it is "
                "unless a part is no longer true."
            )
        return (
            "Reflection: your note to yourself is in the standing notes. "
            "Change it only to record a tendency you have already shown, "
            "or to correct a fact in it that is no longer true. "
            "If it is still right, leave it. Do not copy a persona you were "
            "given, and do not put the current plan there. This stays "
            "private. Do not mention it in the chat. "
            + _REFLECTION_WAKE_RULE + " " + age
        )
    return (
        "Reflection: you have no note to yourself. If you have already shown "
        "a tendency worth keeping, write that with update_personality. If "
        "you have not, leave it empty. Do not copy a persona you were given, "
        "and do not put the current plan there. This stays private. Do not "
        "mention it in the chat. " + _REFLECTION_WAKE_RULE
    )


def remember_personality(store, text: str, now: datetime | None = None) -> None:
    """Replace the note. The previous text is kept, and the old one is not dropped until then."""
    text = (text or "").strip()
    previous = personality_note(store.get_state("personality"))
    now = now or utcnow()
    stamp = now.isoformat()
    if previous and previous != text:
        history = store.get_state("personality_history")
        if not isinstance(history, list):
            history = []
        history.append({"at": stamp, "text": previous})
        store.set_state("personality_history", history[-_HISTORY_KEEP:])
    if text != previous:
        store.set_state("personality", text or None)
        store.set_state("personality_updated_at", stamp if text else None)
    # Considering the note counts as the reflection, whenever it happens.
    store.set_state("last_reflection_at", stamp)
