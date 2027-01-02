#!/usr/bin/env python3
"""One think-loop tick.

The chat is a normal transcript: the human's messages are user turns, and the
final assistant message with no tool calls is what they see. A scheduled wake
with nothing new adds a [runtime] line so the mind can work on its own.
"""

import json
import os
import contextvars
import requests
import builtins

from attachments import discard_uploads
from clock import after_seconds_iso, format_duration, format_local, prompt_clock_line, seconds_until, utcnow, utcnow_iso
from context_budget import estimate_messages, fit_messages, reply_budget
from personality import (
    REFLECTION_WAKE_ERROR,
    anchor_reflection,
    personality_prompt_block,
    reflection_due,
    reflection_status,
    remember_personality,
    wake_reason_is_reflection,
)
from mind_mail import arriving_mind_mail_note, inbox_prompt_block
from sandbox import configured_sandbox, sandbox_enabled
from storage import auto_wake_enabled
from tools import (
    canonicalize_tool_name,
    execute_tool,
    get_tools,
    merge_promoted_tool_calls,
    parse_tool_args,
    promote_atem_tool_calls,
    promote_inline_json_tool_calls,
)
from tools.context import ToolContext
from tools.mind_tools import resolve_next_wake
from transcript import (
    arriving_human_messages,
    build_llm_messages,
    choose_transcript,
    kept_human_note,
    runtime_wake_line,
)

_print = builtins.print
_log_name: contextvars.ContextVar[str] = contextvars.ContextVar("mind_log_name", default="")

_GLOBAL_TURN_LIMIT = 64
_FALLBACK_WAKE_SECONDS = 300
_TRANSCRIPT_LIMIT = 48
# Failed ticks with automatic wake off, and unhealthy Auto providers, wait
# 30s, then double, capped at 10 minutes.
FAILURE_BACKOFF_START = 30.0
FAILURE_BACKOFF_CAP = 600.0
HARNESS_RETRY_REASONS = frozenset({
    "waiting for a healthy Auto provider",
    "retry after failed tick",
    "retry after failed call",
})


def set_log_name(name: str):
    return _log_name.set(name or "")


def reset_log_name(token) -> None:
    _log_name.reset(token)


def log(*args, sep=" ", end="\n"):
    ts = format_local(utcnow())
    who = _log_name.get()
    prefix = f"[{ts}]" + (f" {who}" if who else "")
    if not args:
        _print(prefix, end=end)
        return
    msg = sep.join(str(x) for x in args)
    leading = ""
    while msg.startswith("\n"):
        leading += "\n"
        msg = msg[1:]
    _print(f"{leading}{prefix} {msg}", end=end)


def message_text(content) -> str:
    """Visible text from an assistant message. Empty means stay quiet."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text") or "")
        return "\n".join(parts).strip()
    return str(content).strip()


def _post_chat(store, text: str, attachments=None) -> bool:
    try:
        sent = store.add_message("mind", text or "", attachments or [])
    except Exception as e:
        log("Could not deliver reply:", e)
        return False
    store.bump("replies")
    n_files = len(sent.get("attachments") or [])
    log(
        f"💬 sent #{sent.get('id')}: {(sent.get('text') or '')[:100]}"
        + (f" [{n_files} file(s)]" if n_files else "")
    )
    return True


def final_reply_text(reply: str, already: str, has_files: bool) -> str | None:
    """Text to post after the tool loop.

    None means the chat already has this text and there is nothing to add.
    An empty string posts attachments only.
    """
    reply = (reply or "").strip()
    already = (already or "").strip()
    if reply and reply == already:
        return "" if has_files else None
    if reply or has_files:
        return reply
    return None


def _state_text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def build_notes(store, *, human_name: str, kept_ids=None, through_id=None) -> str:
    """Standing notes. These stay at the front of the prompt so the prefix cache can hold.

    Anything that changes on a tick belongs in build_status, after the chat.
    Human messages that have left the transcript, and memory pages, sit ahead
    of focus and goals. A last-resort clip cuts the end of this text first.
    """
    username = store.username
    parts = [
        f"Your name: {username}",
        f"Human: {human_name}",
    ]
    workspace = getattr(store, "workspace_dir", None) or getattr(store, "tool_calls_dir", None)
    if workspace:
        if sandbox_enabled():
            parts.append(
                "Private workspace (run_terminal starts here): /workspace\n"
                "That directory is the only host folder mounted into your Fedora container. "
                "Chat uploads are files in /workspace/uploads/. You can read and change them from here. "
                "Install tools with dnf install -y or pip install. They persist in the container. "
                "You cannot see the host filesystem, this chat's database, or another mind's workspace."
            )
        else:
            uploads = os.path.join(os.path.abspath(workspace), "uploads")
            parts.append(
                f"Private workspace (run_terminal starts here): {os.path.abspath(workspace)}\n"
                f"Chat uploads are files in {uploads}."
            )
    personality = personality_prompt_block(store.get_state("personality"))
    if personality:
        parts.append(personality)
    kept = {int(i) for i in (kept_ids or set())}
    # through_id is the newest message that existed when this tick started.
    # A human line written after that is for a later turn, not a lost one.
    ceiling = None if through_id is None else int(through_id)
    outside = []
    for msg in store.messages_from("human"):
        mid = int(msg["id"])
        if mid in kept:
            continue
        if ceiling is not None and mid > ceiling:
            continue
        outside.append(msg)
    human_note = kept_human_note(outside, human_name)
    if human_note:
        parts.append(
            "What the human has told you that is no longer in the chat below:\n"
            + human_note
        )
    memory = store.memory_prompt()
    if memory:
        parts.append("Durable memory:\n" + memory)
    focus = _state_text(store.get_state("focus"))
    goals = _state_text(store.get_state("goals"))
    next_steps = _state_text(store.get_state("next_steps"))
    if focus:
        parts.append(f"Focus: {focus}")
    if goals:
        parts.append(f"Goals:\n{goals}")
    if next_steps:
        parts.append(f"Next steps:\n{next_steps}")
    return "\n".join(parts)


def build_status(
    store,
    *,
    session_seconds: float,
    total_uptime: float,
    earlier: bool,
    unseen_omitted: int,
    reflect: bool = False,
) -> str:
    """Clock and other per-tick lines. Placed after the chat."""
    parts = [
        prompt_clock_line(),
        (
            f"Uptime: {format_duration(session_seconds)} this run, "
            f"{format_duration(total_uptime)} total."
        ),
    ]
    wake_reason = _state_text(store.get_state("wake_reason"))
    if wake_reason:
        parts.append(f"Why this loop started: {wake_reason}")
    planned = _future_wake_line(store)
    if planned:
        parts.append(planned)
    last_loop_at = store.get_state("last_loop_at") or ""
    last_loop_status = _state_text(store.get_state("last_loop_status"))
    if last_loop_status or last_loop_at:
        when = format_local(last_loop_at) if last_loop_at else ""
        prev = last_loop_status or "n/a"
        parts.append("Previous loop: " + (f"{prev} at {when}" if when else prev))
    obs = store.recent_observations(10)
    if obs:
        parts.append("Recent private observations:")
        for o in obs:
            when = format_local(o.get("ts") or "")
            label = f"[{when}] " if when else ""
            parts.append(f"  • {label}{o.get('note', '')}")
    if earlier:
        parts.append(
            "Earlier messages exist beyond this prompt. "
            "Human messages that scrolled out are in the notes above. "
            "read_chat pages the rest."
        )
    if unseen_omitted > 0:
        parts.append(
            f"{unseen_omitted} older new message(s) did not fit in this prompt. read_chat can page them."
        )
    if reflect:
        parts.append(reflection_status(store))
    return "\n".join(parts)


def _str_arg(args: dict, key: str) -> str:
    val = args.get(key)
    return val if isinstance(val, str) else ""


def _is_tool_error(out: str) -> bool:
    try:
        body = json.loads(out)
    except Exception:
        return False
    return isinstance(body, dict) and body.get("status") == "error"


def _apply_side_effects(store, name: str, args: dict):
    if name == "set_focus":
        text = _str_arg(args, "text").strip()
        store.set_state("focus", text or None)
        log(f"🧠 focus: {text or '(cleared)'}")
    elif name == "log_observation":
        note = _str_arg(args, "note").strip()
        if note:
            store.add_observation(note)
            log(f"🧠 observation: {note[:90]}")
    elif name == "plan_next_wake":
        resolved = resolve_next_wake(args.get("delay_seconds"), args.get("at"))
        if not resolved:
            return
        reason = _str_arg(args, "reason")[:120]
        set_planned_wake(store, resolved["next_wake_after"], reason)
        secs = resolved["delay_seconds"]
        at = resolved["at"]
        extra = f" ({reason})" if reason else ""
        if at:
            extra = f" at {at}" + extra
        log(f"🧠 next wake in ~{secs}s" + extra)
    elif name == "write_next_steps":
        steps = _str_arg(args, "steps").strip()
        if steps:
            store.set_state("next_steps", steps)
            log(f"🧠 next_steps saved ({len(steps)} chars)")
    elif name == "update_goals":
        goals = _str_arg(args, "goals").strip()
        store.set_state("goals", goals)
        log("🧠 goals updated")
    elif name == "update_personality":
        text = _str_arg(args, "text").strip()
        remember_personality(store, text)
        log(f"🧠 personality: {text[:90] or '(cleared)'}")
    elif name == "remember":
        title = _str_arg(args, "title").strip()
        log(f"🧠 remembered: {title or '(empty)'}")
    elif name == "forget":
        title = _str_arg(args, "title").strip()
        log(f"🧠 forgot: {title or '(empty)'}")


def _future_wake_delta(store) -> float | None:
    """Seconds until next_wake_after when that time is still ahead. Else None."""
    nw = store.get_state("next_wake_after")
    if not nw:
        return None
    delta = seconds_until(nw)
    if delta is None or delta <= 0:
        return None
    return float(delta)


def _future_wake_line(store) -> str:
    """Status line for a wake that was already scheduled and is still ahead."""
    if _future_wake_delta(store) is None:
        return ""
    nw = store.get_state("next_wake_after")
    when = format_local(nw)
    if not when:
        return ""
    reason = _state_text(store.get_state("next_wake_reason"))
    line = f"Previously planned wake: {when}"
    if reason:
        line += f" ({reason})"
    return line


def _parse_wake(value):
    if not value:
        return None
    delta = seconds_until(value)
    if delta is None:
        return None
    return float(delta)


def adopt_legacy_wake(store) -> None:
    """Treat a lone next_wake_after as a wake slot.

    Older rows only stored the effective wake. A still-future legacy wake
    whose reason is a known harness fallback is adopted into the matching
    retry or automatic slot once. Any other future legacy wake is an
    explicit plan. A plan already stored in planned_wake_after is not
    reclassified by its reason text.
    """
    nw = store.get_state("next_wake_after")
    known = {
        store.get_state("planned_wake_after"),
        store.get_state("retry_wake_after"),
        store.get_state("auto_wake_after"),
    }
    if nw and nw in known:
        return
    if store.get_state("planned_wake_after") or store.get_state("retry_wake_after") or store.get_state("auto_wake_after"):
        # A direct write to next_wake_after replaced the stored slots.
        store.set_state("planned_wake_after", None)
        store.set_state("planned_wake_reason", None)
        store.set_state("retry_wake_after", None)
        store.set_state("retry_wake_reason", None)
        store.set_state("auto_wake_after", None)
        store.set_state("auto_wake_reason", None)
        if not nw:
            return
    delta = _parse_wake(nw) if nw else None
    # An overdue legacy wake is consumed by the tick that is due now.
    # Only a still-future wake is an explicit plan.
    if delta is None or delta <= 0:
        return
    reason = str(store.get_state("next_wake_reason") or "")
    # Legacy rows have no slot fields. Known harness reasons are adopted
    # into the matching slot once. A plan stored by plan_next_wake already
    # has planned_wake_after and is not reclassified by its reason text.
    if reason.startswith("fallback 300s (model did not call plan_next_wake)"):
        store.set_state("auto_wake_after", nw)
        store.set_state("auto_wake_reason", reason)
        return
    if (
        reason.startswith("fallback 300s (LLM call failed)")
        or reason in HARNESS_RETRY_REASONS
    ):
        store.set_state("retry_wake_after", nw)
        store.set_state("retry_wake_reason", reason)
        return
    store.set_state("planned_wake_after", nw)
    store.set_state("planned_wake_reason", reason)


_WAKE_SLOTS = (
    ("planned_wake_after", "planned_wake_reason"),
    ("retry_wake_after", "retry_wake_reason"),
    ("auto_wake_after", "auto_wake_reason"),
)


def note_due_wake_slots(store) -> None:
    """Remember which wake slots are already due at the start of this tick."""
    adopt_legacy_wake(store)
    due = {}
    for after_key, _reason_key in _WAKE_SLOTS:
        when = store.get_state(after_key)
        delta = _parse_wake(when) if when else None
        if delta is not None and delta <= 0:
            due[after_key] = when
    store.set_state("consumed_wake_slots", due)


def clear_consumed_wake_slots(store) -> None:
    """Drop slots that were already due when this tick started.

    A slot rewritten during the tick has a new timestamp and stays. A plan
    that becomes due during the tick was not due at the start, so it stays
    for one follow-up tick.
    """
    due = store.get_state("consumed_wake_slots") or {}
    if not isinstance(due, dict):
        due = {}
    for after_key, reason_key in _WAKE_SLOTS:
        stamped = due.get(after_key)
        if stamped and store.get_state(after_key) == stamped:
            store.set_state(after_key, None)
            store.set_state(reason_key, None)
    store.set_state("consumed_wake_slots", None)
    sync_effective_wake(store)


def sync_effective_wake(store) -> None:
    """Write next_wake_after as the earliest plan, retry, or automatic wake.

    An overdue slot is eligible only while it is still waiting to fire.
    """
    choices = []
    for after_key, reason_key in _WAKE_SLOTS:
        when = store.get_state(after_key)
        delta = _parse_wake(when) if when else None
        if delta is None:
            continue
        choices.append((delta, when, store.get_state(reason_key) or ""))
    if not choices:
        store.set_state("next_wake_after", None)
        store.set_state("next_wake_reason", None)
        return
    choices.sort(key=lambda item: item[0])
    _delta, when, reason = choices[0]
    store.set_state("next_wake_after", when)
    store.set_state("next_wake_reason", reason)


def set_planned_wake(store, when, reason) -> None:
    store.set_state("planned_wake_after", when)
    store.set_state("planned_wake_reason", reason or "")
    store.set_state("auto_wake_after", None)
    store.set_state("auto_wake_reason", None)
    sync_effective_wake(store)


def clear_planned_wake(store) -> None:
    store.set_state("planned_wake_after", None)
    store.set_state("planned_wake_reason", None)


def set_retry_wake(store, delay: float, reason: str) -> str:
    when = after_seconds_iso(delay)
    store.set_state("retry_wake_after", when)
    store.set_state("retry_wake_reason", reason)
    sync_effective_wake(store)
    return when


def clear_retry_wake(store) -> None:
    store.set_state("retry_wake_after", None)
    store.set_state("retry_wake_reason", None)
    sync_effective_wake(store)


def set_auto_wake_slot(store, delay: float, reason: str) -> None:
    store.set_state("auto_wake_after", after_seconds_iso(delay))
    store.set_state("auto_wake_reason", reason)
    sync_effective_wake(store)


def clear_auto_wake_slot(store) -> None:
    store.set_state("auto_wake_after", None)
    store.set_state("auto_wake_reason", None)
    sync_effective_wake(store)


def harness_retry_wake(store) -> bool:
    return bool(store.get_state("retry_wake_after"))


def next_failure_backoff_seconds(store) -> float:
    """30s, then double on each consecutive miss, capped at 10 minutes."""
    prev = store.get_state("provider_backoff_seconds")
    try:
        prev_n = float(prev) if prev is not None else 0.0
    except (TypeError, ValueError):
        prev_n = 0.0
    if prev_n < FAILURE_BACKOFF_START:
        delay = FAILURE_BACKOFF_START
    else:
        delay = min(FAILURE_BACKOFF_CAP, prev_n * 2.0)
    store.set_state("provider_backoff_seconds", delay)
    return delay


def reset_failure_backoff(store) -> None:
    if store.get_state("provider_backoff_seconds") is not None:
        store.set_state("provider_backoff_seconds", None)


def schedule_failure_backoff(store, reason: str, activity: str | None = None) -> float:
    adopt_legacy_wake(store)
    delay = next_failure_backoff_seconds(store)
    when = set_retry_wake(store, delay, reason)
    if activity:
        when_local = format_local(when) or when
        store.add_activity("loop", f"{activity} Retrying at {when_local}.")
    return delay


def clear_harness_retry_wake(store) -> None:
    clear_retry_wake(store)
    sync_effective_wake(store)


def apply_auto_wake_setting(store, enabled: bool) -> bool:
    """Apply an automatic-wake change. Returns True when the effective setting changed.

    A missing stored value already means on, so saving on again is a no-op.
    Turning the setting off drops the automatic wake and keeps an explicit plan.
    Turning it on schedules the normal 5-minute wake when the mind has no plan
    and no failure retry.
    """
    before = auto_wake_enabled(store)
    if before == bool(enabled):
        return False
    store.set_config("auto_wake", bool(enabled))
    adopt_legacy_wake(store)
    if enabled:
        if not store.get_state("planned_wake_after") and not store.get_state("retry_wake_after"):
            set_auto_wake_slot(
                store,
                _FALLBACK_WAKE_SECONDS,
                f"fallback {_FALLBACK_WAKE_SECONDS}s (model did not call plan_next_wake)",
            )
        else:
            sync_effective_wake(store)
    else:
        clear_auto_wake_slot(store)
        sync_effective_wake(store)
    return True


def _planned_delta(store):
    adopt_legacy_wake(store)
    when = store.get_state("planned_wake_after")
    if not when:
        return None
    return _parse_wake(when)


def _ensure_wake_plan(store, planned: bool, llm_ok: bool) -> None:
    adopt_legacy_wake(store)
    if planned:
        # plan_next_wake already stored the explicit plan.
        if store.get_state("next_wake_after") and not store.get_state("planned_wake_after"):
            set_planned_wake(
                store,
                store.get_state("next_wake_after"),
                store.get_state("next_wake_reason") or "",
            )
        clear_auto_wake_slot(store)
        if llm_ok:
            clear_retry_wake(store)
        else:
            # The plan stays. A failed tick still stores a retry beside it.
            if not auto_wake_enabled(store):
                schedule_failure_backoff(store, "retry after failed call")
            else:
                set_retry_wake(
                    store,
                    _FALLBACK_WAKE_SECONDS,
                    f"fallback {_FALLBACK_WAKE_SECONDS}s (LLM call failed)",
                )
        sync_effective_wake(store)
        return
    if llm_ok:
        clear_retry_wake(store)
        reset_failure_backoff(store)
        planned_delta = _planned_delta(store)
        if planned_delta is not None and planned_delta > 0:
            clear_auto_wake_slot(store)
            sync_effective_wake(store)
            log("🧠 no plan_next_wake — keeping the wake already scheduled")
            return
        if planned_delta is not None and planned_delta <= 0 and not _slot_consumed(store, "planned_wake_after"):
            # Became due during this tick. Leave it for one follow-up tick.
            clear_auto_wake_slot(store)
            sync_effective_wake(store)
            log("🧠 no plan_next_wake — keeping the wake already scheduled")
            return
        clear_planned_wake(store)
        if not auto_wake_enabled(store):
            clear_auto_wake_slot(store)
            sync_effective_wake(store)
            log("🧠 no plan_next_wake — waiting for a message")
            return
        set_auto_wake_slot(
            store,
            _FALLBACK_WAKE_SECONDS,
            f"fallback {_FALLBACK_WAKE_SECONDS}s (model did not call plan_next_wake)",
        )
        log(f"🧠 no plan_next_wake — defaulting to {_FALLBACK_WAKE_SECONDS}s (model did not call plan_next_wake)")
        return
    # Failed call: keep any explicit plan and schedule the retry beside it.
    _schedule_failed_call_retry(store)


def _slot_consumed(store, after_key: str) -> bool:
    due = store.get_state("consumed_wake_slots") or {}
    if not isinstance(due, dict):
        return False
    stamped = due.get(after_key)
    return bool(stamped) and store.get_state(after_key) == stamped


def _schedule_failed_call_retry(store) -> None:
    if not auto_wake_enabled(store):
        delay = schedule_failure_backoff(store, "retry after failed call")
        log(f"🧠 no plan_next_wake — retrying failed call in {int(delay)}s")
        return
    planned_delta = _planned_delta(store)
    if (
        planned_delta is not None
        and planned_delta > 0
        and not store.get_state("retry_wake_after")
    ):
        sync_effective_wake(store)
        log("🧠 no plan_next_wake — keeping the wake already scheduled")
        return
    set_retry_wake(store, _FALLBACK_WAKE_SECONDS, f"fallback {_FALLBACK_WAKE_SECONDS}s (LLM call failed)")
    log(f"🧠 no plan_next_wake — defaulting to {_FALLBACK_WAKE_SECONDS}s (LLM call failed)")


def _coerce_max_context(raw) -> int:
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return 0
    return n if n > 0 else 0


def _attach_pending_images(messages: list, ctx: ToolContext) -> None:
    images = ctx.take_pending_images()
    if not images:
        return
    content = [{
        "type": "text",
        "text": "Image(s) from look_at_image are attached below. You can see them.",
    }]
    for img in images:
        label = (
            f"Image from look_at_image: {img.get('source')} "
            f"({img.get('mime')}, {img.get('nbytes')} bytes)"
        )
        focus = (img.get("focus") or "").strip()
        if focus:
            label += f"\nWhat to look at: {focus}"
        content.append({"type": "text", "text": label})
        content.append({"type": "image_url", "image_url": {"url": img["data_url"]}})
    messages.append({"role": "user", "content": content})
    log(f"  🖼  attached {len(images)} image(s) for vision")


def _extract_llm_message(data) -> tuple[dict | None, str | None]:
    """Validate and normalize an OpenAI-compatible chat/completions response."""
    if not isinstance(data, dict):
        return None, "response body is not a JSON object"
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        err = data.get("error")
        if err:
            return None, f"error payload without choices: {str(err)[:200]}"
        return None, "missing or empty choices"
    first = choices[0]
    if not isinstance(first, dict):
        return None, "choices[0] is not an object"
    raw_msg = first.get("message")
    if not isinstance(raw_msg, dict):
        return None, "choices[0].message is missing or not an object"
    has_content = raw_msg.get("content") is not None
    raw_tcs = raw_msg.get("tool_calls")
    if raw_tcs is not None and not isinstance(raw_tcs, list):
        return None, "message.tool_calls is not a list"
    if not has_content and not raw_tcs and not raw_msg.get("role"):
        return None, "empty message object"
    msg = dict(raw_msg)
    if not isinstance(msg.get("role"), str) or not msg.get("role"):
        msg["role"] = "assistant"
    if raw_tcs:
        norm_tcs = []
        for i, tc in enumerate(raw_tcs):
            if not isinstance(tc, dict):
                return None, f"tool_calls[{i}] is not an object"
            fn = tc.get("function")
            if not isinstance(fn, dict):
                return None, f"tool_calls[{i}].function is missing or not an object"
            tc_copy = dict(tc)
            fn_copy = dict(fn)
            if not isinstance(tc_copy.get("id"), str):
                tc_copy["id"] = "" if tc_copy.get("id") is None else str(tc_copy["id"])
            raw_name = fn_copy.get("name")
            if isinstance(raw_name, str):
                fn_copy["name"] = canonicalize_tool_name(raw_name)
            raw_args = fn_copy.get("arguments")
            if raw_args is None:
                fn_copy["arguments"] = "{}"
            elif not isinstance(raw_args, str):
                fn_copy["arguments"] = json.dumps(raw_args, ensure_ascii=False)
            tc_copy["function"] = fn_copy
            norm_tcs.append(tc_copy)
        msg["tool_calls"] = norm_tcs
    content = msg.get("content")
    if isinstance(content, str) and "<atem:" in content.lower():
        cleaned, lifted = promote_atem_tool_calls(content)
        if lifted or cleaned != content:
            msg["content"] = cleaned or None
            if lifted:
                msg["tool_calls"] = merge_promoted_tool_calls(msg.get("tool_calls"), lifted)
    content = msg.get("content")
    if isinstance(content, str) and '"name"' in content and '"args"' in content:
        cleaned, lifted = promote_inline_json_tool_calls(content)
        if lifted or cleaned != content:
            msg["content"] = cleaned or None
            if lifted:
                msg["tool_calls"] = merge_promoted_tool_calls(msg.get("tool_calls"), lifted)
    return msg, None


def _llm_fields(llm: dict | None, store) -> tuple[str, str, int]:
    if llm is None:
        llm_base = (store.get_config("llm_base_url") or "").rstrip("/")
        llm_model = store.get_config("llm_model") or ""
        max_context = _coerce_max_context(store.get_config("max_context"))
    else:
        llm_base = (llm.get("llm_base_url") or "").rstrip("/")
        llm_model = llm.get("llm_model") or ""
        max_context = _coerce_max_context(llm.get("max_context"))
    return llm_base, llm_model, max_context


def run_think_loop(store, system_prompt: str, *, human_name: str, session_seconds: float, total_uptime: float, llm: dict | None = None, llm_resolver=None, manager=None) -> str:
    token = set_log_name(store.username)
    try:
        return _run_think_loop(
            store, system_prompt,
            human_name=human_name,
            session_seconds=session_seconds,
            total_uptime=total_uptime,
            llm=llm,
            llm_resolver=llm_resolver,
            manager=manager,
        )
    finally:
        reset_log_name(token)


def _run_think_loop(store, system_prompt: str, *, human_name: str, session_seconds: float, total_uptime: float, llm: dict | None = None, llm_resolver=None, manager=None) -> str:
    llm_base, llm_model, max_context = _llm_fields(llm, store)
    if not llm_base or not llm_model:
        return "error: llm_base_url / llm_model not configured"

    human_name = (human_name or "You").strip() or "You"
    last_seen = int(store.get_state("last_seen_message_id") or 0)
    # Snapshot ids and chat rows together so a message arriving during setup
    # cannot be duplicated or misclassified as already answered. A human line
    # written after this snapshot has a higher id and is appended before the
    # next model call. A reply posted during this tick can still land above a
    # line that arrived too late to be included; build_llm_messages moves that
    # leftover line after the reply so the next tick still ends on it.
    snap = store.transcript_snapshot(last_seen, limit=80)
    start_latest = snap["latest_id"]
    inject_after = start_latest

    unseen = snap["unseen"]
    recent = snap["recent"]
    transcript, trimmed = choose_transcript(recent, unseen, _TRANSCRIPT_LIMIT)
    earlier = trimmed
    if transcript and snap["oldest_id"] and int(transcript[0]["id"]) > snap["oldest_id"]:
        earlier = True
    unseen_ids = {int(m["id"]) for m in unseen}
    shown_unseen = sum(1 for m in transcript if int(m["id"]) in unseen_ids)
    omitted = max(0, snap["unseen_count"] - shown_unseen)

    unread_mail = store.unread_incoming_mind_messages()
    shown_mail_ids = [int(m["id"]) for m in unread_mail]
    mind_inbox = inbox_prompt_block(unread_mail)

    wake_line = None
    if not any(int(m["id"]) in unseen_ids for m in transcript) and not unread_mail:
        reason = _state_text(store.get_state("wake_reason")) or "Scheduled wake"
        wake_line = runtime_wake_line(reason)

    anchor_reflection(store)
    reflect = reflection_due(store.get_state("last_reflection_at"))
    notes = build_notes(
        store,
        human_name=human_name,
        kept_ids={int(m["id"]) for m in transcript},
        through_id=start_latest,
    )
    status = build_status(
        store,
        session_seconds=session_seconds,
        total_uptime=total_uptime,
        earlier=earlier,
        unseen_omitted=omitted,
        reflect=reflect,
    )
    messages = build_llm_messages(
        system_prompt=system_prompt,
        notes=notes,
        transcript=transcript,
        unseen_ids=unseen_ids,
        human_name=human_name,
        wake_line=wake_line,
        status=status,
        mind_inbox=mind_inbox,
    )

    brave_key = store.get_config("brave_api_key") or ""
    ctx = ToolContext(
        tool_calls_dir=getattr(store, "workspace_dir", None) or store.tool_calls_dir,
        brave_api_key=brave_key or None,
        store=store,
    )
    ctx.human_name = human_name
    ctx.mind_name = store.username
    ctx.sandbox = configured_sandbox()
    ctx.manager = manager
    ctx.llm = {
        "llm_base_url": llm_base,
        "llm_model": llm_model,
        "max_context": max_context or None,
    }
    ctx.llm_resolver = llm_resolver
    tools = get_tools(web_search_enabled=bool(brave_key))

    turn = 0
    llm_ok = False
    fail_detail = ""
    planned_wake = False
    hit_step_limit = False
    used: list[str] = []
    reply = ""
    delivered = ""
    posted = False

    while turn < _GLOBAL_TURN_LIMIT:
        turn += 1
        if turn > 1:
            fresh = store.unseen_human(inject_after)
            if fresh:
                ids = ", ".join(f"#{m['id']}" for m in fresh)
                log(f"🧠 human message arrived mid-loop {ids}")
                messages.extend(arriving_human_messages(fresh, human_name=human_name))
                inject_after = max(int(m["id"]) for m in fresh)
            fresh_mail = [
                m for m in store.unread_incoming_mind_messages()
                if int(m["id"]) not in shown_mail_ids
            ]
            if fresh_mail:
                ids = ", ".join(str(m["id"]) for m in fresh_mail)
                log(f"🧠 mind message arrived mid-loop {ids}")
                messages.append({"role": "user", "content": arriving_mind_mail_note()})
                block = inbox_prompt_block(fresh_mail)
                if block:
                    messages.append({"role": "user", "content": block})
                shown_mail_ids.extend(int(m["id"]) for m in fresh_mail)
        if llm_resolver is not None:
            try:
                chosen = llm_resolver()
            except Exception as e:
                log("LLM resolver exception:", e)
                chosen = None
            if not chosen:
                log("🧠 no healthy auto provider")
                llm_ok = False
                fail_detail = "no healthy auto provider"
                break
            llm_base, llm_model, max_context = _llm_fields(chosen, store)
            if not llm_base or not llm_model:
                log("🧠 no healthy auto provider")
                llm_ok = False
                fail_detail = "no healthy auto provider"
                break
            ctx.llm = {
                "llm_base_url": llm_base,
                "llm_model": llm_model,
                "max_context": max_context or None,
            }
        if max_context:
            messages, budget_notes = fit_messages(messages, max_context, tools=tools)
            for note in budget_notes:
                log(f"🧠 context: {note}")
        payload = {
            "model": llm_model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
        }
        if max_context:
            used_tokens = estimate_messages(messages, tools)
            payload["max_tokens"] = reply_budget(max_context, used_tokens)
        try:
            r = requests.post(
                f"{llm_base}/chat/completions",
                json=payload,
                timeout=300,
            )
            if r.status_code != 200:
                log(f"LLM HTTP {r.status_code}: {r.text[:250]}")
                llm_ok = False
                break
            data = r.json()
        except Exception as e:
            log("LLM exception:", e)
            llm_ok = False
            break
        msg, err = _extract_llm_message(data)
        if err is not None:
            log(f"LLM malformed response: {err}")
            llm_ok = False
            break
        llm_ok = True
        messages.append(msg)
        if msg.get("tool_calls"):
            aside = message_text(msg.get("content"))
            if aside and _post_chat(store, aside):
                posted = True
                delivered = aside
            for tc in msg.get("tool_calls", []):
                fn = tc.get("function") or {}
                name = fn.get("name") or "tool"
                args, args_err = parse_tool_args(fn.get("arguments"))
                safe_args = args if args is not None else {}
                used.append(name)
                if name == "run_terminal":
                    log(f"  🔧 run_terminal: {_str_arg(safe_args, 'command')[:80]}")
                elif name == "web_search":
                    log(f"  🔧 web_search: {_str_arg(safe_args, 'query')[:80]}")
                elif name == "look_at_image":
                    log(f"  🔧 look_at_image: {_str_arg(safe_args, 'source')[:120]}")
                elif name == "attach_file":
                    log(f"  🔧 attach_file: {_str_arg(safe_args, 'source')[:120]}")
                elif name == "ask_llm":
                    log(f"  🔧 ask_llm: {_str_arg(safe_args, 'prompt')[:80]}")
                elif name == "search_chat":
                    log(f"  🔧 search_chat: {_str_arg(safe_args, 'query')[:80]}")
                elif name == "send_mind_message":
                    log(f"  🔧 send_mind_message: {_str_arg(safe_args, 'to')[:40]}")
                elif name == "save_mind_file":
                    log(f"  🔧 save_mind_file: {_str_arg(safe_args, 'filename')[:80]}")
                else:
                    log(f"  🔧 {name}")
                if args_err is not None:
                    out = json.dumps({"status": "error", "message": args_err})
                elif name == "plan_next_wake" and wake_reason_is_reflection(_str_arg(safe_args, "reason")):
                    # A reflection wake comes back as why the next loop
                    # started, and the mind can schedule another one.
                    log("🧠 ignored a reflection wake")
                    out = json.dumps({
                        "status": "error",
                        "message": REFLECTION_WAKE_ERROR,
                    })
                else:
                    out = execute_tool(ctx, tc)
                    if not _is_tool_error(out):
                        try:
                            _apply_side_effects(store, name, safe_args)
                        except Exception as e:
                            log(f"🧠 side effect error for {name}: {e}")
                if name == "plan_next_wake":
                    try:
                        body = json.loads(out)
                    except Exception:
                        body = {}
                    if isinstance(body, dict) and body.get("status") == "next wake scheduled":
                        planned_wake = True
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id") or "",
                    "content": out,
                })
            _attach_pending_images(messages, ctx)
            continue
        reply = message_text(msg.get("content"))
        break
    else:
        hit_step_limit = True
        log(f"🧠 step limit ({_GLOBAL_TURN_LIMIT}) reached")

    final = final_reply_text(reply, delivered, bool(ctx.outgoing)) if llm_ok else None
    final_posted = False
    if final is not None and _post_chat(store, final, ctx.outgoing):
        posted = True
        final_posted = True
    elif llm_ok and not posted:
        log("🧠 no reply this loop")
    if ctx.outgoing and not final_posted:
        discard_uploads(store, ctx.outgoing)

    if llm_ok:
        # inject_after moves when a line is shown. A later failed call sets
        # llm_ok false and leaves every id from this tick unseen.
        store.set_state("last_seen_message_id", max(last_seen, start_latest, inject_after))
        if shown_mail_ids:
            store.mark_mind_messages_read(shown_mail_ids)
        if reflect:
            # The ask was delivered. Do not repeat it on the next wake.
            store.set_state("last_reflection_at", utcnow_iso())
    else:
        log("🧠 last_seen not advanced (no successful LLM response)")

    _ensure_wake_plan(store, planned_wake, llm_ok)
    store.set_state("last_loop_at", utcnow_iso())
    store.bump("loops")

    tool_names = list(dict.fromkeys(used))
    if not llm_ok:
        detail = "The model call failed."
    else:
        detail = ("Used " + ", ".join(tool_names)) if tool_names else "No tools"
        detail += ". Sent a reply." if posted else ". No reply."
    store.add_activity("loop", detail)

    status = f"turns={turn} reply={'yes' if posted else 'no'}"
    if tool_names:
        status += " tools=" + ",".join(tool_names)
    if not llm_ok:
        status += " llm_failed"
        if fail_detail:
            status += ": " + fail_detail
    if hit_step_limit:
        status += " step_limit"
    if not planned_wake:
        status += " no_wake_plan"
    store.set_state("last_loop_status", status)
    log(f"🧠 {status}")
    return status
