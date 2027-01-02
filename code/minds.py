"""Several minds in one process. Each mind has its own chat and think loop.

A human message wakes that mind immediately. Otherwise it sleeps until the
time it set with plan_next_wake. There is no shared room.
"""

import os
import secrets
import shutil
import threading
import time

from agent import (
    apply_auto_wake_setting,
    clear_consumed_wake_slots,
    clear_harness_retry_wake,
    log,
    note_due_wake_slots,
    reset_failure_backoff,
    reset_log_name,
    run_think_loop,
    schedule_failure_backoff,
    set_log_name,
    set_retry_wake,
    sync_effective_wake,
)
from clock import seconds_until, utcnow_iso
from groups import group_id_for
from llm_auto import (
    NO_HEALTHY_PROVIDER,
    auto_llm_ready,
    configured_providers,
    effective_auto_llm,
    resolve_auto_llm,
)
from mind_mail import (
    MAX_MIND_TEXT,
    TransferStore,
    messaging_enabled,
    messaging_scope,
    new_thread_id,
    normalize_file_paths,
    pair_allows,
    read_sender_file,
    set_messaging_scope,
    valid_thread_id,
    workspace_dest_path,
    write_workspace_file,
)
from personality import next_reflection_at
from sandbox import SandboxError, configured_sandbox, sandbox_enabled
from storage import MindStore, auto_wake_enabled, list_usernames, safe_filename
from tools.run_terminal import expire_terminal_output

_MAX_SLEEP_SECONDS = 24 * 3600
_DEFAULT_SLEEP_SECONDS = 300.0
# Early mind-to-mind wakes only interrupt a sleep longer than this.
_MIND_WAKE_HORIZON_SECONDS = 300.0
# Per sender→recipient pair: at most this many early wakes in the window.
_PAIR_WAKE_LIMIT = 4
_PAIR_WAKE_WINDOW_SECONDS = 600.0
# Consecutive mind-triggered early wakes with no human message in between.
_STREAK_WAKE_LIMIT = 5


def _coerce_max_context(value) -> int | None:
    """Positive int context limit, or None for no limit."""
    if isinstance(value, bool):
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _text_setting(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _personality_history(store: MindStore) -> list:
    history = store.get_state("personality_history")
    if not isinstance(history, list):
        return []
    out = []
    for item in history:
        if isinstance(item, dict) and (item.get("text") or "").strip():
            out.append({"at": item.get("at") or "", "text": item.get("text")})
    return out


def _seconds_until_wake(store: MindStore) -> float | None:
    """Seconds until next_wake_after. Overdue → 0. Missing → 5 min. Cap 24h.

    None means wait until a human or mind message: automatic wake is off and
    there is no valid future scheduled wake.
    """
    from agent import adopt_legacy_wake, sync_effective_wake
    raw = store.get_state("next_wake_after")
    raw_delta = seconds_until(raw) if raw else None
    slotted = (
        store.get_state("planned_wake_after")
        or store.get_state("retry_wake_after")
        or store.get_state("auto_wake_after")
    )
    if raw_delta is not None and raw_delta <= 0 and not slotted:
        return 0.0
    adopt_legacy_wake(store)
    sync_effective_wake(store)
    nw = store.get_state("next_wake_after")
    delta = seconds_until(nw) if nw else None
    if delta is not None and delta > 0:
        return min(float(_MAX_SLEEP_SECONDS), delta)
    if delta is not None and delta <= 0:
        # A slot that is due and still stored has not been consumed yet.
        return 0.0
    if not auto_wake_enabled(store):
        return None
    if not nw or delta is None:
        return _DEFAULT_SLEEP_SECONDS
    return 0.0


def _schedule_provider_backoff(store: MindStore) -> float:
    return schedule_failure_backoff(
        store,
        "waiting for a healthy Auto provider",
        activity="Waiting for a healthy Auto provider.",
    )


def _failed_tick_retry_seconds(store: MindStore) -> float:
    """How long to wait before retrying an unread human message after a failed tick.

    The stored next wake is updated to that same delay, while an explicit plan
    stays in planned_wake_after.
    """
    status = store.get_state("last_loop_status") or ""
    provider_down = "no healthy auto provider" in status
    if provider_down or not auto_wake_enabled(store):
        prev = store.get_state("provider_backoff_seconds")
        try:
            delay = float(prev) if prev is not None else 30.0
        except (TypeError, ValueError):
            delay = 30.0
        delay = max(30.0, delay)
        if not store.get_state("retry_wake_after"):
            reason = "waiting for a healthy Auto provider" if provider_down else "retry after failed call"
            set_retry_wake(store, delay, reason)
    else:
        delay = 30.0
        set_retry_wake(store, delay, "retry after failed tick")
    sync_effective_wake(store)
    effective = seconds_until(store.get_state("next_wake_after"))
    if effective is not None and 0 < effective < delay:
        return float(effective)
    return delay


def _provision_container(store: MindStore) -> None:
    """Create the mind's container if it is missing. A failure does not block the chat."""
    sb = configured_sandbox()
    if sb is None:
        return
    try:
        sb.ensure_created(store.username, store.workspace_dir)
    except SandboxError as exc:
        log(f"Could not create container for {store.username}: {exc}")


def _remove_container(username: str) -> None:
    sb = configured_sandbox()
    if sb is None:
        return
    try:
        sb.remove(username)
    except SandboxError as exc:
        log(f"Could not remove container for {username}: {exc}")


def valid_username(username: str) -> str | None:
    username = (username or "").strip()
    if len(username) < 2 or len(username) > 32:
        return "username must be 2–32 characters"
    if not all(c.isalnum() or c in "_-" for c in username):
        return "username may only contain letters, numbers, _ and -"
    return None


class MindRuntime:
    def __init__(self, store: MindStore, system_prompt: str, settings_getter):
        self.store = store
        self.system_prompt = system_prompt
        self.settings_getter = settings_getter
        self.loop_stop = threading.Event()
        self.loop_refresh = threading.Event()
        self.loop_gate = threading.Event()
        self.loop_wake = self._bind_wake_event(threading.Event())
        self.tick_lock = threading.Lock()
        self.loop_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.loop_thread: threading.Thread | None = None
        self.loop_running = False
        self.thinking = False
        self.suppress_until_id = 0
        self.manager = None
        self._session_mark = time.monotonic()
        self._uptime_mark = time.monotonic()

    def _bind_wake_event(self, event: threading.Event) -> threading.Event:
        """Wake the sleep gate whenever the message wake event is set."""
        gate = self.loop_gate
        original = event.set

        def set_and_gate():
            original()
            gate.set()

        event.set = set_and_gate
        return event

    @property
    def username(self) -> str:
        return self.store.username

    def llm_mode(self) -> str:
        mode = self.store.get_config("llm_mode")
        return mode if mode in ("auto", "manual") else "manual"

    def effective_llm(self) -> dict:
        """LLM settings this mind will use on its next call.

        Auto reads the system-wide settings live, so an edit there reaches
        every auto mind without touching their stored values. Manual reads
        the mind's own config. The Brave key is not part of this: it stays
        per-mind.
        """
        if self.llm_mode() == "auto":
            try:
                data = self.settings_getter() or {}
            except Exception:
                data = {}
            return effective_auto_llm(data)
        return {
            "llm_base_url": _text_setting(self.store.get_config("llm_base_url")),
            "llm_model": _text_setting(self.store.get_config("llm_model")),
            "max_context": _coerce_max_context(self.store.get_config("max_context")),
        }

    def llm_ready(self) -> bool:
        if self.llm_mode() == "auto":
            try:
                data = self.settings_getter() or {}
            except Exception:
                data = {}
            return auto_llm_ready(data)
        eff = self.effective_llm()
        return bool(eff["llm_base_url"] and eff["llm_model"])

    def _settings_data(self) -> dict:
        try:
            data = self.settings_getter() or {}
        except Exception:
            data = {}
        return data if isinstance(data, dict) else {}

    def resolve_call_llm(self) -> dict | None:
        """LLM for the next model call. Auto may health-check providers."""
        if self.llm_mode() != "auto":
            return self.effective_llm()
        return resolve_auto_llm(self._settings_data())

    def on_human_message(self) -> None:
        """Wake so this mind can read a new human message.

        A tick that is already running reads the new row itself, before its
        next model call. This returns without signaling in that case. A line
        that arrives during the last call is picked up when the tick finishes
        and looks again. Safe to call from the request thread.
        """
        if not self.store.get_config("loop_enabled"):
            return
        latest = self.store.latest_message_id()
        if latest <= int(self.store.get_state("last_seen_message_id") or 0):
            return
        if latest <= self.suppress_until_id:
            return
        if self.tick_lock.locked():
            return
        with self.state_lock:
            if self.tick_lock.locked():
                return
            first = not self.loop_wake.is_set()
            self.store.set_state("wake_reason", "message from the human")
            self.loop_wake.set()
        if first:
            token = set_log_name(self.username)
            try:
                log("👀 message from the human — waking")
            finally:
                reset_log_name(token)
        if self.manager is not None:
            self.manager.note_human_message(self.username)

    def consider_mind_wake(self, sender: str) -> dict:
        """Maybe interrupt sleep for a mind-to-mind message.

        Delivery has already happened. This only decides whether to wake.
        A sleep that ends within 5 minutes is left alone so the GPU stays
        quiet until the scheduled tick.
        """
        sender = (sender or "").strip() or "another mind"
        if not self.store.get_config("loop_enabled"):
            return {"woke": False, "wake_detail": "loop stopped"}
        if not self.loop_running:
            return {"woke": False, "wake_detail": "loop stopped"}
        if self.thinking or self.tick_lock.locked():
            return {"woke": False, "wake_detail": "already thinking"}
        remaining = _seconds_until_wake(self.store)
        if remaining is not None and remaining <= _MIND_WAKE_HORIZON_SECONDS:
            return {"woke": False, "wake_detail": "already waking within 5 minutes"}
        with self.state_lock:
            if self.thinking or self.tick_lock.locked():
                return {"woke": False, "wake_detail": "already thinking"}
            if not self.loop_running:
                return {"woke": False, "wake_detail": "loop stopped"}
            first = not self.loop_wake.is_set()
            self.store.set_state("wake_reason", f"message from mind {sender}")
            self.loop_wake.set()
        if first:
            token = set_log_name(self.username)
            try:
                log(f"👀 message from mind {sender} — waking")
            finally:
                reset_log_name(token)
        return {"woke": True, "wake_detail": "woke early"}

    def _unseen_human(self) -> bool:
        last_seen = int(self.store.get_state("last_seen_message_id") or 0)
        floor = max(last_seen, self.suppress_until_id)
        return self.store.count_human_after(floor) > 0

    def _human_name(self) -> str:
        try:
            data = self.settings_getter() or {}
        except Exception:
            data = {}
        name = (data.get("display_name") or "").strip()
        return name or "You"

    def _uptime_pending(self) -> float:
        with self.state_lock:
            if not self.loop_running:
                return 0.0
            return max(0.0, time.monotonic() - self._uptime_mark)

    def _flush_uptime(self) -> None:
        with self.state_lock:
            if not self.loop_running:
                return
            now = time.monotonic()
            delta = now - self._uptime_mark
            self._uptime_mark = now
        if delta > 0:
            self.store.add_uptime(delta)

    def _run_tick_llm(self) -> str:
        llm = None
        llm_resolver = None
        if self.llm_mode() == "auto":
            data = self._settings_data()
            if configured_providers(data):
                llm = resolve_auto_llm(data)
                if llm is None:
                    status = f"llm_failed: {NO_HEALTHY_PROVIDER}"
                    self.store.set_state("last_loop_status", status)
                    self.store.set_state("last_loop_at", utcnow_iso())
                    delay = _schedule_provider_backoff(self.store)
                    log(f"🧠 {status} — retrying in {int(delay)}s")
                    return status
                llm_resolver = self.resolve_call_llm
            else:
                llm = self.effective_llm()
        else:
            llm = self.effective_llm()
        return run_think_loop(
            self.store,
            self.system_prompt,
            human_name=self._human_name(),
            session_seconds=max(0.0, time.monotonic() - self._session_mark) if self.loop_running else 0.0,
            total_uptime=float(self.store.get_state("uptime_seconds") or 0) + self._uptime_pending(),
            llm=llm,
            llm_resolver=llm_resolver,
            manager=self.manager,
        )

    def run_tick(
        self,
        reason: str | None = None,
        wake_event: threading.Event | None = None,
    ) -> tuple[str, bool]:
        """One think cycle. Returns (status, should_think_again)."""
        try:
            expire_terminal_output(self.store.workspace_dir)
        except Exception:
            pass
        note_due_wake_slots(self.store)
        with self.tick_lock:
            if reason:
                self.store.set_state("wake_reason", reason)
            self.thinking = True
            try:
                status = self._run_tick_llm()
            finally:
                self.thinking = False
        self._flush_uptime()
        with self.state_lock:
            (wake_event or self.loop_wake).clear()
        failed = "llm_failed" in (status or "")
        clear_consumed_wake_slots(self.store)
        if not failed:
            self.suppress_until_id = 0
            reset_failure_backoff(self.store)
            clear_harness_retry_wake(self.store)
            self._finish_success_wake()
        unseen = self._unseen_human()
        unread_mail = self.store.unread_mind_message_count() > 0
        if unseen and not failed:
            self.store.set_state("wake_reason", "message from the human")
            return status, True
        if unread_mail and not failed:
            sender = self._unread_mail_sender()
            self.store.set_state("wake_reason", f"message from mind {sender}")
            return status, True
        if unseen and failed:
            self.suppress_until_id = max(self.suppress_until_id, self.store.latest_message_id())
            return status, False
        self.suppress_until_id = 0
        return status, False

    def _finish_success_wake(self) -> None:
        """After a successful tick, replace a consumed wake with the normal next wake."""
        from agent import (
            adopt_legacy_wake,
            clear_auto_wake_slot,
            set_auto_wake_slot,
            sync_effective_wake,
        )
        adopt_legacy_wake(self.store)
        planned = self.store.get_state("planned_wake_after")
        if planned and seconds_until(planned) is not None:
            clear_auto_wake_slot(self.store)
            sync_effective_wake(self.store)
            return
        retry = self.store.get_state("retry_wake_after")
        if retry and (seconds_until(retry) or 0) > 0:
            sync_effective_wake(self.store)
            return
        auto_at = self.store.get_state("auto_wake_after")
        if auto_at and (seconds_until(auto_at) or 0) > 0:
            sync_effective_wake(self.store)
            return
        if not auto_wake_enabled(self.store):
            clear_auto_wake_slot(self.store)
            sync_effective_wake(self.store)
            return
        set_auto_wake_slot(
            self.store,
            300,
            "fallback 300s (model did not call plan_next_wake)",
        )

    def _unread_mail_sender(self) -> str:
        unread = self.store.unread_incoming_mind_messages(1)
        if unread:
            return unread[0].get("sender") or unread[0].get("peer") or "another mind"
        return "another mind"

    def _loop_body(self, stop_event: threading.Event, wake_event: threading.Event):
        token = set_log_name(self.username)
        try:
            self._loop_body_inner(stop_event, wake_event)
        finally:
            with self.loop_lock:
                if self.loop_thread is threading.current_thread():
                    with self.state_lock:
                        self.loop_running = False
            reset_log_name(token)

    def _scheduled_wake_reason(self) -> str:
        nxt = (self.store.get_state("next_wake_reason") or "").strip()
        return f"scheduled: {nxt}" if nxt else "scheduled"

    def _sleep_until_wake(
        self,
        stop_event: threading.Event,
        wake_event: threading.Event,
        sleep_secs: float | None,
    ) -> bool:
        """Sleep until the next tick. Returns False if the loop should stop.

        Does not clear wake_event before waiting, so a human message that
        arrived during the startup settle still interrupts this sleep.
        A None sleep waits until a human or mind message, with no timer.
        """
        while True:
            sleep_secs = _seconds_until_wake(self.store)
            if sleep_secs is None:
                log("🧠 sleeping until a message (a new message wakes immediately)")
            else:
                log(f"🧠 sleeping ~{int(sleep_secs)}s (a new message wakes immediately)")
            self.loop_gate.clear()
            if wake_event.is_set():
                woke = True
            elif self.loop_refresh.is_set():
                woke = False
            elif sleep_secs is None:
                self.loop_gate.wait()
                woke = wake_event.is_set()
            else:
                self.loop_gate.wait(timeout=sleep_secs)
                woke = wake_event.is_set()
            if stop_event.is_set():
                wake_event.clear()
                return False
            if self.loop_refresh.is_set() and not wake_event.is_set():
                self.loop_refresh.clear()
                self.loop_gate.clear()
                sleep_secs = _seconds_until_wake(self.store)
                continue
            wake_event.clear()
            if woke:
                reason = (self.store.get_state("wake_reason") or "").strip()
                if reason:
                    log(f"🧠 woken early by {reason}")
                else:
                    log("🧠 woken early")
                    self.store.set_state("wake_reason", "interrupted")
            else:
                self.store.set_state("wake_reason", self._scheduled_wake_reason())
            return True

    def note_auto_wake_changed(self) -> None:
        """Recompute sleep after an automatic-wake change. Does not tick."""
        if self.loop_running and not self.thinking:
            self.loop_refresh.set()
            self.loop_gate.set()

    def _prepare_startup_wake(
        self,
        stop_event: threading.Event,
        wake_event: threading.Event,
    ) -> bool:
        """Choose the first tick after a loop start. False means stop.

        An unread human message ticks immediately. A future next_wake_after
        sleeps out the rest of that delay. An overdue wake ticks now. A mind
        with no usable next_wake_after ticks now as a loop start, unless
        automatic wake is off, in which case it waits for a message.
        """
        last_seen = int(self.store.get_state("last_seen_message_id") or 0)
        if self.store.count_human_after(last_seen) > 0:
            self.store.set_state("wake_reason", "message from the human")
            return True
        if self.store.unread_mind_message_count() > 0:
            sender = self._unread_mail_sender()
            self.store.set_state("wake_reason", f"message from mind {sender}")
            return True
        from agent import adopt_legacy_wake
        raw = self.store.get_state("next_wake_after")
        raw_delta = seconds_until(raw) if raw else None
        if raw_delta is not None and raw_delta <= 0 and not self.store.get_state("retry_wake_after"):
            self.store.set_state("wake_reason", self._scheduled_wake_reason())
            return True
        adopt_legacy_wake(self.store)
        sync_effective_wake(self.store)
        nw = self.store.get_state("next_wake_after")
        delta = seconds_until(nw) if nw else None
        if delta is not None:
            if delta > 0:
                sleep_secs = min(float(_MAX_SLEEP_SECONDS), delta)
                return self._sleep_until_wake(stop_event, wake_event, sleep_secs)
            self.store.set_state("wake_reason", self._scheduled_wake_reason())
            return True
        if not auto_wake_enabled(self.store):
            return self._sleep_until_wake(stop_event, wake_event, None)
        if not self.store.get_state("wake_reason"):
            self.store.set_state("wake_reason", "loop start")
        return True

    def _loop_body_inner(self, stop_event: threading.Event, wake_event: threading.Event):
        log("🧠 Think loop started")
        # Settle briefly. Wait on stop_event, and leave wake_event alone so a
        # human message during these 2s is still visible to the first sleep.
        if stop_event.wait(2):
            log("🧠 Think loop stopped")
            return
        if not self._prepare_startup_wake(stop_event, wake_event):
            log("🧠 Think loop stopped")
            return
        while not stop_event.is_set():
            try:
                if not self.store.get_config("loop_enabled"):
                    wake_event.wait(timeout=5)
                    wake_event.clear()
                    continue
                try:
                    status, again = self.run_tick(wake_event=wake_event)
                    log(f"🧠 tick: {status}")
                except Exception as e:
                    log("Think loop error:", e)
                    self.store.set_state("last_loop_status", f"error: {e}")
                    self.store.set_state("last_loop_at", utcnow_iso())
                    self.store.add_activity("loop", f"Error: {e}")
                    again = False
                if stop_event.is_set():
                    break
                if again:
                    continue
                last_seen_now = int(self.store.get_state("last_seen_message_id") or 0)
                if self.suppress_until_id > last_seen_now and not stop_event.is_set():
                    delay = _failed_tick_retry_seconds(self.store)
                    log(f"🧠 unread message after a failed tick — retrying in {int(delay)}s")
                    wake_event.wait(timeout=delay)
                    wake_event.clear()
                    self.suppress_until_id = 0
                    if not stop_event.is_set():
                        self.store.set_state("wake_reason", "retry unread message")
                    continue
                sleep_secs = _seconds_until_wake(self.store)
                if not self._sleep_until_wake(stop_event, wake_event, sleep_secs):
                    break
            except Exception as e:
                log("Loop outer error:", e)
                stop_event.wait(30)
        log("🧠 Think loop stopped")

    def start(self):
        with self.loop_lock:
            if not self.llm_ready():
                raise RuntimeError("Set an LLM endpoint and model first")
            self.store.set_config("loop_enabled", True)
            if (
                self.loop_running
                and self.loop_thread
                and self.loop_thread.is_alive()
                and not self.loop_stop.is_set()
            ):
                self.store.set_state("wake_reason", "loop start")
                self.loop_wake.set()
                return
            now = time.monotonic()
            stop_event = threading.Event()
            wake_event = threading.Event()
            with self.state_lock:
                self._session_mark = now
                self._uptime_mark = now
                self.loop_stop = stop_event
                self.loop_gate = threading.Event()
                self.loop_refresh = threading.Event()
                self.loop_wake = self._bind_wake_event(wake_event)
                self.loop_running = True
                self.suppress_until_id = 0
            self.store.set_state("running_since", utcnow_iso())
            self.store.add_activity("loop", "Loop started")
            self.loop_thread = threading.Thread(
                target=self._loop_body,
                args=(stop_event, wake_event),
                daemon=True,
                name=f"mind-{self.username}",
            )
            self.loop_thread.start()

    def stop(self):
        with self.loop_lock:
            was_running = self.loop_running
            self._flush_uptime()
            self.store.set_config("loop_enabled", False)
            self.store.set_state("running_since", None)
            with self.state_lock:
                self.loop_running = False
                self.loop_stop.set()
                self.loop_wake.set()
            if was_running:
                self.store.add_activity("loop", "Loop stopped")

    def tick_once(self) -> str:
        if not self.llm_ready():
            raise RuntimeError("Set an LLM endpoint and model first")
        status, again = self.run_tick("manual tick")
        if again and self.loop_running:
            self.loop_wake.set()
        return status

    def snapshot(self) -> dict:
        loop_on = bool(
            self.loop_running
            and self.loop_thread
            and self.loop_thread.is_alive()
            and self.store.get_config("loop_enabled")
        )
        pending = self._uptime_pending() if loop_on else 0.0
        session = max(0.0, time.monotonic() - self._session_mark) if loop_on else 0.0
        stored = float(self.store.get_state("uptime_seconds") or 0)
        topics = self.store.list_topics()
        return {
            "username": self.username,
            "created_at": self.store.get_config("created_at"),
            "loop_running": loop_on,
            "thinking": bool(self.thinking),
            "llm_ready": self.llm_ready(),
            "config": {
                "llm_mode": self.llm_mode(),
                "llm_base_url": self.store.get_config("llm_base_url") or "",
                "llm_model": self.store.get_config("llm_model") or "",
                "max_context": self.store.get_config("max_context") or None,
                "loop_enabled": bool(self.store.get_config("loop_enabled")),
                "brave_api_key_set": bool(self.store.get_config("brave_api_key")),
                "mind_messaging_scope": messaging_scope(self.store),
                "mind_messaging_enabled": messaging_enabled(self.store),
                "auto_wake": auto_wake_enabled(self.store),
                "effective_llm": self.effective_llm(),
            },
            "uptime_seconds": round(stored + pending, 3),
            "session_seconds": round(session, 3),
            "running_since": self.store.get_state("running_since") if loop_on else None,
            "loops": int(self.store.get_state("loops") or 0),
            "replies": int(self.store.get_state("replies") or 0),
            "personality": self.store.get_state("personality") or "",
            "personality_updated_at": self.store.get_state("personality_updated_at"),
            "personality_history": _personality_history(self.store),
            "last_reflection_at": self.store.get_state("last_reflection_at"),
            "next_reflection_at": next_reflection_at(self.store.get_state("last_reflection_at")),
            "focus": self.store.get_state("focus") or "",
            "goals": self.store.get_state("goals") or "",
            "next_steps": self.store.get_state("next_steps") or "",
            "next_wake_after": self.store.get_state("next_wake_after"),
            "wake_reason": self.store.get_state("wake_reason") or "",
            "next_wake_reason": self.store.get_state("next_wake_reason") or "",
            "last_loop_at": self.store.get_state("last_loop_at"),
            "last_loop_status": self.store.get_state("last_loop_status") or "",
            "last_seen_message_id": self.store.get_state("last_seen_message_id") or 0,
            "recent_observations": self.store.recent_observations(8),
            "memory_topics": [
                {"title": t["title"], "summary": t["summary"]}
                for t in topics
            ],
            "activity": self.store.recent_activity(12),
            "preview": self.store.latest_preview(),
            "latest_message_id": self.store.latest_message_id(),
            "message_count": self.store.message_count(),
            "mind_inbox_unread": self.store.unread_mind_message_count(),
            "mind_message_count": self.store.mind_message_count(),
        }


class MindManager:
    def __init__(self, mind_root: str, system_prompt: str, settings_getter, shared_root: str | None = None):
        self.mind_root = mind_root
        self.system_prompt = system_prompt
        self.settings_getter = settings_getter
        data_dir = os.path.dirname(os.path.abspath(mind_root))
        self.shared_root = shared_root or os.path.join(data_dir, "shared", "transfers")
        self.transfers = TransferStore(self.shared_root)
        self._minds: dict[str, MindRuntime] = {}
        self._lock = threading.Lock()
        self._wake_lock = threading.Lock()
        self._pair_wakes: dict[tuple[str, str], list[float]] = {}
        self._wake_streak: dict[str, int] = {}

    def notify(self, username: str) -> None:
        rt = self.get(username)
        if rt is None:
            return
        try:
            rt.on_human_message()
        except Exception as e:
            log(f"wake error for {username}: {e}")

    def note_human_message(self, username: str) -> None:
        key = (username or "").strip().lower()
        if not key:
            return
        with self._wake_lock:
            self._wake_streak[key] = 0

    def messaging_enabled(self, username: str) -> bool:
        rt = self.get(username)
        if rt is None:
            return False
        return messaging_enabled(rt.store)

    def messaging_scope(self, username: str) -> str:
        rt = self.get(username)
        if rt is None:
            return "none"
        return messaging_scope(rt.store)

    def _settings_data(self) -> dict:
        try:
            data = self.settings_getter() or {}
        except Exception:
            data = {}
        return data if isinstance(data, dict) else {}

    def group_id(self, username: str) -> str | None:
        return group_id_for(self._settings_data(), username)

    def can_reach(self, viewer: str, other: str) -> bool:
        """True when both minds' current scope and group allow the pair."""
        src = self.get(viewer)
        dest = self.get(other)
        if src is None or dest is None:
            return False
        if src.username.lower() == dest.username.lower():
            return False
        return pair_allows(
            messaging_scope(src.store),
            self.group_id(src.username),
            messaging_scope(dest.store),
            self.group_id(dest.username),
        )

    def list_reachable_minds(self, viewer: str) -> dict:
        """Other minds this viewer can message. A firewalled viewer sees none."""
        me = self.get(viewer)
        if me is None:
            return {"minds": [], "note": "unknown mind"}
        scope = messaging_scope(me.store)
        if scope == "none":
            return {
                "minds": [],
                "note": "mind-to-mind messaging is disabled for this mind",
            }
        if scope == "group" and not self.group_id(me.username):
            return {
                "minds": [],
                "note": (
                    "this mind is set to group-only messaging and is not in a group"
                ),
            }
        rows = []
        for rt in self.all():
            if rt.username.lower() == me.username.lower():
                continue
            if not self.can_reach(me.username, rt.username):
                continue
            snap = rt.snapshot()
            rows.append({
                "username": rt.username,
                "loop_running": bool(snap.get("loop_running")),
                "focus": snap.get("focus") or "",
            })
        rows.sort(key=lambda item: item["username"].lower())
        return {"minds": rows}

    def send_mind_message(
        self,
        sender: str,
        to: str,
        message: str,
        *,
        wake: bool = True,
        thread_id: str | None = None,
        file_paths=None,
        ctx=None,
    ) -> dict:
        src = self.get(sender)
        if src is None:
            return {"status": "error", "message": "unknown mind"}
        scope = messaging_scope(src.store)
        if scope == "none":
            return {"status": "error", "message": "mind-to-mind messaging is disabled for this mind"}
        dest_name = (to or "").strip()
        if not dest_name:
            return {"status": "error", "message": "recipient is required"}
        if dest_name.lower() == src.username.lower():
            return {"status": "error", "message": "cannot send a mind message to yourself"}
        if scope == "group" and not self.group_id(src.username):
            return {
                "status": "error",
                "message": "this mind is set to group-only messaging and is not in a group",
            }
        dest = self.get(dest_name)
        if dest is None or not self.can_reach(src.username, dest.username):
            return {"status": "error", "message": "that mind is not reachable"}
        text = message if isinstance(message, str) else ""
        if not isinstance(message, str) and message is not None:
            return {"status": "error", "message": "message must be text"}
        text = text or ""
        if len(text) > MAX_MIND_TEXT:
            return {"status": "error", "message": f"message is longer than {MAX_MIND_TEXT} characters"}
        try:
            paths = normalize_file_paths(file_paths)
        except ValueError as exc:
            return {"status": "error", "message": str(exc)}
        if not text.strip() and not paths:
            return {"status": "error", "message": "empty message"}
        thread = valid_thread_id(thread_id) if thread_id else None
        if thread_id and not thread:
            return {"status": "error", "message": "thread_id must be 1–64 letters, numbers, _ or -"}
        if not thread:
            thread = new_thread_id()
        files = []
        try:
            for path in paths:
                filename, data = read_sender_file(ctx, path)
                files.append({"filename": filename, "data": data})
        except Exception as exc:
            return {"status": "error", "message": str(exc)}
        attachments = []
        if files:
            try:
                attachments = self.transfers.create(
                    files, sender=src.username, recipient=dest.username
                )
            except Exception as exc:
                return {"status": "error", "message": f"could not store attachments: {exc}"}
        wake_flag = bool(wake)
        outgoing = src.store.add_mind_message(
            direction="out",
            peer=dest.username,
            sender=src.username,
            recipient=dest.username,
            thread_id=thread,
            text=text,
            attachments=attachments,
            wake=wake_flag,
            read_at=utcnow_iso(),
        )
        incoming = dest.store.add_mind_message(
            direction="in",
            peer=src.username,
            sender=src.username,
            recipient=dest.username,
            thread_id=thread,
            text=text,
            attachments=attachments,
            wake=wake_flag,
        )
        wake_info = self._maybe_wake_recipient(src.username, dest, wake_flag)
        src.store.add_activity(
            "mail",
            f"Sent a message to {dest.username}"
            + (f" [{len(attachments)} file(s)]" if attachments else ""),
        )
        dest.store.add_activity("mail", f"Received a message from {src.username}")
        return {
            "status": "delivered",
            "to": dest.username,
            "message_id": outgoing["id"],
            "recipient_message_id": incoming["id"],
            "thread_id": thread,
            "attachments": [
                {"filename": att["filename"], "bytes": att["bytes"]}
                for att in attachments
            ],
            "woke": bool(wake_info.get("woke")),
            "wake_detail": wake_info.get("wake_detail") or "",
        }

    def save_mind_file(
        self,
        username: str,
        message_id,
        filename: str,
        dest_path: str | None = None,
        ctx=None,
    ) -> dict:
        rt = self.get(username)
        if rt is None:
            return {"status": "error", "message": "unknown mind"}
        if not messaging_enabled(rt.store):
            return {"status": "error", "message": "mind-to-mind messaging is disabled for this mind"}
        try:
            mid = int(message_id)
        except (TypeError, ValueError):
            return {"status": "error", "message": "message_id must be an integer"}
        msg = rt.store.get_mind_message(mid)
        if not msg or msg.get("direction") != "in":
            return {"status": "error", "message": "no incoming mind message with that id"}
        want = safe_filename(filename or "")
        raw_name = (filename or "").strip()
        match = None
        for att in msg.get("attachments") or []:
            names = {
                (att.get("filename") or "").strip(),
                (att.get("stored_name") or "").strip(),
                (att.get("name") or "").strip(),
            }
            if raw_name in names or want in names:
                match = att
                break
        if match is None:
            return {"status": "error", "message": "that message has no attachment with that filename"}
        data = self.transfers.read_file(match.get("transfer_id") or "", match.get("stored_name") or match.get("filename") or "")
        if data is None:
            return {"status": "error", "message": "the attached file is no longer available"}
        workspace = rt.store.workspace_dir
        try:
            host, shown = workspace_dest_path(
                workspace,
                sender=msg.get("sender") or msg.get("peer") or "mind",
                filename=match.get("filename") or want or "file",
                dest_path=dest_path,
            )
            write_workspace_file(workspace, host, data)
        except ValueError as exc:
            return {"status": "error", "message": str(exc)}
        except OSError as exc:
            return {"status": "error", "message": f"could not write the file: {exc}"}
        if not sandbox_enabled():
            shown = host
        return {
            "status": "saved",
            "path": shown,
            "filename": match.get("filename") or want,
            "bytes": len(data),
            "message_id": mid,
        }

    def public_mind_messages(self, username: str, **kwargs) -> list[dict]:
        rt = self.get(username)
        if rt is None:
            return []
        rows = rt.store.list_mind_messages(**kwargs)
        out = []
        for msg in rows:
            item = dict(msg)
            atts = []
            for att in msg.get("attachments") or []:
                rec = dict(att)
                name = rec.get("filename") or rec.get("name") or "file"
                rec["url"] = (
                    f"/api/minds/{rt.username}/mind-files/{msg['id']}/"
                    f"{name}"
                )
                atts.append(rec)
            item["attachments"] = atts
            out.append(item)
        return out

    def transfer_file_for_message(self, username: str, message_id, filename: str) -> tuple[str, dict] | None:
        rt = self.get(username)
        if rt is None:
            return None
        msg = rt.store.get_mind_message(message_id)
        if not msg:
            return None
        want = (filename or "").strip()
        for att in msg.get("attachments") or []:
            names = {
                (att.get("filename") or "").strip(),
                (att.get("stored_name") or "").strip(),
            }
            if want in names:
                path = self.transfers.file_path(
                    att.get("transfer_id") or "",
                    att.get("stored_name") or att.get("filename") or "",
                )
                if path:
                    return path, att
        return None

    def _maybe_wake_recipient(self, sender: str, dest: MindRuntime, wake: bool) -> dict:
        if not wake:
            return {"woke": False, "wake_detail": "wake=False"}
        if not dest.store.get_config("loop_enabled") or not dest.loop_running:
            return {"woke": False, "wake_detail": "loop stopped"}
        if dest.thinking or dest.tick_lock.locked():
            return {"woke": False, "wake_detail": "already thinking"}
        remaining = _seconds_until_wake(dest.store)
        if remaining is not None and remaining <= _MIND_WAKE_HORIZON_SECONDS:
            return {"woke": False, "wake_detail": "already waking within 5 minutes"}
        limited = self._wake_rate_limited(sender, dest.username)
        if limited:
            return {"woke": False, "wake_detail": "rate-limited"}
        result = dest.consider_mind_wake(sender)
        if result.get("woke"):
            self._record_mind_wake(sender, dest.username)
        return result

    def _wake_rate_limited(self, sender: str, recipient: str) -> bool:
        now = time.monotonic()
        pair = ((sender or "").lower(), (recipient or "").lower())
        recip = (recipient or "").lower()
        with self._wake_lock:
            stamps = [t for t in self._pair_wakes.get(pair, []) if now - t < _PAIR_WAKE_WINDOW_SECONDS]
            self._pair_wakes[pair] = stamps
            if len(stamps) >= _PAIR_WAKE_LIMIT:
                return True
            if int(self._wake_streak.get(recip) or 0) >= _STREAK_WAKE_LIMIT:
                return True
        return False

    def _record_mind_wake(self, sender: str, recipient: str) -> None:
        now = time.monotonic()
        pair = ((sender or "").lower(), (recipient or "").lower())
        recip = (recipient or "").lower()
        with self._wake_lock:
            stamps = [t for t in self._pair_wakes.get(pair, []) if now - t < _PAIR_WAKE_WINDOW_SECONDS]
            stamps.append(now)
            self._pair_wakes[pair] = stamps
            self._wake_streak[recip] = int(self._wake_streak.get(recip) or 0) + 1

    def all(self) -> list[MindRuntime]:
        with self._lock:
            return list(self._minds.values())

    def usernames(self) -> list[str]:
        return [rt.username for rt in self.all()]

    def get(self, username: str) -> MindRuntime | None:
        key = (username or "").strip().lower()
        with self._lock:
            for name, rt in self._minds.items():
                if name.lower() == key:
                    return rt
        return None

    def load_existing(self) -> None:
        if os.path.isdir(self.mind_root):
            for name in os.listdir(self.mind_root):
                if ".deleting-" not in name:
                    continue
                shutil.rmtree(os.path.join(self.mind_root, name), ignore_errors=True)
        for name in list_usernames(self.mind_root):
            if self.get(name):
                continue
            store = MindStore(self.mind_root, name)
            rt = MindRuntime(store, self.system_prompt, self.settings_getter)
            rt.manager = self
            with self._lock:
                self._minds[store.username] = rt
            if store.get_config("loop_enabled") and rt.llm_ready():
                try:
                    rt.start()
                    log(f"🧠 Auto-resumed {store.username}")
                except Exception as e:
                    log(f"Could not auto-start {store.username}: {e}")

    def create(
        self,
        username: str,
        *,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
        brave_api_key: str | None = None,
        max_context: int | None = None,
    ) -> MindRuntime:
        username = (username or "").strip()
        err = valid_username(username)
        if err:
            raise ValueError(err)
        with self._lock:
            known = {n.lower() for n in list_usernames(self.mind_root)}
            if username.lower() in known or any(n.lower() == username.lower() for n in self._minds):
                raise FileExistsError("a mind with that name already exists")
            store = MindStore(self.mind_root, username)
            store.set_config("created_at", utcnow_iso())
            store.set_config("loop_enabled", False)
            store.set_config("llm_mode", "auto")
            store.set_config("auto_wake", True)
            set_messaging_scope(store, "all")
            store.set_state("last_seen_message_id", 0)
            if llm_base_url:
                store.set_config("llm_base_url", llm_base_url)
            if llm_model:
                store.set_config("llm_model", llm_model)
            if brave_api_key:
                store.set_config("brave_api_key", brave_api_key)
            if max_context:
                store.set_config("max_context", int(max_context))
            rt = MindRuntime(store, self.system_prompt, self.settings_getter)
            rt.manager = self
            self._minds[store.username] = rt
            log(f"✨ Created mind {username}")
        _provision_container(store)
        return rt

    def delete(self, username: str) -> str:
        """Stop the mind and remove its files, including its chat.

        An in-flight tick is allowed to finish. The directory is renamed
        immediately so a restart will not bring the mind back.
        """
        rt = self.get(username)
        if rt is None:
            raise FileNotFoundError(username)
        name = rt.username
        rt.stop()
        _remove_container(name)
        with self._lock:
            self._minds.pop(name, None)
        src = rt.store.dir
        trash = src + ".deleting-" + secrets.token_hex(4)
        try:
            os.rename(src, trash)
        except OSError as e:
            log(f"Could not move {name} aside: {e}")
            trash = src
        thread = rt.loop_thread

        def _finish():
            if thread and thread.is_alive():
                thread.join(timeout=360)
            shutil.rmtree(trash, ignore_errors=True)
            log(f"🗑 Deleted mind {name}")

        threading.Thread(target=_finish, daemon=True, name=f"delete-{name}").start()
        return name
