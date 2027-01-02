"""Loop-level wake consumption across auto-wake, slots, plans, and failures."""

import os
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import requests

import agent
import clock
from minds import MindRuntime, _seconds_until_wake
from storage import MindStore


_START = datetime(2027, 1, 2, 12, 0, tzinfo=timezone.utc)
_SLOTS = ("planned_wake_after", "retry_wake_after", "auto_wake_after")
_MAX_TICKS = 8


class _FakeClock:
    def __init__(self):
        self.now = _START

    def utcnow(self):
        return self.now

    def advance(self, seconds):
        self.now = self.now + timedelta(seconds=float(seconds))


def _ok_reply():
    resp = mock.MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}]
    }
    resp.text = ""
    return resp


def _healthy():
    resp = mock.MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"status": "ok"}
    return resp


class WakeLoopMatrixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        previous = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.addCleanup(
            lambda: os.environ.__setitem__("MARMOT_SANDBOX", previous)
            if previous is not None
            else os.environ.pop("MARMOT_SANDBOX", None)
        )
        self.clock = _FakeClock()
        self._mind_n = 0
        patcher = mock.patch("clock.utcnow", side_effect=self.clock.utcnow)
        patcher.start()
        self.addCleanup(patcher.stop)
        agent_clock = mock.patch("agent.utcnow", side_effect=self.clock.utcnow)
        agent_clock.start()
        self.addCleanup(agent_clock.stop)

    def _iso(self, delta):
        return (self.clock.now + timedelta(seconds=delta)).isoformat()

    def _settings(self, outcome):
        if outcome == "provider_down":
            return {
                "auto_llm_mode": "first_healthy",
                "auto_providers": [
                    {
                        "llm_base_url": "http://one.example/v1",
                        "llm_model": "model-one",
                        "health_check_url": "http://one.example/health",
                    }
                ],
            }
        return {}

    def _prepare(self, auto_wake, legacy, plan, unread):
        self._mind_n += 1
        store = MindStore(self.tmp.name, f"ada{self._mind_n}")
        store.set_config("auto_wake", auto_wake)
        store.set_config("loop_enabled", True)
        store.set_config("llm_base_url", "http://127.0.0.1:8000/v1")
        store.set_config("llm_model", "test-model")
        store.set_config("llm_mode", "manual")
        store.set_state("last_seen_message_id", store.latest_message_id())
        if plan == "due":
            when, reason = self._iso(-5), "check the oven"
        elif plan == "future":
            when, reason = self._iso(600), "check the oven"
        else:
            when, reason = None, None
        if legacy:
            store.set_state("planned_wake_after", None)
            store.set_state("planned_wake_reason", None)
            store.set_state("retry_wake_after", None)
            store.set_state("retry_wake_reason", None)
            store.set_state("auto_wake_after", None)
            store.set_state("auto_wake_reason", None)
            store.set_state("next_wake_after", when)
            store.set_state("next_wake_reason", reason)
        elif when:
            agent.set_planned_wake(store, when, reason)
        if unread:
            store.add_message("human", "are you there?")
        return store

    def _due_slots(self, store):
        due = {}
        for key in _SLOTS:
            when = store.get_state(key)
            delta = clock.seconds_until(when) if when else None
            if delta is not None and delta <= 0:
                due[key] = when
        raw = store.get_state("next_wake_after")
        raw_delta = clock.seconds_until(raw) if raw else None
        slotted = any(store.get_state(key) for key in _SLOTS)
        if raw_delta is not None and raw_delta <= 0 and not slotted:
            due["next_wake_after"] = raw
        return due

    def _run_loop(self, store, outcome, unread):
        settings = self._settings(outcome)
        if outcome == "provider_down":
            store.set_config("llm_mode", "auto")
        rt = MindRuntime(store, "You are a mind.", lambda: settings)
        stop = threading.Event()
        wake = threading.Event()
        ticks = []
        zero_run = 0
        slot_errors = []

        orig_tick = rt.run_tick

        def wrapped_tick(reason=None, wake_event=None):
            due = self._due_slots(store)
            before = self.clock.now
            status, again = orig_tick(reason=reason, wake_event=wake_event)
            ticks.append(
                {
                    "at": self.clock.now,
                    "before": before,
                    "due": due,
                    "status": status,
                    "again": again,
                    "unread": unread,
                }
            )
            for key, stamped in due.items():
                if store.get_state(key) == stamped:
                    slot_errors.append(key)
            if slot_errors or len(ticks) >= _MAX_TICKS:
                stop.set()
            return status, again

        rt.run_tick = wrapped_tick

        def fake_wait(ev, timeout=None):
            if ev is stop and timeout == 2:
                return False
            if timeout is None:
                stop.set()
                return False
            if timeout <= 0:
                if len(ticks) >= _MAX_TICKS or slot_errors:
                    stop.set()
                return ev.is_set()
            self.clock.advance(timeout)
            return False

        post = (
            mock.patch("agent.requests.post", side_effect=RuntimeError("down"))
            if outcome == "model_fail"
            else mock.patch("agent.requests.post", return_value=_ok_reply())
        )
        health = (
            mock.patch(
                "llm_auto.requests.get",
                side_effect=requests.ConnectionError("down"),
            )
            if outcome == "provider_down"
            else mock.patch("llm_auto.requests.get", return_value=_healthy())
        )
        with mock.patch.object(threading.Event, "wait", fake_wait), post, health:
            rt._loop_body_inner(stop, wake)
        self.assertEqual(slot_errors, [], "consumed slots were still stored after the tick")

        gaps = []
        for prev, cur in zip(ticks, ticks[1:]):
            gap = (cur["at"] - prev["at"]).total_seconds()
            gaps.append(gap)
            if gap <= 0:
                zero_run += 1
                justified = prev["again"] or bool(cur["due"])
                self.assertTrue(
                    justified,
                    "two ticks ran with a 0s sleep and no unread message or due wake",
                )
                self.assertEqual(
                    zero_run,
                    1,
                    "a 0s sleep justified only one follow-up tick",
                )
            else:
                zero_run = 0
        return ticks, gaps

    def test_loop_matrix_does_not_busy_tick(self):
        cases = []
        for auto_wake in (True, False):
            for legacy in (True, False):
                for plan in ("due", "future", "none"):
                    for outcome in ("success", "provider_down", "model_fail"):
                        for unread in (False, True):
                            cases.append((auto_wake, legacy, plan, outcome, unread))
        for auto_wake, legacy, plan, outcome, unread in cases:
            with self.subTest(
                auto_wake=auto_wake,
                legacy=legacy,
                plan=plan,
                outcome=outcome,
                unread=unread,
            ):
                self.clock.now = _START
                store = self._prepare(auto_wake, legacy, plan, unread)
                ticks, _gaps = self._run_loop(store, outcome, unread)
                if (
                    not auto_wake
                    and plan == "none"
                    and not unread
                    and outcome == "success"
                ):
                    self.assertEqual(ticks, [])
                    self.assertIsNone(_seconds_until_wake(store))
                elif not auto_wake and plan == "none" and not unread:
                    self.assertEqual(ticks, [])
                    self.assertIsNone(_seconds_until_wake(store))
                if ticks and outcome == "success" and plan == "due":
                    self.assertIsNone(store.get_state("planned_wake_after"))
                    if legacy:
                        self.assertNotEqual(
                            store.get_state("next_wake_after"),
                            ticks[0]["due"].get("next_wake_after"),
                        )


class WakeConsumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        previous = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.addCleanup(
            lambda: os.environ.__setitem__("MARMOT_SANDBOX", previous)
            if previous is not None
            else os.environ.pop("MARMOT_SANDBOX", None)
        )
        self.store = MindStore(self.tmp.name, "ada")
        self.store.set_config("llm_base_url", "http://127.0.0.1:8000/v1")
        self.store.set_config("llm_model", "test-model")
        self.store.set_config("llm_mode", "manual")
        self.store.set_state("last_seen_message_id", 0)
        self.rt = MindRuntime(self.store, "You are a mind.", lambda: {})

    def test_legacy_failed_call_fallback_is_a_retry_not_a_plan(self):
        when = clock.after_seconds_iso(300)
        self.store.set_state("next_wake_after", when)
        self.store.set_state("next_wake_reason", "fallback 300s (LLM call failed)")
        agent.adopt_legacy_wake(self.store)
        self.assertEqual(self.store.get_state("retry_wake_after"), when)
        self.assertIsNone(self.store.get_state("planned_wake_after"))
        self.store.set_config("auto_wake", True)
        agent.apply_auto_wake_setting(self.store, False)
        self.assertIsNone(self.store.get_state("planned_wake_after"))
        self.assertEqual(self.store.get_state("retry_wake_after"), when)

    def test_failed_tick_keeps_a_new_plan_and_stores_a_retry(self):
        turn1 = mock.MagicMock()
        turn1.status_code = 200
        turn1.json.return_value = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_plan",
                                "type": "function",
                                "function": {
                                    "name": "plan_next_wake",
                                    "arguments": '{"delay_seconds": 600, "reason": "check the oven"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }
        turn1.text = ""
        calls = {"n": 0}

        def fake_post(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return turn1
            raise RuntimeError("down")

        with mock.patch("agent.requests.post", side_effect=fake_post):
            status, again = self.rt.run_tick()
        self.assertIn("llm_failed", status)
        self.assertFalse(again)
        planned = self.store.get_state("planned_wake_after")
        self.assertTrue(planned)
        self.assertEqual(self.store.get_state("planned_wake_reason"), "check the oven")
        retry = self.store.get_state("retry_wake_after")
        self.assertTrue(retry)
        self.assertGreater(clock.seconds_until(retry), 0)
        self.assertLess(clock.seconds_until(retry), clock.seconds_until(planned))
        sleep_for = _seconds_until_wake(self.store)
        self.assertIsNotNone(sleep_for)
        self.assertGreater(sleep_for, 0)

        self.store.set_config("auto_wake", False)
        self.store.set_state("planned_wake_after", None)
        self.store.set_state("retry_wake_after", None)
        self.store.set_state("next_wake_after", None)
        calls["n"] = 0
        with mock.patch("agent.requests.post", side_effect=fake_post):
            status, again = self.rt.run_tick()
        self.assertIn("llm_failed", status)
        self.assertTrue(self.store.get_state("planned_wake_after"))
        self.assertEqual(self.store.get_state("retry_wake_reason"), "retry after failed call")

    def test_fired_automatic_wake_does_not_override_provider_backoff(self):
        self.store.set_config("llm_mode", "auto")
        self.store.set_config("auto_wake", True)
        past = clock.after_seconds_iso(-5)
        self.store.set_state("auto_wake_after", past)
        self.store.set_state(
            "auto_wake_reason",
            "fallback 300s (model did not call plan_next_wake)",
        )
        agent.sync_effective_wake(self.store)
        settings = {
            "auto_llm_mode": "first_healthy",
            "auto_providers": [
                {
                    "llm_base_url": "http://one.example/v1",
                    "llm_model": "model-one",
                    "health_check_url": "http://one.example/health",
                }
            ],
        }
        self.rt.settings_getter = lambda: settings
        with mock.patch(
            "llm_auto.requests.get",
            side_effect=requests.ConnectionError("down"),
        ):
            status, again = self.rt.run_tick()
        self.assertIn("no healthy auto provider", status)
        self.assertFalse(again)
        self.assertIsNone(self.store.get_state("auto_wake_after"))
        sleep_for = _seconds_until_wake(self.store)
        self.assertIsNotNone(sleep_for)
        self.assertGreaterEqual(sleep_for, 28)
