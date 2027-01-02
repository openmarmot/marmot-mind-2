"""Backoff when every Auto provider is unhealthy."""

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import requests

import agent
from clock import after_seconds_iso, seconds_until
from minds import MindRuntime, _failed_tick_retry_seconds, _seconds_until_wake
from storage import MindStore


class ProviderBackoffTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        previous = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"

        def restore():
            if previous is None:
                os.environ.pop("MARMOT_SANDBOX", None)
            else:
                os.environ["MARMOT_SANDBOX"] = previous

        self.addCleanup(restore)
        self.settings = {
            "auto_llm_mode": "first_healthy",
            "auto_providers": [
                {
                    "llm_base_url": "http://one.example/v1",
                    "llm_model": "model-one",
                    "health_check_url": "http://one.example/health",
                }
            ],
        }
        self.store = MindStore(self.tmp.name, "ada")
        self.store.set_config("llm_mode", "auto")
        self.store.set_config("loop_enabled", True)
        self.rt = MindRuntime(self.store, "You are a mind.", lambda: self.settings)
        past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
        self.store.set_state("next_wake_after", past)
        self.store.set_state("next_wake_reason", "already due")

    def _fail_tick(self):
        with mock.patch("llm_auto.requests.get", side_effect=requests.ConnectionError("down")):
            with mock.patch("minds.run_think_loop") as think:
                status, again = self.rt.run_tick()
        think.assert_not_called()
        self.assertIn("no healthy auto provider", status)
        self.assertFalse(again)
        return status

    def _wake_delay(self):
        delay = seconds_until(self.store.get_state("next_wake_after"))
        self.assertIsNotNone(delay)
        return delay

    def test_backoff_sequence_doubles_and_caps_at_ten_minutes(self):
        expected = [30, 60, 120, 240, 480, 600, 600]
        for want in expected:
            self._fail_tick()
            delay = self._wake_delay()
            self.assertGreater(delay, want - 2)
            self.assertLessEqual(delay, want + 1)
            sleep_for = _seconds_until_wake(self.store)
            self.assertIsNotNone(sleep_for)
            self.assertGreater(sleep_for, 0)
            self.assertEqual(self.store.get_state("provider_backoff_seconds"), float(want))
            reason = self.store.get_state("next_wake_reason") or ""
            self.assertIn("waiting for a healthy Auto provider", reason)
            activity = " ".join(row["detail"] for row in self.store.recent_activity(3))
            self.assertIn("Waiting for a healthy Auto provider", activity)
            self.assertIn("Retrying at", activity)

    def test_successful_tick_resets_backoff(self):
        self._fail_tick()
        self._fail_tick()
        self.assertEqual(self.store.get_state("provider_backoff_seconds"), 60.0)

        def fake_think(store, *args, **kwargs):
            store.set_state("next_wake_after", None)
            return "turns=1 reply=no"

        with mock.patch("llm_auto.requests.get", return_value=_healthy()):
            with mock.patch("minds.run_think_loop", side_effect=fake_think):
                status, again = self.rt.run_tick()
        self.assertNotIn("llm_failed", status)
        self.assertFalse(again)
        self.assertIsNone(self.store.get_state("provider_backoff_seconds"))

        self._fail_tick()
        delay = self._wake_delay()
        self.assertGreater(delay, 28)
        self.assertLessEqual(delay, 31)
        self.assertEqual(self.store.get_state("provider_backoff_seconds"), 30.0)

    def test_human_message_wakes_during_backoff(self):
        self._fail_tick()
        self.assertGreater(_seconds_until_wake(self.store), 0)
        self.rt.loop_wake.clear()
        self.store.add_message("human", "are you there?")
        self.rt.on_human_message()
        self.assertTrue(self.rt.loop_wake.is_set())
        self.assertEqual(self.store.get_state("wake_reason"), "message from the human")

    def test_overdue_wake_does_not_sleep_zero_after_unhealthy_tick(self):
        self.assertEqual(_seconds_until_wake(self.store), 0.0)
        self._fail_tick()
        sleep_for = _seconds_until_wake(self.store)
        self.assertIsNotNone(sleep_for)
        self.assertGreaterEqual(sleep_for, 28)

    def _succeed(self):
        def fake_post(*args, **kwargs):
            resp = mock.MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "choices": [{"message": {"role": "assistant", "content": ""}}]
            }
            resp.text = ""
            return resp

        with mock.patch("llm_auto.requests.get", return_value=_healthy()):
            with mock.patch("agent.requests.post", side_effect=fake_post):
                status, again = self.rt.run_tick()
        self.assertNotIn("llm_failed", status)
        self.assertFalse(again)
        return status

    def test_success_clears_harness_retry_wake_when_auto_wake_is_on(self):
        self._fail_tick()
        self._fail_tick()
        self.assertIn("waiting for a healthy Auto provider", self.store.get_state("next_wake_reason") or "")
        self._succeed()
        self.assertIsNone(self.store.get_state("provider_backoff_seconds"))
        reason = self.store.get_state("next_wake_reason") or ""
        self.assertNotIn("waiting for a healthy Auto provider", reason)
        self.assertIn("fallback 300s", reason)

    def test_success_clears_harness_retry_wake_when_auto_wake_is_off(self):
        self.store.set_config("auto_wake", False)
        self._fail_tick()
        self._succeed()
        self.assertIsNone(self.store.get_state("next_wake_after"))
        self.assertIsNone(_seconds_until_wake(self.store))
        self.assertIsNone(self.store.get_state("provider_backoff_seconds"))

    def test_success_keeps_a_wake_the_mind_planned(self):
        planned = after_seconds_iso(1800)
        self.store.set_state("next_wake_after", planned)
        self.store.set_state("next_wake_reason", "check the oven")
        self._fail_tick()
        self.assertEqual(self.store.get_state("planned_wake_after"), planned)

        def fake_post(*args, **kwargs):
            resp = mock.MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "choices": [{"message": {"role": "assistant", "content": ""}}]
            }
            resp.text = ""
            return resp

        with mock.patch("llm_auto.requests.get", return_value=_healthy()):
            with mock.patch("agent.requests.post", side_effect=fake_post):
                self.rt.run_tick()
        self.assertEqual(self.store.get_state("next_wake_after"), planned)
        self.assertEqual(self.store.get_state("next_wake_reason"), "check the oven")

    def test_unread_human_retry_uses_provider_backoff_delay(self):
        self.store.add_message("human", "are you there?")
        waits = []
        real_wait = self.rt.loop_wake.wait

        def record_wait(timeout=None):
            waits.append(timeout)
            if timeout is not None and timeout >= 20:
                self.rt.loop_stop.set()
                return False
            return real_wait(timeout=0)

        self.rt.loop_stop.clear()
        with mock.patch.object(self.rt.loop_wake, "wait", side_effect=record_wait):
            with mock.patch("llm_auto.requests.get", side_effect=requests.ConnectionError("down")):
                with mock.patch("minds.run_think_loop") as think:
                    self.rt._loop_body_inner(self.rt.loop_stop, self.rt.loop_wake)
        think.assert_not_called()
        retry_waits = [item for item in waits if item is not None and item >= 20]
        self.assertTrue(retry_waits)
        self.assertGreaterEqual(retry_waits[0], 28)
        self.assertLessEqual(retry_waits[0], 31)
        self.assertEqual(self.store.get_state("provider_backoff_seconds"), 30.0)
        self.assertIn("waiting for a healthy Auto provider", self.store.get_state("next_wake_reason") or "")
        delay = self._wake_delay()
        self.assertGreater(delay, 20)
        activity = " ".join(row["detail"] for row in self.store.recent_activity(3))
        self.assertIn("Retrying at", activity)
        retry_delay = _failed_tick_retry_seconds(self.store)
        self.assertGreater(retry_delay, 28)
        self.assertLessEqual(retry_delay, 31)

        self.rt.loop_stop.clear()
        waits.clear()
        with mock.patch.object(self.rt.loop_wake, "wait", side_effect=record_wait):
            with mock.patch("llm_auto.requests.get", side_effect=requests.ConnectionError("down")):
                with mock.patch("minds.run_think_loop"):
                    self.rt._loop_body_inner(self.rt.loop_stop, self.rt.loop_wake)
        retry_waits = [item for item in waits if item is not None and item >= 20]
        self.assertTrue(retry_waits)
        self.assertGreaterEqual(retry_waits[0], 58)
        self.assertLessEqual(retry_waits[0], 61)
        self.assertEqual(self.store.get_state("provider_backoff_seconds"), 60.0)

    def test_failed_human_retry_keeps_plan_and_stores_the_retry_time(self):
        planned = after_seconds_iso(1800)
        agent.set_planned_wake(self.store, planned, "check the oven")
        self.store.add_message("human", "are you there?")
        with mock.patch("llm_auto.requests.get", return_value=_healthy()):
            with mock.patch("agent.requests.post", side_effect=RuntimeError("down")):
                status, again = self.rt.run_tick()
        self.assertIn("llm_failed", status)
        self.assertFalse(again)
        delay = _failed_tick_retry_seconds(self.store)
        self.assertGreater(delay, 28)
        self.assertLessEqual(delay, 31)
        stored = seconds_until(self.store.get_state("next_wake_after"))
        self.assertGreater(stored, 28)
        self.assertLessEqual(stored, 31)
        self.assertEqual(self.store.get_state("planned_wake_after"), planned)

        def fake_post(*args, **kwargs):
            resp = mock.MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "choices": [{"message": {"role": "assistant", "content": ""}}]
            }
            resp.text = ""
            return resp

        with mock.patch("llm_auto.requests.get", return_value=_healthy()):
            with mock.patch("agent.requests.post", side_effect=fake_post):
                self.rt.run_tick()
        self.assertEqual(self.store.get_state("next_wake_after"), planned)
        self.assertEqual(self.store.get_state("planned_wake_reason"), "check the oven")

    def test_failed_human_retry_restores_plan_when_auto_wake_is_off(self):
        self.store.set_config("auto_wake", False)
        planned = after_seconds_iso(1800)
        agent.set_planned_wake(self.store, planned, "retry after failed call")
        self.store.add_message("human", "are you there?")
        with mock.patch("llm_auto.requests.get", return_value=_healthy()):
            with mock.patch("agent.requests.post", side_effect=RuntimeError("down")):
                status, again = self.rt.run_tick()
        self.assertIn("llm_failed", status)
        delay = _failed_tick_retry_seconds(self.store)
        self.assertGreater(delay, 28)
        self.assertLessEqual(delay, 31)
        stored = seconds_until(self.store.get_state("next_wake_after"))
        self.assertGreater(stored, 28)
        self.assertLessEqual(stored, 31)
        self.assertEqual(self.store.get_state("planned_wake_after"), planned)

        def fake_post(*args, **kwargs):
            resp = mock.MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "choices": [{"message": {"role": "assistant", "content": ""}}]
            }
            resp.text = ""
            return resp

        with mock.patch("llm_auto.requests.get", return_value=_healthy()):
            with mock.patch("agent.requests.post", side_effect=fake_post):
                self.rt.run_tick()
        self.assertEqual(self.store.get_state("next_wake_after"), planned)

    def test_mind_mail_failure_schedules_backoff_and_keeps_plan(self):
        self.store.set_config("auto_wake", False)
        planned = after_seconds_iso(1800)
        agent.set_planned_wake(self.store, planned, "check the oven")
        with mock.patch("llm_auto.requests.get", return_value=_healthy()):
            with mock.patch("agent.requests.post", side_effect=RuntimeError("down")):
                status, again = self.rt.run_tick()
        self.assertIn("llm_failed", status)
        self.assertFalse(again)
        stored = seconds_until(self.store.get_state("next_wake_after"))
        self.assertGreater(stored, 28)
        self.assertLessEqual(stored, 31)
        self.assertEqual(self.store.get_state("planned_wake_after"), planned)
        self.assertEqual(self.store.get_state("retry_wake_reason"), "retry after failed call")

    def test_overdue_plan_fires_after_recovery(self):
        planned = after_seconds_iso(1800)
        agent.set_planned_wake(self.store, planned, "waiting for a healthy Auto provider")
        self._fail_tick()
        past = after_seconds_iso(-5)
        self.store.set_state("planned_wake_after", past)
        self.store.set_state("next_wake_after", past)
        self._succeed()
        self.assertIsNone(self.store.get_state("planned_wake_after"))
        self.assertNotEqual(_seconds_until_wake(self.store), 0.0)

    def test_overdue_plan_fires_once_when_auto_wake_is_off(self):
        self.store.set_config("auto_wake", False)
        planned = after_seconds_iso(1800)
        agent.set_planned_wake(self.store, planned, "check the oven")
        self._fail_tick()
        past = after_seconds_iso(-5)
        self.store.set_state("planned_wake_after", past)
        self.store.set_state("next_wake_after", past)
        self.assertEqual(_seconds_until_wake(self.store), 0.0)
        self._succeed()
        self.assertIsNone(self.store.get_state("planned_wake_after"))
        self.assertIsNone(_seconds_until_wake(self.store))

    def test_backoff_still_schedules_when_auto_wake_is_off(self):
        self.store.set_config("auto_wake", False)
        self._fail_tick()
        sleep_for = _seconds_until_wake(self.store)
        self.assertIsNotNone(sleep_for)
        self.assertGreater(sleep_for, 0)
        self.assertIn(
            "waiting for a healthy Auto provider",
            self.store.get_state("next_wake_reason") or "",
        )


def _healthy():
    resp = mock.MagicMock()
    resp.status_code = 200
    resp.text = '{"status":"ok"}'
    resp.json.return_value = {"status": "ok"}
    return resp
