"""Backoff when every Auto provider is unhealthy."""

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import requests

from clock import seconds_until
from minds import MindRuntime, _seconds_until_wake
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
