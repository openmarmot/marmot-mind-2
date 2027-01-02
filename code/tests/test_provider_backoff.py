"""Backoff when every Auto provider is unhealthy."""

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import requests

from clock import seconds_until
from minds import MindRuntime, _seconds_until_wake, provider_backoff_seconds
from storage import MindStore


class FakeClock:
    def __init__(self, start):
        self.now = start

    def utcnow(self):
        return self.now

    def advance(self, seconds):
        self.now = self.now + timedelta(seconds=seconds)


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
        self.clock = FakeClock(datetime(2027, 1, 2, 12, 0, tzinfo=timezone.utc))
        clock_patch = mock.patch("clock.utcnow", side_effect=self.clock.utcnow)
        clock_patch.start()
        self.addCleanup(clock_patch.stop)

    def _fail_tick(self):
        with mock.patch("llm_auto.requests.get", side_effect=requests.ConnectionError("down")):
            with mock.patch("minds.run_think_loop") as think:
                status, again = self.rt.run_tick()
        think.assert_not_called()
        self.assertIn("llm_failed", status)
        self.assertIn("no healthy auto provider", status)
        self.assertFalse(again)
        return status

    def _wake_delay(self):
        delay = seconds_until(self.store.get_state("next_wake_after"), now=self.clock.now)
        self.assertIsNotNone(delay)
        return delay

    def test_backoff_sequence_doubles_and_caps(self):
        expected = [30, 60, 120, 240, 480, 600, 600]
        for delay in expected:
            self.store.set_state("next_wake_after", None)
            status = self._fail_tick()
            self.assertAlmostEqual(self._wake_delay(), delay, delta=1)
            self.assertEqual(self.store.get_state("next_wake_reason"), "waiting for a provider")
            self.assertIn("waiting for a provider", status)
            self.assertIn("retrying at", status)
            self.assertGreater(_seconds_until_wake(self.store), 0)
            activity = self.store.recent_activity(1)[0]["detail"]
            self.assertIn("Waiting for a provider", activity)
            self.assertIn("Retrying at", activity)
            self.clock.advance(delay)

    def test_successful_tick_resets_backoff(self):
        self._fail_tick()
        self.clock.advance(30)
        self._fail_tick()
        self.assertEqual(self.store.get_state("provider_unhealthy_failures"), 2)

        def fake_think(store, *args, **kwargs):
            store.set_state("next_wake_after", None)
            return "turns=1 reply=no"

        with mock.patch("llm_auto.requests.get", return_value=_healthy()):
            with mock.patch("minds.run_think_loop", side_effect=fake_think):
                status, again = self.rt.run_tick()
        self.assertNotIn("llm_failed", status)
        self.assertFalse(again)
        self.assertEqual(self.store.get_state("provider_unhealthy_failures"), 0)

        self._fail_tick()
        self.assertAlmostEqual(self._wake_delay(), 30, delta=1)

    def test_human_message_wakes_during_backoff(self):
        self.rt.loop_running = True
        self._fail_tick()
        self.assertGreater(_seconds_until_wake(self.store), 0)
        self.assertFalse(self.rt.loop_wake.is_set())
        self.store.add_message("human", "are you there?")
        self.rt.on_human_message()
        self.assertTrue(self.rt.loop_wake.is_set())
        self.assertEqual(self.store.get_state("wake_reason"), "message from the human")

    def test_unread_human_still_uses_the_failed_tick_retry(self):
        self.store.add_message("human", "hello")
        status, again = None, None
        with mock.patch("llm_auto.requests.get", side_effect=requests.ConnectionError("down")):
            with mock.patch("minds.run_think_loop") as think:
                status, again = self.rt.run_tick()
        think.assert_not_called()
        self.assertIn("llm_failed", status)
        self.assertFalse(again)
        self.assertGreater(self.rt.suppress_until_id, 0)
        self.assertEqual(self.store.get_state("last_seen_message_id") or 0, 0)

    def test_backoff_helper_matches_the_required_sequence(self):
        self.assertEqual(
            [provider_backoff_seconds(n) for n in range(7)],
            [30, 60, 120, 240, 480, 600, 600],
        )


def _healthy():
    resp = mock.MagicMock()
    resp.status_code = 200
    resp.text = ""
    resp.json.return_value = {"status": "ok"}
    return resp
