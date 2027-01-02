"""Per-mind auto_wake: default on, and sleep until a message when off."""

import os
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import agent
from app import create_app
from auth_support import make_authed_app
from clock import after_seconds_iso
from minds import MindManager, MindRuntime, _seconds_until_wake
from storage import MindStore


def _ok_reply():
    resp = mock.MagicMock()
    resp.status_code = 200
    resp.text = ""
    resp.json.return_value = {
        "choices": [{"message": {"role": "assistant", "content": ""}}],
    }
    return resp


class AutoWakeDefaultTests(unittest.TestCase):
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

    def test_existing_mind_without_the_key_defaults_on(self):
        store = MindStore(self.tmp.name, "ada")
        self.assertIsNone(store.get_config("auto_wake"))
        rt = MindRuntime(store, "You are a mind.", lambda: {})
        self.assertTrue(rt.snapshot()["config"]["auto_wake"])
        store.set_state("next_wake_after", None)
        self.assertEqual(_seconds_until_wake(store), 300.0)

    def test_new_mind_starts_with_auto_wake_on(self):
        manager = MindManager(self.tmp.name, "You are a mind.", lambda: {})
        rt = manager.create("bea")
        self.assertTrue(rt.store.get_config("auto_wake"))
        self.assertTrue(rt.snapshot()["config"]["auto_wake"])


class AutoWakeOffTests(unittest.TestCase):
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
        self.store = MindStore(self.tmp.name, "ada")
        self.store.set_config("llm_base_url", "http://127.0.0.1:8000/v1")
        self.store.set_config("llm_model", "test-model")
        self.store.set_config("llm_mode", "manual")
        self.store.set_config("auto_wake", False)
        self.store.set_config("loop_enabled", True)
        self.rt = MindRuntime(self.store, "You are a mind.", lambda: {"display_name": "Andrew"})

    def test_no_wake_without_a_message(self):
        self.store.set_state("next_wake_after", None)
        self.assertEqual(_seconds_until_wake(self.store), float("inf"))
        stop = threading.Event()
        wake = threading.Event()
        wake.set()
        self.assertTrue(self.rt._prepare_startup_wake(stop, wake))
        self.assertNotEqual(self.store.get_state("wake_reason"), "loop start")

    def test_scheduled_wake_still_fires(self):
        past = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
        self.store.set_state("next_wake_after", past)
        self.store.set_state("next_wake_reason", "check the oven")
        self.assertEqual(_seconds_until_wake(self.store), 0.0)
        stop = threading.Event()
        wake = threading.Event()
        self.assertTrue(self.rt._prepare_startup_wake(stop, wake))
        self.assertEqual(self.store.get_state("wake_reason"), "scheduled: check the oven")

    def test_future_scheduled_wake_is_kept(self):
        when = after_seconds_iso(3600)
        self.store.set_state("next_wake_after", when)
        self.store.set_state("next_wake_reason", "check the oven")
        self.store.set_state("wake_reason", "message from the human")
        with mock.patch("agent.requests.post", return_value=_ok_reply()):
            agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertEqual(self.store.get_state("next_wake_after"), when)
        self.assertEqual(self.store.get_state("next_wake_reason"), "check the oven")

    def test_missing_plan_does_not_set_the_five_minute_fallback(self):
        self.store.set_state("next_wake_after", None)
        self.store.set_state("next_wake_reason", None)
        with mock.patch("agent.requests.post", return_value=_ok_reply()):
            agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertIsNone(self.store.get_state("next_wake_after"))
        self.assertEqual(_seconds_until_wake(self.store), float("inf"))

    def test_mind_mail_wakes_when_auto_wake_is_off(self):
        self.rt.loop_running = True
        self.store.set_state("next_wake_after", None)
        result = self.rt.consider_mind_wake("bea")
        self.assertTrue(result["woke"], result)
        self.assertEqual(result["wake_detail"], "woke early")
        self.assertTrue(self.rt.loop_wake.is_set())

    def test_human_message_wakes_when_auto_wake_is_off(self):
        self.rt.loop_running = True
        self.store.set_state("last_seen_message_id", 0)
        self.store.add_message("human", "work to do")
        self.rt.on_human_message()
        self.assertTrue(self.rt.loop_wake.is_set())

    def test_failed_tick_with_unread_human_still_retries(self):
        self.store.add_message("human", "please answer")
        with mock.patch("agent.requests.post", side_effect=RuntimeError("down")):
            status, again = self.rt.run_tick()
        self.assertIn("llm_failed", status)
        self.assertFalse(again)
        self.assertGreater(self.rt.suppress_until_id, 0)

    def test_provider_backoff_runs_when_there_is_work(self):
        self.store.set_config("llm_mode", "auto")
        self.store.add_message("human", "hello")
        settings = {
            "auto_providers": [
                {
                    "llm_base_url": "http://one.example/v1",
                    "llm_model": "model-one",
                    "health_check_url": "http://one.example/health",
                }
            ]
        }
        self.rt.settings_getter = lambda: settings
        import requests
        with mock.patch("llm_auto.requests.get", side_effect=requests.ConnectionError("down")):
            status, again = self.rt.run_tick()
        self.assertFalse(again)
        self.assertIn("waiting for a provider", status)
        self.assertTrue(self.store.get_state("next_wake_after"))

    def test_provider_backoff_skips_when_nothing_is_waiting(self):
        self.store.set_config("llm_mode", "auto")
        settings = {
            "auto_providers": [
                {
                    "llm_base_url": "http://one.example/v1",
                    "llm_model": "model-one",
                    "health_check_url": "http://one.example/health",
                }
            ]
        }
        self.rt.settings_getter = lambda: settings
        import requests
        with mock.patch("llm_auto.requests.get", side_effect=requests.ConnectionError("down")):
            status, again = self.rt.run_tick()
        self.assertFalse(again)
        self.assertIn("no healthy auto provider", status)
        self.assertNotIn("retrying at", status)
        self.assertIsNone(self.store.get_state("next_wake_after"))
        self.assertEqual(_seconds_until_wake(self.store), float("inf"))

    def test_prompt_does_not_mention_auto_wake(self):
        status = agent.build_status(
            self.store,
            session_seconds=10,
            total_uptime=10,
            earlier=False,
            unseen_omitted=0,
        )
        self.assertNotIn("auto_wake", status)
        self.assertNotIn("automatic wake", status.lower())
        prompt_path = os.path.join(os.path.dirname(__file__), "..", "prompts", "system_prompt.txt")
        with open(prompt_path, encoding="utf-8") as handle:
            prompt = handle.read()
        self.assertNotIn("auto_wake", prompt)
        self.assertNotIn("automatic wake", prompt.lower())


class AutoWakeApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = tempfile.TemporaryDirectory()
        self.addCleanup(self.config.cleanup)
        previous = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"

        def restore():
            if previous is None:
                os.environ.pop("MARMOT_SANDBOX", None)
            else:
                os.environ["MARMOT_SANDBOX"] = previous

        self.addCleanup(restore)
        self.flask, self.client, _ = make_authed_app(self.tmp.name, self.config.name)
        created = self.client.post("/api/minds", json={"username": "Ada"})
        self.assertEqual(created.status_code, 201)

    def test_config_round_trip_and_restart(self):
        listed = self.client.get("/api/minds/Ada")
        self.assertTrue(listed.get_json()["config"]["auto_wake"])
        off = self.client.post("/api/minds/Ada/config", json={"auto_wake": False})
        self.assertEqual(off.status_code, 200)
        self.assertFalse(off.get_json()["mind"]["config"]["auto_wake"])
        bad = self.client.post("/api/minds/Ada/config", json={"auto_wake": "no"})
        self.assertEqual(bad.status_code, 400)
        again = create_app(self.tmp.name, config_dir=self.config.name)
        store = MindStore(os.path.join(self.tmp.name, "minds"), "Ada")
        self.assertFalse(store.get_config("auto_wake"))
        on = self.client.post("/api/minds/Ada/config", json={"auto_wake": True})
        self.assertTrue(on.get_json()["mind"]["config"]["auto_wake"])
        self.assertIsNotNone(again)
