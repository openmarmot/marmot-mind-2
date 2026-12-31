import json
import os
import tempfile
import unittest
from unittest import mock

import agent
from app import create_app
from auth_support import make_authed_app
from minds import MindManager, MindRuntime
from storage import MindStore


def _fake_response(status_code=200, payload=None, text=""):
    resp = mock.MagicMock()
    resp.status_code = status_code
    resp.text = text or (json.dumps(payload) if payload is not None else "")
    resp.json.return_value = payload
    return resp


class AutoModeRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self._sandbox = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.addCleanup(self._restore_sandbox)
        self.globals = {}
        self.store = MindStore(self.tmp.name, "ada")
        self.rt = MindRuntime(self.store, "You are a mind.", lambda: self.globals)

    def _restore_sandbox(self):
        if self._sandbox is None:
            os.environ.pop("MARMOT_SANDBOX", None)
        else:
            os.environ["MARMOT_SANDBOX"] = self._sandbox

    def test_missing_mode_defaults_to_manual(self):
        self.assertEqual(self.rt.llm_mode(), "manual")

    def test_new_minds_start_on_auto(self):
        manager = MindManager(self.tmp.name, "You are a mind.", lambda: self.globals)
        rt = manager.create("bea")
        self.assertEqual(rt.llm_mode(), "auto")
        self.assertEqual(rt.store.get_config("llm_mode"), "auto")

    def test_auto_reads_global_settings_live(self):
        self.store.set_config("llm_mode", "auto")
        self.store.set_config("llm_base_url", "http://manual.example/v1")
        self.store.set_config("llm_model", "manual-model")
        self.store.set_config("max_context", 1111)
        self.globals.update({
            "llm_base_url": "http://auto.example/v1",
            "llm_model": "auto-model",
            "max_context": 32000,
        })
        self.assertEqual(self.rt.effective_llm(), {
            "llm_base_url": "http://auto.example/v1",
            "llm_model": "auto-model",
            "max_context": 32000,
            "auto_llm_mode": "first_healthy",
            "provider_count": 1,
        })
        # Editing the global settings reaches the mind without touching its store.
        self.globals["llm_model"] = "auto-model-2"
        self.globals.pop("max_context", None)
        self.assertEqual(self.rt.effective_llm()["llm_model"], "auto-model-2")
        self.assertIsNone(self.rt.effective_llm()["max_context"])
        self.assertEqual(self.store.get_config("llm_model"), "manual-model")

    def test_manual_ignores_global_settings(self):
        self.store.set_config("llm_base_url", "http://manual.example/v1")
        self.store.set_config("llm_model", "manual-model")
        self.store.set_config("max_context", 16000)
        self.globals.update({
            "llm_base_url": "http://auto.example/v1",
            "llm_model": "auto-model",
            "max_context": 32000,
        })
        self.assertEqual(self.rt.effective_llm(), {
            "llm_base_url": "http://manual.example/v1",
            "llm_model": "manual-model",
            "max_context": 16000,
        })

    def test_max_context_coercion(self):
        self.store.set_config("llm_mode", "auto")
        self.globals["max_context"] = "26000"
        self.assertEqual(self.rt.effective_llm()["max_context"], 26000)
        self.globals["max_context"] = True
        self.assertIsNone(self.rt.effective_llm()["max_context"])
        self.globals["max_context"] = 0
        self.assertIsNone(self.rt.effective_llm()["max_context"])
        self.globals.pop("max_context", None)
        self.assertIsNone(self.rt.effective_llm()["max_context"])

    def test_llm_ready_uses_effective_settings(self):
        # Manual values do not make an auto mind ready when global is empty.
        self.store.set_config("llm_mode", "auto")
        self.store.set_config("llm_base_url", "http://manual.example/v1")
        self.store.set_config("llm_model", "manual-model")
        self.assertFalse(self.rt.llm_ready())
        # Global settings make it ready even with nothing stored.
        self.globals.update({"llm_base_url": "http://auto.example/v1", "llm_model": "auto-model"})
        self.assertTrue(self.rt.llm_ready())
        # A manual mind is ready from its own config alone.
        self.store.set_config("llm_mode", "manual")
        self.globals.clear()
        self.assertTrue(self.rt.llm_ready())
        self.store.set_config("llm_model", "")
        self.assertFalse(self.rt.llm_ready())

    def test_run_tick_passes_effective_llm(self):
        self.store.set_config("llm_mode", "auto")
        self.globals.update({
            "llm_base_url": "http://auto.example/v1",
            "llm_model": "auto-model",
            "max_context": 32000,
        })
        seen = {}

        def fake_think(store, *args, **kwargs):
            seen.update(kwargs)
            return "turns=1 reply=no"

        with mock.patch("minds.run_think_loop", side_effect=fake_think):
            self.rt.run_tick()
        self.assertEqual(seen["llm"], {
            "llm_base_url": "http://auto.example/v1",
            "llm_model": "auto-model",
            "max_context": 32000,
        })

    def test_snapshot_exposes_mode_and_effective(self):
        self.store.set_config("llm_mode", "auto")
        self.globals.update({"llm_base_url": "http://auto.example/v1", "llm_model": "auto-model"})
        snap = self.rt.snapshot()
        self.assertEqual(snap["config"]["llm_mode"], "auto")
        self.assertEqual(snap["config"]["effective_llm"]["llm_model"], "auto-model")
        self.assertTrue(snap["llm_ready"])


class AutoModeApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._sandbox = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.config = tempfile.TemporaryDirectory()
        self.flask, self.client, _ = make_authed_app(self.tmp.name, self.config.name)

    def tearDown(self):
        if self._sandbox is None:
            os.environ.pop("MARMOT_SANDBOX", None)
        else:
            os.environ["MARMOT_SANDBOX"] = self._sandbox
        self.tmp.cleanup()
        self.config.cleanup()

    def _create(self, username="Ada"):
        resp = self.client.post("/api/minds", json={"username": username})
        self.assertEqual(resp.status_code, 201, resp.get_data(as_text=True))
        return resp.get_json()["mind"]

    def test_new_mind_is_auto_and_effective_follows_global(self):
        self.client.post("/api/settings", json={
            "llm_base_url": "http://127.0.0.1:8000/v1",
            "llm_model": "demo",
            "max_context": 32000,
        })
        mind = self._create()
        self.assertEqual(mind["config"]["llm_mode"], "auto")
        self.assertEqual(mind["config"]["effective_llm"], {
            "llm_base_url": "http://127.0.0.1:8000/v1",
            "llm_model": "demo",
            "max_context": 32000,
            "auto_llm_mode": "first_healthy",
            "provider_count": 1,
        })
        self.assertTrue(mind["llm_ready"])
        # A later global edit changes the effective settings, not the stored ones.
        self.client.post("/api/settings", json={"llm_model": "demo-2"})
        got = self.client.get("/api/minds/Ada").get_json()
        self.assertEqual(got["config"]["effective_llm"]["llm_model"], "demo-2")
        self.assertEqual(got["config"]["llm_model"], "demo")

    def test_auto_mind_not_ready_without_global_settings(self):
        mind = self._create()
        self.assertEqual(mind["config"]["llm_mode"], "auto")
        self.assertFalse(mind["llm_ready"])
        resp = self.client.post("/api/minds/Ada/start")
        self.assertEqual(resp.status_code, 400)

    def test_mode_toggle_and_manual_edits(self):
        self.client.post("/api/settings", json={
            "llm_base_url": "http://auto.example/v1",
            "llm_model": "auto-model",
        })
        self._create()
        # Switch to manual: stored fallback values (copied at create) take over.
        resp = self.client.post("/api/minds/Ada/config", json={"llm_mode": "manual"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["mind"]["config"]["llm_mode"], "manual")
        self.assertEqual(resp.get_json()["mind"]["config"]["effective_llm"]["llm_model"], "auto-model")
        # Edit the manual values.
        resp = self.client.post("/api/minds/Ada/config", json={
            "llm_base_url": "http://manual.example/v1",
            "llm_model": "manual-model",
            "max_context": 8000,
        })
        self.assertEqual(resp.get_json()["mind"]["config"]["effective_llm"], {
            "llm_base_url": "http://manual.example/v1",
            "llm_model": "manual-model",
            "max_context": 8000,
        })
        # Back to auto: global settings win again, manual values are preserved.
        resp = self.client.post("/api/minds/Ada/config", json={"llm_mode": "auto"})
        self.assertEqual(resp.get_json()["mind"]["config"]["effective_llm"]["llm_model"], "auto-model")
        self.assertEqual(resp.get_json()["mind"]["config"]["llm_model"], "manual-model")
        # LLM fields sent while on auto are ignored; the Brave key still applies.
        resp = self.client.post("/api/minds/Ada/config", json={
            "llm_model": "should-not-stick",
            "brave_api_key": "brave-1",
        })
        self.assertEqual(resp.get_json()["mind"]["config"]["llm_model"], "manual-model")
        self.assertTrue(resp.get_json()["mind"]["config"]["brave_api_key_set"])

    def test_manual_auto_manual_roundtrip_preserves_mind_db(self):
        self.client.post("/api/settings", json={
            "llm_base_url": "http://auto.example/v1",
            "llm_model": "auto-model",
            "max_context": 32000,
        })
        self._create()
        self.client.post("/api/minds/Ada/config", json={"llm_mode": "manual"})
        self.client.post("/api/minds/Ada/config", json={
            "llm_base_url": "http://manual.example/v1",
            "llm_model": "manual-model",
            "max_context": 8000,
        })
        # Switching to auto, even if the client also sends the live auto values,
        # must leave the stored manual copy alone.
        resp = self.client.post("/api/minds/Ada/config", json={
            "llm_mode": "auto",
            "llm_base_url": "http://auto.example/v1",
            "llm_model": "auto-model",
            "max_context": 32000,
        })
        self.assertEqual(resp.status_code, 200)
        mind = resp.get_json()["mind"]["config"]
        self.assertEqual(mind["llm_mode"], "auto")
        self.assertEqual(mind["llm_base_url"], "http://manual.example/v1")
        self.assertEqual(mind["llm_model"], "manual-model")
        self.assertEqual(mind["max_context"], 8000)
        self.assertEqual(mind["effective_llm"]["llm_model"], "auto-model")
        store = MindStore(os.path.join(self.tmp.name, "minds"), "Ada")
        self.assertEqual(store.get_config("llm_mode"), "auto")
        self.assertEqual(store.get_config("llm_base_url"), "http://manual.example/v1")
        self.assertEqual(store.get_config("llm_model"), "manual-model")
        self.assertEqual(store.get_config("max_context"), 8000)
        # Brave key can change while on auto without touching the manual LLM copy.
        resp = self.client.post("/api/minds/Ada/config", json={"brave_api_key": "brave-roundtrip"})
        self.assertTrue(resp.get_json()["mind"]["config"]["brave_api_key_set"])
        self.assertEqual(store.get_config("brave_api_key"), "brave-roundtrip")
        self.assertEqual(store.get_config("llm_base_url"), "http://manual.example/v1")
        self.assertEqual(store.get_config("llm_model"), "manual-model")
        self.assertEqual(store.get_config("max_context"), 8000)
        resp = self.client.post("/api/minds/Ada/config", json={"llm_mode": "manual"})
        mind = resp.get_json()["mind"]["config"]
        self.assertEqual(mind["llm_mode"], "manual")
        self.assertEqual(mind["effective_llm"], {
            "llm_base_url": "http://manual.example/v1",
            "llm_model": "manual-model",
            "max_context": 8000,
        })
        self.assertEqual(store.get_config("llm_mode"), "manual")
        self.assertEqual(store.get_config("llm_model"), "manual-model")
        self.assertEqual(store.get_config("brave_api_key"), "brave-roundtrip")

    def test_invalid_mode_is_rejected(self):
        self._create()
        self.assertEqual(
            self.client.post("/api/minds/Ada/config", json={"llm_mode": "sometimes"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/minds/Ada/config", json={"llm_mode": 42}).status_code,
            400,
        )
        self.assertEqual(self.client.get("/api/minds/Ada").get_json()["config"]["llm_mode"], "auto")


class AutoModeAgentTests(unittest.TestCase):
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
        self.store.set_config("llm_base_url", "http://manual.example/v1")
        self.store.set_config("llm_model", "manual-model")
        self.store.set_state("last_reflection_at", "2026-12-01T00:00:00+00:00")

    def test_llm_argument_overrides_store_config(self):
        self.store.add_message("human", "hello")
        captured = []
        turn = _fake_response(200, {
            "choices": [{"message": {"role": "assistant", "content": "hi"}}]
        })

        def fake_post(url, json=None, timeout=None):
            captured.append((url, json))
            return turn

        with mock.patch("agent.requests.post", side_effect=fake_post):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
                llm={
                    "llm_base_url": "http://auto.example/v1",
                    "llm_model": "auto-model",
                    "max_context": 32000,
                },
            )
        self.assertNotIn("llm_failed", status)
        self.assertEqual(captured[0][0], "http://auto.example/v1/chat/completions")
        self.assertEqual(captured[0][1]["model"], "auto-model")

    def test_without_llm_argument_store_config_is_used(self):
        self.store.add_message("human", "hello")
        captured = []
        turn = _fake_response(200, {
            "choices": [{"message": {"role": "assistant", "content": "hi"}}]
        })

        def fake_post(url, json=None, timeout=None):
            captured.append((url, json))
            return turn

        with mock.patch("agent.requests.post", side_effect=fake_post):
            agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertEqual(captured[0][0], "http://manual.example/v1/chat/completions")
        self.assertEqual(captured[0][1]["model"], "manual-model")


if __name__ == "__main__":
    unittest.main()
