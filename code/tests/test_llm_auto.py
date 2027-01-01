import json
import os
import tempfile
import unittest
from unittest import mock

import requests

from app import create_app
from auth_support import make_authed_app
from llm_auto import (
    auto_llm_ready,
    check_provider_health,
    configured_providers,
    first_configured_provider,
    interpret_health_response,
    migrate_settings,
    normalize_provider,
    providers_from_settings,
    resolve_first_healthy,
)
from minds import MindRuntime
from storage import MindStore


TENSORFOLD_OK = {
    "status": "ok",
    "model": "Muse-Glimmer-1.5",
    "model_ids": ["Muse-Glimmer-1.5"],
    "warming": False,
}


def _http_response(status_code=200, payload=None, text=None, json_error=False):
    resp = mock.MagicMock()
    resp.status_code = status_code
    if text is None:
        text = json.dumps(payload) if payload is not None else ""
    resp.text = text
    if json_error:
        resp.json.side_effect = ValueError("not json")
    else:
        resp.json.return_value = payload
    return resp


class HealthParsingTests(unittest.TestCase):
    def test_tensorfold_ok(self):
        result = interpret_health_response(200, TENSORFOLD_OK)
        self.assertTrue(result["healthy"])
        self.assertEqual(result["state"], "healthy")

    def test_warming_is_unhealthy(self):
        result = interpret_health_response(200, {"status": "ok", "warming": True})
        self.assertFalse(result["healthy"])
        self.assertEqual(result["state"], "warming")

    def test_non_ok_status_is_unhealthy(self):
        result = interpret_health_response(200, {"status": "error"})
        self.assertFalse(result["healthy"])
        self.assertEqual(result["state"], "unhealthy")

    def test_ready_and_up_are_healthy(self):
        self.assertTrue(interpret_health_response(200, {"status": "READY"})["healthy"])
        self.assertTrue(interpret_health_response(200, {"status": "up"})["healthy"])
        self.assertTrue(interpret_health_response(200, {"status": "healthy"})["healthy"])

    def test_http_503(self):
        result = interpret_health_response(503, {"status": "ok"})
        self.assertFalse(result["healthy"])
        self.assertEqual(result["state"], "unhealthy")

    def test_plain_200_non_json_is_healthy(self):
        provider = {
            "llm_base_url": "http://llm.example/v1",
            "llm_model": "demo",
            "health_check_url": "http://llm.example/health",
        }
        with mock.patch("llm_auto.requests.get", return_value=_http_response(200, text="OK", json_error=True)):
            result = check_provider_health(provider)
        self.assertTrue(result["healthy"])
        self.assertEqual(result["state"], "healthy")

    def test_connection_error_and_timeout(self):
        provider = {
            "llm_base_url": "http://llm.example/v1",
            "llm_model": "demo",
            "health_check_url": "http://llm.example/health",
        }
        with mock.patch("llm_auto.requests.get", side_effect=requests.ConnectionError("down")):
            down = check_provider_health(provider)
        self.assertFalse(down["healthy"])
        self.assertEqual(down["state"], "unhealthy")
        with mock.patch("llm_auto.requests.get", side_effect=requests.Timeout("slow")):
            slow = check_provider_health(provider)
        self.assertFalse(slow["healthy"])
        self.assertIn("timeout", slow["detail"])

    def test_empty_health_url_is_unverified_but_usable(self):
        result = check_provider_health({
            "llm_base_url": "http://llm.example/v1",
            "llm_model": "demo",
            "health_check_url": "",
        })
        self.assertTrue(result["healthy"])
        self.assertEqual(result["state"], "unverified")
        self.assertEqual(result["detail"], "no health check URL")

    def test_incomplete_provider_is_unchecked(self):
        result = check_provider_health({"llm_base_url": "http://llm.example/v1", "llm_model": ""})
        self.assertEqual(result["state"], "unchecked")
        self.assertFalse(result["healthy"])

    def test_live_get_uses_json_body(self):
        provider = {
            "llm_base_url": "http://10.11.0.12:8888/v1",
            "llm_model": "Muse-Glimmer-1.5",
            "health_check_url": "http://10.11.0.12:8888/health",
        }
        with mock.patch("llm_auto.requests.get", return_value=_http_response(200, TENSORFOLD_OK)) as get:
            result = check_provider_health(provider)
        get.assert_called_once()
        self.assertEqual(get.call_args.kwargs.get("timeout") or get.call_args[1].get("timeout"), 2.5)
        self.assertTrue(result["healthy"])


class FirstHealthyRoutingTests(unittest.TestCase):
    def setUp(self):
        self.settings = {
            "auto_llm_mode": "first_healthy",
            "auto_providers": [
                {
                    "llm_base_url": "http://one.example/v1",
                    "llm_model": "model-one",
                    "max_context": 8000,
                    "health_check_url": "http://one.example/health",
                },
                {
                    "llm_base_url": "http://two.example/v1",
                    "llm_model": "model-two",
                    "max_context": 16000,
                    "health_check_url": "http://two.example/health",
                },
            ],
        }

    def test_routes_to_first_when_healthy(self):
        def fake_get(url, timeout=None):
            return _http_response(200, {"status": "ok", "warming": False})

        with mock.patch("llm_auto.requests.get", side_effect=fake_get):
            chosen = resolve_first_healthy(self.settings)
        self.assertEqual(chosen["llm_model"], "model-one")
        self.assertEqual(chosen["llm_base_url"], "http://one.example/v1")
        self.assertEqual(chosen["max_context"], 8000)

    def test_falls_back_when_first_is_unhealthy(self):
        def fake_get(url, timeout=None):
            if "one.example" in url:
                return _http_response(503, {"status": "error"})
            return _http_response(200, TENSORFOLD_OK)

        with mock.patch("llm_auto.requests.get", side_effect=fake_get):
            chosen = resolve_first_healthy(self.settings)
        self.assertEqual(chosen["llm_model"], "model-two")
        self.assertEqual(chosen["max_context"], 16000)

    def test_warming_first_falls_back(self):
        def fake_get(url, timeout=None):
            if "one.example" in url:
                return _http_response(200, {"status": "ok", "warming": True})
            return _http_response(200, {"status": "ready"})

        with mock.patch("llm_auto.requests.get", side_effect=fake_get):
            chosen = resolve_first_healthy(self.settings)
        self.assertEqual(chosen["llm_model"], "model-two")

    def test_all_unhealthy_returns_none(self):
        with mock.patch("llm_auto.requests.get", side_effect=requests.ConnectionError("down")):
            self.assertIsNone(resolve_first_healthy(self.settings))

    def test_skips_incomplete_providers(self):
        self.settings["auto_providers"].insert(0, {"llm_base_url": "", "llm_model": "nope"})
        with mock.patch("llm_auto.requests.get", return_value=_http_response(200, TENSORFOLD_OK)):
            chosen = resolve_first_healthy(self.settings)
        self.assertEqual(chosen["llm_model"], "model-one")

    def test_unverified_provider_is_still_routable(self):
        self.settings["auto_providers"][0]["health_check_url"] = ""
        with mock.patch("llm_auto.requests.get", side_effect=AssertionError("blank health URL should not be fetched")):
            chosen = resolve_first_healthy(self.settings)
        self.assertEqual(chosen["llm_model"], "model-one")
        self.assertEqual(chosen["llm_base_url"], "http://one.example/v1")

    def test_falls_back_to_unverified_when_first_is_unhealthy(self):
        self.settings["auto_providers"][1]["health_check_url"] = ""

        def fake_get(url, timeout=None):
            if "one.example" in url:
                return _http_response(503, {"status": "error"})
            raise AssertionError("unverified fallback should not be fetched")

        with mock.patch("llm_auto.requests.get", side_effect=fake_get):
            chosen = resolve_first_healthy(self.settings)
        self.assertEqual(chosen["llm_model"], "model-two")
        self.assertEqual(chosen["max_context"], 16000)


class AutoTickRoutingTests(unittest.TestCase):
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
                },
                {
                    "llm_base_url": "http://two.example/v1",
                    "llm_model": "model-two",
                    "health_check_url": "http://two.example/health",
                },
            ],
        }
        self.store = MindStore(self.tmp.name, "ada")
        self.store.set_config("llm_mode", "auto")
        self.rt = MindRuntime(self.store, "You are a mind.", lambda: self.settings)

    def test_tick_uses_first_healthy_provider(self):
        seen = {}

        def fake_get(url, timeout=None):
            if "one.example" in url:
                return _http_response(503, {})
            return _http_response(200, TENSORFOLD_OK)

        def fake_think(store, *args, **kwargs):
            seen.update(kwargs)
            return "turns=1 reply=no"

        with mock.patch("llm_auto.requests.get", side_effect=fake_get):
            with mock.patch("minds.run_think_loop", side_effect=fake_think):
                status, again = self.rt.run_tick()
        self.assertEqual(seen["llm"]["llm_model"], "model-two")
        self.assertTrue(callable(seen["llm_resolver"]))
        self.assertNotIn("llm_failed", status)
        self.assertFalse(again)

    def test_tick_fails_cleanly_when_all_unhealthy(self):
        self.store.add_message("human", "hello")
        with mock.patch("llm_auto.requests.get", side_effect=requests.ConnectionError("down")):
            with mock.patch("minds.run_think_loop") as think:
                status, again = self.rt.run_tick()
        think.assert_not_called()
        self.assertIn("llm_failed", status)
        self.assertIn("no healthy auto provider", status)
        self.assertEqual(self.store.get_state("last_seen_message_id") or 0, 0)
        self.assertFalse(again)

    def test_llm_ready_does_not_health_check(self):
        with mock.patch("llm_auto.requests.get", side_effect=AssertionError("health check during ready")):
            self.assertTrue(self.rt.llm_ready())
            snap = self.rt.snapshot()
        self.assertTrue(snap["llm_ready"])
        self.assertEqual(snap["config"]["effective_llm"]["llm_model"], "model-one")
        self.assertEqual(snap["config"]["effective_llm"]["provider_count"], 2)


class SettingsMigrationApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._sandbox = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"

    def tearDown(self):
        if self._sandbox is None:
            os.environ.pop("MARMOT_SANDBOX", None)
        else:
            os.environ["MARMOT_SANDBOX"] = self._sandbox
        self.tmp.cleanup()

    def _write_settings(self, data):
        path = os.path.join(self.tmp.name, "settings.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
            f.write("\n")

    def _client(self):
        _flask, client, owned = make_authed_app(self.tmp.name)
        if owned is not None:
            self.addCleanup(owned.cleanup)
        return client

    def test_legacy_settings_migrate_to_one_provider(self):
        self._write_settings({
            "display_name": "Andrew",
            "llm_base_url": "10.11.0.12:8888/v1",
            "llm_model": "Muse-Glimmer-1.5",
            "max_context": 32000,
        })
        client = self._client()
        body = client.get("/api/settings").get_json()
        self.assertEqual(body["auto_llm_mode"], "first_healthy")
        self.assertEqual(len(body["auto_providers"]), 1)
        self.assertEqual(body["auto_providers"][0]["llm_base_url"], "http://10.11.0.12:8888/v1")
        self.assertEqual(body["auto_providers"][0]["llm_model"], "Muse-Glimmer-1.5")
        self.assertEqual(body["auto_providers"][0]["max_context"], 32000)
        self.assertTrue(body["auto_providers"][0]["enabled"])
        self.assertEqual(body["llm_model"], "Muse-Glimmer-1.5")
        with open(os.path.join(self.tmp.name, "settings.json"), encoding="utf-8") as f:
            saved = json.load(f)
        self.assertIn("auto_providers", saved)
        self.assertEqual(saved["auto_llm_mode"], "first_healthy")

    def test_post_providers_normalizes_and_validates(self):
        client = self._client()
        saved = client.post("/api/settings", json={
            "auto_llm_mode": "first_healthy",
            "auto_providers": [
                {
                    "llm_base_url": "10.11.0.12:8888/v1",
                    "llm_model": "Muse-Glimmer-1.5",
                    "max_context": "32000",
                    "health_check_url": "10.11.0.12:8888/health",
                },
                {
                    "llm_base_url": "http://backup.example/v1",
                    "llm_model": "backup",
                    "max_context": "",
                },
            ],
        })
        self.assertEqual(saved.status_code, 200, saved.get_data(as_text=True))
        settings = saved.get_json()["settings"]
        self.assertEqual(settings["auto_providers"][0]["llm_base_url"], "http://10.11.0.12:8888/v1")
        self.assertEqual(settings["auto_providers"][0]["health_check_url"], "http://10.11.0.12:8888/health")
        self.assertEqual(settings["auto_providers"][0]["max_context"], 32000)
        self.assertTrue(settings["auto_providers"][0]["enabled"])
        self.assertTrue(settings["auto_providers"][1]["enabled"])
        self.assertIsNone(settings["auto_providers"][1]["max_context"])
        bad_mode = client.post("/api/settings", json={"auto_llm_mode": "random"})
        self.assertEqual(bad_mode.status_code, 400)
        bad_list = client.post("/api/settings", json={"auto_providers": {"no": "list"}})
        self.assertEqual(bad_list.status_code, 400)
        bad_ctx = client.post("/api/settings", json={
            "auto_providers": [{"llm_base_url": "http://x/v1", "llm_model": "m", "max_context": "nope"}],
        })
        self.assertEqual(bad_ctx.status_code, 400)

    def test_legacy_post_still_updates_first_provider(self):
        client = self._client()
        saved = client.post("/api/settings", json={
            "llm_base_url": "http://127.0.0.1:8000/v1",
            "llm_model": "demo",
            "max_context": 16000,
        })
        self.assertEqual(saved.status_code, 200)
        settings = saved.get_json()["settings"]
        self.assertEqual(settings["llm_model"], "demo")
        self.assertEqual(settings["auto_providers"][0]["llm_model"], "demo")
        again = client.post("/api/settings", json={"llm_model": "demo-2"})
        self.assertEqual(again.get_json()["settings"]["auto_providers"][0]["llm_model"], "demo-2")
        self.assertEqual(again.get_json()["settings"]["auto_providers"][0]["llm_base_url"], "http://127.0.0.1:8000/v1")

    def test_health_endpoint_reports_states(self):
        client = self._client()
        client.post("/api/settings", json={
            "auto_providers": [
                {
                    "llm_base_url": "http://one.example/v1",
                    "llm_model": "one",
                    "health_check_url": "http://one.example/health",
                },
                {
                    "llm_base_url": "http://two.example/v1",
                    "llm_model": "two",
                },
            ],
        })

        def fake_get(url, timeout=None):
            return _http_response(200, {"status": "ok", "warming": True})

        with mock.patch("llm_auto.requests.get", side_effect=fake_get):
            body = client.get("/api/settings/providers/health").get_json()
        self.assertEqual(body["providers"][0]["state"], "warming")
        self.assertEqual(body["providers"][1]["state"], "unverified")
        self.assertTrue(body["providers"][1]["healthy"])
        self.assertEqual(body["providers"][1]["detail"], "no health check URL")

    def test_migrate_helper_and_provider_list(self):
        data, changed = migrate_settings({
            "llm_base_url": "http://auto.example/v1",
            "llm_model": "auto-model",
        })
        self.assertTrue(changed)
        self.assertEqual(providers_from_settings(data)[0]["llm_model"], "auto-model")
        listed = providers_from_settings({
            "auto_providers": [{"llm_base_url": "http://a/v1", "llm_model": "a"}],
            "llm_model": "ignored",
        })
        self.assertEqual(listed[0]["llm_model"], "a")
        self.assertTrue(listed[0]["enabled"])


class ProviderEnabledTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._sandbox = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.settings = {
            "auto_llm_mode": "first_healthy",
            "auto_providers": [
                {
                    "llm_base_url": "http://one.example/v1",
                    "llm_model": "model-one",
                    "max_context": 8000,
                    "health_check_url": "http://one.example/health",
                },
                {
                    "llm_base_url": "http://two.example/v1",
                    "llm_model": "model-two",
                    "max_context": 16000,
                    "health_check_url": "http://two.example/health",
                },
            ],
        }

    def tearDown(self):
        if self._sandbox is None:
            os.environ.pop("MARMOT_SANDBOX", None)
        else:
            os.environ["MARMOT_SANDBOX"] = self._sandbox
        self.tmp.cleanup()

    def _write_settings(self, data):
        path = os.path.join(self.tmp.name, "settings.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
            f.write("\n")

    def _client(self):
        _flask, client, owned = make_authed_app(self.tmp.name)
        if owned is not None:
            self.addCleanup(owned.cleanup)
        return client

    def test_omitted_enabled_defaults_true(self):
        provider = normalize_provider({
            "llm_base_url": "http://llm.example/v1",
            "llm_model": "demo",
        })
        self.assertTrue(provider["enabled"])
        listed = providers_from_settings({
            "auto_providers": [{"llm_base_url": "http://a/v1", "llm_model": "a"}],
        })
        self.assertTrue(listed[0]["enabled"])
        self.assertTrue(auto_llm_ready({
            "auto_providers": [{"llm_base_url": "http://a/v1", "llm_model": "a"}],
        }))

    def test_non_bool_enabled_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_provider({
                "llm_base_url": "http://llm.example/v1",
                "llm_model": "demo",
                "enabled": "no",
            })
        client = self._client()
        bad = client.post("/api/settings", json={
            "auto_providers": [{
                "llm_base_url": "http://llm.example/v1",
                "llm_model": "demo",
                "enabled": "no",
            }],
        })
        self.assertEqual(bad.status_code, 400)
        self.assertIn("enabled", bad.get_json()["error"])

    def test_disable_and_enable_via_api(self):
        client = self._client()
        saved = client.post("/api/settings", json={"auto_providers": self.settings["auto_providers"]})
        self.assertEqual(saved.status_code, 200, saved.get_data(as_text=True))
        providers = saved.get_json()["settings"]["auto_providers"]
        providers[0]["enabled"] = False
        disabled = client.post("/api/settings", json={"auto_providers": providers})
        self.assertEqual(disabled.status_code, 200, disabled.get_data(as_text=True))
        body = disabled.get_json()["settings"]
        self.assertFalse(body["auto_providers"][0]["enabled"])
        self.assertTrue(body["auto_providers"][1]["enabled"])
        self.assertEqual(body["auto_providers"][0]["llm_model"], "model-one")
        self.assertEqual(body["auto_providers"][0]["health_check_url"], "http://one.example/health")
        self.assertEqual(body["llm_model"], "model-two")
        self.assertEqual(body["llm_base_url"], "http://two.example/v1")
        providers = body["auto_providers"]
        providers[0]["enabled"] = True
        enabled = client.post("/api/settings", json={"auto_providers": providers})
        self.assertEqual(enabled.status_code, 200)
        again = enabled.get_json()["settings"]
        self.assertTrue(again["auto_providers"][0]["enabled"])
        self.assertEqual(again["llm_model"], "model-one")

    def test_resolve_skips_disabled_first_provider(self):
        self.settings["auto_providers"][0]["enabled"] = False

        def fake_get(url, timeout=None):
            if "one.example" in url:
                raise AssertionError("disabled provider should not be health-checked")
            return _http_response(200, TENSORFOLD_OK)

        with mock.patch("llm_auto.requests.get", side_effect=fake_get):
            chosen = resolve_first_healthy(self.settings)
        self.assertEqual(chosen["llm_model"], "model-two")
        self.assertEqual(chosen["llm_base_url"], "http://two.example/v1")
        self.assertEqual(chosen["max_context"], 16000)
        self.assertEqual(first_configured_provider(self.settings)["llm_model"], "model-two")
        self.assertEqual([p["llm_model"] for p in configured_providers(self.settings)], ["model-two"])

    def test_all_disabled_is_not_ready(self):
        self.settings["auto_providers"][0]["enabled"] = False
        self.settings["auto_providers"][1]["enabled"] = False
        with mock.patch("llm_auto.requests.get", side_effect=AssertionError("disabled providers should not be fetched")):
            self.assertIsNone(resolve_first_healthy(self.settings))
        self.assertFalse(auto_llm_ready(self.settings))
        self.assertEqual(configured_providers(self.settings), [])
        self.assertIsNone(first_configured_provider(self.settings))

    def test_disabled_health_skips_http(self):
        provider = {
            "llm_base_url": "http://one.example/v1",
            "llm_model": "model-one",
            "health_check_url": "http://one.example/health",
            "enabled": False,
        }
        with mock.patch("llm_auto.requests.get", side_effect=AssertionError("disabled provider should not be fetched")):
            result = check_provider_health(provider)
        self.assertFalse(result["healthy"])
        self.assertEqual(result["state"], "disabled")
        self.assertEqual(result["detail"], "disabled")
        self.assertFalse(result["enabled"])

    def test_health_endpoint_marks_disabled(self):
        client = self._client()
        providers = [dict(item) for item in self.settings["auto_providers"]]
        providers[0]["enabled"] = False
        client.post("/api/settings", json={"auto_providers": providers})

        def fake_get(url, timeout=None):
            if "one.example" in url:
                raise AssertionError("disabled provider should not be fetched")
            return _http_response(200, TENSORFOLD_OK)

        with mock.patch("llm_auto.requests.get", side_effect=fake_get):
            body = client.get("/api/settings/providers/health").get_json()
        self.assertEqual(body["providers"][0]["state"], "disabled")
        self.assertFalse(body["providers"][0]["healthy"])
        self.assertEqual(body["providers"][0]["detail"], "disabled")
        self.assertEqual(body["providers"][1]["state"], "healthy")

    def test_disabled_state_persists_across_reload(self):
        client = self._client()
        providers = [dict(item) for item in self.settings["auto_providers"]]
        providers[0]["enabled"] = False
        saved = client.post("/api/settings", json={"auto_providers": providers})
        self.assertEqual(saved.status_code, 200)
        with open(os.path.join(self.tmp.name, "settings.json"), encoding="utf-8") as f:
            stored = json.load(f)
        self.assertFalse(stored["auto_providers"][0]["enabled"])
        self.assertEqual(stored["llm_model"], "model-two")
        reloaded = self._client()
        body = reloaded.get("/api/settings").get_json()
        self.assertFalse(body["auto_providers"][0]["enabled"])
        self.assertTrue(body["auto_providers"][1]["enabled"])
        self.assertEqual(body["auto_providers"][0]["llm_base_url"], "http://one.example/v1")
        self.assertEqual(body["auto_providers"][0]["llm_model"], "model-one")
        self.assertEqual(body["llm_model"], "model-two")
        self.assertFalse(auto_llm_ready({
            "auto_providers": [
                {**providers[0], "enabled": False},
                {**providers[1], "enabled": False},
            ],
        }))

    def test_all_disabled_clears_legacy_primary_fields(self):
        data, _ = migrate_settings({
            "llm_base_url": "http://one.example/v1",
            "llm_model": "model-one",
            "max_context": 8000,
            "auto_providers": [
                {
                    "llm_base_url": "http://one.example/v1",
                    "llm_model": "model-one",
                    "max_context": 8000,
                    "enabled": False,
                },
            ],
        })
        self.assertNotIn("llm_base_url", data)
        self.assertNotIn("llm_model", data)
        self.assertNotIn("max_context", data)
        client = self._client()
        saved = client.post("/api/settings", json={
            "auto_providers": [{
                "llm_base_url": "http://one.example/v1",
                "llm_model": "model-one",
                "enabled": False,
            }],
        })
        self.assertEqual(saved.status_code, 200)
        body = saved.get_json()["settings"]
        self.assertEqual(body["llm_base_url"], "")
        self.assertEqual(body["llm_model"], "")
        self.assertIsNone(body["max_context"])
        self.assertFalse(body["auto_providers"][0]["enabled"])

    def test_tick_skips_disabled_provider(self):
        previous = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.addCleanup(lambda: os.environ.__setitem__("MARMOT_SANDBOX", previous) if previous is not None else os.environ.pop("MARMOT_SANDBOX", None))
        self.settings["auto_providers"][0]["enabled"] = False
        store = MindStore(self.tmp.name, "ada")
        store.set_config("llm_mode", "auto")
        rt = MindRuntime(store, "You are a mind.", lambda: self.settings)
        seen = {}

        def fake_get(url, timeout=None):
            if "one.example" in url:
                raise AssertionError("disabled provider should not be health-checked")
            return _http_response(200, TENSORFOLD_OK)

        def fake_think(store, *args, **kwargs):
            seen.update(kwargs)
            return "turns=1 reply=no"

        with mock.patch("llm_auto.requests.get", side_effect=fake_get):
            with mock.patch("minds.run_think_loop", side_effect=fake_think):
                status, again = rt.run_tick()
        self.assertEqual(seen["llm"]["llm_model"], "model-two")
        self.assertNotIn("llm_failed", status)
        self.assertFalse(again)
        self.assertTrue(rt.llm_ready())
        self.assertEqual(rt.snapshot()["config"]["effective_llm"]["llm_model"], "model-two")
        self.assertEqual(rt.snapshot()["config"]["effective_llm"]["provider_count"], 1)
