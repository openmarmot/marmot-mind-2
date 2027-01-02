"""Per-mind automatic wake setting."""

import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import agent
from auth_support import make_authed_app
from clock import after_seconds_iso, seconds_until
from minds import MindManager, MindRuntime, _seconds_until_wake
from storage import MindStore, auto_wake_enabled


def _skip_startup_settle():
    orig_wait = threading.Event.wait

    def fast_wait(self_ev, timeout=None):
        if timeout == 2:
            return self_ev.is_set()
        return orig_wait(self_ev, timeout=timeout)

    return mock.patch.object(threading.Event, "wait", fast_wait)


def _ok_reply():
    resp = mock.MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}]
    }
    resp.text = ""
    return resp


class AutoWakeDefaultTests(unittest.TestCase):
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

    def test_existing_mind_without_the_key_defaults_on(self):
        store = MindStore(self.tmp.name, "ada")
        self.assertIsNone(store.get_config("auto_wake"))
        self.assertTrue(auto_wake_enabled(store))
        self.assertEqual(_seconds_until_wake(store), 300.0)
        rt = MindRuntime(store, "You are a mind.", lambda: {})
        self.assertTrue(rt.snapshot()["config"]["auto_wake"])

    def test_new_mind_starts_with_auto_wake_on(self):
        manager = MindManager(self.tmp.name, "You are a mind.", lambda: {})
        rt = manager.create("bea")
        self.assertTrue(rt.store.get_config("auto_wake"))
        self.assertTrue(rt.snapshot()["config"]["auto_wake"])

    def test_setting_persists_across_reopen(self):
        store = MindStore(self.tmp.name, "ada")
        store.set_config("auto_wake", False)
        again = MindStore(self.tmp.name, "ada")
        self.assertFalse(auto_wake_enabled(again))
        self.assertIsNone(_seconds_until_wake(again))


class AutoWakePlanTests(unittest.TestCase):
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
        self.store.set_config("auto_wake", False)
        self.store.set_state("last_seen_message_id", 0)

    def test_successful_tick_without_a_plan_does_not_schedule_a_wake(self):
        with mock.patch("agent.requests.post", return_value=_ok_reply()):
            agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertIsNone(self.store.get_state("next_wake_after"))
        self.assertIsNone(_seconds_until_wake(self.store))

    def test_scheduled_wake_still_fires_when_auto_wake_is_off(self):
        when = after_seconds_iso(120)
        self.store.set_state("next_wake_after", when)
        self.store.set_state("next_wake_reason", "check the oven")
        sleep_for = _seconds_until_wake(self.store)
        self.assertIsNotNone(sleep_for)
        self.assertGreater(sleep_for, 100)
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

    def test_failed_tick_still_falls_back_when_auto_wake_is_off(self):
        with mock.patch("agent.requests.post", side_effect=RuntimeError("down")):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertIn("llm_failed", status)
        self.assertTrue(self.store.get_state("next_wake_after"))
        self.assertEqual(self.store.get_state("next_wake_reason"), "retry after failed call")
        sleep_for = _seconds_until_wake(self.store)
        self.assertIsNotNone(sleep_for)
        self.assertGreater(sleep_for, 0)

    def test_failed_calls_back_off_and_reset_when_auto_wake_is_off(self):
        expected = [30, 60, 120, 240, 480, 600, 600]
        for want in expected:
            with mock.patch("agent.requests.post", side_effect=RuntimeError("down")):
                status = agent.run_think_loop(
                    self.store,
                    "You are a mind.",
                    human_name="Andrew",
                    session_seconds=10,
                    total_uptime=10,
                )
            self.assertIn("llm_failed", status)
            self.assertEqual(self.store.get_state("provider_backoff_seconds"), float(want))
            self.assertEqual(self.store.get_state("next_wake_reason"), "retry after failed call")
            delay = seconds_until(self.store.get_state("next_wake_after"))
            self.assertGreater(delay, want - 2)
            self.assertLessEqual(delay, want + 1)

        with mock.patch("agent.requests.post", return_value=_ok_reply()):
            agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertIsNone(self.store.get_state("provider_backoff_seconds"))
        self.assertIsNone(self.store.get_state("next_wake_after"))

        with mock.patch("agent.requests.post", side_effect=RuntimeError("down")):
            agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertEqual(self.store.get_state("provider_backoff_seconds"), 30.0)

    def test_prompt_and_status_do_not_mention_auto_wake(self):
        status = agent.build_status(
            self.store,
            session_seconds=10,
            total_uptime=10,
            earlier=False,
            unseen_omitted=0,
        )
        notes = agent.build_notes(self.store, human_name="Andrew")
        self.assertNotIn("auto_wake", status)
        self.assertNotIn("auto_wake", notes)
        self.assertNotIn("automatic wake", status.lower())
        prompt_path = os.path.join(os.path.dirname(agent.__file__), "prompts", "system_prompt.txt")
        with open(prompt_path, encoding="utf-8") as handle:
            prompt = handle.read()
        self.assertNotIn("auto_wake", prompt)
        self.assertNotIn("automatic wake", prompt.lower())


class AutoWakeLoopTests(unittest.TestCase):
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
        self.manager = MindManager(
            self.tmp.name,
            "You are a mind.",
            lambda: {"display_name": "Andrew"},
            shared_root=os.path.join(self.tmp.name, "shared", "transfers"),
        )
        self.ada = self.manager.create("ada")
        self.bea = self.manager.create("bea")
        for rt in (self.ada, self.bea):
            rt.store.set_config("llm_mode", "manual")
            rt.store.set_config("llm_base_url", "http://127.0.0.1:8000/v1")
            rt.store.set_config("llm_model", "test-model")
            rt.store.set_config("auto_wake", False)
            rt.store.set_state("last_seen_message_id", 0)
        self.ticks = []
        self.tick_started = threading.Event()

        def fake_think(store, *args, **kwargs):
            self.ticks.append((store.username, store.get_state("wake_reason")))
            self.tick_started.set()
            store.mark_mind_messages_read(
                [m["id"] for m in store.unread_incoming_mind_messages()]
            )
            store.set_state("last_seen_message_id", store.latest_message_id())
            return "turns=1 reply=no"

        think = mock.patch("minds.run_think_loop", side_effect=fake_think)
        think.start()
        self.addCleanup(think.stop)
        settle = _skip_startup_settle()
        settle.start()
        self.addCleanup(settle.stop)
        self.addCleanup(self._stop)

    def _stop(self):
        for rt in (self.ada, self.bea):
            try:
                rt.stop()
            except Exception:
                pass
            thread = rt.loop_thread
            if thread is not None:
                thread.join(timeout=3)

    def test_auto_wake_off_does_not_tick_without_a_message(self):
        self.bea.start()
        time.sleep(0.4)
        self.assertEqual([row for row in self.ticks if row[0] == "bea"], [])
        self.assertFalse(self.bea.thinking)

        self.bea.store.add_message("human", "please look")
        self.bea.on_human_message()
        self.assertTrue(self.tick_started.wait(timeout=3))
        self.assertEqual(self.ticks[-1], ("bea", "message from the human"))

    def test_mind_mail_wakes_when_auto_wake_is_off_and_no_wake_is_set(self):
        self.ada.store.set_config("auto_wake", True)
        self.bea.start()
        time.sleep(0.4)
        self.assertEqual([row for row in self.ticks if row[0] == "bea"], [])
        result = self.manager.send_mind_message("ada", "bea", "please look", wake=True)
        self.assertTrue(result["woke"], result)
        self.assertEqual(result["wake_detail"], "woke early")
        self.assertTrue(self.tick_started.wait(timeout=3))
        self.assertEqual(self.ticks[-1][0], "bea")
        self.assertEqual(self.ticks[-1][1], "message from mind ada")

    def test_scheduled_wake_still_starts_the_loop_tick(self):
        self.bea.store.set_state("next_wake_after", after_seconds_iso(-1))
        self.bea.store.set_state("next_wake_reason", "check later")
        self.bea.start()
        self.assertTrue(self.tick_started.wait(timeout=3))
        self.assertEqual(self.ticks[-1], ("bea", "scheduled: check later"))


class AutoWakeApiTests(unittest.TestCase):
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

    def test_api_reads_and_writes_auto_wake(self):
        created = self.client.post("/api/minds", json={"username": "Ada"})
        self.assertEqual(created.status_code, 201, created.get_data(as_text=True))
        self.assertTrue(created.get_json()["mind"]["config"]["auto_wake"])
        off = self.client.post("/api/minds/Ada/config", json={"auto_wake": False})
        self.assertEqual(off.status_code, 200)
        self.assertFalse(off.get_json()["mind"]["config"]["auto_wake"])
        got = self.client.get("/api/minds/Ada").get_json()
        self.assertFalse(got["config"]["auto_wake"])
        bad = self.client.post("/api/minds/Ada/config", json={"auto_wake": "no"})
        self.assertEqual(bad.status_code, 400)
        on = self.client.post("/api/minds/Ada/config", json={"auto_wake": True})
        self.assertTrue(on.get_json()["mind"]["config"]["auto_wake"])


class AutoWakeToggleTests(unittest.TestCase):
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
        self.config = tempfile.TemporaryDirectory()
        self.addCleanup(self.config.cleanup)
        self.flask, self.client, _owned = make_authed_app(self.tmp.name, self.config.name)
        self.ticks = []

        def fake_think(store, *args, **kwargs):
            self.ticks.append(store.get_state("wake_reason"))
            store.set_state("last_seen_message_id", store.latest_message_id())
            return "turns=1 reply=no"

        think = mock.patch("minds.run_think_loop", side_effect=fake_think)
        think.start()
        self.addCleanup(think.stop)
        settle = _skip_startup_settle()
        settle.start()
        self.addCleanup(settle.stop)

    def _start_idle(self, auto_wake=None):
        created = self.client.post("/api/minds", json={"username": "Ada"})
        self.assertEqual(created.status_code, 201, created.get_data(as_text=True))
        store = MindStore(os.path.join(self.tmp.name, "minds"), "Ada")
        configured = self.client.post(
            "/api/minds/Ada/config",
            json={
                "llm_mode": "manual",
                "llm_base_url": "http://127.0.0.1:8000/v1",
                "llm_model": "test-model",
            },
        )
        self.assertEqual(configured.status_code, 200, configured.get_data(as_text=True))
        store.set_config("auto_wake", auto_wake)
        store.set_state("last_seen_message_id", 0)
        started = self.client.post("/api/minds/Ada/start")
        self.assertEqual(started.status_code, 200, started.get_data(as_text=True))
        self.addCleanup(lambda: self.client.post("/api/minds/Ada/stop"))
        rt = type("RuntimeView", (), {"store": store})()
        deadline = time.time() + 3
        while time.time() < deadline and not self.ticks:
            time.sleep(0.05)
        self.assertTrue(self.ticks)
        time.sleep(0.2)
        return rt

    def test_toggle_recomputes_sleep_without_ticking(self):
        rt = self._start_idle(auto_wake=True)
        before = len(self.ticks)
        off = self.client.post("/api/minds/Ada/config", json={"auto_wake": False})
        self.assertEqual(off.status_code, 200)
        time.sleep(0.3)
        self.assertEqual(len(self.ticks), before)
        self.assertIsNone(rt.store.get_state("next_wake_after"))
        self.assertIsNone(_seconds_until_wake(rt.store))

        on = self.client.post("/api/minds/Ada/config", json={"auto_wake": True})
        self.assertEqual(on.status_code, 200)
        time.sleep(0.3)
        self.assertEqual(len(self.ticks), before)
        delay = seconds_until(rt.store.get_state("next_wake_after"))
        self.assertIsNotNone(delay)
        self.assertGreater(delay, 280)
        self.assertLessEqual(delay, 301)

    def test_saving_auto_wake_on_when_missing_does_not_tick(self):
        rt = self._start_idle(auto_wake=None)
        self.assertIsNone(rt.store.get_config("auto_wake"))
        before = len(self.ticks)
        saved = self.client.post(
            "/api/minds/Ada/config",
            json={"auto_wake": True, "mind_messaging_scope": "all"},
        )
        self.assertEqual(saved.status_code, 200)
        time.sleep(0.3)
        self.assertEqual(len(self.ticks), before)
        self.assertIsNone(rt.store.get_config("auto_wake"))

    def test_toggle_keeps_an_explicit_plan(self):
        rt = self._start_idle(auto_wake=True)
        planned = after_seconds_iso(1800)
        agent.set_planned_wake(rt.store, planned, "check the oven")
        before = len(self.ticks)
        self.client.post("/api/minds/Ada/config", json={"auto_wake": False})
        time.sleep(0.3)
        self.assertEqual(len(self.ticks), before)
        self.assertEqual(rt.store.get_state("next_wake_after"), planned)
        self.assertEqual(rt.store.get_state("planned_wake_after"), planned)

    def test_toggle_during_failed_retry_does_not_tick(self):
        rt = self._start_idle(auto_wake=True)
        rt.store.add_message("human", "still there?")
        before = len(self.ticks)

        def fail_think(store, *args, **kwargs):
            self.ticks.append(store.get_state("wake_reason"))
            return "turns=1 reply=no llm_failed"

        with mock.patch("minds.run_think_loop", side_effect=fail_think):
            # Wake the sleeping mind with the unread message, then toggle
            # while the failed-message retry is waiting.
            self.client.post("/api/minds/Ada/config", json={"auto_wake": True})
            # The idle mind is asleep; a human message is what starts the tick.
            posted = self.client.post("/api/minds/Ada/messages", json={"text": "still there?"})
            self.assertIn(posted.status_code, (200, 201))
            deadline = time.time() + 3
            while time.time() < deadline and len(self.ticks) <= before:
                time.sleep(0.05)
            self.assertGreater(len(self.ticks), before)
            mid = len(self.ticks)
            toggled = self.client.post("/api/minds/Ada/config", json={"auto_wake": False})
            self.assertEqual(toggled.status_code, 200)
            time.sleep(0.3)
            self.assertEqual(len(self.ticks), mid)


class AutoWakeRealTickToggleTests(unittest.TestCase):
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
        self.config = tempfile.TemporaryDirectory()
        self.addCleanup(self.config.cleanup)
        self.flask, self.client, _owned = make_authed_app(self.tmp.name, self.config.name)
        settle = _skip_startup_settle()
        settle.start()
        self.addCleanup(settle.stop)
        post = mock.patch("agent.requests.post", return_value=_ok_reply())
        post.start()
        self.addCleanup(post.stop)

    def _start_real(self):
        created = self.client.post("/api/minds", json={"username": "Ada"})
        self.assertEqual(created.status_code, 201, created.get_data(as_text=True))
        configured = self.client.post(
            "/api/minds/Ada/config",
            json={
                "llm_mode": "manual",
                "llm_base_url": "http://127.0.0.1:8000/v1",
                "llm_model": "test-model",
                "auto_wake": True,
            },
        )
        self.assertEqual(configured.status_code, 200, configured.get_data(as_text=True))
        store = MindStore(os.path.join(self.tmp.name, "minds"), "Ada")
        store.set_state("last_seen_message_id", 0)
        started = self.client.post("/api/minds/Ada/start")
        self.assertEqual(started.status_code, 200, started.get_data(as_text=True))
        self.addCleanup(lambda: self.client.post("/api/minds/Ada/stop"))
        deadline = time.time() + 3
        while time.time() < deadline and not store.get_state("auto_wake_after"):
            time.sleep(0.05)
        self.assertTrue(store.get_state("auto_wake_after"))
        time.sleep(0.2)
        return store

    def test_turning_auto_wake_off_removes_the_wake_a_real_tick_created(self):
        store = self._start_real()
        self.assertIn(
            "model did not call plan_next_wake",
            store.get_state("auto_wake_reason") or "",
        )
        off = self.client.post("/api/minds/Ada/config", json={"auto_wake": False})
        self.assertEqual(off.status_code, 200)
        time.sleep(0.3)
        self.assertIsNone(store.get_state("auto_wake_after"))
        self.assertIsNone(store.get_state("next_wake_after"))
        self.assertIsNone(_seconds_until_wake(store))

    def test_sleeping_loop_wait_changes_after_auto_wake_toggle(self):
        store = self._start_real()
        waits = []
        orig_wait = threading.Event.wait

        def record_wait(ev, timeout=None):
            waits.append(timeout)
            return orig_wait(ev, timeout=timeout)

        with mock.patch.object(threading.Event, "wait", record_wait):
            off = self.client.post("/api/minds/Ada/config", json={"auto_wake": False})
            self.assertEqual(off.status_code, 200)
            deadline = time.time() + 2
            while time.time() < deadline and None not in waits:
                time.sleep(0.05)
        self.assertIn(None, waits)
        self.assertIsNone(store.get_state("auto_wake_after"))
        self.assertIsNone(_seconds_until_wake(store))
        loops = store.get_state("loops") or 0
        time.sleep(0.3)
        self.assertEqual(store.get_state("loops") or 0, loops)
