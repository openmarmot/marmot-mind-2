import os
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from clock import after_seconds_iso
from minds import MindRuntime
from storage import MindStore


def _skip_startup_settle():
    """Skip the 2s loop-start settle without changing later waits."""
    orig_wait = threading.Event.wait

    def fast_wait(self_ev, timeout=None):
        if timeout == 2:
            return self_ev.is_set()
        return orig_wait(self_ev, timeout=timeout)

    return mock.patch.object(threading.Event, "wait", fast_wait)


class LoopStartupScheduleTests(unittest.TestCase):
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
        self.store.set_state("last_seen_message_id", 0)
        self.rt = MindRuntime(self.store, "You are a mind.", lambda: {"display_name": "Andrew"})
        self.ticks = []
        self.tick_started = threading.Event()

        def fake_think(store, *args, **kwargs):
            self.ticks.append(store.get_state("wake_reason"))
            self.tick_started.set()
            store.set_state("next_wake_after", after_seconds_iso(3600))
            store.set_state("next_wake_reason", "later")
            return "turns=1 reply=no"

        self._think_patch = mock.patch("minds.run_think_loop", side_effect=fake_think)
        self._think_patch.start()
        self.addCleanup(self._think_patch.stop)
        settle = _skip_startup_settle()
        settle.start()
        self.addCleanup(settle.stop)
        self.addCleanup(self._stop_loop)

    def _stop_loop(self):
        try:
            self.rt.stop()
        except Exception:
            pass
        thread = self.rt.loop_thread
        if thread is not None:
            thread.join(timeout=3)

    def test_future_wake_does_not_tick_until_human_message(self):
        self.store.set_state("next_wake_after", after_seconds_iso(3600))
        self.store.set_state("next_wake_reason", "check later")
        self.rt.start()
        time.sleep(0.4)
        self.assertEqual(self.ticks, [])
        self.assertFalse(self.rt.thinking)

        self.store.add_message("human", "are you there?")
        self.rt.on_human_message()
        self.assertTrue(self.tick_started.wait(timeout=3))
        self.assertEqual(self.ticks, ["message from the human"])

    def test_future_wake_with_unread_human_ticks_immediately(self):
        self.store.set_state("next_wake_after", after_seconds_iso(3600))
        self.store.set_state("next_wake_reason", "check later")
        self.store.add_message("human", "hello after restart")
        self.rt.start()
        self.assertTrue(self.tick_started.wait(timeout=3))
        self.assertEqual(self.ticks, ["message from the human"])

    def test_overdue_wake_ticks_immediately_with_scheduled_reason(self):
        past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
        self.store.set_state("next_wake_after", past)
        self.store.set_state("next_wake_reason", "check the oven")
        self.rt.start()
        self.assertTrue(self.tick_started.wait(timeout=3))
        self.assertEqual(self.ticks, ["scheduled: check the oven"])

    def test_new_mind_without_next_wake_ticks_immediately(self):
        self.assertIsNone(self.store.get_state("next_wake_after"))
        self.rt.start()
        self.assertTrue(self.tick_started.wait(timeout=3))
        self.assertEqual(self.ticks, ["loop start"])

    def test_unparseable_next_wake_ticks_immediately_as_loop_start(self):
        self.store.set_state("next_wake_after", "not-a-timestamp")
        self.rt.start()
        self.assertTrue(self.tick_started.wait(timeout=3))
        self.assertEqual(self.ticks, ["loop start"])

    def test_startup_sleep_honors_wake_already_set(self):
        """A wake signaled before the scheduled sleep must not be cleared away."""
        self.store.set_state("next_wake_after", after_seconds_iso(3600))
        self.store.set_state("next_wake_reason", "check later")
        stop_event = threading.Event()
        wake_event = threading.Event()
        wake_event.set()
        self.store.set_state("wake_reason", "message from the human")
        done = threading.Event()
        result = []

        def run():
            result.append(self.rt._prepare_startup_wake(stop_event, wake_event))
            done.set()

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        self.assertTrue(done.wait(timeout=1))
        worker.join(timeout=1)
        self.assertEqual(result, [True])
        self.assertEqual(self.store.get_state("wake_reason"), "message from the human")
        self.assertFalse(wake_event.is_set())


class LoopStartupSettleTests(unittest.TestCase):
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
        self.store.set_state("last_seen_message_id", 0)
        self.rt = MindRuntime(self.store, "You are a mind.", lambda: {"display_name": "Andrew"})
        self.ticks = []
        self.tick_started = threading.Event()

        def fake_think(store, *args, **kwargs):
            self.ticks.append(store.get_state("wake_reason"))
            self.tick_started.set()
            store.set_state("next_wake_after", after_seconds_iso(3600))
            store.set_state("next_wake_reason", "later")
            return "turns=1 reply=no"

        think = mock.patch("minds.run_think_loop", side_effect=fake_think)
        think.start()
        self.addCleanup(think.stop)
        self.addCleanup(self._stop_loop)

    def _stop_loop(self):
        try:
            self.rt.stop()
        except Exception:
            pass
        thread = self.rt.loop_thread
        if thread is not None:
            thread.join(timeout=3)

    def test_human_message_during_startup_settle_is_not_lost(self):
        self.store.set_state("next_wake_after", after_seconds_iso(3600))
        self.store.set_state("next_wake_reason", "check later")
        self.rt.start()
        time.sleep(0.2)
        self.assertEqual(self.ticks, [])
        self.store.add_message("human", "woke during settle")
        self.rt.on_human_message()
        self.assertTrue(self.rt.loop_wake.is_set())
        self.assertTrue(self.tick_started.wait(timeout=4))
        self.assertEqual(self.ticks, ["message from the human"])


if __name__ == "__main__":
    unittest.main()
