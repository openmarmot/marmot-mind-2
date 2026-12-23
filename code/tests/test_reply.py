import tempfile
import unittest
from datetime import timedelta
from unittest import mock

import agent
from agent import build_notes, build_status, final_reply_text
from clock import after_seconds_iso, format_local, utcnow
from context_budget import reply_budget
from personality import (
    anchor_reflection,
    reflection_due,
    remember_personality,
    wake_reason_is_reflection,
)
from storage import MindStore


class ReplyBudgetTests(unittest.TestCase):
    def test_a_near_full_window_does_not_claim_every_remaining_token(self):
        # Bob's failing call: a 260000 setting, a short local count, and a
        # server that rendered the same prompt as 29169 tokens.
        budget = reply_budget(260000, 26845)
        self.assertEqual(budget, 32768)
        self.assertLess(29169 + budget, 262144)

    def test_a_small_prompt_stops_at_the_reply_cap(self):
        self.assertEqual(reply_budget(260000, 500), 32768)

    def test_a_long_prompt_keeps_the_reply_inside_the_remaining_room(self):
        budget = reply_budget(260000, 250000)
        self.assertLess(budget, 32768)
        self.assertGreater(budget, 1)


class FinalReplyTests(unittest.TestCase):
    def test_new_text_is_posted(self):
        self.assertEqual(final_reply_text("Done.", "", False), "Done.")

    def test_repeat_of_the_tool_text_is_skipped(self):
        self.assertIsNone(final_reply_text("On it.", "On it.", False))

    def test_repeat_still_sends_files(self):
        self.assertEqual(final_reply_text("On it.", "On it.", True), "")

    def test_empty_with_files_posts_attachments_only(self):
        self.assertEqual(final_reply_text("", "On it.", True), "")

    def test_silence_posts_nothing(self):
        self.assertIsNone(final_reply_text("", "", False))
        self.assertIsNone(final_reply_text("  ", "  ", False))


class NotesSplitTests(unittest.TestCase):
    def test_clock_and_previous_loop_are_not_in_the_standing_notes(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = MindStore(tmp.name, "ada")
        store.set_state("goals", "Hold the port.")
        store.set_state("wake_reason", "message from the human")
        store.set_state("last_loop_at", "2026-11-28T20:00:00+00:00")
        store.set_state("last_loop_status", "turns=2 reply=yes")
        notes = build_notes(store, human_name="Andrew")
        status = build_status(
            store,
            session_seconds=3700,
            total_uptime=90000,
            earlier=True,
            unseen_omitted=0,
        )
        self.assertIn("Hold the port.", notes)
        self.assertNotIn("Current time:", notes)
        self.assertNotIn("Previous loop:", notes)
        self.assertNotIn("Uptime:", notes)
        self.assertTrue(status.startswith("Current time:"))
        self.assertIn("Uptime:", status)
        self.assertIn("Why this loop started: message from the human", status)
        self.assertNotIn("Previously planned wake:", status)
        self.assertIn("Previous loop:", status)
        self.assertIn("Earlier messages exist", status)
        self.assertIn("Human messages that scrolled out are in the notes", status)
        self.assertNotIn("Reflection:", status)

    def test_a_scrolled_out_human_line_and_a_memory_page_stay_in_the_notes(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = MindStore(tmp.name, "ada")
        opening = store.add_message("human", "Bearer token: acs_keepme and http://10.11.0.10:8787")
        store.add_message("mind", "posted a status and forgot")
        store.write_topic("Credentials", "Bearer token: acs_keepme\nAPI http://10.11.0.10:8787")
        notes = build_notes(store, human_name="Andrew", kept_ids=set())
        self.assertIn("acs_keepme", notes)
        self.assertIn("10.11.0.10:8787", notes)
        self.assertIn("no longer in the chat", notes)
        still_visible = build_notes(store, human_name="Andrew", kept_ids={opening["id"]})
        self.assertNotIn("no longer in the chat", still_visible)
        self.assertIn("acs_keepme", still_visible)

    def test_reflection_is_a_status_line_and_leaves_an_old_note_alone(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = MindStore(tmp.name, "bob")
        store.set_state("personality", "I sit tight and I do not churn.")
        store.set_state("goals", "Hold Earth.")
        status = build_status(
            store,
            session_seconds=10,
            total_uptime=10,
            earlier=False,
            unseen_omitted=0,
            reflect=True,
        )
        self.assertIn("Reflection:", status)
        self.assertIn("If it is still right, leave it.", status)
        self.assertIn("no recorded edit time", status)
        self.assertIn("Do not mention it in the chat.", status)
        self.assertIn("Do not change your next wake because of this.", status)
        self.assertEqual(store.get_state("personality"), "I sit tight and I do not churn.")
        self.assertEqual(store.get_state("goals"), "Hold Earth.")
        notes = build_notes(store, human_name="Andrew")
        self.assertIn("I sit tight and I do not churn.", notes)
        self.assertNotIn("Reflection:", notes)


class ReflectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MindStore(self.tmp.name, "bob")
        self.store.set_state("personality", "I sit tight.")
        self.store.set_state("goals", "Hold Earth.")

    def test_the_first_loop_starts_the_wait_and_keeps_the_note(self):
        now = utcnow()
        anchor_reflection(self.store, now)
        self.assertFalse(reflection_due(self.store.get_state("last_reflection_at"), now))
        self.assertEqual(self.store.get_state("personality"), "I sit tight.")
        self.assertEqual(self.store.get_state("goals"), "Hold Earth.")
        anchor_reflection(self.store, now + timedelta(hours=1))
        self.assertEqual(self.store.get_state("last_reflection_at"), now.isoformat())

    def test_a_day_later_the_ask_is_due(self):
        now = utcnow()
        anchor_reflection(self.store, now)
        self.assertFalse(reflection_due(self.store.get_state("last_reflection_at"), now + timedelta(hours=23)))
        self.assertTrue(reflection_due(self.store.get_state("last_reflection_at"), now + timedelta(hours=24)))

    def test_replacing_the_note_keeps_the_previous_text(self):
        remember_personality(self.store, "I verify, then I sit tight.")
        self.assertEqual(self.store.get_state("personality"), "I verify, then I sit tight.")
        history = self.store.get_state("personality_history")
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["text"], "I sit tight.")
        self.assertEqual(self.store.get_state("goals"), "Hold Earth.")

    def test_the_same_note_does_not_grow_history(self):
        remember_personality(self.store, "I sit tight.")
        self.assertIsNone(self.store.get_state("personality_history"))
        self.assertEqual(self.store.get_state("personality"), "I sit tight.")

    def test_an_empty_note_is_invited_to_stay_empty(self):
        self.store.set_state("personality", None)
        status = build_status(
            self.store,
            session_seconds=10,
            total_uptime=10,
            earlier=False,
            unseen_omitted=0,
            reflect=True,
        )
        self.assertIn("leave it empty", status)
        self.assertIn("Do not change your next wake because of this.", status)
        self.assertNotIn("no recorded edit time", status)

    def test_a_reflection_wake_is_not_a_work_wake(self):
        self.assertTrue(wake_reason_is_reflection("continue the reflection"))
        self.assertTrue(wake_reason_is_reflection("update the personality note"))
        self.assertTrue(wake_reason_is_reflection("reflect on my tendencies"))
        self.assertFalse(wake_reason_is_reflection("Check Luna's reply and the rare burn"))
        self.assertFalse(wake_reason_is_reflection("reflect on the rare burn rate"))
        self.assertFalse(wake_reason_is_reflection(""))


def _ok_reply():
    resp = mock.MagicMock()
    resp.status_code = 200
    resp.text = ""
    resp.json.return_value = {
        "choices": [{"message": {"role": "assistant", "content": ""}}],
    }
    return resp


class PreviouslyPlannedWakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MindStore(self.tmp.name, "ada")
        self.store.set_config("llm_base_url", "http://127.0.0.1:8000/v1")
        self.store.set_config("llm_model", "test-model")

    def _status(self):
        return build_status(
            self.store,
            session_seconds=10,
            total_uptime=10,
            earlier=False,
            unseen_omitted=0,
        )

    def test_status_names_a_still_future_planned_wake(self):
        when = after_seconds_iso(3600)
        self.store.set_state("wake_reason", "message from mind bea")
        self.store.set_state("next_wake_after", when)
        self.store.set_state("next_wake_reason", "check the oven")
        status = self._status()
        self.assertIn("Why this loop started: message from mind bea", status)
        self.assertIn("Previously planned wake: " + format_local(when), status)
        self.assertIn("(check the oven)", status)

    def test_status_omits_a_past_or_missing_planned_wake(self):
        self.store.set_state("wake_reason", "message from the human")
        self.assertNotIn("Previously planned wake:", self._status())
        past = (utcnow() - timedelta(minutes=5)).isoformat()
        self.store.set_state("next_wake_after", past)
        self.store.set_state("next_wake_reason", "already due")
        status = self._status()
        self.assertNotIn("Previously planned wake:", status)
        self.assertNotIn("already due", status)
        self.store.set_state("next_wake_after", "not-a-timestamp")
        self.assertNotIn("Previously planned wake:", self._status())

    def test_missing_plan_keeps_a_still_future_wake(self):
        when = after_seconds_iso(3600)
        self.store.set_state("next_wake_after", when)
        self.store.set_state("next_wake_reason", "check the oven")
        self.store.set_state("wake_reason", "message from the human")
        with mock.patch("agent.requests.post", return_value=_ok_reply()):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertIn("no_wake_plan", status)
        self.assertEqual(self.store.get_state("next_wake_after"), when)
        self.assertEqual(self.store.get_state("next_wake_reason"), "check the oven")

    def test_missing_plan_falls_back_when_the_wake_is_due_or_missing(self):
        past = (utcnow() - timedelta(seconds=5)).isoformat()
        self.store.set_state("next_wake_after", past)
        self.store.set_state("next_wake_reason", "check the oven")
        with mock.patch("agent.requests.post", return_value=_ok_reply()):
            agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertNotEqual(self.store.get_state("next_wake_after"), past)
        self.assertIn("fallback 300s", self.store.get_state("next_wake_reason") or "")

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
        self.assertTrue(self.store.get_state("next_wake_after"))
        self.assertIn("fallback 300s", self.store.get_state("next_wake_reason") or "")

    def test_failed_tick_keeps_a_future_wake_and_falls_back_when_due(self):
        when = after_seconds_iso(1800)
        self.store.set_state("next_wake_after", when)
        self.store.set_state("next_wake_reason", "later")
        self.store.add_message("human", "are you there?")
        with mock.patch("agent.requests.post", side_effect=RuntimeError("down")):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertIn("llm_failed", status)
        self.assertEqual(self.store.get_state("next_wake_after"), when)
        self.assertEqual(self.store.get_state("next_wake_reason"), "later")
        # minds.py still retries an unread human message in 30s after a failed tick.
        self.assertEqual(self.store.get_state("last_seen_message_id") or 0, 0)

        past = (utcnow() - timedelta(seconds=2)).isoformat()
        self.store.set_state("next_wake_after", past)
        self.store.set_state("next_wake_reason", "due")
        with mock.patch("agent.requests.post", side_effect=RuntimeError("down")):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertIn("llm_failed", status)
        self.assertNotEqual(self.store.get_state("next_wake_after"), past)
        self.assertIn("LLM call failed", self.store.get_state("next_wake_reason") or "")

    def test_ensure_wake_plan_preserves_or_falls_back_directly(self):
        when = after_seconds_iso(900)
        self.store.set_state("next_wake_after", when)
        self.store.set_state("next_wake_reason", "keep me")
        agent._ensure_wake_plan(self.store, planned=False, llm_ok=True)
        self.assertEqual(self.store.get_state("next_wake_after"), when)
        self.assertEqual(self.store.get_state("next_wake_reason"), "keep me")
        agent._ensure_wake_plan(self.store, planned=True, llm_ok=True)
        self.assertEqual(self.store.get_state("next_wake_after"), when)

        self.store.set_state("next_wake_after", "bogus")
        agent._ensure_wake_plan(self.store, planned=False, llm_ok=False)
        self.assertNotEqual(self.store.get_state("next_wake_after"), "bogus")
        self.assertIn("fallback 300s (LLM call failed)", self.store.get_state("next_wake_reason") or "")
