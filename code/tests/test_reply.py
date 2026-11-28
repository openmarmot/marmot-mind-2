import tempfile
import unittest

from agent import build_notes, build_status, final_reply_text
from context_budget import reply_budget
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
        self.assertIn("Previous loop:", status)
        self.assertIn("Earlier messages exist", status)
