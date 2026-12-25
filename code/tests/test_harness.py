import io
import json
import os
import signal
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from unittest import mock
from zoneinfo import ZoneInfo

from PIL import Image

import agent
import clock
from context_budget import estimate_message, fit_messages
from minds import MindRuntime
from storage import MindStore
from tools import execute_tool
from tools.chat_history import execute_read_chat
from tools.context import ToolContext
from tools.look_at_image import _load_url
from tools.mind_tools import resolve_next_wake
from tools import run_terminal


def _fake_response(status_code=200, payload=None, text=""):
    resp = mock.MagicMock()
    resp.status_code = status_code
    resp.text = text or (json.dumps(payload) if payload is not None else "")
    resp.json.return_value = payload
    return resp


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


class AgentLoopRobustnessTests(unittest.TestCase):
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

    def test_exception_on_second_turn_marks_tick_failed_and_preserves_unseen(self):
        human = self.store.add_message("human", "attach report and summarize")
        old_reflection = "2020-01-01T00:00:00+00:00"
        self.store.set_state("last_reflection_at", old_reflection)
        img_path = os.path.join(self.store.tool_calls_dir, "chart.png")
        with open(img_path, "wb") as f:
            f.write(_png_bytes())

        turn1 = _fake_response(200, {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "attach_file",
                            "arguments": json.dumps({"source": "chart.png"}),
                        },
                    }],
                }
            }]
        })

        with mock.patch("agent.requests.post", side_effect=[turn1, RuntimeError("connection reset")]):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )

        self.assertIn("llm_failed", status)
        self.assertEqual(self.store.get_state("last_seen_message_id") or 0, 0)
        self.assertEqual(self.store.get_state("last_reflection_at"), old_reflection)
        # Only the human message should exist; no empty attachment-only reply posted.
        self.assertEqual(self.store.message_count(), 1)
        self.assertEqual(self.store.recent_messages(5)[0]["id"], human["id"])
        # The queued upload from turn 1 must be discarded, not leaked on disk.
        self.assertEqual(os.listdir(self.store.uploads_dir), [])

    def test_malformed_llm_responses_do_not_advance_last_seen(self):
        self.store.add_message("human", "are you there?")
        bad_payloads = [
            {"error": {"message": "overloaded"}},
            {"choices": []},
            {"choices": [None]},
            {"choices": [{"message": None}]},
            {"choices": [{"message": {}}]},
            {"choices": [{"message": {"role": "assistant", "tool_calls": "not-a-list"}}]},
            {"choices": [{"message": {"role": "assistant", "tool_calls": [{"id": "1", "function": None}]}}]},
            None,
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with mock.patch("agent.requests.post", return_value=_fake_response(200, payload)):
                    status = agent.run_think_loop(
                        self.store,
                        "You are a mind.",
                        human_name="Andrew",
                        session_seconds=10,
                        total_uptime=10,
                    )
                self.assertIn("llm_failed", status)
                self.assertEqual(self.store.get_state("last_seen_message_id") or 0, 0)

    def test_malformed_tool_args_and_tool_errors_do_not_wipe_state_or_crash(self):
        self.store.set_state("goals", "Hold Earth.")
        self.store.set_state("focus", "Watch orbit.")
        self.store.set_state("next_steps", "Keep watching.")
        self.store.add_message("human", "update your notes")

        captured_payloads = []
        turn1 = _fake_response(200, {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "tc_bad_json",
                            "type": "function",
                            "function": {
                                "name": "update_goals",
                                "arguments": '{"goals": "truncated',
                            },
                        },
                        {
                            "id": "tc_empty_steps",
                            "type": "function",
                            "function": {
                                "name": "write_next_steps",
                                "arguments": '{"steps": "   "}',
                            },
                        },
                        {
                            "id": "tc_bad_type",
                            "type": "function",
                            "function": {
                                "name": "set_focus",
                                "arguments": '{"text": 123}',
                            },
                        },
                        {
                            "id": "tc_bad_reason",
                            "type": "function",
                            "function": {
                                "name": "plan_next_wake",
                                "arguments": '{"delay_seconds": 60, "reason": 999}',
                            },
                        },
                    ],
                }
            }]
        })
        turn2 = _fake_response(200, {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Recovered cleanly.",
                }
            }]
        })

        responses = [turn1, turn2]

        def fake_post(url, json=None, timeout=None):
            captured_payloads.append(json)
            return responses.pop(0)

        with mock.patch("agent.requests.post", side_effect=fake_post):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )

        self.assertNotIn("llm_failed", status)
        self.assertEqual(self.store.get_state("goals"), "Hold Earth.")
        self.assertEqual(self.store.get_state("focus"), "Watch orbit.")
        self.assertEqual(self.store.get_state("next_steps"), "Keep watching.")
        # Every tool call got a matching tool result message in turn 2.
        tool_msgs = [m for m in captured_payloads[1]["messages"] if m.get("role") == "tool"]
        self.assertEqual(
            [m["tool_call_id"] for m in tool_msgs],
            ["tc_bad_json", "tc_empty_steps", "tc_bad_type", "tc_bad_reason"],
        )
        for m in tool_msgs:
            body = json.loads(m["content"])
            self.assertEqual(body["status"], "error")
        self.assertEqual(self.store.recent_messages(5)[-1]["text"], "Recovered cleanly.")

    def test_dict_tool_arguments_are_normalized_to_json_strings(self):
        self.store.add_message("human", "set focus")
        captured = []
        turn1 = _fake_response(200, {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "tc_dict",
                        "type": "function",
                        "function": {
                            "name": "set_focus",
                            "arguments": {"text": "Deep focus"},
                        },
                    }],
                }
            }]
        })
        turn2 = _fake_response(200, {
            "choices": [{"message": {"role": "assistant", "content": "Done."}}]
        })
        responses = [turn1, turn2]

        def fake_post(url, json=None, timeout=None):
            captured.append(json)
            return responses.pop(0)

        self.store.set_config("max_context", 16000)
        with mock.patch("agent.requests.post", side_effect=fake_post):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )

        self.assertNotIn("llm_failed", status)
        self.assertEqual(self.store.get_state("focus"), "Deep focus")
        asst_tc = [m for m in captured[1]["messages"] if m.get("tool_calls")][0]
        self.assertIsInstance(asst_tc["tool_calls"][0]["function"]["arguments"], str)

    def test_mid_loop_arrival_not_injected_on_turn_one_and_picked_up_after(self):
        # Scheduled wake with no human messages at snapshot time.
        self.store.add_message("mind", "earlier note")
        orig_snapshot = self.store.transcript_snapshot

        def snapshot_then_human(last_seen, limit=80):
            snap = orig_snapshot(last_seen, limit=limit)
            # Simulate human posting right after the snapshot, before turn 1 LLM call.
            self.store.add_message("human", "just arrived")
            return snap

        captured = []
        turn1 = _fake_response(200, {
            "choices": [{"message": {"role": "assistant", "content": ""}}]
        })

        def fake_post(url, json=None, timeout=None):
            captured.append(json)
            return turn1

        with mock.patch.object(self.store, "transcript_snapshot", side_effect=snapshot_then_human):
            with mock.patch("agent.requests.post", side_effect=fake_post):
                agent.run_think_loop(
                    self.store,
                    "You are a mind.",
                    human_name="Andrew",
                    session_seconds=10,
                    total_uptime=10,
                )

        # Turn 1 must not contradict the runtime wake line with an injected message,
        # and last_seen must stay behind the arriving human message so the next tick reads it.
        turn1_text = "\n".join(str(m.get("content", "")) for m in captured[0]["messages"])
        self.assertNotIn("just arrived", turn1_text)
        last_seen = int(self.store.get_state("last_seen_message_id") or 0)
        self.assertEqual(self.store.count_human_after(last_seen), 1)


class ContextBudgetTests(unittest.TestCase):
    def test_drops_oldest_chat_message_instead_of_pinning_it(self):
        messages = [
            {"role": "system", "content": "System rules."},
            {"role": "user", "content": "OLDEST_CHAT " + ("x" * 1800)},
            {"role": "assistant", "content": "OLD_REPLY " + ("y" * 1800)},
            {"role": "user", "content": "NEWEST_QUESTION"},
        ]
        fitted, _ = fit_messages(messages, max_context=1200)
        self.assertEqual(fitted[0]["role"], "system")
        self.assertEqual(fitted[0]["content"], "System rules.")
        self.assertEqual(fitted[-1]["content"], "NEWEST_QUESTION")
        # Oldest chat message should have been summarized rather than pinned verbatim.
        self.assertFalse(any("x" * 500 in str(m.get("content", "")) for m in fitted))

    def test_drops_an_old_tool_round_before_the_opening_message(self):
        assignment = "KEEP_THIS_ASSIGNMENT " + ("token " * 80)
        messages = [
            {"role": "system", "content": "System rules."},
            {"role": "user", "content": assignment},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run_terminal", "arguments": "{}"},
                }],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "Z" * 4000},
            {"role": "user", "content": "NEWEST_QUESTION"},
        ]
        # Big enough that the opening message and the newest line fit, and
        # small enough that the briefing does not, even after it is shortened.
        fitted, notes = fit_messages(messages, max_context=700)
        blob = "\n".join(str(m.get("content", "")) for m in fitted)
        self.assertIn("KEEP_THIS_ASSIGNMENT", blob)
        self.assertIn("token " * 40, blob)
        self.assertIn("NEWEST_QUESTION", blob)
        self.assertTrue(any("tool" in note for note in notes))

    def test_never_orphans_tool_message_even_with_missing_call_id(self):
        messages = [
            {"role": "system", "content": "System rules."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": None, "type": "function", "function": {"name": "run_terminal", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "", "content": "A" * 3000},
            {"role": "user", "content": "Latest question."},
        ]
        fitted, _ = fit_messages(messages, max_context=900)
        # No role=="tool" message may exist without a preceding assistant(tool_calls).
        for idx, msg in enumerate(fitted):
            if msg.get("role") == "tool":
                self.assertGreater(idx, 0)
                prev = fitted[idx - 1]
                self.assertTrue(
                    prev.get("role") == "tool"
                    or (prev.get("role") == "assistant" and prev.get("tool_calls"))
                )

    def test_strips_remaining_image_before_touching_system_prompt(self):
        system_text = "Important system instructions. " * 25
        messages = [
            {"role": "system", "content": system_text},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at these four pictures"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BBB"}},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,CCC"}},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,DDD"}},
                ],
            },
        ]
        fitted, notes = fit_messages(messages, max_context=2000)
        self.assertEqual(fitted[0]["content"], system_text)
        self.assertIn("cleared remaining images", notes)

    def test_estimate_message_handles_dict_arguments(self):
        msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "function": {"name": "set_focus", "arguments": {"text": "abc"}}}],
        }
        self.assertGreater(estimate_message(msg), 0)


class MindRuntimeConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MindStore(self.tmp.name, "ada")
        self.store.set_config("llm_base_url", "http://127.0.0.1:8000/v1")
        self.store.set_config("llm_model", "test-model")

    def test_stop_then_start_during_inflight_tick_keeps_restarted_loop_alive(self):
        rt = MindRuntime(self.store, "You are a mind.", lambda: {"display_name": "Andrew"})
        first_entered = threading.Event()
        release_first = threading.Event()
        second_ran = threading.Event()
        calls = 0

        def fake_think(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                first_entered.set()
                release_first.wait(timeout=5)
            else:
                second_ran.set()
            return "turns=1 reply=no"

        with mock.patch("minds.run_think_loop", side_effect=fake_think):
            # Trigger first tick directly inside loop thread by shortening initial wait via start + wake.
            orig_wait = threading.Event.wait

            def fast_wait(self_ev, timeout=None):
                if timeout == 2:
                    return self_ev.is_set()
                return orig_wait(self_ev, timeout=timeout)

            with mock.patch.object(threading.Event, "wait", fast_wait):
                rt.start()
                self.assertTrue(first_entered.wait(timeout=3))
                old_thread = rt.loop_thread

                # Stop while tick 1 is in flight, then immediately start again.
                rt.stop()
                rt.start()
                new_thread = rt.loop_thread
                self.assertIsNot(old_thread, new_thread)

                release_first.set()
                old_thread.join(timeout=3)
                self.assertFalse(old_thread.is_alive())
                self.assertTrue(second_ran.wait(timeout=3))
                self.assertTrue(rt.loop_running)
                self.assertTrue(new_thread.is_alive())

                rt.stop()
                new_thread.join(timeout=3)

    def test_concurrent_tick_once_keeps_thinking_flag_true(self):
        rt = MindRuntime(self.store, "You are a mind.", lambda: {"display_name": "Andrew"})
        t1_entered = threading.Event()
        t1_release = threading.Event()
        t2_entered = threading.Event()
        t2_release = threading.Event()
        observed_t2_thinking = []
        observed_reasons = []
        n = 0

        def fake_think(store, *args, **kwargs):
            nonlocal n
            n += 1
            observed_reasons.append(store.get_state("wake_reason"))
            if n == 1:
                t1_entered.set()
                t1_release.wait(timeout=5)
                # wake_reason must not have been overwritten while tick 1 is running
                observed_reasons.append(store.get_state("wake_reason"))
            else:
                observed_t2_thinking.append(rt.thinking)
                t2_entered.set()
                t2_release.wait(timeout=5)
            return "turns=1 reply=no"

        with mock.patch("minds.run_think_loop", side_effect=fake_think):
            th1 = threading.Thread(target=rt.run_tick, args=("scheduled",))
            th1.start()
            self.assertTrue(t1_entered.wait(timeout=3))

            th2 = threading.Thread(target=rt.tick_once)
            th2.start()
            time.sleep(0.05)

            t1_release.set()
            self.assertTrue(t2_entered.wait(timeout=3))
            self.assertTrue(rt.thinking)
            t2_release.set()

            th1.join(timeout=3)
            th2.join(timeout=3)

        self.assertEqual(observed_t2_thinking, [True])
        self.assertEqual(observed_reasons, ["scheduled", "scheduled", "manual tick"])
        self.assertFalse(rt.thinking)


class WakeAndClockEdgeTests(unittest.TestCase):
    def test_clamped_at_reports_actual_scheduled_time(self):
        now = datetime(2026, 10, 5, 17, 0, 0, tzinfo=timezone.utc)
        past = resolve_next_wake(at="2026-10-05T16:00:00+00:00", now=now)
        self.assertEqual(past["delay_seconds"], 20)
        self.assertEqual(past["at"], clock.format_local(past["next_wake_after"]))

        far = resolve_next_wake(at="2026-10-09T17:00:00+00:00", now=now)
        self.assertEqual(far["delay_seconds"], 24 * 3600)
        self.assertEqual(far["at"], clock.format_local(far["next_wake_after"]))

    def test_at_does_not_wake_early_from_subsecond_truncation(self):
        now = datetime(2026, 10, 5, 20, 55, 0, 800000, tzinfo=timezone.utc)
        res = resolve_next_wake(at="2026-10-05T21:00:00+00:00", now=now)
        self.assertEqual(res["delay_seconds"], 300)
        self.assertEqual(res["next_wake_after"], "2026-10-05T21:00:00+00:00")

    def test_non_string_at_and_weird_delay_seconds(self):
        self.assertIsNone(resolve_next_wake(at=2100))
        self.assertEqual(resolve_next_wake(delay_seconds="30.5")["delay_seconds"], 30)
        self.assertEqual(resolve_next_wake(delay_seconds=True)["delay_seconds"], 300)

    def test_seconds_until_across_dst_boundary_in_same_zone(self):
        tz = ZoneInfo("America/Denver")
        before = datetime(2026, 3, 8, 1, 30, 0, tzinfo=tz)
        after = datetime(2026, 3, 8, 3, 30, 0, tzinfo=tz)
        # Spring-forward skips 02:00..02:59, so elapsed real time is 3600s, not 7200s.
        self.assertEqual(clock.seconds_until(after, now=before), 3600.0)
        # Naive now is treated as UTC without raising TypeError.
        self.assertEqual(
            clock.seconds_until(
                datetime(2026, 10, 5, 18, 0, 0, tzinfo=timezone.utc),
                now=datetime(2026, 10, 5, 17, 59, 0),
            ),
            60.0,
        )

    def test_posix_colon_tz_env_is_recognized(self):
        with mock.patch.dict(os.environ, {"TZ": ":America/Denver"}):
            self.assertEqual(clock._resolve_zone_name(), "America/Denver")


class ToolSafetyAndPaginationTests(unittest.TestCase):
    def test_run_terminal_does_not_hang_on_stdin(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = ToolContext(tmp.name)
        t0 = time.monotonic()
        out = run_terminal.execute_run_terminal(ctx, "cat")
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 2.0)
        self.assertIn("Exit code: 0", out)

    def test_run_terminal_timeout_does_not_hang_on_detached_grandchild(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = ToolContext(tmp.name)
        pid_file = os.path.join(tmp.name, "grandchild.pid")
        script = os.path.join(tmp.name, "spawn.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(
                "import subprocess, sys, time\n"
                "p = subprocess.Popen(['sleep', '30'], start_new_session=True, stdout=sys.stdout, stderr=sys.stderr)\n"
                f"open({pid_file!r}, 'w').write(str(p.pid))\n"
                "time.sleep(30)\n"
            )
        t0 = time.monotonic()
        try:
            with (
                mock.patch.object(run_terminal, "_RUN_TERMINAL_TIMEOUT", 0.2),
                mock.patch.object(run_terminal, "_KILL_DRAIN_TIMEOUT", 0.2),
            ):
                out = run_terminal.execute_run_terminal(ctx, f"python3 {script}")
            elapsed = time.monotonic() - t0
            self.assertTrue(os.path.isfile(pid_file))
            self.assertIn("timed out", out)
            self.assertLess(elapsed, 3.0)
        finally:
            if os.path.isfile(pid_file):
                try:
                    with open(pid_file, encoding="utf-8") as f:
                        pid = int(f.read().strip())
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass

    def test_read_chat_shows_ids_for_pagination_and_handles_before_zero(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = MindStore(tmp.name, "ada")
        ids = [store.add_message("human", f"msg {i}")["id"] for i in range(1, 6)]
        ctx = ToolContext(tmp.name, store=store)
        ctx.human_name = "Andrew"

        page1 = execute_read_chat(ctx, limit=2)
        self.assertIn(f"#{ids[3]} ", page1)
        self.assertIn(f"#{ids[4]} ", page1)
        self.assertIn(f"#{ids[0]} ", page1)
        self.assertIn("Opening message", page1)

        page2 = execute_read_chat(ctx, before_id=ids[3], limit=2)
        self.assertIn(f"#{ids[1]} ", page2)
        self.assertIn(f"#{ids[2]} ", page2)
        self.assertNotIn("msg 4", page2)

        self.assertEqual(execute_read_chat(ctx, before_id=0), "(no messages)")
        self.assertEqual(store.messages_before(0), [])
        self.assertEqual(json.loads(execute_read_chat(ctx, before_id=True))["status"], "error")

    def test_look_at_image_closes_response_on_http_error(self):
        resp = mock.MagicMock()
        resp.status_code = 404
        with mock.patch("tools.look_at_image.requests.get", return_value=resp):
            with self.assertRaises(ValueError):
                _load_url("http://example.test/missing.png")
        resp.close.assert_called_once()

    def test_execute_tool_catches_unexpected_executor_errors(self):
        ctx = ToolContext("/tmp")
        out = execute_tool(ctx, {
            "id": "x",
            "function": {"name": "set_focus", "arguments": '{"text": 123}'},
        })
        self.assertEqual(json.loads(out)["status"], "error")


class AtemToolCallTests(unittest.TestCase):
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

    def test_extract_lifts_atem_blocks_and_doubled_names(self):
        command = "pwd; ls -la\necho \"hi\""
        content = (
            "Checking the workspace.\n\n"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"run_terminal.run_terminal\">\n"
            f"<atem:parameter name=\"command\">{command}</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>\n\n"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"read_chat.read_chat\">\n"
            "<atem:parameter name=\"limit\">20</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>"
        )
        msg, err = agent._extract_llm_message({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        self.assertIsNone(err)
        self.assertEqual(msg["content"], "Checking the workspace.")
        self.assertEqual(
            [tc["function"]["name"] for tc in msg["tool_calls"]],
            ["run_terminal", "read_chat"],
        )
        args = [json.loads(tc["function"]["arguments"]) for tc in msg["tool_calls"]]
        self.assertEqual(args[0]["command"], command)
        self.assertEqual(args[1]["limit"], 20)

    def test_leading_word_name_is_the_tool(self):
        content = (
            "One real check.\n\n"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"run_terminal.run\">\n"
            "<atem:parameter name=\"command\">python3 api.py</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>\n"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"read_memory.read\">\n"
            "<atem:parameter name=\"title\">Chloes Traders plan</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>"
        )
        msg, err = agent._extract_llm_message({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        self.assertIsNone(err)
        self.assertEqual(msg["content"], "One real check.")
        self.assertEqual(
            [tc["function"]["name"] for tc in msg["tool_calls"]],
            ["run_terminal", "read_memory"],
        )
        args = [json.loads(tc["function"]["arguments"]) for tc in msg["tool_calls"]]
        self.assertEqual(args[0]["command"], "python3 api.py")
        self.assertEqual(args[1]["title"], "Chloes Traders plan")

    def test_any_suffix_on_a_known_tool_is_that_tool(self):
        content = (
            "<atem:function_calls>\n"
            "<atem:invoke name=\"run_terminal.execute\">\n"
            "<atem:parameter name=\"command\">pwd</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>"
        )
        msg, err = agent._extract_llm_message({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        self.assertIsNone(err)
        self.assertEqual(msg["content"], None)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "run_terminal")
        self.assertEqual(
            json.loads(msg["tool_calls"][0]["function"]["arguments"])["command"],
            "pwd",
        )

    def test_unknown_atem_is_stripped_and_names_the_tool(self):
        content = (
            "An example:\n"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"example_tool_name.example_function_name\">\n"
            "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>"
        )
        msg, err = agent._extract_llm_message({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        self.assertIsNone(err)
        self.assertEqual(msg["content"], "An example:")
        self.assertNotIn("<atem:", msg["content"])
        call = msg["tool_calls"][0]
        self.assertEqual(
            call["function"]["name"],
            "example_tool_name.example_function_name",
        )
        out = execute_tool(ToolContext(self.tmp.name), call)
        self.assertIn("unknown tool", out)
        self.assertIn("example_tool_name.example_function_name", out)

    def test_atem_block_without_an_invoke_is_an_error_call(self):
        content = "Before.\n<atem:function_calls></atem:function_calls>\nAfter."
        msg, err = agent._extract_llm_message({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        self.assertIsNone(err)
        self.assertEqual(msg["content"], "Before.\n\nAfter.")
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "")
        out = execute_tool(ToolContext(self.tmp.name), msg["tool_calls"][0])
        self.assertIn("missing tool name", out)

    def test_existing_tool_calls_are_kept_and_markup_is_removed(self):
        content = (
            "Running pwd.\n"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"run_terminal\">\n"
            "<atem:parameter name=\"command\">pwd</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>"
        )
        msg, err = agent._extract_llm_message({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [{
                        "id": "call_server",
                        "type": "function",
                        "function": {
                            "name": "run_terminal",
                            "arguments": "{\"command\": \"pwd\"}",
                        },
                    }],
                }
            }]
        })
        self.assertIsNone(err)
        self.assertEqual(msg["content"], "Running pwd.")
        self.assertEqual(len(msg["tool_calls"]), 1)
        self.assertEqual(msg["tool_calls"][0]["id"], "call_server")

    def test_structured_suffixed_name_is_the_tool(self):
        msg, err = agent._extract_llm_message({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "run_terminal.run",
                            "arguments": "{\"command\": \"pwd\"}",
                        },
                    }],
                }
            }]
        })
        self.assertIsNone(err)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "run_terminal")
        self.assertEqual(msg["tool_calls"][0]["id"], "call_1")

    def test_markup_for_a_different_tool_is_kept_beside_a_server_call(self):
        content = (
            "Checking both.\n"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"run_terminal.run\">\n"
            "<atem:parameter name=\"command\">ls</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>"
        )
        msg, err = agent._extract_llm_message({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [{
                        "id": "call_server",
                        "type": "function",
                        "function": {
                            "name": "set_focus",
                            "arguments": "{\"text\": \"Watch the market\"}",
                        },
                    }],
                }
            }]
        })
        self.assertIsNone(err)
        self.assertEqual(msg["content"], "Checking both.")
        self.assertEqual(
            [tc["function"]["name"] for tc in msg["tool_calls"]],
            ["set_focus", "run_terminal"],
        )
        self.assertEqual(msg["tool_calls"][0]["id"], "call_server")
        self.assertEqual(
            json.loads(msg["tool_calls"][1]["function"]["arguments"])["command"],
            "ls",
        )

    def test_atem_json_text_stays_text_and_numbers_stay_numbers(self):
        content = (
            "<atem:function_calls>\n"
            "<atem:invoke name=\"run_terminal\">\n"
            "<atem:parameter name=\"command\">true</atem:parameter>\n"
            "</atem:invoke>\n"
            "<atem:invoke name=\"read_chat\">\n"
            "<atem:parameter name=\"limit\">20</atem:parameter>\n"
            "</atem:invoke>\n"
            "<atem:invoke name=\"run_terminal.run\">\n"
            "<atem:parameter name=\"command\">{\"a\": 1}</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>"
        )
        msg, err = agent._extract_llm_message({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        self.assertIsNone(err)
        args = [json.loads(tc["function"]["arguments"]) for tc in msg["tool_calls"]]
        self.assertEqual(args[0]["command"], "true")
        self.assertEqual(args[1]["limit"], 20)
        self.assertEqual(args[2]["command"], "{\"a\": 1}")

    def test_think_loop_runs_atem_text_as_a_tool(self):
        self.store.add_message("human", "set your focus")
        turn1 = _fake_response(200, {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": (
                        "Setting focus.\n"
                        "<atem:function_calls>\n"
                        "<atem:invoke name=\"set_focus.set_focus\">\n"
                        "<atem:parameter name=\"text\">Watch the market</atem:parameter>\n"
                        "</atem:invoke>\n"
                        "</atem:function_calls>"
                    ),
                }
            }]
        })
        turn2 = _fake_response(200, {
            "choices": [{
                "message": {"role": "assistant", "content": "Focus is set."}
            }]
        })
        with mock.patch("agent.requests.post", side_effect=[turn1, turn2]):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertIn("tools=set_focus", status)
        self.assertEqual(self.store.get_state("focus"), "Watch the market")
        posted = [m["text"] for m in self.store.recent_messages(10) if m["author"] == "mind"]
        self.assertTrue(posted)
        self.assertTrue(all("<atem:" not in text for text in posted))
        self.assertIn("Setting focus.", posted)
        self.assertIn("Focus is set.", posted)

    def test_structured_suffixed_wake_is_scheduled(self):
        self.store.add_message("human", "come back later")
        turn1 = _fake_response(200, {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "plan_next_wake.plan",
                            "arguments": "{\"delay_seconds\": 120, \"reason\": \"check the market\"}",
                        },
                    }],
                }
            }]
        })
        turn2 = _fake_response(200, {
            "choices": [{
                "message": {"role": "assistant", "content": "Scheduled."}
            }]
        })
        with mock.patch("agent.requests.post", side_effect=[turn1, turn2]):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertIn("tools=plan_next_wake", status)
        self.assertNotIn("no_wake_plan", status)
        self.assertIn("check the market", self.store.get_state("next_wake_reason"))

    def test_unknown_atem_error_is_sent_back_to_the_model(self):
        self.store.add_message("human", "do the thing")
        content = (
            "<atem:function_calls>\n"
            "<atem:invoke name=\"example_tool_name.example_function_name\">\n"
            "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>"
        )
        sent = []

        def fake_post(url, json=None, timeout=None):
            sent.append(json)
            if len(sent) == 1:
                return _fake_response(200, {
                    "choices": [{"message": {"role": "assistant", "content": content}}]
                })
            return _fake_response(200, {
                "choices": [{"message": {"role": "assistant", "content": "That tool is not available."}}]
            })

        with mock.patch("agent.requests.post", side_effect=fake_post):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertIn("tools=example_tool_name.example_function_name", status)
        tool_msgs = [m for m in sent[1]["messages"] if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("unknown tool", tool_msgs[0]["content"])
        self.assertIn("example_tool_name.example_function_name", tool_msgs[0]["content"])
        posted = [m["text"] for m in self.store.recent_messages(10) if m["author"] == "mind"]
        self.assertTrue(posted)
        self.assertTrue(all("<atem:" not in text for text in posted))
        self.assertIn("That tool is not available.", posted)

    def test_inline_json_wake_multiplies_and_drops_the_object(self):
        content = (
            '{"name":"plan_next_wake","args":{"delay_seconds":180*60,'
            '"reason":"Track fleet flight Moon→L5. Arrival ~2029-07-17 '
            '(~29 sim days / 174 real min). Hauler is binding constraint '
            '(4 days to floor) - watch closely."}}'
        )
        msg, err = agent._extract_llm_message({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        self.assertIsNone(err)
        self.assertIsNone(msg["content"])
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "plan_next_wake")
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["delay_seconds"], 10800)
        self.assertIn("binding constraint", args["reason"])

    def test_inline_json_keeps_prose_and_a_spaced_product(self):
        content = (
            "Fleet is filed and about to depart."
            '{"name":"plan_next_wake","args":{"delay_seconds":50 * 60,'
            '"reason":"confirm launch"}}'
            " Then track arrival."
        )
        msg, err = agent._extract_llm_message({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        self.assertIsNone(err)
        self.assertEqual(
            msg["content"],
            "Fleet is filed and about to depart. Then track arrival.",
        )
        self.assertNotIn("plan_next_wake", msg["content"])
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["delay_seconds"], 3000)
        self.assertEqual(args["reason"], "confirm launch")

    def test_inline_json_product_inside_a_string_stays_text(self):
        content = '{"name":"run_terminal","args":{"command":"echo 2 * 3"}}'
        msg, err = agent._extract_llm_message({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        self.assertIsNone(err)
        self.assertIsNone(msg["content"])
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["command"], "echo 2 * 3")

    def test_inline_json_dotted_name_is_the_tool(self):
        content = (
            '{"name":"plan_next_wake.plan","args":{"delay_seconds":90,'
            '"reason":"soon"}}'
        )
        msg, err = agent._extract_llm_message({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        self.assertIsNone(err)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "plan_next_wake")
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["delay_seconds"], 90)

    def test_inline_json_unknown_name_stays_in_the_text(self):
        content = '{"name":"read_terminal","args":{"command":"cat file"}}'
        msg, err = agent._extract_llm_message({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        self.assertIsNone(err)
        self.assertEqual(msg["content"], content)
        self.assertIsNone(msg.get("tool_calls"))

    def test_inline_json_unquoted_value_stays_in_the_text(self):
        content = (
            '{"name":"read_mind_messages","args":{"limit":5,'
            '"thread_id":fde89941738a833b}}'
        )
        msg, err = agent._extract_llm_message({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        self.assertIsNone(err)
        self.assertEqual(msg["content"], content)
        self.assertIsNone(msg.get("tool_calls"))

    def test_inline_json_duplicate_of_a_server_call_runs_once(self):
        content = (
            '{"name":"plan_next_wake","args":{"delay_seconds":120,'
            '"reason":"check the market"}}'
        )
        msg, err = agent._extract_llm_message({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [{
                        "id": "call_server",
                        "type": "function",
                        "function": {
                            "name": "plan_next_wake",
                            "arguments": (
                                '{"delay_seconds": 120, "reason": "check the market"}'
                            ),
                        },
                    }],
                }
            }]
        })
        self.assertIsNone(err)
        self.assertIsNone(msg["content"])
        self.assertEqual(len(msg["tool_calls"]), 1)
        self.assertEqual(msg["tool_calls"][0]["id"], "call_server")

    def test_think_loop_runs_inline_json_wake_and_does_not_post_it(self):
        self.store.add_message("human", "come back later")
        leaked = (
            '{"name":"plan_next_wake","args":{"delay_seconds":40*60,'
            '"reason":"confirm the launch"}}'
        )
        turn1 = _fake_response(200, {
            "choices": [{"message": {"role": "assistant", "content": leaked}}]
        })
        turn2 = _fake_response(200, {
            "choices": [{"message": {"role": "assistant", "content": "Scheduled."}}]
        })
        with mock.patch("agent.requests.post", side_effect=[turn1, turn2]):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=10,
                total_uptime=10,
            )
        self.assertIn("tools=plan_next_wake", status)
        self.assertNotIn("no_wake_plan", status)
        self.assertEqual(self.store.get_state("next_wake_reason"), "confirm the launch")
        posted = [m["text"] for m in self.store.recent_messages(10) if m["author"] == "mind"]
        self.assertEqual(posted, ["Scheduled."])


if __name__ == "__main__":
    unittest.main()
