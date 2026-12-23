"""Mind-to-mind inbox, firewall, wake rules, and immutable file transfers."""

import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import agent
import app as app_module
from app import create_app
from clock import after_seconds_iso
from minds import MindManager
from storage import MindStore
from tools.context import ToolContext
from tools.mind_mail import (
    execute_list_minds,
    execute_read_mind_messages,
    execute_save_mind_file,
    execute_send_mind_message,
)


def _skip_startup_settle():
    orig_wait = threading.Event.wait

    def fast_wait(self_ev, timeout=None):
        if timeout == 2:
            return self_ev.is_set()
        return orig_wait(self_ev, timeout=timeout)

    return mock.patch.object(threading.Event, "wait", fast_wait)


class MindMailStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MindStore(self.tmp.name, "ada")

    def test_mind_mail_stays_out_of_the_human_chat(self):
        self.store.add_message("human", "hello from the human")
        rec = self.store.add_mind_message(
            direction="in",
            peer="bea",
            sender="bea",
            recipient="ada",
            thread_id="thread1",
            text="secret mail",
            attachments=[{"filename": "notes.txt", "bytes": 4, "transfer_id": "abcd1234", "stored_name": "notes.txt"}],
            wake=True,
        )
        self.assertEqual(self.store.message_count(), 1)
        self.assertEqual(self.store.recent_messages(5)[0]["text"], "hello from the human")
        self.assertEqual(self.store.unread_mind_message_count(), 1)
        unread = self.store.unread_incoming_mind_messages()
        self.assertEqual(unread[0]["id"], rec["id"])
        self.assertEqual(unread[0]["sender"], "bea")
        self.assertEqual(unread[0]["attachments"][0]["filename"], "notes.txt")
        self.store.mark_mind_messages_read([rec["id"]])
        self.assertEqual(self.store.unread_mind_message_count(), 0)
        again = self.store.get_mind_message(rec["id"])
        self.assertTrue(again["read_at"])
        self.assertEqual(self.store.message_count(), 1)

    def test_tick_shows_unread_mail_and_marks_it_read(self):
        previous = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.addCleanup(lambda: os.environ.__setitem__("MARMOT_SANDBOX", previous) if previous is not None else os.environ.pop("MARMOT_SANDBOX", None))
        self.store.set_config("llm_base_url", "http://127.0.0.1:8000/v1")
        self.store.set_config("llm_model", "test-model")
        rec = self.store.add_mind_message(
            direction="in",
            peer="bea",
            sender="bea",
            recipient="ada",
            thread_id="thread9",
            text="please review the draft",
            attachments=[{"filename": "draft.txt", "bytes": 12, "transfer_id": "abcd1234abcd", "stored_name": "draft.txt"}],
            wake=True,
        )
        captured = {}

        def fake_post(url, json=None, timeout=None):
            captured["messages"] = json["messages"]
            resp = mock.MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "choices": [{"message": {"role": "assistant", "content": ""}}],
            }
            resp.text = ""
            return resp

        with mock.patch("agent.requests.post", side_effect=fake_post):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=1,
                total_uptime=1,
            )
        self.assertNotIn("llm_failed", status)
        blob = json.dumps(captured["messages"])
        self.assertIn("Mind-to-mind inbox", blob)
        self.assertIn("please review the draft", blob)
        self.assertIn("message_id", blob)
        self.assertIn("thread9", blob)
        self.assertIn("draft.txt", blob)
        self.assertIn("12 bytes", blob)
        self.assertEqual(self.store.unread_mind_message_count(), 0)
        self.assertTrue(self.store.get_mind_message(rec["id"])["read_at"])
        self.assertEqual(self.store.message_count(), 0)

    def test_failed_tick_leaves_mind_mail_unread(self):
        previous = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.addCleanup(lambda: os.environ.__setitem__("MARMOT_SANDBOX", previous) if previous is not None else os.environ.pop("MARMOT_SANDBOX", None))
        self.store.set_config("llm_base_url", "http://127.0.0.1:8000/v1")
        self.store.set_config("llm_model", "test-model")
        self.store.add_mind_message(
            direction="in", peer="bea", sender="bea", recipient="ada",
            thread_id="t", text="still waiting", wake=True,
        )

        def fake_post(url, json=None, timeout=None):
            raise RuntimeError("down")

        with mock.patch("agent.requests.post", side_effect=fake_post):
            status = agent.run_think_loop(
                self.store,
                "You are a mind.",
                human_name="Andrew",
                session_seconds=1,
                total_uptime=1,
            )
        self.assertIn("llm_failed", status)
        self.assertEqual(self.store.unread_mind_message_count(), 1)

    def test_history_filters_by_peer_and_thread(self):
        self.store.add_mind_message(
            direction="out", peer="bea", sender="ada", recipient="bea",
            thread_id="t1", text="one", wake=True, read_at="2026-01-01T00:00:00+00:00",
        )
        self.store.add_mind_message(
            direction="in", peer="cy", sender="cy", recipient="ada",
            thread_id="t2", text="two", wake=False,
        )
        bea = self.store.list_mind_messages(with_mind="Bea")
        self.assertEqual(len(bea), 1)
        self.assertEqual(bea[0]["text"], "one")
        thread = self.store.list_mind_messages(thread_id="t2")
        self.assertEqual(thread[0]["peer"], "cy")


class MindMailManagerTests(unittest.TestCase):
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
        self.mind_root = os.path.join(self.tmp.name, "minds")
        os.makedirs(self.mind_root)
        self.shared = os.path.join(self.tmp.name, "shared", "transfers")
        self.manager = MindManager(
            self.mind_root,
            "You are a mind.",
            lambda: {"display_name": "Andrew"},
            shared_root=self.shared,
        )
        self.ada = self.manager.create("ada")
        self.bea = self.manager.create("bea")
        self.cy = self.manager.create("cy")
        for rt in (self.ada, self.bea, self.cy):
            rt.store.set_config("llm_base_url", "http://127.0.0.1:8000/v1")
            rt.store.set_config("llm_model", "test-model")
            rt.store.set_config("llm_mode", "manual")

    def _ctx(self, rt):
        ctx = ToolContext(rt.store.workspace_dir, store=rt.store)
        ctx.mind_name = rt.username
        ctx.manager = self.manager
        ctx.sandbox = None
        return ctx

    def test_new_minds_allow_messaging_by_default(self):
        self.assertTrue(self.ada.snapshot()["config"]["mind_messaging_enabled"])
        listed = json.loads(execute_list_minds(self._ctx(self.ada)))
        names = sorted(row["username"] for row in listed["minds"])
        self.assertEqual(names, ["bea", "cy"])
        self.assertIn("loop_running", listed["minds"][0])
        self.assertIn("focus", listed["minds"][0])

    def test_send_writes_both_inboxes_and_not_the_human_chat(self):
        result = json.loads(execute_send_mind_message(self._ctx(self.ada), {
            "to": "bea",
            "message": "hello bea",
            "wake": False,
        }))
        self.assertEqual(result["status"], "delivered")
        self.assertEqual(result["wake_detail"], "wake=False")
        self.assertFalse(result["woke"])
        self.assertEqual(self.ada.store.message_count(), 0)
        self.assertEqual(self.bea.store.message_count(), 0)
        out = self.ada.store.list_mind_messages()
        incoming = self.bea.store.unread_incoming_mind_messages()
        self.assertEqual(out[0]["direction"], "out")
        self.assertEqual(incoming[0]["text"], "hello bea")
        self.assertEqual(incoming[0]["thread_id"], result["thread_id"])
        history = json.loads(execute_read_mind_messages(self._ctx(self.bea), {}))
        self.assertEqual(history["messages"][0]["text"], "hello bea")

    def test_firewall_is_bidirectional(self):
        self.bea.store.set_config("mind_messaging_enabled", False)
        listed = json.loads(execute_list_minds(self._ctx(self.ada)))
        names = [row["username"] for row in listed["minds"]]
        self.assertEqual(names, ["cy"])
        blocked = json.loads(execute_send_mind_message(self._ctx(self.ada), {
            "to": "bea",
            "message": "can you hear me",
        }))
        self.assertEqual(blocked["status"], "error")
        self.assertEqual(blocked["message"], "that mind is not reachable")
        self.assertNotIn("firewall", blocked["message"].lower())
        self.assertEqual(self.bea.store.mind_message_count(), 0)

        self_list = json.loads(execute_list_minds(self._ctx(self.bea)))
        self.assertEqual(self_list["minds"], [])
        self.assertIn("disabled", self_list["note"])
        send = json.loads(execute_send_mind_message(self._ctx(self.bea), {
            "to": "ada",
            "message": "hi",
        }))
        self.assertEqual(send["status"], "error")
        self.assertIn("disabled", send["message"])

        path = os.path.join(self.ada.store.workspace_dir, "note.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("payload")
        self.ada.store.set_config("mind_messaging_enabled", False)
        denied = json.loads(execute_send_mind_message(self._ctx(self.ada), {
            "to": "cy",
            "message": "file",
            "file_paths": ["note.txt"],
        }))
        self.assertEqual(denied["status"], "error")

    def test_file_transfer_is_immutable_and_save_copies_into_workspace(self):
        src = os.path.join(self.ada.store.workspace_dir, "report.txt")
        with open(src, "wb") as handle:
            handle.write(b"shared-bytes")
        sent = json.loads(execute_send_mind_message(self._ctx(self.ada), {
            "to": "bea",
            "message": "see attached",
            "wake": False,
            "file_paths": ["report.txt"],
        }))
        self.assertEqual(sent["status"], "delivered")
        incoming = self.bea.store.unread_incoming_mind_messages()[0]
        att = incoming["attachments"][0]
        transfer = os.path.join(self.shared, att["transfer_id"], att["stored_name"])
        self.assertTrue(os.path.isfile(transfer))
        with open(transfer, "rb") as handle:
            self.assertEqual(handle.read(), b"shared-bytes")
        self.assertFalse(os.access(transfer, os.W_OK))
        with open(src, "wb") as handle:
            handle.write(b"changed")
        with open(transfer, "rb") as handle:
            self.assertEqual(handle.read(), b"shared-bytes")

        saved = json.loads(execute_save_mind_file(self._ctx(self.bea), {
            "message_id": incoming["id"],
            "filename": "report.txt",
        }))
        self.assertEqual(saved["status"], "saved")
        dest = os.path.join(self.bea.store.workspace_dir, "inbox", "ada", "report.txt")
        self.assertTrue(os.path.isfile(dest))
        with open(dest, "rb") as handle:
            self.assertEqual(handle.read(), b"shared-bytes")
        self.assertFalse(os.path.isfile(os.path.join(self.ada.store.workspace_dir, "inbox", "ada", "report.txt")))

        custom = json.loads(execute_save_mind_file(self._ctx(self.bea), {
            "message_id": incoming["id"],
            "filename": "report.txt",
            "dest_path": "from-ada/copy.txt",
        }))
        self.assertEqual(custom["status"], "saved")
        self.assertTrue(os.path.isfile(os.path.join(self.bea.store.workspace_dir, "from-ada", "copy.txt")))

    def test_file_guards_reject_traversal_missing_and_firewall(self):
        missing = json.loads(execute_send_mind_message(self._ctx(self.ada), {
            "to": "bea",
            "message": "missing",
            "file_paths": ["no-such.txt"],
            "wake": False,
        }))
        self.assertEqual(missing["status"], "error")

        outside = json.loads(execute_send_mind_message(self._ctx(self.ada), {
            "to": "bea",
            "message": "escape",
            "file_paths": ["../bea/workspace/secret.txt"],
            "wake": False,
        }))
        self.assertEqual(outside["status"], "error")
        self.assertIn("outside", outside["message"])

        src = os.path.join(self.ada.store.workspace_dir, "ok.txt")
        with open(src, "w", encoding="utf-8") as handle:
            handle.write("ok")
        sent = json.loads(execute_send_mind_message(self._ctx(self.ada), {
            "to": "bea",
            "message": "file",
            "file_paths": ["ok.txt"],
            "wake": False,
        }))
        incoming = self.bea.store.unread_incoming_mind_messages()[0]
        traversal = json.loads(execute_save_mind_file(self._ctx(self.bea), {
            "message_id": incoming["id"],
            "filename": "ok.txt",
            "dest_path": "../ada/workspace/stolen.txt",
        }))
        self.assertEqual(traversal["status"], "error")
        self.assertFalse(os.path.isfile(os.path.join(self.ada.store.workspace_dir, "stolen.txt")))

        self.bea.store.set_config("mind_messaging_enabled", False)
        blocked = json.loads(execute_save_mind_file(self._ctx(self.bea), {
            "message_id": incoming["id"],
            "filename": "ok.txt",
        }))
        self.assertEqual(blocked["status"], "error")
        self.assertIn("disabled", blocked["message"])
        self.assertEqual(sent["status"], "delivered")

    def test_deleted_sender_leaves_mail_and_transfer_readable(self):
        src = os.path.join(self.ada.store.workspace_dir, "keep.txt")
        with open(src, "w", encoding="utf-8") as handle:
            handle.write("keep me")
        sent = json.loads(execute_send_mind_message(self._ctx(self.ada), {
            "to": "bea",
            "message": "from ada",
            "file_paths": ["keep.txt"],
            "wake": False,
        }))
        incoming = self.bea.store.unread_incoming_mind_messages()[0]
        self.manager.delete("ada")
        deadline = time.time() + 3
        while time.time() < deadline and self.manager.get("ada") is not None:
            time.sleep(0.05)
        still = self.bea.store.get_mind_message(incoming["id"])
        self.assertEqual(still["text"], "from ada")
        saved = self.manager.save_mind_file("bea", incoming["id"], "keep.txt")
        self.assertEqual(saved["status"], "saved")
        dest = os.path.join(self.bea.store.workspace_dir, "inbox", "ada", "keep.txt")
        with open(dest, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "keep me")
        self.assertEqual(sent["status"], "delivered")


class MindMailWakeTests(unittest.TestCase):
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
        mind_root = os.path.join(self.tmp.name, "minds")
        os.makedirs(mind_root)
        self.manager = MindManager(
            mind_root,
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
        self.ticks = []
        self.tick_started = threading.Event()

        def fake_think(store, *args, **kwargs):
            self.ticks.append((store.username, store.get_state("wake_reason")))
            self.tick_started.set()
            store.set_state("next_wake_after", after_seconds_iso(3600))
            store.set_state("next_wake_reason", "later")
            store.mark_mind_messages_read(
                [m["id"] for m in store.unread_incoming_mind_messages()]
            )
            return "turns=1 reply=no"

        self._think_patch = mock.patch("minds.run_think_loop", side_effect=fake_think)
        self._think_patch.start()
        self.addCleanup(self._think_patch.stop)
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

    def _start_asleep(self, rt, seconds):
        rt.store.set_state("next_wake_after", after_seconds_iso(seconds))
        rt.store.set_state("next_wake_reason", "later")
        rt.start()
        time.sleep(0.35)
        self.assertEqual([row for row in self.ticks if row[0] == rt.username], [])

    def test_wakes_when_next_wake_is_more_than_five_minutes_away(self):
        self._start_asleep(self.bea, 600)
        result = self.manager.send_mind_message("ada", "bea", "please look", wake=True)
        self.assertTrue(result["woke"], result)
        self.assertEqual(result["wake_detail"], "woke early")
        self.assertTrue(self.tick_started.wait(timeout=3))
        self.assertEqual(self.ticks[-1][0], "bea")
        self.assertEqual(self.ticks[-1][1], "message from mind ada")

    def test_does_not_wake_when_next_wake_is_within_five_minutes(self):
        self._start_asleep(self.bea, 240)
        result = self.manager.send_mind_message("ada", "bea", "later is fine", wake=True)
        self.assertFalse(result["woke"])
        self.assertEqual(result["wake_detail"], "already waking within 5 minutes")
        time.sleep(0.4)
        self.assertEqual([row for row in self.ticks if row[0] == "bea"], [])
        unread = self.bea.store.unread_incoming_mind_messages()
        self.assertEqual(unread[0]["text"], "later is fine")

    def test_does_not_wake_at_exactly_five_minutes(self):
        self._start_asleep(self.bea, 300)
        result = self.manager.send_mind_message("ada", "bea", "on the boundary", wake=True)
        self.assertFalse(result["woke"])
        self.assertEqual(result["wake_detail"], "already waking within 5 minutes")

    def test_rate_limit_still_delivers_without_waking(self):
        self.bea.store.set_state("next_wake_after", after_seconds_iso(3600))
        self.bea.loop_running = True
        self.bea.store.set_config("loop_enabled", True)
        for i in range(4):
            self.bea.store.set_state("next_wake_after", after_seconds_iso(3600))
            result = self.manager.send_mind_message("ada", "bea", f"ping {i}", wake=True)
            self.assertTrue(result["woke"], result)
            self.bea.loop_wake.clear()
        self.bea.store.set_state("next_wake_after", after_seconds_iso(3600))
        limited = self.manager.send_mind_message("ada", "bea", "one more", wake=True)
        self.assertFalse(limited["woke"])
        self.assertEqual(limited["wake_detail"], "rate-limited")
        texts = [m["text"] for m in self.bea.store.unread_incoming_mind_messages()]
        self.assertIn("one more", texts)

    def test_human_message_resets_the_mind_wake_streak(self):
        senders = ["ada"]
        for name in ("cy", "dee", "eli", "fay"):
            self.manager.create(name)
            senders.append(name)
        self.bea.loop_running = True
        self.bea.store.set_config("loop_enabled", True)
        for i, sender in enumerate(senders):
            self.bea.store.set_state("next_wake_after", after_seconds_iso(3600))
            result = self.manager.send_mind_message(sender, "bea", f"n{i}", wake=True)
            self.assertTrue(result["woke"], result)
            self.bea.loop_wake.clear()
        self.bea.store.set_state("next_wake_after", after_seconds_iso(3600))
        blocked = self.manager.send_mind_message("ada", "bea", "streak full", wake=True)
        self.assertFalse(blocked["woke"])
        self.assertEqual(blocked["wake_detail"], "rate-limited")
        self.manager.note_human_message("bea")
        self.bea.store.set_state("next_wake_after", after_seconds_iso(3600))
        again = self.manager.send_mind_message("cy", "bea", "after human", wake=True)
        self.assertTrue(again["woke"], again)


class MindMailApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._sandbox = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.flask = create_app(self.tmp.name)
        self.flask.config["TESTING"] = True
        self.client = self.flask.test_client()

    def tearDown(self):
        if self._sandbox is None:
            os.environ.pop("MARMOT_SANDBOX", None)
        else:
            os.environ["MARMOT_SANDBOX"] = self._sandbox
        self.tmp.cleanup()

    def test_page_and_config_and_inbox_endpoint(self):
        page = self.client.get("/")
        html = page.get_data(as_text=True)
        self.assertIn("Mind inbox", html)
        self.assertIn("Allow mind-to-mind messages", html)
        self.assertIn("m-messaging", html)
        self.assertIn("open-inbox", html)

        created = self.client.post("/api/minds", json={"username": "Ada"})
        self.assertEqual(created.status_code, 201)
        snap = created.get_json()["mind"]
        self.assertTrue(snap["config"]["mind_messaging_enabled"])
        self.assertEqual(snap["mind_inbox_unread"], 0)

        listed = self.client.get("/api/minds/Ada").get_json()
        self.assertTrue(listed["config"]["mind_messaging_enabled"])

        off = self.client.post("/api/minds/Ada/config", json={"mind_messaging_enabled": False})
        self.assertEqual(off.status_code, 200)
        self.assertFalse(off.get_json()["mind"]["config"]["mind_messaging_enabled"])
        bad = self.client.post("/api/minds/Ada/config", json={"mind_messaging_enabled": "no"})
        self.assertEqual(bad.status_code, 400)
        on = self.client.post("/api/minds/Ada/config", json={"mind_messaging_enabled": True})
        self.assertTrue(on.get_json()["mind"]["config"]["mind_messaging_enabled"])

        self.client.post("/api/minds", json={"username": "Bea"})
        manager = app_module._minds
        manager.send_mind_message("Bea", "Ada", "hello from bea", wake=False)
        inbox = self.client.get("/api/minds/Ada/mind-messages")
        self.assertEqual(inbox.status_code, 200)
        body = inbox.get_json()
        self.assertEqual(body["count"], 1)
        self.assertEqual(body["unread"], 1)
        self.assertEqual(body["messages"][0]["text"], "hello from bea")
        self.assertEqual(body["messages"][0]["sender"], "Bea")
        chat = self.client.get("/api/minds/Ada/messages").get_json()
        self.assertEqual(chat["count"], 0)

    def test_attachment_download_and_human_chat_stay_separate(self):
        self.client.post("/api/minds", json={"username": "Ada"})
        self.client.post("/api/minds", json={"username": "Bea"})
        manager = app_module._minds
        ada = manager.get("Ada")
        path = os.path.join(ada.store.workspace_dir, "pack.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("pack-bytes")
        ctx = ToolContext(ada.store.workspace_dir, store=ada.store)
        ctx.mind_name = "Ada"
        ctx.manager = manager
        sent = manager.send_mind_message(
            "Ada", "Bea", "file for you", wake=False, file_paths=["pack.txt"], ctx=ctx
        )
        self.assertEqual(sent["status"], "delivered")
        inbox = self.client.get("/api/minds/Bea/mind-messages").get_json()
        msg = inbox["messages"][0]
        url = msg["attachments"][0]["url"]
        fetched = self.client.get(url)
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.get_data(), b"pack-bytes")
        fetched.close()
        self.assertEqual(self.client.get("/api/minds/Bea/messages").get_json()["count"], 0)


if __name__ == "__main__":
    unittest.main()
