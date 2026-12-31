import io
import os
import tempfile
import unittest

from PIL import Image

import app as app_module
from app import create_app
from auth_support import make_authed_app
from clock import zone_label, zone_name
from attachments import store_upload
from storage import MindStore, _parse_topic


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 4), (20, 80, 200)).save(buf, format="PNG")
    return buf.getvalue()


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MindStore(self.tmp.name, "ada")

    def tearDown(self):
        self.tmp.cleanup()

    def test_message_is_timestamped_and_keeps_a_file(self):
        rec = store_upload(self.store, b"hello file", "notes.txt")
        self.assertEqual(rec["kind"], "file")
        msg = self.store.add_message("human", "see this", [rec])
        self.assertEqual(msg["author"], "human")
        self.assertIn("T", msg["created_at"])
        self.assertTrue(msg["attachments"][0]["name"].endswith("notes.txt"))
        self.assertTrue(os.path.isfile(msg["attachments"][0]["path"]))
        again = self.store.messages_after(0)
        self.assertEqual(again[0]["id"], msg["id"])
        self.assertEqual(self.store.count_human_after(0), 1)
        self.assertEqual(self.store.count_human_after(msg["id"]), 0)

    def test_image_upload_becomes_jpeg(self):
        rec = store_upload(self.store, _png_bytes(), "shot.png")
        self.assertEqual(rec["kind"], "image")
        self.assertEqual(rec["mime"], "image/jpeg")
        self.assertTrue(rec["name"].endswith(".jpg"))

    def test_clear_and_uptime(self):
        self.store.add_message("human", "one")
        self.assertEqual(self.store.clear_messages(), 1)
        self.assertEqual(self.store.message_count(), 0)
        self.assertEqual(self.store.get_state("last_seen_message_id"), 0)
        self.store.add_uptime(12.5)
        self.store.add_uptime(1)
        self.assertEqual(self.store.get_state("uptime_seconds"), 13.5)

    def test_workspace_is_separate_from_the_database(self):
        self.assertEqual(self.store.tool_calls_dir, self.store.workspace_dir)
        self.assertTrue(self.store.workspace_dir.endswith(os.path.join("ada", "workspace")))
        self.assertTrue(os.path.isdir(self.store.workspace_dir))
        self.assertFalse(self.store.db_path.startswith(self.store.workspace_dir + os.sep))
        self.assertNotEqual(os.path.dirname(self.store.db_path), self.store.workspace_dir)

    def test_uploads_live_in_the_workspace(self):
        self.assertEqual(self.store.uploads_dir, os.path.join(self.store.workspace_dir, "uploads"))
        self.assertTrue(os.path.isdir(self.store.uploads_dir))
        self.assertFalse(os.path.isdir(os.path.join(self.store.dir, "uploads")))
        rec = store_upload(self.store, b"hello file", "notes.txt")
        self.assertTrue(rec["path"].startswith(os.path.abspath(self.store.uploads_dir) + os.sep))
        self.assertTrue(os.access(self.store.uploads_dir, os.W_OK))

    def test_legacy_uploads_move_and_references_are_rewritten(self):
        old = os.path.join(self.store.dir, "uploads")
        os.makedirs(old)
        name = "abcdabcdabcdabcd_notes.txt"
        spaced = "abcdabcdabcdabcd_my notes.txt"
        with open(os.path.join(old, name), "wb") as handle:
            handle.write(b"hello file")
        with open(os.path.join(old, spaced), "wb") as handle:
            handle.write(b"spaced")
        # A symlink is not followed into the workspace.
        os.symlink(self.store.db_path, os.path.join(old, "linked"))
        old_path = os.path.abspath(os.path.join(old, name))
        spaced_path = os.path.abspath(os.path.join(old, spaced))
        relocated = f"/elsewhere/minds/{self.store.username}/uploads/{name}"
        self.store.add_message("human", f"see {old_path}", [{
            "id": "abcdabcdabcdabcd",
            "name": "notes.txt",
            "mime": "text/plain",
            "kind": "file",
            "path": relocated,
            "bytes": 10,
        }])
        self.store.add_message("human", "other", [{
            "id": "bbbbbbbbbbbbbbbb",
            "name": "my notes.txt",
            "mime": "text/plain",
            "kind": "file",
            "path": spaced_path,
            "bytes": 6,
        }])
        self.store.add_observation(f"file was {old_path}")
        self.store.set_state("goals", f"read {spaced_path}")
        self.store.set_state("next_steps", f"leave {self.store.db_path} alone")
        self.store.add_activity("note", f"copied {relocated}")
        self.store.write_topic("Notes", f"The upload is {old_path}.")
        # Different bytes at the destination: that one name stays put.
        clash = "cccccccccccccccc_clash.txt"
        os.makedirs(self.store.uploads_dir, exist_ok=True)
        with open(os.path.join(old, clash), "wb") as handle:
            handle.write(b"old")
        with open(os.path.join(self.store.uploads_dir, clash), "wb") as handle:
            handle.write(b"new")
        clash_path = os.path.abspath(os.path.join(old, clash))
        self.store.add_message("mind", f"clash {clash_path}", [{
            "id": "cccccccccccccccc",
            "name": "clash.txt",
            "mime": "text/plain",
            "kind": "file",
            "path": clash_path,
            "bytes": 3,
        }])

        self.store._migrate_legacy_uploads()

        self.assertFalse(os.path.exists(os.path.join(old, name)))
        self.assertFalse(os.path.exists(os.path.join(old, spaced)))
        with open(os.path.join(self.store.uploads_dir, name), "rb") as handle:
            self.assertEqual(handle.read(), b"hello file")
        with open(os.path.join(self.store.uploads_dir, spaced), "rb") as handle:
            self.assertEqual(handle.read(), b"spaced")
        self.assertTrue(os.path.islink(os.path.join(old, "linked")))
        with open(os.path.join(old, clash), "rb") as handle:
            self.assertEqual(handle.read(), b"old")
        with open(os.path.join(self.store.uploads_dir, clash), "rb") as handle:
            self.assertEqual(handle.read(), b"new")

        by_id = {}
        for msg in self.store.recent_messages(10):
            for att in msg["attachments"]:
                by_id[att["id"]] = att
        self.assertEqual(
            by_id["abcdabcdabcdabcd"]["path"],
            os.path.abspath(os.path.join(self.store.uploads_dir, name)),
        )
        self.assertEqual(
            by_id["bbbbbbbbbbbbbbbb"]["path"],
            os.path.abspath(os.path.join(self.store.uploads_dir, spaced)),
        )
        self.assertEqual(by_id["cccccccccccccccc"]["path"], clash_path)
        texts = [m["text"] for m in self.store.recent_messages(10)]
        joined = "\n".join(texts)
        self.assertIn(f"/workspace/uploads/{name}", joined)
        self.assertIn(f"/workspace/uploads/{spaced}", self.store.get_state("goals"))
        self.assertIn(f"/workspace/uploads/{name}", self.store.recent_observations(5)[0]["note"])
        self.assertIn(f"/workspace/uploads/{name}", self.store.recent_activity(5)[0]["detail"])
        self.assertNotIn(old_path, joined)
        self.assertNotIn(relocated, self.store.recent_activity(5)[0]["detail"])
        self.assertIn(clash_path, joined)
        self.assertIn(self.store.db_path, self.store.get_state("next_steps"))
        topic = self.store.read_topic("Notes")["body"]
        self.assertIn(f"/workspace/uploads/{name}", topic)
        self.assertNotIn(old_path, topic)

        # Running it again does not move the files or rewrite the container path twice.
        self.store._migrate_legacy_uploads()
        again = MindStore(self.tmp.name, "ada")
        with open(os.path.join(again.uploads_dir, name), "rb") as handle:
            self.assertEqual(handle.read(), b"hello file")
        self.assertEqual(
            again.get_attachment("abcdabcdabcdabcd")["path"],
            os.path.abspath(os.path.join(again.uploads_dir, name)),
        )
        self.assertEqual(again.recent_observations(5)[0]["note"].count("/workspace/uploads/"), 1)
        self.assertTrue(os.path.isdir(old))

    def test_search_and_memory(self):
        self.store.add_message("human", "the gate code is 4412")
        self.store.add_message("mind", "got it")
        hits = self.store.search_messages("4412")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["author"], "human")
        written = self.store.write_topic("Gate", "Code is 4412.")
        self.assertEqual(written["slug"], "gate")
        self.assertIn("4412", self.store.read_topic("Gate")["body"])
        self.assertIn("Gate", self.store.memory_prompt())
        self.assertIn("4412", self.store.memory_prompt())

    def test_memory_prompt_keeps_a_short_page_and_does_not_cut_it(self):
        token = "acs_" + ("ab" * 30)
        self.store.write_topic(
            "Credentials",
            "API base URL: http://10.11.0.10:8787\nBearer token: " + token,
        )
        self.store.write_topic("Dump", "x" * 30_000)
        text = self.store.memory_prompt()
        self.assertIn(token, text)
        self.assertIn("http://10.11.0.10:8787", text)
        self.assertNotIn("x" * 200, text)
        self.assertIn("Dump", text)
        self.assertNotIn(token[:40] + "…", text)

    def test_summary_skips_a_second_heading(self):
        title, summary = _parse_topic(
            "# mars-authority-state\n# A subtitle the drawer should skip\n"
            "Corp token acs_abc kept on the first real line.\n",
            "mars-authority-state",
        )
        self.assertEqual(title, "mars-authority-state")
        self.assertIn("acs_abc", summary)


class ApiTests(unittest.TestCase):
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

    def test_health_and_page(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["service"], "marmot-mind-2")
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        html = page.get_data(as_text=True)
        self.assertIn("Create a mind", html)
        self.assertIn("<title>Marmot Mind 2</title>", html)
        self.assertIn("<h1>Marmot Mind 2</h1>", html)
        self.assertIn("Mind settings", html)
        self.assertIn("Message", html)
        self.assertIn("this computer's clock", html)
        self.assertIn("[hidden] { display: none !important; }", html)
        self.assertIn(".dot.sleeping", html)
        self.assertIn("wakeIsAhead", html)
        self.assertIn("These settings belong to", html)
        self.assertIn("Close settings", html)
        self.assertIn("Web Search", html)
        self.assertIn("Mind inbox", html)
        self.assertIn("Mind messaging", html)
        self.assertIn("Group only", html)
        self.assertIn("m-messaging-scope", html)
        self.assertIn("New group", html)
        self.assertIn("Sidebar group", html)
        self.assertIn("Auto LLM Settings", html)
        self.assertIn("first_healthy", html)
        self.assertIn("Add Provider", html)
        self.assertIn("Check Health", html)
        self.assertIn("d-health-status", html)
        self.assertIn("Checking…", html)
        self.assertIn("health-badge.checking", html)
        self.assertIn("health-badge.unverified", html)
        self.assertIn("health-badge.disabled", html)
        self.assertIn('stateName === "unverified"', html)
        self.assertIn("unverified", html)
        self.assertIn("no health check URL", html)
        self.assertIn("p-toggle", html)
        self.assertIn("Disable", html)
        self.assertIn("Enable", html)
        self.assertIn("disabled", html)
        self.assertIn("d-save-status", html)
        self.assertIn("m-save-status", html)
        self.assertNotIn('id="d-save"', html)
        self.assertNotIn('id="m-save"', html)
        self.assertNotIn("Save auto settings", html)
        self.assertNotIn("America/Phoenix", html)

    def test_settings_hide_the_key(self):
        saved = self.client.post("/api/settings", json={
            "display_name": "Andrew",
            "llm_base_url": "http://127.0.0.1:8000/v1",
            "llm_model": "demo",
            "max_context": "32000",
            "brave_api_key": "secret-key",
        })
        self.assertEqual(saved.status_code, 200)
        body = saved.get_json()["settings"]
        self.assertEqual(body["display_name"], "Andrew")
        self.assertEqual(body["llm_model"], "demo")
        self.assertEqual(body["max_context"], 32000)
        self.assertEqual(body["time_zone"], zone_name())
        self.assertEqual(body["time_zone_label"], zone_label())
        self.assertTrue(body["brave_api_key_set"])
        self.assertNotIn("secret-key", saved.get_data(as_text=True))
        cleared = self.client.post("/api/settings", json={"brave_api_key": ""})
        self.assertFalse(cleared.get_json()["settings"]["brave_api_key_set"])

    def test_chat_roundtrip_with_image_and_file(self):
        created = self.client.post("/api/minds", json={"username": "Ada", "start": True})
        self.assertEqual(created.status_code, 201)
        body = created.get_json()
        self.assertEqual(body["mind"]["username"], "Ada")
        self.assertFalse(body["started"])
        self.assertTrue(body["warning"])

        self.client.post("/api/settings", json={
            "llm_base_url": "http://127.0.0.1:8000/v1",
            "llm_model": "demo",
        })
        made = self.client.post("/api/minds", json={"username": "Bea", "start": False})
        self.assertEqual(made.status_code, 201)
        # Defaults apply to minds created after they are saved.
        self.assertEqual(made.get_json()["mind"]["config"]["llm_model"], "demo")

        data = {
            "text": "two attachments",
        }
        posted = self.client.post(
            "/api/minds/Bea/messages",
            data={
                "text": "two attachments",
                "files": [
                    (io.BytesIO(_png_bytes()), "shot.png"),
                    (io.BytesIO(b"alpha,beta\n"), "table.csv"),
                ],
            },
        )
        self.assertEqual(posted.status_code, 201, posted.get_data(as_text=True))
        msg = posted.get_json()["message"]
        self.assertEqual(msg["author"], "human")
        self.assertTrue(msg["created_at"])
        kinds = sorted(att["kind"] for att in msg["attachments"])
        self.assertEqual(kinds, ["file", "image"])

        listed = self.client.get("/api/minds/Bea/messages")
        self.assertEqual(listed.get_json()["count"], 1)
        image = next(att for att in msg["attachments"] if att["kind"] == "image")
        self.assertIn(f"{os.sep}workspace{os.sep}uploads{os.sep}", image["path"])
        fetched = self.client.get(image["url"])
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.mimetype, "image/jpeg")
        fetched.close()

        minds = self.client.get("/api/minds").get_json()["minds"]
        bea = next(m for m in minds if m["username"] == "Bea")
        self.assertIn("two attachments", bea["preview"]["text"])

        cleared = self.client.post("/api/minds/Bea/clear")
        self.assertEqual(cleared.get_json()["cleared"], 1)
        self.assertEqual(self.client.get("/api/minds/Bea/messages").get_json()["count"], 0)

        gone = self.client.delete("/api/minds/Bea")
        self.assertEqual(gone.status_code, 200)
        self.assertIsNone(app_module._minds.get("Bea"))

    def test_bad_name_and_empty_message(self):
        self.assertEqual(self.client.post("/api/minds", json={"username": "x"}).status_code, 400)
        self.client.post("/api/minds", json={"username": "Ada"})
        self.assertEqual(
            self.client.post("/api/minds/Ada/messages", json={"text": "   "}).status_code,
            400,
        )
        ok = self.client.post("/api/minds/Ada/messages", json={"text": "hello"})
        self.assertEqual(ok.status_code, 201)
        self.assertEqual(ok.get_json()["message"]["text"], "hello")


if __name__ == "__main__":
    unittest.main()
