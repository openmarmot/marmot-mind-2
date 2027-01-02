import json
import os
import tempfile
import unittest
from unittest import mock

from minds import MindRuntime
from storage import MindStore
from tools.context import ToolContext
from tools.run_terminal import (
    _present_stream,
    digest_json,
    execute_run_terminal,
    expire_terminal_output,
)


def _spill_files(workdir):
    folder = os.path.join(workdir, "terminal-output")
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, name))
    )


class DigestTests(unittest.TestCase):
    def test_a_long_route_list_keeps_the_last_path_and_drops_the_example_blob(self):
        routes = []
        for i in range(51):
            routes.append({
                "method": "POST" if i == 50 else "GET",
                "path": f"/api/r{i}",
                "authRequired": i == 50,
                "summary": "x" * 40,
                "exampleResponse": {"blob": "y" * 500},
            })
        text = digest_json({"routes": routes})
        self.assertIn("/api/r50", text)
        self.assertIn("/api/r0", text)
        self.assertNotIn("y" * 80, text)
        self.assertLess(len(text), 7000)

    def test_a_short_site_list_keeps_inventory_and_facility_condition(self):
        payload = {
            "sites": [
                {
                    "bodyId": "earth",
                    "inventory": {"rare_minerals": 0, "propellant": 244.6},
                    "facilities": [
                        {"name": f"Plant {i}", "kind": "factory", "condition": 0.5 + i / 100}
                        for i in range(14)
                    ],
                }
            ]
        }
        text = digest_json(payload)
        self.assertIn("rare_minerals=0", text)
        self.assertIn("propellant=244.6", text)
        self.assertIn("Plant 13", text)
        self.assertIn("0.63", text)

    def test_a_fat_catalog_does_not_hide_a_later_section(self):
        payload = {
            "facilitySites": [
                {"id": f"s{i}", "blob": "q" * 200, "condition": 0.5}
                for i in range(40)
            ],
            "sites": [
                {"bodyId": "earth", "inventory": {"rare_minerals": 0, "propellant": 12}}
            ],
            "orders": [
                {"id": "ord_1", "side": "buy", "commodity": "rare_minerals", "qty": 25, "price": 850}
            ],
        }
        text = digest_json(payload)
        self.assertIn("rare_minerals=0", text)
        self.assertIn("ord_1", text)
        self.assertIn("850", text)


class PresentStreamTests(unittest.TestCase):
    def test_small_text_is_inline(self):
        shown = _present_stream("STDOUT", "hello\n", "/tmp")
        self.assertEqual(shown, "STDOUT:\nhello\n")

    def test_large_json_is_a_digest_and_the_file_is_the_whole_document(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        payload = {
            "routes": [
                {
                    "method": "GET",
                    "path": f"/api/r{i}",
                    "summary": "route",
                    "exampleResponse": {"blob": "z" * 400},
                }
                for i in range(30)
            ]
        }
        raw = json.dumps(payload)
        self.assertGreater(len(raw), 8000)
        shown = _present_stream("STDOUT", raw, tmp.name)
        self.assertIn("characters of JSON, saved to", shown)
        self.assertIn("Do not run the same command again.", shown)
        self.assertIn("/api/r29", shown)
        self.assertNotIn("z" * 80, shown)
        files = _spill_files(tmp.name)
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].endswith(".json"))
        self.assertIn("terminal-output", shown)
        with open(files[0], encoding="utf-8") as f:
            saved = f.read()
        self.assertEqual(json.loads(saved), payload)
        self.assertFalse(
            any(name.startswith("terminal-") for name in os.listdir(tmp.name) if name != "terminal-output")
        )

    def test_large_plain_text_is_a_preview_plus_a_file(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = "line\n" * 8000
        shown = _present_stream("STDOUT", raw, tmp.name)
        self.assertIn("saved to", shown)
        self.assertIn("terminal-output", shown)
        self.assertIn("Do not run the same command again", shown)
        self.assertNotIn("characters of JSON", shown)
        self.assertLess(len(shown), 4000)
        self.assertEqual(len(_spill_files(tmp.name)), 1)

    def test_a_command_that_prints_large_json_comes_back_as_a_digest(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = ToolContext(tmp.name)
        command = (
            "python3 -c 'import json; "
            "print(json.dumps({\"routes\": ["
            + ",".join(
                "{\"method\": \"GET\", \"path\": \"/api/r%d\", \"exampleResponse\": {\"blob\": \"%s\"}}"
                % (i, "q" * 300)
                for i in range(30)
            )
            + "]}))'"
        )
        shown = execute_run_terminal(ctx, command)
        self.assertIn("characters of JSON", shown)
        self.assertIn("/api/r29", shown)
        self.assertNotIn("q" * 80, shown)
        self.assertEqual(len(_spill_files(tmp.name)), 1)


class TerminalOutputExpiryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now = 1_800_000_000.0

    def _write(self, path, age_seconds, body="x"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(body)
        stamp = self.now - age_seconds
        os.utime(path, (stamp, stamp))

    def test_seven_day_expiry_deletes_only_old_files_in_terminal_output(self):
        old = os.path.join(self.tmp.name, "terminal-output", "terminal-stdout-old.txt")
        recent = os.path.join(self.tmp.name, "terminal-output", "terminal-stdout-new.txt")
        nested = os.path.join(self.tmp.name, "terminal-output", "nested", "keep.txt")
        top_level = os.path.join(self.tmp.name, "terminal-stdout-legacy.txt")
        other = os.path.join(self.tmp.name, "notes.txt")
        uploads = os.path.join(self.tmp.name, "uploads", "photo.jpg")
        week = 7 * 24 * 3600
        self._write(old, week + 60, "old")
        self._write(recent, week - 60, "new")
        self._write(nested, week + 60, "nested")
        self._write(top_level, week + 60, "legacy")
        self._write(other, week + 60, "notes")
        self._write(uploads, week + 60, "img")

        expire_terminal_output(self.tmp.name, now=self.now)

        self.assertFalse(os.path.exists(old))
        self.assertTrue(os.path.isfile(recent))
        self.assertTrue(os.path.isfile(nested))
        self.assertTrue(os.path.isfile(top_level))
        self.assertTrue(os.path.isfile(other))
        self.assertTrue(os.path.isfile(uploads))

    def test_writing_a_spill_expires_old_files_and_keeps_other_workspace_files(self):
        old = os.path.join(self.tmp.name, "terminal-output", "terminal-stdout-old.txt")
        keeper = os.path.join(self.tmp.name, "keep-me.txt")
        legacy = os.path.join(self.tmp.name, "terminal-stderr-old.txt")
        week = 7 * 24 * 3600
        self._write(old, week + 120, "old")
        self._write(keeper, week + 120, "keep")
        self._write(legacy, week + 120, "legacy")
        raw = "line\n" * 8000
        with mock.patch("tools.run_terminal.time.time", return_value=self.now):
            shown = _present_stream("STDOUT", raw, self.tmp.name)
        self.assertIn("saved to", shown)
        self.assertFalse(os.path.exists(old))
        self.assertTrue(os.path.isfile(keeper))
        self.assertTrue(os.path.isfile(legacy))
        self.assertEqual(len(_spill_files(self.tmp.name)), 1)

    def test_sandbox_reply_names_the_container_path(self):
        raw = "line\n" * 8000
        with mock.patch.dict(os.environ, {"MARMOT_SANDBOX": "on"}):
            shown = _present_stream("STDOUT", raw, self.tmp.name)
        files = _spill_files(self.tmp.name)
        self.assertEqual(len(files), 1)
        name = os.path.basename(files[0])
        self.assertIn(f"/workspace/terminal-output/{name}", shown)

    def test_cleanup_permission_error_does_not_break_the_write(self):
        raw = "line\n" * 8000
        with mock.patch("tools.run_terminal.os.scandir", side_effect=PermissionError("denied")):
            shown = _present_stream("STDOUT", raw, self.tmp.name)
        self.assertIn("saved to", shown)
        self.assertEqual(len(_spill_files(self.tmp.name)), 1)

    def test_unlink_permission_error_does_not_break_cleanup_or_write(self):
        old = os.path.join(self.tmp.name, "terminal-output", "terminal-stdout-old.txt")
        week = 7 * 24 * 3600
        self._write(old, week + 60, "old")
        raw = "line\n" * 8000
        with mock.patch("tools.run_terminal.time.time", return_value=self.now):
            with mock.patch("tools.run_terminal.os.unlink", side_effect=PermissionError("denied")):
                expire_terminal_output(self.tmp.name, now=self.now)
                shown = _present_stream("STDOUT", raw, self.tmp.name)
        self.assertTrue(os.path.isfile(old))
        self.assertIn("saved to", shown)

    def test_symlinked_terminal_output_does_not_touch_the_target(self):
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        victim = os.path.join(outside.name, "terminal-stdout-old.txt")
        week = 7 * 24 * 3600
        self._write(victim, week + 60, "outside")
        os.chmod(outside.name, 0o700)
        before_mode = os.stat(outside.name).st_mode & 0o777
        os.symlink(outside.name, os.path.join(self.tmp.name, "terminal-output"))
        raw = "line\n" * 8000
        with mock.patch("tools.run_terminal.time.time", return_value=self.now):
            expire_terminal_output(self.tmp.name, now=self.now)
            shown = _present_stream("STDOUT", raw, self.tmp.name)
        self.assertTrue(os.path.isfile(victim))
        self.assertEqual(os.listdir(outside.name), ["terminal-stdout-old.txt"])
        self.assertEqual(os.stat(outside.name).st_mode & 0o777, before_mode)
        self.assertNotIn("saved to", shown)
        self.assertTrue(os.path.islink(os.path.join(self.tmp.name, "terminal-output")))

    def test_symlinked_entry_inside_terminal_output_is_not_followed(self):
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        victim = os.path.join(outside.name, "secret.txt")
        week = 7 * 24 * 3600
        self._write(victim, week + 60, "secret")
        folder = os.path.join(self.tmp.name, "terminal-output")
        os.makedirs(folder, exist_ok=True)
        os.symlink(victim, os.path.join(folder, "terminal-stdout-link.txt"))
        expire_terminal_output(self.tmp.name, now=self.now)
        self.assertTrue(os.path.isfile(victim))
        self.assertTrue(os.path.islink(os.path.join(folder, "terminal-stdout-link.txt")))

    def test_tick_start_expires_old_terminal_output(self):
        previous = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.addCleanup(
            lambda: os.environ.__setitem__("MARMOT_SANDBOX", previous)
            if previous is not None
            else os.environ.pop("MARMOT_SANDBOX", None)
        )
        store = MindStore(self.tmp.name, "ada")
        store.set_config("llm_base_url", "http://127.0.0.1:8000/v1")
        store.set_config("llm_model", "test-model")
        old = os.path.join(store.workspace_dir, "terminal-output", "terminal-stdout-old.txt")
        keeper = os.path.join(store.workspace_dir, "notes.txt")
        week = 7 * 24 * 3600
        self._write(old, week + 90, "old")
        self._write(keeper, week + 90, "keep")
        rt = MindRuntime(store, "You are a mind.", lambda: {})
        with mock.patch("tools.run_terminal.time.time", return_value=self.now):
            with mock.patch("minds.run_think_loop", return_value="turns=1 reply=no"):
                rt.run_tick()
        self.assertFalse(os.path.exists(old))
        self.assertTrue(os.path.isfile(keeper))

    def test_tick_survives_unlink_permission_error(self):
        previous = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.addCleanup(
            lambda: os.environ.__setitem__("MARMOT_SANDBOX", previous)
            if previous is not None
            else os.environ.pop("MARMOT_SANDBOX", None)
        )
        store = MindStore(self.tmp.name, "ada")
        store.set_config("llm_base_url", "http://127.0.0.1:8000/v1")
        store.set_config("llm_model", "test-model")
        old = os.path.join(store.workspace_dir, "terminal-output", "terminal-stdout-old.txt")
        week = 7 * 24 * 3600
        self._write(old, week + 90, "old")
        rt = MindRuntime(store, "You are a mind.", lambda: {})
        with mock.patch("tools.run_terminal.time.time", return_value=self.now):
            with mock.patch("tools.run_terminal.os.unlink", side_effect=PermissionError("denied")):
                with mock.patch("minds.run_think_loop", return_value="turns=1 reply=no"):
                    status, again = rt.run_tick()
        self.assertEqual(status, "turns=1 reply=no")
        self.assertFalse(again)
        self.assertTrue(os.path.isfile(old))
