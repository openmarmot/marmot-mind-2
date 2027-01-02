import json
import os
import tempfile
import unittest
from unittest import mock

from tools.context import ToolContext
from tools.run_terminal import (
    _present_stream,
    digest_json,
    execute_run_terminal,
    expire_terminal_output,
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
        shown = _present_stream("STDOUT", raw, tmp.name, sandbox=True)
        self.assertIn("characters of JSON, saved to", shown)
        self.assertIn("/workspace/terminal-output/", shown)
        self.assertIn("Do not run the same command again.", shown)
        self.assertIn("/api/r29", shown)
        self.assertNotIn("z" * 80, shown)
        name = shown.split("/workspace/terminal-output/", 1)[1].split(".", 1)[0] + ".json"
        with open(os.path.join(tmp.name, "terminal-output", name), encoding="utf-8") as f:
            saved = f.read()
        self.assertEqual(json.loads(saved), payload)
        self.assertFalse(
            any(
                n.startswith("terminal-") and n != "terminal-output"
                for n in os.listdir(tmp.name)
            )
        )

    def test_large_plain_text_is_a_preview_plus_a_file(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = "line\n" * 8000
        shown = _present_stream("STDOUT", raw, tmp.name, sandbox=False)
        self.assertIn("saved to", shown)
        self.assertIn("terminal-output", shown)
        self.assertIn("Do not run the same command again", shown)
        self.assertNotIn("characters of JSON", shown)
        self.assertLess(len(shown), 4000)
        saved = os.listdir(os.path.join(tmp.name, "terminal-output"))
        self.assertEqual(len(saved), 1)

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
        self.assertTrue(os.path.isdir(os.path.join(tmp.name, "terminal-output")))


class TerminalOutputExpiryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "terminal-output")
        os.makedirs(self.out)
        self.now = 1_800_000_000.0

    def _write(self, folder, name, age_seconds, body="x"):
        path = os.path.join(folder, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(body)
        stamp = self.now - age_seconds
        os.utime(path, (stamp, stamp))
        return path

    def test_deletes_only_old_files_in_terminal_output(self):
        old = self._write(self.out, "terminal-stdout-old.txt", 8 * 24 * 3600)
        recent = self._write(self.out, "terminal-stdout-new.txt", 2 * 24 * 3600)
        top = self._write(self.tmp.name, "terminal-stdout-legacy.txt", 30 * 24 * 3600)
        notes = self._write(self.tmp.name, "notes.txt", 30 * 24 * 3600)
        nested_dir = os.path.join(self.out, "keep-dir")
        os.makedirs(nested_dir)
        nested = self._write(nested_dir, "nested.txt", 30 * 24 * 3600)
        expire_terminal_output(self.tmp.name, now=self.now)
        self.assertFalse(os.path.exists(old))
        self.assertTrue(os.path.isfile(recent))
        self.assertTrue(os.path.isfile(top))
        self.assertTrue(os.path.isfile(notes))
        self.assertTrue(os.path.isfile(nested))

    def test_writing_a_new_spill_expires_old_files(self):
        old = self._write(self.out, "terminal-stdout-old.txt", 8 * 24 * 3600)
        raw = "line\n" * 8000
        with mock.patch("tools.run_terminal.time.time", return_value=self.now):
            shown = _present_stream("STDOUT", raw, self.tmp.name, sandbox=True)
        self.assertIn("/workspace/terminal-output/", shown)
        self.assertFalse(os.path.exists(old))
        kept = [
            name for name in os.listdir(self.out)
            if name.startswith("terminal-stdout-")
        ]
        self.assertEqual(len(kept), 1)

    def test_cleanup_failure_does_not_break_the_write(self):
        old = self._write(self.out, "terminal-stdout-old.txt", 8 * 24 * 3600)
        raw = "line\n" * 8000
        with mock.patch("tools.run_terminal.os.remove", side_effect=PermissionError("root")):
            shown = _present_stream("STDOUT", raw, self.tmp.name, sandbox=True)
        self.assertIn("saved to", shown)
        self.assertTrue(os.path.isfile(old))
        self.assertGreater(len(os.listdir(self.out)), 1)

    def test_does_not_follow_a_symlink_out_of_the_folder(self):
        outside = self._write(self.tmp.name, "secret.txt", 30 * 24 * 3600, body="keep")
        link = os.path.join(self.out, "escape.txt")
        os.symlink(outside, link)
        expire_terminal_output(self.tmp.name, now=self.now)
        self.assertTrue(os.path.isfile(outside))
        self.assertTrue(os.path.islink(link))
