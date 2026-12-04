import json
import tempfile
import unittest

from tools.context import ToolContext
from tools.run_terminal import _present_stream, digest_json, execute_run_terminal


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
        name = shown.split("saved to ", 1)[1].split(".", 1)[0] + ".json"
        with open(f"{tmp.name}/{name}", encoding="utf-8") as f:
            saved = f.read()
        self.assertEqual(json.loads(saved), payload)

    def test_large_plain_text_is_a_preview_plus_a_file(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = "line\n" * 8000
        shown = _present_stream("STDOUT", raw, tmp.name)
        self.assertIn("saved to", shown)
        self.assertIn("Do not run the same command again", shown)
        self.assertNotIn("characters of JSON", shown)
        self.assertLess(len(shown), 4000)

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
