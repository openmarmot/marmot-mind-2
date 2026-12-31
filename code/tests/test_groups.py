import json
import os
import tempfile
import unittest

from app import create_app
from auth_support import login_client, make_authed_app
from groups import (
    assign_mind,
    create_group,
    delete_group,
    group_id_for,
    groups_from_settings,
    parse_group_name,
    prune_mind_groups,
    rename_group,
    reorder_groups,
)


class GroupHelperTests(unittest.TestCase):
    def test_parse_group_name(self):
        self.assertEqual(parse_group_name("  core   team "), "core team")
        with self.assertRaises(ValueError):
            parse_group_name("   ")
        with self.assertRaises(ValueError):
            parse_group_name(12)
        with self.assertRaises(ValueError):
            parse_group_name("x" * 41)

    def test_unknown_assignment_is_ungrouped(self):
        data = {
            "groups": [{"id": "g_aaa", "name": "core team"}],
            "mind_groups": {"ada": "g_missing", "bea": "g_aaa"},
        }
        self.assertIsNone(group_id_for(data, "ada"))
        self.assertEqual(group_id_for(data, "Bea"), "g_aaa")
        self.assertEqual(groups_from_settings(data), [{"id": "g_aaa", "name": "core team"}])


class GroupApiTests(unittest.TestCase):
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

    def _settings(self):
        path = os.path.join(self.tmp.name, "settings.json")
        if not os.path.isfile(path):
            return {}
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    def _mind(self, username):
        listed = self.client.get("/api/minds").get_json()["minds"]
        return next(m for m in listed if m["username"] == username)

    def test_page_includes_group_controls(self):
        html = self.client.get("/").get_data(as_text=True)
        self.assertIn("New group", html)
        self.assertIn('id="group-form"', html)
        self.assertIn('id="m-group"', html)
        self.assertIn("Move to group", html)
        self.assertIn("Ungrouped", html)

    def test_existing_minds_start_ungrouped(self):
        created = self.client.post("/api/minds", json={"username": "Ada"})
        self.assertEqual(created.status_code, 201)
        self.assertIsNone(created.get_json()["mind"]["group_id"])
        listed = self.client.get("/api/minds").get_json()
        self.assertEqual(listed["groups"], [])
        self.assertIsNone(listed["minds"][0]["group_id"])
        self.assertEqual(self.client.get("/api/groups").get_json()["groups"], [])

    def test_create_rename_reorder_and_assign(self):
        self.client.post("/api/minds", json={"username": "Ada"})
        self.client.post("/api/minds", json={"username": "Bea"})
        core = self.client.post("/api/groups", json={"name": "core team"})
        self.assertEqual(core.status_code, 201, core.get_data(as_text=True))
        core_id = core.get_json()["group"]["id"]
        game = self.client.post("/api/groups", json={"name": "ACS Game"})
        self.assertEqual(game.status_code, 201)
        game_id = game.get_json()["group"]["id"]

        moved = self.client.post("/api/minds/Ada/group", json={"group_id": core_id})
        self.assertEqual(moved.status_code, 200)
        self.assertEqual(moved.get_json()["mind"]["group_id"], core_id)
        self.client.post("/api/minds/Bea/group", json={"group_id": game_id})

        renamed = self.client.post(f"/api/groups/{core_id}", json={"name": "Core Team"})
        self.assertEqual(renamed.status_code, 200)
        self.assertEqual(renamed.get_json()["group"]["name"], "Core Team")

        reordered = self.client.post("/api/groups/reorder", json={"ids": [game_id, core_id]})
        self.assertEqual(reordered.status_code, 200)
        self.assertEqual([g["id"] for g in reordered.get_json()["groups"]], [game_id, core_id])

        listed = self.client.get("/api/minds").get_json()
        by_name = {m["username"]: m["group_id"] for m in listed["minds"]}
        self.assertEqual(by_name["Ada"], core_id)
        self.assertEqual(by_name["Bea"], game_id)
        self.assertEqual([g["name"] for g in listed["groups"]], ["ACS Game", "Core Team"])

        ungrouped = self.client.post("/api/minds/Ada/group", json={"group_id": None})
        self.assertEqual(ungrouped.status_code, 200)
        self.assertIsNone(ungrouped.get_json()["mind"]["group_id"])
        self.assertIsNone(self._mind("Ada")["group_id"])
        self.assertEqual(self._mind("Bea")["group_id"], game_id)

    def test_delete_group_ungroups_minds_and_keeps_them(self):
        self.client.post("/api/minds", json={"username": "Ada"})
        self.client.post("/api/minds", json={"username": "Bea"})
        group = self.client.post("/api/groups", json={"name": "core team"}).get_json()["group"]
        self.client.post("/api/minds/Ada/group", json={"group_id": group["id"]})
        self.client.post("/api/minds/Bea/group", json={"group_id": group["id"]})

        deleted = self.client.delete(f"/api/groups/{group['id']}")
        self.assertEqual(deleted.status_code, 200)
        body = deleted.get_json()
        self.assertEqual(body["groups"], [])
        names = sorted(m["username"] for m in body["minds"])
        self.assertEqual(names, ["Ada", "Bea"])
        for mind in body["minds"]:
            self.assertIsNone(mind["group_id"])
        self.assertEqual(self.client.get("/api/minds/Ada").status_code, 200)
        self.assertEqual(self.client.get("/api/minds/Bea").status_code, 200)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp.name, "minds", "Ada", "mind.db")))
        self.assertTrue(os.path.isfile(os.path.join(self.tmp.name, "minds", "Bea", "mind.db")))

    def test_validation_and_missing_targets(self):
        self.assertEqual(self.client.post("/api/groups", json={}).status_code, 400)
        self.assertEqual(self.client.post("/api/groups", json={"name": "  "}).status_code, 400)
        self.assertEqual(self.client.post("/api/groups", json={"name": 3}).status_code, 400)
        first = self.client.post("/api/groups", json={"name": "core team"})
        self.assertEqual(first.status_code, 201)
        dup = self.client.post("/api/groups", json={"name": "Core Team"})
        self.assertEqual(dup.status_code, 409)
        gid = first.get_json()["group"]["id"]
        self.assertEqual(
            self.client.post("/api/groups/missing", json={"name": "other"}).status_code,
            404,
        )
        self.assertEqual(self.client.delete("/api/groups/missing").status_code, 404)
        self.assertEqual(
            self.client.post("/api/groups/reorder", json={"ids": [gid, "nope"]}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/groups/reorder", json={"ids": []}).status_code,
            400,
        )
        self.client.post("/api/minds", json={"username": "Ada"})
        self.assertEqual(
            self.client.post("/api/minds/Ada/group", json={}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/minds/Ada/group", json={"group_id": "missing"}).status_code,
            404,
        )
        self.assertEqual(
            self.client.post("/api/minds/Nobody/group", json={"group_id": None}).status_code,
            404,
        )
        self.assertEqual(
            self.client.post("/api/minds/Ada/group", json={"group_id": 4}).status_code,
            400,
        )

    def test_groups_survive_reload_and_settings_save(self):
        self.client.post("/api/minds", json={"username": "Ada"})
        group = self.client.post("/api/groups", json={"name": "core team"}).get_json()["group"]
        self.client.post("/api/minds/Ada/group", json={"group_id": group["id"]})
        saved = self.client.post("/api/settings", json={"display_name": "Andrew"})
        self.assertEqual(saved.status_code, 200)
        stored = self._settings()
        self.assertEqual(stored["groups"][0]["name"], "core team")
        self.assertEqual(stored["mind_groups"]["ada"], group["id"])

        again = create_app(self.tmp.name, config_dir=self.config.name)
        again.config["TESTING"] = True
        client = login_client(again.test_client())
        listed = client.get("/api/minds").get_json()
        self.assertEqual(listed["groups"][0]["id"], group["id"])
        self.assertEqual(listed["groups"][0]["name"], "core team")
        ada = next(m for m in listed["minds"] if m["username"] == "Ada")
        self.assertEqual(ada["group_id"], group["id"])

    def test_deleting_a_mind_clears_its_assignment(self):
        self.client.post("/api/minds", json={"username": "Ada"})
        group = self.client.post("/api/groups", json={"name": "core team"}).get_json()["group"]
        self.client.post("/api/minds/Ada/group", json={"group_id": group["id"]})
        gone = self.client.delete("/api/minds/Ada")
        self.assertEqual(gone.status_code, 200)
        stored = self._settings()
        self.assertNotIn("ada", stored.get("mind_groups") or {})
        self.assertEqual(stored["groups"][0]["id"], group["id"])
        listed = self.client.get("/api/minds").get_json()
        self.assertEqual(listed["minds"], [])
        self.assertEqual(listed["groups"][0]["id"], group["id"])

    def test_helper_roundtrip_on_a_settings_dict(self):
        data = {}
        group = create_group(data, "core team")
        assign_mind(data, "Ada", group["id"])
        rename_group(data, group["id"], "Core Team")
        other = create_group(data, "ACS Game")
        reorder_groups(data, [other["id"], group["id"]])
        self.assertEqual([g["name"] for g in data["groups"]], ["ACS Game", "Core Team"])
        delete_group(data, group["id"])
        self.assertIsNone(group_id_for(data, "Ada"))
        self.assertEqual(data["groups"][0]["id"], other["id"])
        assign_mind(data, "Bea", other["id"])
        self.assertTrue(prune_mind_groups(data, []))
        self.assertEqual(data.get("mind_groups"), None)


if __name__ == "__main__":
    unittest.main()
