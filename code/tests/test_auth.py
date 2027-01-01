import json
import os
import stat
import tempfile
import time
import unittest

from app import create_app
from auth import (
    AuthError,
    LoginLimiter,
    SessionStore,
    assert_outside_repo,
    assert_password_policy,
    load_password_file,
    password_file_path,
    resolve_config_dir,
    verify_password,
    write_password_file,
)


TEST_PASSWORD = "correct-horse"
ORIGIN = {"Origin": "http://localhost"}


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


class PasswordFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "auth.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_write_and_verify(self):
        write_password_file(self.path, TEST_PASSWORD)
        self.assertTrue(verify_password(self.path, TEST_PASSWORD))
        self.assertFalse(verify_password(self.path, "wrong-password"))
        stored = load_password_file(self.path)
        self.assertEqual(stored["N"], 16384)
        self.assertEqual(stored["r"], 8)
        self.assertEqual(stored["p"], 1)
        self.assertEqual(stored["keylen"], 32)
        self.assertEqual(len(stored["salt"]), 16)
        self.assertEqual(len(stored["hash"]), 32)
        with open(self.path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        self.assertEqual(raw["version"], 1)
        self.assertEqual(raw["algorithm"], "scrypt")
        self.assertEqual(_mode(self.path), 0o600)
        self.assertEqual(_mode(self.tmp.name), 0o700)

    def test_bad_parameters_are_rejected(self):
        write_password_file(self.path, TEST_PASSWORD)
        with open(self.path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        raw["N"] = 1024
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(raw, handle)
        with self.assertRaises(AuthError):
            load_password_file(self.path)
        with self.assertRaises(AuthError):
            verify_password(self.path, TEST_PASSWORD)

    def test_policy_limits(self):
        with self.assertRaises(AuthError):
            assert_password_policy("short")
        with self.assertRaises(AuthError):
            write_password_file(self.path, "1234567")
        assert_password_policy("12345678")
        write_password_file(self.path, "12345678")
        self.assertTrue(verify_password(self.path, "12345678"))
        too_long = "x" * 1025
        with self.assertRaises(AuthError):
            assert_password_policy(too_long)
        self.assertFalse(verify_password(self.path, too_long))
        write_password_file(self.path, "x" * 1024)
        self.assertTrue(verify_password(self.path, "x" * 1024))

    def test_in_repo_config_path_is_refused(self):
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        inside = os.path.join(repo, "data", "auth-config")
        with self.assertRaises(AuthError):
            assert_outside_repo(inside, "the config directory")
        with self.assertRaises(AuthError):
            resolve_config_dir(inside)
        with self.assertRaises(AuthError):
            create_app(self.tmp.name, config_dir=inside)


class SessionAndLimiterTests(unittest.TestCase):
    def test_session_expires(self):
        store = SessionStore(ttl_sec=12 * 60 * 60)
        token = store.create(now=1000)
        self.assertIsNotNone(store.get(token, now=1000 + 12 * 60 * 60 - 1))
        self.assertIsNone(store.get(token, now=1000 + 12 * 60 * 60))

    def test_rate_limit_backoff(self):
        limiter = LoginLimiter()
        now = 1_000_000.0
        for _ in range(4):
            self.assertEqual(limiter.check("1.2.3.4", now=now), (True, 0))
            self.assertIsNone(limiter.fail("1.2.3.4", now=now))
        blocked = limiter.fail("1.2.3.4", now=now)
        self.assertEqual(blocked, 2)
        ok, retry = limiter.check("1.2.3.4", now=now)
        self.assertFalse(ok)
        self.assertEqual(retry, 2)
        ok, retry = limiter.check("1.2.3.4", now=now + 2)
        self.assertTrue(ok)
        blocked = limiter.fail("1.2.3.4", now=now + 2)
        self.assertEqual(blocked, 4)


class AuthHttpTests(unittest.TestCase):
    def setUp(self):
        self.data = tempfile.TemporaryDirectory()
        self.config = tempfile.TemporaryDirectory()
        self._sandbox = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        write_password_file(password_file_path(self.config.name), TEST_PASSWORD)
        self.flask = create_app(self.data.name, config_dir=self.config.name)
        self.flask.config["TESTING"] = True
        self.client = self.flask.test_client()

    def tearDown(self):
        if self._sandbox is None:
            os.environ.pop("MARMOT_SANDBOX", None)
        else:
            os.environ["MARMOT_SANDBOX"] = self._sandbox
        self.data.cleanup()
        self.config.cleanup()

    def _login(self, password=TEST_PASSWORD, **kwargs):
        headers = dict(ORIGIN)
        headers.update(kwargs.pop("headers", {}))
        return self.client.post("/login", data={"password": password}, headers=headers, **kwargs)

    def test_unauthenticated_page_and_api_are_blocked(self):
        page = self.client.get("/")
        self.assertIn(page.status_code, (302, 303))
        self.assertTrue(page.headers["Location"].endswith("/login"))
        login = self.client.get("/login")
        self.assertEqual(login.status_code, 200)
        html = login.get_data(as_text=True)
        self.assertIn("Unlock", html)
        self.assertIn('name="password"', html)
        self.assertNotIn("Create a mind", html)
        api = self.client.get("/api/minds")
        self.assertEqual(api.status_code, 401)
        self.assertEqual(api.get_json()["error"], "Unauthorized")
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 401)
        posted = self.client.post("/api/minds", json={"username": "Ada"}, headers=ORIGIN)
        self.assertEqual(posted.status_code, 401)

    def test_login_sets_cookie_flags_and_logout_clears_it(self):
        bad = self._login("wrong-password")
        self.assertEqual(bad.status_code, 401)
        self.assertIn("Wrong password.", bad.get_data(as_text=True))

        ok = self._login()
        self.assertIn(ok.status_code, (302, 303))
        self.assertTrue(ok.headers["Location"].endswith("/"))
        cookie = ok.headers.get("Set-Cookie", "")
        self.assertIn("mm_session=", cookie)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Strict", cookie)
        self.assertIn("Path=/", cookie)
        self.assertIn("Max-Age=43200", cookie)
        self.assertNotIn("Secure", cookie)

        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Create a mind", page.get_data(as_text=True))
        minds = self.client.get("/api/minds")
        self.assertEqual(minds.status_code, 200)

        denied = self.client.post("/logout")
        self.assertEqual(denied.status_code, 403)

        out = self.client.post("/logout", headers=ORIGIN)
        self.assertIn(out.status_code, (302, 303))
        self.assertTrue(out.headers["Location"].endswith("/login"))
        cleared = out.headers.get("Set-Cookie", "")
        self.assertIn("mm_session=", cleared)
        self.assertTrue("Max-Age=0" in cleared or "Expires=" in cleared)
        self.assertEqual(self.client.get("/api/minds").status_code, 401)

    def test_session_expiry_http(self):
        self._login()
        token = self.client.get_cookie("mm_session").value
        store = self.flask.config["MARMOT_SESSIONS"]
        store._sessions[token]["expires_at"] = time.time() - 1
        self.assertEqual(self.client.get("/api/minds").status_code, 401)
        page = self.client.get("/")
        self.assertIn(page.status_code, (302, 303))

    def test_rate_limit_rejects_correct_password_while_blocked(self):
        for _ in range(5):
            failed = self._login("wrong-password")
            self.assertIn(failed.status_code, (401, 429))
        blocked = self._login(TEST_PASSWORD)
        self.assertEqual(blocked.status_code, 429)
        self.assertIn("Too many attempts", blocked.get_data(as_text=True))
        self.assertTrue(blocked.headers.get("Retry-After"))
        self.assertEqual(self.client.get("/api/minds").status_code, 401)

    def test_origin_check(self):
        missing = self.client.post("/login", data={"password": TEST_PASSWORD})
        self.assertEqual(missing.status_code, 403)
        wrong_host = self.client.post(
            "/login",
            data={"password": TEST_PASSWORD},
            headers={"Origin": "http://evil.example"},
        )
        self.assertEqual(wrong_host.status_code, 403)
        wrong_scheme = self.client.post(
            "/login",
            data={"password": TEST_PASSWORD},
            headers={"Origin": "https://localhost"},
        )
        self.assertEqual(wrong_scheme.status_code, 403)
        self._login()
        no_origin = self.client.post("/api/settings", json={"display_name": "Andrew"})
        self.assertEqual(no_origin.status_code, 403)
        ok = self.client.post(
            "/api/settings",
            json={"display_name": "Andrew"},
            headers=ORIGIN,
        )
        self.assertEqual(ok.status_code, 200)

    def test_security_headers(self):
        login = self.client.get("/login")
        self.assertEqual(login.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(login.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(login.headers.get("Referrer-Policy"), "same-origin")
        self.assertIn("frame-ancestors 'none'", login.headers.get("Content-Security-Policy", ""))

    def test_change_password_requires_current(self):
        self._login()
        bad = self.client.post(
            "/api/password",
            json={"current": "nope-nope", "next": "new-password"},
            headers=ORIGIN,
        )
        self.assertEqual(bad.status_code, 401)
        short = self.client.post(
            "/api/password",
            json={"current": TEST_PASSWORD, "next": "short"},
            headers=ORIGIN,
        )
        self.assertEqual(short.status_code, 400)
        changed = self.client.post(
            "/api/password",
            json={"current": TEST_PASSWORD, "next": "new-password"},
            headers=ORIGIN,
        )
        self.assertEqual(changed.status_code, 200)
        self.assertTrue(verify_password(password_file_path(self.config.name), "new-password"))
        self.client.post("/logout", headers=ORIGIN)
        old = self._login(TEST_PASSWORD)
        self.assertEqual(old.status_code, 401)
        fresh = self._login("new-password")
        self.assertIn(fresh.status_code, (302, 303))


if __name__ == "__main__":
    unittest.main()
