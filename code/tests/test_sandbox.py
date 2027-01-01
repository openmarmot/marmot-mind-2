"""Container lifecycle, exec routing, and mount isolation. The runtime is mocked."""

import io
import json
import os
import tempfile
import unittest
from unittest import mock

from PIL import Image

import sandbox as sandbox_mod
from app import create_app
from auth_support import make_authed_app
from attachments import store_upload
from minds import MindManager
from sandbox import (
    IMAGE_BASE,
    Sandbox,
    SandboxConfig,
    ShellResult,
    classify_runtime_failure,
    container_name,
    mind_container_status,
    to_container_path,
)
from storage import MindStore
from tools.attach_file import execute_attach_file
from tools.context import ToolContext
from tools.chat_history import execute_read_chat
from tools.look_at_image import execute_look_at_image
from tools.run_terminal import execute_run_terminal
from tools.web_search import execute_web_search


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (1, 2, 3)).save(buf, format="PNG")
    return buf.getvalue()


class FakeRunner:
    def __init__(self, state="missing"):
        self.state = state
        self.calls = []
        self.inputs = []
        self.shell_stdout = "hello\n"
        self.exec_bytes_out = b""

    def run(self, argv, timeout, input_bytes=None, binary=False):
        self.calls.append(list(argv))
        if input_bytes is not None:
            self.inputs.append(input_bytes)
        sub = argv[1]
        if sub == "inspect":
            return self._inspect()
        if sub == "image":
            payload = {
                "Id": "sha256:abcdef1234567890",
                "Created": "2026-12-01T00:00:00.123456789Z",
                "Config": {"Labels": {"org.marmot.base": "fedora:latest"}},
            }
            return 0, json.dumps(payload), "", False
        if sub == "create":
            if self.state != "missing":
                return 1, "", "Conflict. The container name is already in use", False
            self.state = "stopped"
            return 0, "id\n", "", False
        if sub == "start":
            self.state = "running"
            return 0, "", "", False
        if sub == "rm":
            self.state = "missing"
            return 0, name_line(argv), "", False
        if sub == "exec":
            if binary:
                return 0, self.exec_bytes_out, "", False
            return 0, self.shell_stdout, "", False
        return 1, "", f"unexpected {' '.join(argv[:4])}", False

    def exec_command(self, argv, timeout, kill_argv=None):
        self.calls.append(list(argv))
        self.calls.append(list(kill_argv or []))
        return ShellResult(0, self.shell_stdout, "", False)

    def _inspect(self):
        if self.state == "timeout":
            return 124, "", "", True
        if self.state == "daemon":
            return (
                1,
                "",
                "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. "
                "Is the docker daemon running?",
                False,
            )
        if self.state == "missing":
            return 1, "", "Error: No such object: marmot-mind-x", False
        status = "running" if self.state == "running" else "exited"
        started = "2026-12-10T18:00:01.000000000Z"
        if self.state == "created":
            status = "created"
            started = "0001-01-01T00:00:00Z"
        elif self.state == "stopped":
            status = "exited"
        payload = {
            "Created": "2026-12-10T18:00:00.123456789Z",
            "Image": "sha256:abcdef1234567890ffff",
            "Config": {"Image": "marmot-mind:sandbox"},
            "State": {"Status": status, "StartedAt": started},
            "HostConfig": {
                "NanoCpus": 1_000_000_000,
                "Memory": 1024 ** 3,
                "PidsLimit": 512,
            },
        }
        return 0, json.dumps(payload), "", False


def name_line(argv):
    return argv[-1]


def _subs(calls):
    return [c[1] for c in calls if len(c) > 1]


class CommandShapeTests(unittest.TestCase):
    def test_create_mounts_only_the_workspace_and_runs_as_root(self):
        sb = Sandbox(SandboxConfig())
        argv = sb.create_argv("marmot-mind-ada", "/data/minds/ada/workspace")
        mounts = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--mount"]
        self.assertEqual(
            mounts,
            ["type=bind,src=/data/minds/ada/workspace,dst=/workspace"],
        )
        self.assertNotIn("-v", argv)
        self.assertNotIn("--user", argv)
        self.assertNotIn("--rm", argv)
        self.assertNotIn("--privileged", argv)
        self.assertNotIn("--network", argv)
        self.assertNotIn("--read-only", argv)
        blob = " ".join(argv)
        self.assertNotIn("mind.db", blob)
        self.assertNotIn("docker.sock", blob)
        self.assertNotIn("/data/minds/ada/memory", blob)
        self.assertNotIn("/data/minds/other", blob)
        self.assertIn("--cpus", argv)
        self.assertIn("1", argv)
        self.assertIn("--memory", argv)
        self.assertIn("1g", argv)
        self.assertIn("--pids-limit", argv)
        self.assertIn("512", argv)
        self.assertIn("--init", argv)
        self.assertEqual(argv[-3:], ["marmot-mind:sandbox", "sleep", "infinity"])

    def test_network_hook_is_off_unless_configured(self):
        hooked = Sandbox(SandboxConfig(network="none")).create_argv(
            "marmot-mind-ada", "/data/minds/ada/workspace"
        )
        self.assertEqual(hooked[hooked.index("--network") + 1], "none")
        plain = Sandbox(SandboxConfig(network="")).create_argv(
            "marmot-mind-ada", "/data/minds/ada/workspace"
        )
        self.assertNotIn("--network", plain)

    def test_exec_argv_stays_inside_the_container(self):
        sb = Sandbox(SandboxConfig())
        with mock.patch.dict(os.environ, {"MARMOT_SENTINEL_SECRET": "hunter2-secret"}):
            argv = sb.shell_argv("marmot-mind-ada", "echo hi", "abc123")
        blob = " ".join(argv)
        self.assertNotIn("hunter2-secret", blob)
        self.assertNotIn("mind.db", blob)
        self.assertNotIn("/data/minds", blob)
        self.assertIn("-w", argv)
        self.assertIn("/workspace", argv)
        self.assertEqual(argv[-3:], ["bash", "-c", "echo hi"])
        self.assertIn("marmot-mind-ada", argv)
        self.assertIn("PIP_BREAK_SYSTEM_PACKAGES=1", blob)

    def test_relative_paths_land_in_the_workspace(self):
        self.assertEqual(to_container_path("notes.txt"), "/workspace/notes.txt")
        self.assertEqual(to_container_path("/etc/passwd"), "/etc/passwd")
        self.assertEqual(to_container_path("file:///etc/passwd"), "/etc/passwd")
        self.assertEqual(to_container_path("../mind.db"), "/mind.db")

    def test_runtime_failure_classes(self):
        self.assertEqual(classify_runtime_failure("Error: No such object: x"), "missing")
        self.assertEqual(
            classify_runtime_failure("Cannot connect to the Docker daemon"),
            "unavailable",
        )
        self.assertEqual(classify_runtime_failure("something else broke"), "unknown")

    def test_image_base_matches_the_dockerfile(self):
        path = os.path.join(os.path.dirname(__file__), "..", "..", "sandbox", "Dockerfile")
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn("FROM fedora:latest", text)
        self.assertIn('org.marmot.base="fedora:latest"', text)
        self.assertEqual(IMAGE_BASE, "fedora:latest")
        self.assertIn("PIP_BREAK_SYSTEM_PACKAGES=1", text)
        self.assertIn("PIP_ROOT_USER_ACTION=ignore", text)
        self.assertIn("break-system-packages = true", text)
        for package in ("python3", "python3-pip", "git", "curl", "wget", "gcc", "make"):
            self.assertIn(package, text)
        self.assertNotIn("apt-get", text)
        for line in text.splitlines():
            self.assertFalse(line.strip().startswith("USER "))


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        sandbox_mod._IMAGE_CACHE.clear()
        self.fake = FakeRunner()
        self.sb = Sandbox(SandboxConfig(), runner=self.fake)
        self.workspace = os.path.join(self.tmp.name, "ada", "workspace")

    def test_missing_container_is_created_and_started_once(self):
        self.sb.ensure_running("ada", self.workspace)
        self.assertEqual(_subs(self.fake.calls), ["inspect", "create", "start"])
        self.sb.ensure_running("ada", self.workspace)
        self.assertEqual(_subs(self.fake.calls), ["inspect", "create", "start", "inspect"])
        self.assertNotIn("rm", _subs(self.fake.calls))

    def test_stopped_container_is_started_and_not_recreated(self):
        self.fake.state = "stopped"
        self.sb.ensure_running("ada", self.workspace)
        self.assertEqual(_subs(self.fake.calls), ["inspect", "start"])

    def test_running_container_is_left_alone(self):
        self.fake.state = "running"
        self.sb.ensure_running("ada", self.workspace)
        self.assertEqual(_subs(self.fake.calls), ["inspect"])

    def test_ensure_created_does_not_start_or_recreate(self):
        self.sb.ensure_created("ada", self.workspace)
        self.assertEqual(_subs(self.fake.calls), ["inspect", "create"])
        self.sb.ensure_created("ada", self.workspace)
        self.assertEqual(_subs(self.fake.calls), ["inspect", "create", "inspect"])

    def test_remove_uses_rm_force(self):
        self.fake.state = "running"
        self.sb.remove("ada")
        rm = next(c for c in self.fake.calls if c[1] == "rm")
        self.assertIn("-f", rm)
        self.assertIn(container_name("ada"), rm)

    def test_shell_is_exec_not_a_host_process(self):
        ctx = ToolContext(self.workspace)
        ctx.sandbox = self.sb
        ctx.mind_name = "ada"
        with mock.patch("tools.run_terminal.subprocess.Popen") as popen:
            out = execute_run_terminal(ctx, "echo hi")
            popen.assert_not_called()
        self.assertIn("Exit code: 0", out)
        self.assertIn("hello", out)
        execs = [c for c in self.fake.calls if len(c) > 1 and c[1] == "exec"]
        self.assertTrue(execs)
        argv = execs[0]
        self.assertIn("/workspace", argv)
        self.assertIn("echo hi", argv)
        self.assertNotIn(self.workspace, argv)
        self.assertNotIn("mind.db", " ".join(argv))
        self.assertIn("inspect", _subs(self.fake.calls))
        self.assertIn("create", _subs(self.fake.calls))

    def test_unavailable_runtime_fails_the_tool(self):
        self.fake.state = "daemon"
        ctx = ToolContext(self.workspace)
        ctx.sandbox = self.sb
        ctx.mind_name = "ada"
        with mock.patch("tools.run_terminal.subprocess.Popen") as popen:
            out = execute_run_terminal(ctx, "echo hi")
            popen.assert_not_called()
        self.assertIn("sandbox unavailable", out)
        self.assertIn("MARMOT_SANDBOX=off", out)
        self.assertNotIn("Exit code", out)
        self.assertNotIn("exec", _subs(self.fake.calls))


class ToolRoutingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        sandbox_mod._IMAGE_CACHE.clear()
        self.store = MindStore(self.tmp.name, "ada")
        self.fake = FakeRunner(state="running")
        self.sb = Sandbox(SandboxConfig(), runner=self.fake)
        self.ctx = ToolContext(self.store.workspace_dir, brave_api_key="super-secret-key", store=self.store)
        self.ctx.sandbox = self.sb
        self.ctx.mind_name = "ada"

    def test_upload_is_read_in_the_container(self):
        rec = store_upload(self.store, _png_bytes(), "shot.png")
        self.assertTrue(rec["path"].startswith(os.path.abspath(self.store.uploads_dir) + os.sep))
        container = "/workspace/uploads/" + os.path.basename(rec["path"])
        with open(rec["path"], "rb") as handle:
            self.fake.exec_bytes_out = handle.read()
        with mock.patch("tools.look_at_image._load_path", side_effect=AssertionError("host open")):
            out = execute_look_at_image(self.ctx, container)
        self.assertNotIn("host open", out)
        self.assertIn('"status": "ok"', out)
        execs = [c for c in self.fake.calls if len(c) > 1 and c[1] == "exec"]
        self.assertTrue(any(container in c for c in execs))

    def test_a_host_upload_path_is_not_opened_on_the_host(self):
        rec = store_upload(self.store, b"hello file", "notes.txt")
        self.fake.exec_bytes_out = b"not-an-image"
        with mock.patch("tools.look_at_image._load_path", side_effect=AssertionError("host open")):
            out = execute_look_at_image(self.ctx, rec["path"])
        self.assertNotIn("host open", out)
        self.assertIn("error", out)
        execs = [c for c in self.fake.calls if len(c) > 1 and c[1] == "exec"]
        self.assertTrue(any(rec["path"] in c for c in execs))
        # A path that climbs out of uploads is just another container path.
        # It is not opened on the host.
        escaped = os.path.join(self.store.uploads_dir, "..", "mind.db")
        self.fake.calls.clear()
        with mock.patch("tools.look_at_image._load_path", side_effect=AssertionError("host open")):
            out = execute_look_at_image(self.ctx, escaped)
        self.assertNotIn("host open", out)
        execs = [c for c in self.fake.calls if len(c) > 1 and c[1] == "exec"]
        self.assertTrue(any(os.path.normpath(escaped) in c for c in execs))

    def test_chat_names_the_container_upload_path(self):
        rec = store_upload(self.store, b"hello file", "notes.txt")
        self.store.add_message("human", "see this", [rec])
        with mock.patch.dict(os.environ, {"MARMOT_SANDBOX": "on"}):
            text = execute_read_chat(self.ctx, None, 10)
        container = "/workspace/uploads/" + os.path.basename(rec["path"])
        self.assertIn(container, text)
        self.assertNotIn(rec["path"], text)

    def test_workspace_image_is_read_in_the_container(self):
        self.fake.exec_bytes_out = _png_bytes()
        with mock.patch("tools.look_at_image._load_path", side_effect=AssertionError("host open")):
            out = execute_look_at_image(self.ctx, "chart.png")
        self.assertNotIn("host open", out)
        self.assertIn('"status": "ok"', out)
        execs = [c for c in self.fake.calls if len(c) > 1 and c[1] == "exec"]
        self.assertTrue(any("/workspace/chart.png" in c for c in execs))

    def test_database_path_is_not_opened_on_the_host(self):
        self.fake.exec_bytes_out = b"not-an-image"
        with mock.patch("tools.look_at_image._load_path", side_effect=AssertionError("host open")):
            out = execute_look_at_image(self.ctx, self.store.db_path)
        self.assertNotIn("host open", out)
        self.assertIn("error", out)
        execs = [c for c in self.fake.calls if len(c) > 1 and c[1] == "exec"]
        self.assertTrue(any(self.store.db_path in c for c in execs))

    def test_attach_file_stores_the_upload_and_names_the_container_path(self):
        self.fake.exec_bytes_out = b"notes from the container"
        out = execute_attach_file(self.ctx, "notes.txt")
        body = json.loads(out)
        self.assertEqual(body["status"], "attached")
        saved = os.listdir(self.store.uploads_dir)
        self.assertEqual(len(saved), 1)
        self.assertEqual(body["path"], "/workspace/uploads/" + saved[0])
        self.assertNotIn(self.tmp.name, body["path"])
        with open(os.path.join(self.store.uploads_dir, saved[0]), "rb") as handle:
            self.assertEqual(handle.read(), b"notes from the container")
        self.assertTrue(os.path.dirname(os.path.join(self.store.uploads_dir, saved[0])).startswith(
            os.path.abspath(self.store.workspace_dir)
        ))

    def test_web_search_runs_in_the_container_and_keeps_the_key_off_the_argv(self):
        self.fake.exec_bytes_out = (
            b'200\napplication/json\n\n'
            b'{"web":{"results":[{"title":"Marmot","url":"https://example.com","description":"a"}]}}'
        )
        with mock.patch("tools.web_search.requests.get") as get:
            out = execute_web_search(self.ctx, "marmots")
            get.assert_not_called()
        self.assertIn("Marmot", out)
        blob = json.dumps(self.fake.calls)
        self.assertNotIn("super-secret-key", blob)
        self.assertTrue(self.fake.inputs)
        self.assertIn(b"super-secret-key", self.fake.inputs[-1])


class MindLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fake = FakeRunner()

    def test_creating_a_mind_creates_a_stopped_container(self):
        with mock.patch.dict(os.environ, {"MARMOT_SANDBOX": "on"}):
            with mock.patch("sandbox.make_runner", return_value=self.fake):
                mgr = MindManager(self.tmp.name, "prompt", lambda: {})
                mgr.create("Ada")
                self.assertEqual(_subs(self.fake.calls), ["inspect", "create"])
                create = next(c for c in self.fake.calls if c[1] == "create")
                mount = create[create.index("--mount") + 1]
                self.assertTrue(mount.endswith("/Ada/workspace,dst=/workspace") or mount.endswith(
                    os.path.join("Ada", "workspace") + ",dst=/workspace"
                ))
                self.assertNotIn("mind.db", " ".join(create))
                self.assertNotIn("rm", _subs(self.fake.calls))
                mgr.delete("Ada")
                self.assertIn("rm", _subs(self.fake.calls))
                rm = next(c for c in self.fake.calls if c[1] == "rm")
                self.assertIn("-f", rm)
                self.assertIn("marmot-mind-Ada", rm)

    def test_loading_existing_minds_does_not_create_containers(self):
        MindStore(self.tmp.name, "old")
        with mock.patch.dict(os.environ, {"MARMOT_SANDBOX": "on"}):
            with mock.patch("sandbox.make_runner", return_value=self.fake) as make:
                mgr = MindManager(self.tmp.name, "prompt", lambda: {})
                mgr.load_existing()
                make.assert_not_called()
        self.assertEqual(self.fake.calls, [])
        self.assertIsNotNone(mgr.get("old"))


class ContainerStatusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        sandbox_mod._IMAGE_CACHE.clear()
        self._sandbox = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.config = tempfile.TemporaryDirectory()
        self.addCleanup(self.config.cleanup)
        self.flask, self.client, _ = make_authed_app(self.tmp.name, self.config.name)
        created = self.client.post("/api/minds", json={"username": "Ada"})
        self.assertEqual(created.status_code, 201)

    def tearDown(self):
        if self._sandbox is None:
            os.environ.pop("MARMOT_SANDBOX", None)
        else:
            os.environ["MARMOT_SANDBOX"] = self._sandbox
        self.tmp.cleanup()

    def _status(self, state):
        fake = FakeRunner(state=state)
        with mock.patch.dict(os.environ, {"MARMOT_SANDBOX": "on"}):
            with mock.patch("sandbox.make_runner", return_value=fake):
                resp = self.client.get("/api/minds/Ada/container")
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        return resp.get_json(), fake

    def test_running(self):
        body, fake = self._status("running")
        self.assertEqual(body["state"], "running")
        self.assertEqual(body["label"], "Running")
        self.assertEqual(body["name"], "marmot-mind-Ada")
        self.assertEqual(body["image"], "marmot-mind:sandbox")
        self.assertEqual(body["base"], "fedora:latest")
        self.assertEqual(body["image_id"], "abcdef123456")
        self.assertEqual(body["created"], "2026-12-10T18:00:00.123Z")
        self.assertEqual(body["started"], "2026-12-10T18:00:01.000Z")
        self.assertEqual(body["limits"], {"cpus": "1", "memory": "1g", "pids": 512})
        self.assertEqual(fake.calls[0][0], "docker")
        self.assertEqual(fake.calls[0][1], "inspect")
        self.assertIn("{{json .}}", fake.calls[0])
        self.assertIn("marmot-mind-Ada", fake.calls[0])

    def test_stopped_created_container_has_not_started(self):
        body, _fake = self._status("created")
        self.assertEqual(body["state"], "stopped")
        self.assertEqual(body["label"], "Stopped")
        self.assertIn("Not started", body["detail"])
        self.assertIsNone(body["started"])

    def test_missing_will_be_recreated(self):
        body, _fake = self._status("missing")
        self.assertEqual(body["state"], "missing")
        self.assertEqual(body["label"], "Missing")
        self.assertIn("recreated on next use", body["detail"])
        self.assertEqual(body["base"], "fedora:latest")

    def test_runtime_unavailable_and_timeout(self):
        unavailable, _fake = self._status("daemon")
        self.assertEqual(unavailable["state"], "unavailable")
        self.assertEqual(unavailable["label"], "Runtime unavailable")
        self.assertIn("MARMOT_SANDBOX=off", unavailable["detail"])
        unknown, _fake = self._status("timeout")
        self.assertEqual(unknown["state"], "unknown")
        self.assertIn("did not answer", unknown["detail"])

    def test_off_and_unknown_mind(self):
        os.environ["MARMOT_SANDBOX"] = "off"
        body = mind_container_status("Ada")
        self.assertEqual(body["state"], "off")
        self.assertFalse(body["sandbox"])
        missing = self.client.get("/api/minds/nobody/container")
        self.assertEqual(missing.status_code, 404)

    def test_page_has_the_container_section(self):
        page = self.client.get("/")
        html = page.get_data(as_text=True)
        self.assertIn("container-state", html)
        self.assertIn("refreshContainer", html)
        self.assertIn("/container", html)
        self.assertIn("Container", html)


class OptOutTests(unittest.TestCase):
    def test_off_means_no_sandbox_object(self):
        with mock.patch.dict(os.environ, {"MARMOT_SANDBOX": "off"}):
            self.assertIsNone(sandbox_mod.configured_sandbox())
        with mock.patch.dict(os.environ, {"MARMOT_SANDBOX": "on"}):
            with mock.patch("sandbox.make_runner", return_value=FakeRunner()):
                sb = sandbox_mod.configured_sandbox()
                self.assertIsNotNone(sb)
                self.assertEqual(sb.config.runtime, "docker")


if __name__ == "__main__":
    unittest.main()
