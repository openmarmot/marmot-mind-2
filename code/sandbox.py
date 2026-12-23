"""Per-mind containers for host-touching tools.

The harness (the think loop, LLM calls, Flask, and each mind's mind.db) stays
on the host. A mind's shell, file, and network tool calls run in one container
named marmot-mind-<name>. Only data/minds/<name>/workspace is mounted, at
/workspace. Chat uploads are files in that directory, at /workspace/uploads.
The container is created when the mind is created and removed when
the mind is deleted. If it is missing later, the next tool that needs it
creates it again. An existing container is never recreated, so packages
installed with dnf or pip stay in its writable layer.

The container is left running between wakes. A tool starts it if it is stopped.
It runs as root so the mind can install packages.

Create passes --init. The runtime init is PID 1 and reaps exited execs.
sleep infinity only keeps the container alive. Without an init, each
exited exec stays a zombie under sleep until the pids limit is full
and every fork fails.

Set MARMOT_SANDBOX=off to run those tools on the host instead. That is for
local development. The default is on.
"""

import json
import os
import secrets
import signal
import subprocess
import threading
import time

# start.sh reads the runtime and image through SandboxConfig.from_env.
# These defaults are the only copy.
IMAGE_NAME = "marmot-mind:sandbox"
IMAGE_BASE = "fedora:latest"
IMAGE_BASE_LABEL = "org.marmot.base"
WORKSPACE_MOUNT = "/workspace"
CONTAINER_PREFIX = "marmot-mind-"

INSPECT_TIMEOUT = 2.0
LIFECYCLE_TIMEOUT = 60.0
IMAGE_CACHE_SECONDS = 30.0

_OFF_VALUES = {"0", "off", "false", "no", "disabled"}

_IMAGE_LOCK = threading.Lock()
_IMAGE_CACHE: dict[str, tuple[float, dict]] = {}


class SandboxError(Exception):
    """The runtime answered, but the operation failed."""


class SandboxUnavailable(SandboxError):
    """The runtime binary is missing or the daemon is not reachable."""


class ShellResult:
    def __init__(self, returncode, stdout, stderr, timed_out=False):
        self.returncode = returncode
        self.stdout = stdout or ""
        self.stderr = stderr or ""
        self.timed_out = bool(timed_out)


class SandboxConfig:
    def __init__(
        self,
        enabled=True,
        runtime="docker",
        image=IMAGE_NAME,
        cpus="1",
        memory="1g",
        pids=512,
        network="",
    ):
        self.enabled = bool(enabled)
        self.runtime = (runtime or "docker").strip() or "docker"
        self.image = (image or IMAGE_NAME).strip() or IMAGE_NAME
        self.cpus = (cpus or "1").strip() or "1"
        self.memory = (memory or "1g").strip() or "1g"
        try:
            self.pids = int(pids)
        except (TypeError, ValueError):
            self.pids = 512
        if self.pids < 1:
            self.pids = 512
        self.network = (network or "").strip()

    @classmethod
    def from_env(cls) -> "SandboxConfig":
        flag = os.environ.get("MARMOT_SANDBOX", "on").strip().lower()
        return cls(
            enabled=flag not in _OFF_VALUES,
            runtime=os.environ.get("MARMOT_SANDBOX_RUNTIME", "docker"),
            image=os.environ.get("MARMOT_SANDBOX_IMAGE", IMAGE_NAME),
            cpus=os.environ.get("MARMOT_SANDBOX_CPUS", "1"),
            memory=os.environ.get("MARMOT_SANDBOX_MEMORY", "1g"),
            pids=os.environ.get("MARMOT_SANDBOX_PIDS", "512"),
            network=os.environ.get("MARMOT_SANDBOX_NETWORK", ""),
        )

    def limits_public(self) -> dict:
        return {"cpus": self.cpus, "memory": self.memory, "pids": self.pids}


def sandbox_enabled() -> bool:
    return SandboxConfig.from_env().enabled


def container_name(mind: str) -> str:
    return f"{CONTAINER_PREFIX}{mind}"


def describe_sandbox() -> str:
    cfg = SandboxConfig.from_env()
    if not cfg.enabled:
        return "off (tools run on the host; MARMOT_SANDBOX=off)"
    net = cfg.network or "default"
    return (
        f"{cfg.runtime}, image {cfg.image} (base {IMAGE_BASE}), "
        f"cpus={cfg.cpus}, memory={cfg.memory}, pids={cfg.pids}, network={net}"
    )


def container_upload_path(path: str) -> str:
    """`/workspace/uploads/<file>` when `path` is a file in workspace/uploads.

    Other paths are returned unchanged. This does not look at MARMOT_SANDBOX.
    """
    if not path:
        return ""
    norm = os.path.normpath(path)
    if norm == "/workspace/uploads" or norm.startswith("/workspace/uploads/"):
        return norm
    marker = f"{os.sep}workspace{os.sep}uploads{os.sep}"
    idx = norm.rfind(marker)
    if idx < 0:
        return path
    name = norm[idx + len(marker):]
    if not name or os.sep in name or name in (".", ".."):
        return path
    return "/workspace/uploads/" + name


def path_for_mind(path: str) -> str:
    """Path to show the mind for a file stored on the host.

    With the sandbox on, a file under workspace/uploads is named
    /workspace/uploads/<file>, which is where run_terminal reads it.
    With the sandbox off, the host path is returned, because that is
    where the host shell is looking.
    """
    if not path or not sandbox_enabled():
        return path or ""
    return container_upload_path(path)


def to_container_path(source: str) -> str:
    """A path inside the container. Relative paths sit under /workspace.

    Absolute paths are container paths, not host paths. `..` is normalized
    the same way the container will see it.
    """
    path = source[7:] if source.startswith("file://") else source
    if path.startswith("~"):
        return path
    if path.startswith("/"):
        return os.path.normpath(path)
    return os.path.normpath("/workspace/" + path)


def classify_runtime_failure(stderr: str) -> str:
    """Map a failed inspect/create stderr to missing, unavailable, or unknown."""
    text = (stderr or "").lower()
    if (
        "no such object" in text
        or "no such container" in text
        or "no container with" in text
        or ("does not exist" in text and "container" in text)
    ):
        return "missing"
    if (
        "cannot connect" in text
        or "is the docker daemon running" in text
        or "is the podman daemon running" in text
        or "connect to podman" in text
        or "permission denied" in text
        or "executable file not found" in text
        or "no such file or directory" in text
    ):
        return "unavailable"
    return "unknown"


def format_cpus(nano) -> str:
    try:
        nano = int(nano or 0)
    except (TypeError, ValueError):
        return "unlimited"
    if nano <= 0:
        return "unlimited"
    cpus = nano / 1_000_000_000
    if cpus == int(cpus):
        return str(int(cpus))
    return f"{cpus:.2f}".rstrip("0").rstrip(".")


def format_memory(num) -> str:
    try:
        num = int(num or 0)
    except (TypeError, ValueError):
        return "unlimited"
    if num <= 0:
        return "unlimited"
    gib = 1024 ** 3
    mib = 1024 ** 2
    if num % gib == 0:
        return f"{num // gib}g"
    if num % mib == 0:
        return f"{num // mib}m"
    if num >= gib:
        return f"{num / gib:.1f}g"
    return f"{max(1, round(num / mib))}m"


def trim_docker_time(value: str | None) -> str | None:
    """Docker's RFC3339 timestamps have nanoseconds. JS Date wants milliseconds."""
    if not value or not isinstance(value, str):
        return None
    if value.startswith("0001-"):
        return None
    if "." not in value:
        return value
    head, frac = value.split(".", 1)
    digits = []
    rest = ""
    for i, ch in enumerate(frac):
        if ch.isdigit():
            digits.append(ch)
        else:
            rest = frac[i:]
            break
    ms = ("".join(digits) + "000")[:3]
    return f"{head}.{ms}{rest}"


def short_image_id(image_id: str | None) -> str:
    raw = (image_id or "").strip()
    if raw.startswith("sha256:"):
        raw = raw[7:]
    return raw[:12]


_READ_FILE_PY = r"""
import os, sys
path, limit = sys.argv[1], int(sys.argv[2])
path = os.path.expanduser(path)
if not os.path.isfile(path):
    sys.stderr.write("not a file: %s\n" % path)
    sys.exit(2)
size = os.path.getsize(path)
if size == 0:
    sys.stderr.write("empty file\n")
    sys.exit(2)
if size > limit:
    sys.stderr.write("file is too large\n")
    sys.exit(2)
with open(path, "rb") as handle:
    sys.stdout.buffer.write(handle.read())
"""

# Status line, content-type, blank line, body. Headers arrive on stdin so a
# search key is not on the process command line.
_HTTP_GET_PY = r"""
import json, sys, urllib.request, urllib.error
spec = json.load(sys.stdin)
url = spec["url"]
limit = int(spec["limit"])
timeout = float(spec["timeout"])
headers = spec.get("headers") or {}
req = urllib.request.Request(url, headers=headers)
try:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        ctype = resp.headers.get("Content-Type", "")
        buf = bytearray()
        while len(buf) <= limit:
            chunk = resp.read(65536)
            if not chunk:
                break
            buf += chunk
        if len(buf) > limit:
            sys.stderr.write("response is too large\n")
            sys.exit(2)
        sys.stdout.buffer.write(("%s\n%s\n\n" % (status, ctype)).encode() + bytes(buf))
except urllib.error.HTTPError as exc:
    body = exc.read(limit) or b""
    ctype = exc.headers.get("Content-Type", "") if exc.headers else ""
    sys.stdout.buffer.write(("%s\n%s\n\n" % (exc.code, ctype)).encode() + body)
except Exception as exc:
    sys.stderr.write(str(exc) + "\n")
    sys.exit(1)
"""

_KILL_EXEC_PY = r"""
import os, signal, sys
want = b"MARMOT_EXEC=" + sys.argv[1].encode()
for name in os.listdir("/proc"):
    if not name.isdigit() or name == "1":
        continue
    try:
        with open("/proc/%s/environ" % name, "rb") as handle:
            env = handle.read().split(b"\0")
    except OSError:
        continue
    if want not in env:
        continue
    pid = int(name)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
"""


def _log(message: str) -> None:
    print(f"[sandbox] {message}", flush=True)


def _decode(data) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", "replace")
    return str(data)


class SubprocessRunner:
    """The real container runtime. Tests pass a stand-in with the same methods."""

    def run(self, argv, timeout, input_bytes=None, binary=False):
        try:
            proc = subprocess.run(
                argv,
                input=input_bytes,
                stdin=subprocess.DEVNULL if input_bytes is None else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return 124, b"" if binary else "", _decode(exc.stderr), True
        stderr = _decode(proc.stderr)
        if binary:
            return proc.returncode, proc.stdout or b"", stderr, False
        return proc.returncode, _decode(proc.stdout), stderr, False

    def exec_command(self, argv, timeout, kill_argv=None) -> ShellResult:
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
        except FileNotFoundError:
            raise
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            if kill_argv:
                try:
                    subprocess.run(
                        kill_argv,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    pass
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
                stdout, stderr = "", ""
        return ShellResult(proc.returncode, stdout, stderr, timed_out)


def make_runner():
    return SubprocessRunner()


class Sandbox:
    def __init__(self, config: SandboxConfig | None = None, runner=None):
        self.config = config or SandboxConfig.from_env()
        self.runner = runner or make_runner()

    def unavailable_message(self) -> str:
        rt = self.config.runtime
        return (
            f"sandbox unavailable ({rt} is not installed or not running). "
            "This tool runs inside the mind's container and was not executed on the host. "
            "Set MARMOT_SANDBOX=off to run tools unsandboxed for local development."
        )

    def create_argv(self, name: str, workspace_host: str) -> list[str]:
        """docker/podman create. One bind mount: the mind's workspace. Runs as root."""
        host = os.path.abspath(workspace_host)
        if "," in host:
            raise SandboxError(f"workspace path cannot contain a comma: {host}")
        argv = [
            self.config.runtime, "create",
            "--name", name,
            # PID 1 must reap. sleep never calls wait, so every exec
            # would stay a zombie until --pids-limit rejects forks.
            "--init",
            "--cpus", self.config.cpus,
            "--memory", self.config.memory,
            "--pids-limit", str(self.config.pids),
            "--mount", f"type=bind,src={host},dst={WORKSPACE_MOUNT}",
            "--workdir", WORKSPACE_MOUNT,
        ]
        # Empty network means the runtime default (bridge). A value is the hook
        # for a later limit; nothing sets it unless MARMOT_SANDBOX_NETWORK is.
        if self.config.network:
            argv.extend(["--network", self.config.network])
        argv.extend([self.config.image, "sleep", "infinity"])
        return argv

    def shell_argv(self, name: str, command: str, exec_id: str) -> list[str]:
        return [
            self.config.runtime, "exec",
            "-w", WORKSPACE_MOUNT,
            "-e", "PIP_BREAK_SYSTEM_PACKAGES=1",
            "-e", f"MARMOT_EXEC={exec_id}",
            name,
            "bash", "-c", command,
        ]

    def kill_argv(self, name: str, exec_id: str) -> list[str]:
        return [
            self.config.runtime, "exec",
            name,
            "python3", "-c", _KILL_EXEC_PY, exec_id,
        ]

    def _prepare_workspace(self, workspace: str) -> str:
        host = os.path.abspath(workspace)
        os.makedirs(host, exist_ok=True)
        try:
            os.chmod(host, 0o777)
        except OSError:
            pass
        return host

    def _run(self, argv, timeout, input_bytes=None, binary=False):
        try:
            return self.runner.run(argv, timeout, input_bytes=input_bytes, binary=binary)
        except FileNotFoundError as exc:
            raise SandboxUnavailable(self.unavailable_message()) from exc

    def _inspect(self, name: str) -> tuple[str, dict | None]:
        """Return (running|stopped|missing|unavailable|unknown, inspect-or-None).

        Never raises. Status polls use this so a slow runtime cannot stall the UI
        past INSPECT_TIMEOUT, and a missing daemon becomes a status, not a 500.
        """
        try:
            code, out, err, timed = self._run(
                [self.config.runtime, "inspect", "--format", "{{json .}}", name],
                INSPECT_TIMEOUT,
            )
        except SandboxUnavailable:
            return "unavailable", None
        except Exception:
            return "unknown", None
        if timed:
            return "unknown", None
        if code != 0:
            kind = classify_runtime_failure(err)
            if kind == "missing":
                return "missing", None
            if kind == "unavailable":
                return "unavailable", None
            return "unknown", None
        try:
            info = json.loads(out)
        except (json.JSONDecodeError, TypeError):
            return "unknown", None
        if isinstance(info, list):
            info = info[0] if info else None
        if not isinstance(info, dict):
            return "unknown", None
        status = ((info.get("State") or {}).get("Status") or "").lower()
        if status in ("running", "restarting"):
            return "running", info
        if status:
            return "stopped", info
        return "unknown", info

    def _create(self, name: str, workspace: str) -> None:
        argv = self.create_argv(name, workspace)
        code, _out, err, timed = self._run(argv, LIFECYCLE_TIMEOUT)
        if timed:
            raise SandboxError(f"timed out creating {name}")
        if code == 0:
            _log(f"created {name}")
            return
        text = err or ""
        if "already in use" in text.lower() or "already exists" in text.lower():
            # Someone else created it. Do not delete and recreate.
            return
        if classify_runtime_failure(text) == "unavailable":
            raise SandboxUnavailable(self.unavailable_message())
        raise SandboxError((text or f"could not create {name}").strip()[:500])

    def _start(self, name: str) -> None:
        code, _out, err, timed = self._run(
            [self.config.runtime, "start", name],
            LIFECYCLE_TIMEOUT,
        )
        if timed:
            raise SandboxError(f"timed out starting {name}")
        if code == 0:
            _log(f"started {name}")
            return
        if classify_runtime_failure(err) == "unavailable":
            raise SandboxUnavailable(self.unavailable_message())
        raise SandboxError((err or f"could not start {name}").strip()[:500])

    def ensure_created(self, mind: str, workspace: str) -> str:
        """Create the container if it is missing. Leave a stopped one stopped.

        Never recreates a container that already exists.
        """
        name = container_name(mind)
        self._prepare_workspace(workspace)
        kind, _info = self._inspect(name)
        if kind == "unavailable":
            raise SandboxUnavailable(self.unavailable_message())
        if kind == "unknown":
            raise SandboxError(f"{self.config.runtime} did not answer while inspecting {name}")
        if kind == "missing":
            self._create(name, workspace)
        return name

    def ensure_running(self, mind: str, workspace: str) -> str:
        """Create if missing, start if not running. Never recreates an existing one."""
        name = container_name(mind)
        self._prepare_workspace(workspace)
        kind, _info = self._inspect(name)
        if kind == "unavailable":
            err = SandboxUnavailable(self.unavailable_message())
            _log(f"{name}: {err}")
            raise err
        if kind == "unknown":
            err = SandboxError(f"{self.config.runtime} did not answer while inspecting {name}")
            _log(f"{name}: {err}")
            raise err
        try:
            if kind == "missing":
                self._create(name, workspace)
                self._start(name)
            elif kind != "running":
                self._start(name)
        except SandboxError as exc:
            _log(f"{name}: {exc}")
            raise
        return name

    def remove(self, mind: str) -> None:
        """docker rm -f. A container that is already gone is success."""
        name = container_name(mind)
        code, _out, err, timed = self._run(
            [self.config.runtime, "rm", "-f", name],
            LIFECYCLE_TIMEOUT,
        )
        if timed:
            raise SandboxError(f"timed out removing {name}")
        if code != 0:
            if classify_runtime_failure(err) == "missing":
                return
            if classify_runtime_failure(err) == "unavailable":
                raise SandboxUnavailable(self.unavailable_message())
            raise SandboxError((err or f"could not remove {name}").strip()[:500])
        _log(f"removed {name}")

    def run_shell(self, mind: str, workspace: str, command: str, timeout: float) -> ShellResult:
        name = self.ensure_running(mind, workspace)
        exec_id = secrets.token_hex(6)
        argv = self.shell_argv(name, command, exec_id)
        try:
            return self.runner.exec_command(argv, timeout, self.kill_argv(name, exec_id))
        except FileNotFoundError as exc:
            err = SandboxUnavailable(self.unavailable_message())
            _log(f"{name}: {err}")
            raise err from exc

    def read_file(self, mind: str, workspace: str, path: str, limit: int, timeout: float = 60) -> bytes:
        name = self.ensure_running(mind, workspace)
        argv = [
            self.config.runtime, "exec",
            "-w", WORKSPACE_MOUNT,
            name,
            "python3", "-c", _READ_FILE_PY, path, str(int(limit)),
        ]
        code, out, err, timed = self._run(argv, timeout, binary=True)
        if timed:
            raise SandboxError("timed out reading the file in the container")
        if code != 0:
            message = (err or "could not read file").strip()[:500]
            raise ValueError(message or "could not read file")
        return out or b""

    def http_get(
        self,
        mind: str,
        workspace: str,
        url: str,
        *,
        headers: dict | None = None,
        limit: int,
        timeout: float,
    ) -> tuple[int, str, bytes]:
        """GET a URL inside the container. Returns status, content-type, body."""
        name = self.ensure_running(mind, workspace)
        payload = json.dumps({
            "url": url,
            "headers": headers or {},
            "limit": int(limit),
            "timeout": float(timeout),
        }).encode("utf-8")
        argv = [
            self.config.runtime, "exec", "-i",
            "-w", WORKSPACE_MOUNT,
            name,
            "python3", "-c", _HTTP_GET_PY,
        ]
        code, out, err, timed = self._run(
            argv,
            timeout=float(timeout) + 5,
            input_bytes=payload,
            binary=True,
        )
        if timed:
            raise SandboxError(f"timed out fetching {url}")
        if code != 0:
            message = (err or "fetch failed").strip()[:500]
            raise SandboxError(message or "fetch failed")
        head, sep, body = (out or b"").partition(b"\n\n")
        if not sep:
            raise SandboxError("container fetch returned a short response")
        lines = head.decode("utf-8", "replace").split("\n")
        try:
            status = int(lines[0].strip())
        except (ValueError, IndexError) as exc:
            raise SandboxError("container fetch returned no status") from exc
        ctype = lines[1].strip() if len(lines) > 1 else ""
        return status, ctype, body

    def _image_metadata(self, ref: str) -> dict:
        if not ref:
            return {}
        now = time.monotonic()
        with _IMAGE_LOCK:
            hit = _IMAGE_CACHE.get(ref)
            if hit and now - hit[0] < IMAGE_CACHE_SECONDS:
                return hit[1]
        try:
            code, out, _err, timed = self._run(
                [self.config.runtime, "image", "inspect", "--format", "{{json .}}", ref],
                INSPECT_TIMEOUT,
            )
        except SandboxUnavailable:
            return {}
        except Exception:
            return {}
        if timed or code != 0 or not out:
            return {}
        try:
            info = json.loads(out)
        except (json.JSONDecodeError, TypeError):
            return {}
        if isinstance(info, list):
            info = info[0] if info else {}
        if not isinstance(info, dict):
            return {}
        labels = ((info.get("Config") or {}).get("Labels") or {}) if isinstance(info.get("Config"), dict) else {}
        if not isinstance(labels, dict):
            labels = {}
        base = labels.get(IMAGE_BASE_LABEL) or ""
        if not base and self.config.image == IMAGE_NAME:
            base = IMAGE_BASE
        meta = {
            "id": info.get("Id") or ref,
            "created": trim_docker_time(info.get("Created")),
            "base": base,
        }
        with _IMAGE_LOCK:
            _IMAGE_CACHE[ref] = (now, meta)
        return meta

    def _limits_from(self, info: dict | None) -> dict:
        host = (info or {}).get("HostConfig") or {}
        if not isinstance(host, dict) or not host:
            return self.config.limits_public()
        pids = host.get("PidsLimit")
        try:
            pids_n = int(pids)
        except (TypeError, ValueError):
            pids_n = 0
        return {
            "cpus": format_cpus(host.get("NanoCpus")),
            "memory": format_memory(host.get("Memory")),
            "pids": pids_n if pids_n > 0 else "unlimited",
        }

    def _header(self, mind: str) -> dict:
        return {
            "username": mind,
            "state": "unknown",
            "label": "Unknown",
            "detail": "",
            "name": container_name(mind),
            "image": self.config.image,
            "base": IMAGE_BASE if self.config.image == IMAGE_NAME else "",
            "image_id": "",
            "image_created": None,
            "created": None,
            "started": None,
            "limits": self.config.limits_public(),
            "runtime": self.config.runtime,
            "network": self.config.network or "default",
            "sandbox": True,
        }

    def status(self, mind: str) -> dict:
        """Container status for the settings panel. Always returns a dict."""
        try:
            return self._status(mind)
        except Exception:
            body = self._header(mind)
            body["state"] = "unknown"
            body["label"] = "Unknown"
            body["detail"] = "Could not read container status"
            return body

    def _status(self, mind: str) -> dict:
        body = self._header(mind)
        name = body["name"]
        kind, info = self._inspect(name)
        if kind == "unavailable":
            body["state"] = "unavailable"
            body["label"] = "Runtime unavailable"
            body["detail"] = self.unavailable_message()
            return body
        if kind == "unknown":
            body["state"] = "unknown"
            body["label"] = "Unknown"
            body["detail"] = f"{self.config.runtime} did not answer in time"
            return body
        if kind == "missing":
            body["state"] = "missing"
            body["label"] = "Missing"
            body["detail"] = "Will be recreated on next use"
            meta = self._image_metadata(self.config.image)
            if meta:
                body["image_id"] = short_image_id(meta.get("id"))
                body["image_created"] = meta.get("created")
                if meta.get("base"):
                    body["base"] = meta["base"]
            return body
        state_name = ((info or {}).get("State") or {}).get("Status") or ""
        body["state"] = "running" if kind == "running" else "stopped"
        body["label"] = "Running" if kind == "running" else "Stopped"
        if kind == "stopped":
            stopped_detail = {
                "created": "Not started yet. It starts on the next tool that needs it.",
                "exited": "Stopped. It starts again on the next tool that needs it.",
                "paused": "Paused. It starts again on the next tool that needs it.",
                "dead": "The container is dead. It will be started again on the next tool that needs it.",
            }
            body["detail"] = stopped_detail.get(state_name, "Stopped. It starts again on the next tool that needs it.")
        body["limits"] = self._limits_from(info)
        body["created"] = trim_docker_time((info or {}).get("Created"))
        body["started"] = trim_docker_time(((info or {}).get("State") or {}).get("StartedAt"))
        image_ref = (info or {}).get("Image") or ((info or {}).get("Config") or {}).get("Image") or self.config.image
        config_image = ((info or {}).get("Config") or {}).get("Image")
        if isinstance(config_image, str) and config_image.strip():
            body["image"] = config_image.strip()
        meta = self._image_metadata(image_ref if isinstance(image_ref, str) else "")
        if not meta and isinstance(config_image, str):
            meta = self._image_metadata(config_image)
        if meta:
            body["image_id"] = short_image_id(meta.get("id") or (image_ref if isinstance(image_ref, str) else ""))
            body["image_created"] = meta.get("created")
            if meta.get("base"):
                body["base"] = meta["base"]
        elif isinstance(image_ref, str):
            body["image_id"] = short_image_id(image_ref)
        return body


def configured_sandbox() -> Sandbox | None:
    cfg = SandboxConfig.from_env()
    if not cfg.enabled:
        return None
    return Sandbox(cfg, runner=make_runner())


def mind_container_status(username: str) -> dict:
    cfg = SandboxConfig.from_env()
    if not cfg.enabled:
        return {
            "username": username,
            "state": "off",
            "label": "Sandbox off",
            "detail": "Tools run on the host. Set MARMOT_SANDBOX=on to use a container.",
            "name": container_name(username),
            "image": cfg.image,
            "base": "",
            "image_id": "",
            "image_created": None,
            "created": None,
            "started": None,
            "limits": {},
            "runtime": cfg.runtime,
            "network": cfg.network or "default",
            "sandbox": False,
        }
    return Sandbox(cfg, runner=make_runner()).status(username)
