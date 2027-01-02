import json
import os
import secrets
import signal
import subprocess
import time

from clock import utcnow
from sandbox import SandboxError, sandbox_enabled

_RUN_TERMINAL_TIMEOUT = 300
_KILL_DRAIN_TIMEOUT = 5
# Plain text up to this size is returned as-is. Bigger text is a file plus a preview.
_INLINE_LIMIT = 32_000
_PREVIEW = 2_000
# JSON over this size is a file plus a digest. A whole API document in the
# tool reply makes the next turn throw the document away and fetch it again.
_JSON_INLINE = 8_000
_DIGEST_LIMIT = 8_000
# A briefing has many top-level keys. One fat catalog must not eat the
# budget before inventory, orders, and the fleet are shown.
_SECTION_CAP = 1_100
_STRING_CAP = 160
_LIST_LABEL_ONLY = 12
_DEPTH_CAP = 6
_TERMINAL_OUTPUT_DIR = "terminal-output"
_TERMINAL_OUTPUT_TTL_SECONDS = 7 * 24 * 3600

_RUN_TERMINAL_TOOL = {
    "type": "function",
    "function": {
        "name": "run_terminal",
        "description": (
            "Run a bash command in your private workspace. "
            "By default that is /workspace inside a Fedora container; the notes name the directory. "
            "Chat uploads are files in /workspace/uploads. "
            "Install packages with dnf install -y or pip install. They persist across commands. "
            "Returns the exit code, stdout, and stderr. "
            "Plain output over 32k characters is written to a file in terminal-output/, with a short preview. "
            "JSON over 8k characters is written to a file in terminal-output/ and this reply is a digest of the whole document. "
            "Read that file for a cut field. Do not run the same command again."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command, e.g. 'ls -la', 'date', 'cat notes.txt'",
                }
            },
            "required": ["command"],
        },
    },
}


def _parse_json(text: str):
    body = (text or "").strip()
    if not body or body[0] not in "{[":
        return None
    try:
        return json.loads(body)
    except (json.JSONDecodeError, ValueError):
        return None


def _write_output(label: str, text: str, workdir: str, suffix: str) -> str:
    os.makedirs(workdir, exist_ok=True)
    stamp = utcnow().strftime("%Y%m%dT%H%M%SZ")
    name = f"terminal-{label.lower()}-{stamp}-{secrets.token_hex(3)}.{suffix}"
    path = os.path.join(workdir, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")
    return name


def expire_terminal_output(workdir: str, *, now: float | None = None) -> None:
    """Delete files in workspace/terminal-output older than 7 days.

    Touches only that subfolder. A missing folder, a symlink, or a file the
    process cannot delete is left alone so a tool call still returns.
    """
    if not workdir:
        return
    folder = os.path.join(workdir, _TERMINAL_OUTPUT_DIR)
    try:
        if os.path.islink(folder) or not os.path.isdir(folder):
            return
        root = os.path.realpath(folder)
        workspace = os.path.realpath(workdir)
        if root != os.path.join(workspace, _TERMINAL_OUTPUT_DIR) and not root.startswith(
            workspace + os.sep
        ):
            return
        names = os.listdir(folder)
    except OSError:
        return
    cutoff = (time.time() if now is None else float(now)) - _TERMINAL_OUTPUT_TTL_SECONDS
    for name in names:
        if not name or name in (".", "..") or os.sep in name or (os.altsep and os.altsep in name):
            continue
        path = os.path.join(folder, name)
        try:
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            real = os.path.realpath(path)
            if real != path and not real.startswith(root + os.sep):
                continue
            if os.path.getmtime(path) < cutoff:
                os.remove(path)
        except OSError:
            continue


def _write_terminal_output(label: str, text: str, workdir: str, suffix: str) -> str:
    expire_terminal_output(workdir)
    folder = os.path.join(workdir, _TERMINAL_OUTPUT_DIR)
    os.makedirs(folder, exist_ok=True)
    stamp = utcnow().strftime("%Y%m%dT%H%M%SZ")
    name = f"terminal-{label.lower()}-{stamp}-{secrets.token_hex(3)}.{suffix}"
    path = os.path.join(folder, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")
    return name


def shown_terminal_output_path(workdir: str, name: str, *, sandbox: bool | None = None) -> str:
    """Path the mind should open. Sandbox cwd is /workspace."""
    rel = f"{_TERMINAL_OUTPUT_DIR}/{name}"
    use_sandbox = sandbox_enabled() if sandbox is None else bool(sandbox)
    if use_sandbox:
        return f"/workspace/{rel}"
    return os.path.join(os.path.abspath(workdir or "."), _TERMINAL_OUTPUT_DIR, name)


def _scalar(value):
    if isinstance(value, str):
        shown = value.replace("\n", " ")
        if len(shown) > _STRING_CAP:
            shown = shown[:_STRING_CAP] + "…"
        return json.dumps(shown, ensure_ascii=False)
    if value is None or isinstance(value, (bool, int, float)):
        return json.dumps(value)
    return None


def _all_scalar(value: dict) -> bool:
    return all(_scalar(v) is not None for v in value.values())


def _one_line(value: dict) -> str:
    parts = []
    for key, item in value.items():
        shown = _scalar(item)
        if shown is None:
            continue
        parts.append(f"{key}={shown}")
    return " ".join(parts)


def _item_label(item: dict) -> str:
    method = item.get("method")
    path = item.get("path")
    if isinstance(method, str) and isinstance(path, str):
        head = f"{method} {path}"
    elif isinstance(item.get("name"), str):
        head = item["name"]
    elif isinstance(item.get("id"), str):
        head = item["id"]
    else:
        head = ""
    extra = ""
    if isinstance(item.get("summary"), str):
        extra = item["summary"][:80]
    elif isinstance(item.get("kind"), str):
        extra = item["kind"]
    elif isinstance(item.get("commodity"), str):
        extra = " ".join(
            str(part)
            for part in (item.get("side"), item.get("commodity"), item.get("qty"), item.get("price"))
            if part is not None and part != ""
        )
    if head and extra:
        return f"{head} — {extra}"
    return head or extra


def _label_keys(item: dict) -> set:
    used = set()
    if isinstance(item.get("method"), str) and isinstance(item.get("path"), str):
        used.update(("method", "path"))
    if isinstance(item.get("summary"), str):
        used.add("summary")
    return used


def _item_oneline(item: dict) -> str:
    """One index line. Nested example payloads are left out."""
    label = _item_label(item)
    used = _label_keys(item)
    bits = []
    for key, val in item.items():
        if key in used:
            continue
        shown = _scalar(val)
        if shown is not None and len(shown) <= 48:
            bits.append(f"{key}={shown}")
            continue
        if isinstance(val, dict) and _all_scalar(val):
            line = _one_line(val)
            if len(line) <= 160:
                bits.append(f"{key}: {line}")
            continue
        if isinstance(val, list):
            bits.append(f"{key}[{len(val)}]")
    body = " ".join(bits)
    if label and body:
        return f"{label} {body}"
    return label or body or "{}"


def digest_json(value, limit: int = _DIGEST_LIMIT) -> str:
    """A readable outline of a JSON document, capped so it can sit in a tool reply.

    When the value is an object, each top-level key gets its own character
    budget. A long catalog cannot push inventory or orders off the end.
    """
    if isinstance(value, dict) and len(value) > 1:
        return _digest_object(value, limit)
    return _digest_block(value, limit, _DEPTH_CAP)


def _digest_object(value: dict, limit: int) -> str:
    index = []
    for key, item in value.items():
        if isinstance(item, list):
            index.append(f"{key}[{len(item)}]")
        elif isinstance(item, dict):
            index.append(f"{key}{{{len(item)}}}")
        else:
            index.append(key)
    chunks = [" ".join(index)]
    used = len(chunks[0]) + 1
    for key, item in value.items():
        if used >= limit:
            chunks.append("… digest truncated. The saved file has the rest.")
            break
        room = min(_SECTION_CAP, limit - used)
        block = _digest_block(item, room, _DEPTH_CAP, heading=key)
        if used + len(block) + 1 > limit:
            room = max(0, limit - used - 80)
            block = _digest_block(item, room, _DEPTH_CAP, heading=key)
            chunks.append(block)
            chunks.append("… digest truncated. The saved file has the rest.")
            break
        chunks.append(block)
        used += len(block) + 1
    return "\n".join(chunks)


def _digest_block(value, limit: int, depth: int, heading: str | None = None) -> str:
    lines: list[str] = []
    size = 0
    truncated = False

    def add(line: str) -> bool:
        nonlocal size, truncated
        if truncated:
            return False
        extra = len(line) + 1
        if size + extra > limit:
            truncated = True
            if size + 60 <= limit:
                lines.append("… rest of this section is in the saved file.")
                size += 60
            return False
        lines.append(line)
        size += extra
        return True

    def emit(node, indent: int, depth_left: int) -> bool:
        pad = "  " * indent
        if depth_left <= 0:
            return add(pad + "…")
        shown = _scalar(node)
        if shown is not None:
            return add(pad + shown)
        if isinstance(node, dict):
            if not node:
                return add(pad + "{}")
            ok = True
            for key, item in node.items():
                if not ok:
                    break
                ok = emit_pair(key, item, indent, depth_left)
            return ok
        if isinstance(node, list):
            return emit_list(node, indent, depth_left)
        return add(pad + str(node)[:80])

    def emit_pair(key, item, indent: int, depth_left: int) -> bool:
        pad = "  " * indent
        shown = _scalar(item)
        if shown is not None:
            return add(f"{pad}{key}: {shown}")
        if isinstance(item, list):
            if not add(f"{pad}{key}: [{len(item)}]"):
                return False
            return emit_list(item, indent + 1, depth_left - 1)
        if isinstance(item, dict):
            if not item:
                return add(f"{pad}{key}: {{}}")
            if _all_scalar(item):
                return add(f"{pad}{key}: {_one_line(item)}")
            if not add(f"{pad}{key}:"):
                return False
            return emit(item, indent + 1, depth_left - 1)
        return add(f"{pad}{key}:")

    def emit_list(items: list, indent: int, depth_left: int) -> bool:
        pad = "  " * indent
        # A long list is an index line per item. Expanding each example
        # payload hides the tail. A short list still opens nested values,
        # so a site's inventory and its facilities stay visible.
        expand = len(items) <= _LIST_LABEL_ONLY
        ok = True
        for item in items:
            if not ok:
                break
            shown = _scalar(item)
            if shown is not None:
                ok = add(f"{pad}- {shown}")
                continue
            if not isinstance(item, dict):
                ok = emit(item, indent, depth_left - 1)
                continue
            if not expand:
                ok = add(f"{pad}- {_item_oneline(item)}")
                continue
            label = _item_label(item)
            ok = add(f"{pad}- {label}" if label else f"{pad}-")
            if not ok:
                break
            for key, val in item.items():
                if key in _label_keys(item):
                    continue
                if not ok:
                    break
                ok = emit_pair(key, val, indent + 1, depth_left - 1)
        return ok

    if heading is not None:
        shown = _scalar(value)
        if shown is not None:
            add(f"{heading}: {shown}")
            return "\n".join(lines)
        add(f"{heading}:")
    emit(value, 1 if heading else 0, depth)
    return "\n".join(lines)


def _present_stream(label: str, text: str, workdir: str, *, sandbox: bool | None = None) -> str:
    """Return a stream for the tool reply. Large JSON becomes a digest plus a file."""
    if not text:
        return ""
    parsed = _parse_json(text)
    if parsed is not None and len(text) > _JSON_INLINE:
        name = _write_terminal_output(label, text, workdir, "json")
        shown = shown_terminal_output_path(workdir, name, sandbox=sandbox)
        digest = digest_json(parsed)
        return (
            f"{label} is {len(text)} characters of JSON, saved to {shown}. "
            "The digest below is the whole document. "
            f"Read {shown} only for a field this digest cut. "
            "Do not run the same command again.\n"
            f"{digest}"
        )
    if len(text) <= _INLINE_LIMIT:
        return f"{label}:\n{text}"
    name = _write_terminal_output(label, text, workdir, "txt")
    shown = shown_terminal_output_path(workdir, name, sandbox=sandbox)
    preview = text[:_PREVIEW]
    return (
        f"{label} is {len(text)} characters — saved to {shown}. "
        "Read that file. Do not run the same command again to see the rest. "
        f"First {_PREVIEW} characters:\n{preview}"
    )


def _finish(stdout, stderr, returncode, timed_out, workdir: str, *, sandbox: bool | None = None) -> str:
    parts = []
    if timed_out:
        parts.append(f"Error: timed out after {_RUN_TERMINAL_TIMEOUT}s (process killed)")
    parts.append(f"Exit code: {returncode}")
    out = _present_stream("STDOUT", stdout or "", workdir, sandbox=sandbox)
    if out:
        parts.append(out)
    err = _present_stream("STDERR", stderr or "", workdir, sandbox=sandbox)
    if err:
        parts.append(err)
    return "\n".join(parts)


def execute_run_terminal(ctx, command: str) -> str:
    if not isinstance(command, str) or not command.strip():
        return "Error: empty command"
    workdir = (ctx.tool_calls_dir if ctx else None) or "."
    sandbox = getattr(ctx, "sandbox", None) if ctx else None
    if sandbox is not None:
        mind = getattr(ctx, "mind_name", "") or ""
        if not mind:
            return "Error: sandbox has no mind to run in"
        try:
            result = sandbox.run_shell(mind, workdir, command, _RUN_TERMINAL_TIMEOUT)
        except SandboxError as exc:
            return f"Error: {exc}"
        return _finish(
            result.stdout, result.stderr, result.returncode, result.timed_out, workdir, sandbox=True
        )
    try:
        proc = subprocess.Popen(
            command,
            shell=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=workdir,
            env={**os.environ},
            start_new_session=True,
        )
    except Exception as e:
        return f"Error: {str(e)}"

    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=_RUN_TERMINAL_TIMEOUT)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            stdout, stderr = proc.communicate(timeout=_KILL_DRAIN_TIMEOUT)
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

    return _finish(stdout, stderr, proc.returncode, timed_out, workdir, sandbox=False)
