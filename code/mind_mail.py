"""Host-managed mind-to-mind mail and immutable file transfers.

Each mind keeps its own inbox in mind.db. Shared files live under
data/shared/transfers/<transfer_id>/ and are never mounted into a container.
A mind reads a sender file through the existing workspace/sandbox checks,
and a recipient copies an attachment into its own workspace when it asks.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import secrets
import stat

from attachments import MAX_ATTACHMENTS, MAX_FILE_BYTES
from clock import format_local, utcnow_iso
from sandbox import SandboxError, to_container_path
from storage import safe_filename

MAX_MIND_TEXT = 16000
MAX_MIND_FILES = MAX_ATTACHMENTS
MAX_MIND_FILE_BYTES = MAX_FILE_BYTES
MESSAGING_SCOPES = ("all", "group", "none")
_WORKSPACE = "/workspace"
_THREAD_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_TRANSFER_RE = re.compile(r"^[A-Za-z0-9]{8,64}$")


def parse_messaging_scope(value) -> str:
    """'all', 'group', or 'none'. Raises ValueError on anything else."""
    if not isinstance(value, str):
        raise ValueError("mind_messaging_scope must be 'all', 'group', or 'none'")
    scope = value.strip().lower()
    if scope not in MESSAGING_SCOPES:
        raise ValueError("mind_messaging_scope must be 'all', 'group', or 'none'")
    return scope


def _legacy_messaging_enabled(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(value)


def messaging_scope(store) -> str:
    """This mind's mind-to-mind scope. Missing config means all.

    A stored mind_messaging_scope wins. Otherwise the old boolean
    mind_messaging_enabled maps False to none and True or unset to all.
    """
    if store is None:
        return "all"
    raw = store.get_config("mind_messaging_scope")
    if isinstance(raw, str):
        scope = raw.strip().lower()
        if scope in MESSAGING_SCOPES:
            return scope
    if _legacy_messaging_enabled(store.get_config("mind_messaging_enabled", True)):
        return "all"
    return "none"


def messaging_enabled(store) -> bool:
    """True unless this mind is firewalled (scope none)."""
    return messaging_scope(store) != "none"


def set_messaging_scope(store, scope: str) -> str:
    """Store the scope and keep the old boolean in step."""
    parsed = parse_messaging_scope(scope)
    store.set_config("mind_messaging_scope", parsed)
    store.set_config("mind_messaging_enabled", parsed != "none")
    return parsed


def pair_allows(scope_a, group_a, scope_b, group_b) -> bool:
    """True when both minds' policies allow them to see and message each other.

    none on either side blocks the pair. If either side is group, both must
    share the same non-empty group id. Two all minds can reach each other
    regardless of group.
    """
    left = scope_a if scope_a in MESSAGING_SCOPES else "all"
    right = scope_b if scope_b in MESSAGING_SCOPES else "all"
    if left == "none" or right == "none":
        return False
    if left == "group" or right == "group":
        return bool(group_a) and group_a == group_b
    return True


def valid_thread_id(value: str | None) -> str | None:
    text = (value or "").strip()
    if not text:
        return None
    if not _THREAD_RE.match(text):
        return None
    return text


def new_thread_id() -> str:
    return secrets.token_hex(8)


def new_transfer_id() -> str:
    return secrets.token_hex(12)


def transfers_root(data_dir: str) -> str:
    return os.path.join(data_dir, "shared", "transfers")


def format_bytes(n: int) -> str:
    try:
        size = int(n)
    except (TypeError, ValueError):
        size = 0
    if size < 1024:
        return f"{size} bytes"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def inbox_prompt_block(messages: list[dict]) -> str:
    """Unread mind-to-mind mail, kept out of the human transcript."""
    if not messages:
        return ""
    lines = [
        "Mind-to-mind inbox. These messages are from other minds, not the human. "
        "They are not in the human chat. save_mind_file copies an attachment into "
        "your workspace. read_mind_messages pages earlier mail.",
    ]
    for msg in messages:
        when = format_local(msg.get("created_at") or "")
        stamp = f"[{when}] " if when else ""
        sender = msg.get("sender") or msg.get("peer") or "another mind"
        lines.append(
            f"{stamp}message_id {msg.get('id')} from {sender} "
            f"(thread_id {msg.get('thread_id')}):"
        )
        text = (msg.get("text") or "").strip()
        lines.append(text if text else "(no text)")
        for att in msg.get("attachments") or []:
            if not isinstance(att, dict):
                continue
            name = att.get("filename") or att.get("name") or "file"
            lines.append(f"  attached {name} ({format_bytes(att.get('bytes') or 0)})")
    return "\n".join(lines)


def arriving_mind_mail_note() -> str:
    return (
        "[runtime] Another mind sent a message while you were in this loop. "
        "It is in the mind-to-mind inbox below, not the human chat. "
        "Keep going with what you were doing."
    )


class TransferStore:
    """Immutable copies of files a mind attached to a mind-to-mind message."""

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def create(self, files: list[dict], *, sender: str, recipient: str) -> list[dict]:
        """Write copies. Each item is {filename, data, mime?}."""
        if not files:
            return []
        transfer_id = new_transfer_id()
        dest_dir = os.path.join(self.root, transfer_id)
        os.makedirs(dest_dir, exist_ok=False)
        saved = []
        used = set()
        try:
            for item in files:
                raw_name = item.get("filename") or "file"
                stored = _unique_name(safe_filename(raw_name), used)
                used.add(stored)
                data = item.get("data") or b""
                path = os.path.join(dest_dir, stored)
                with open(path, "wb") as handle:
                    handle.write(data)
                _make_readonly(path)
                mime = item.get("mime") or mimetypes.guess_type(stored)[0] or "application/octet-stream"
                saved.append({
                    "filename": stored,
                    "stored_name": stored,
                    "bytes": len(data),
                    "mime": mime,
                    "transfer_id": transfer_id,
                })
            meta = {
                "transfer_id": transfer_id,
                "sender": sender,
                "recipient": recipient,
                "created_at": utcnow_iso(),
                "files": [
                    {"filename": row["filename"], "bytes": row["bytes"], "mime": row["mime"]}
                    for row in saved
                ],
            }
            meta_path = os.path.join(dest_dir, "meta.json")
            with open(meta_path, "w", encoding="utf-8") as handle:
                json.dump(meta, handle, indent=2)
                handle.write("\n")
            _make_readonly(meta_path)
            _make_readonly_dir(dest_dir)
        except Exception:
            _force_remove_tree(dest_dir)
            raise
        return saved

    def file_path(self, transfer_id: str, stored_name: str) -> str | None:
        tid = (transfer_id or "").strip()
        name = (stored_name or "").strip()
        if not _TRANSFER_RE.match(tid) or not name or name != os.path.basename(name):
            return None
        if name in (".", "..", "meta.json"):
            return None
        path = os.path.realpath(os.path.join(self.root, tid, name))
        root = os.path.realpath(self.root)
        if path != root and not path.startswith(root + os.sep):
            return None
        if not os.path.isfile(path) or os.path.islink(path):
            return None
        return path

    def read_file(self, transfer_id: str, stored_name: str) -> bytes | None:
        path = self.file_path(transfer_id, stored_name)
        if not path:
            return None
        with open(path, "rb") as handle:
            return handle.read()


def read_sender_file(ctx, source: str) -> tuple[str, bytes]:
    """Read one file from the sender's workspace. Returns (shown name, bytes)."""
    sandbox = getattr(ctx, "sandbox", None) if ctx else None
    workspace = getattr(ctx, "tool_calls_dir", None) if ctx else None
    if sandbox is not None:
        path = container_workspace_file(source)
        mind = getattr(ctx, "mind_name", "") or ""
        if not mind:
            raise ValueError("sandbox has no mind to read files in")
        try:
            data = sandbox.read_file(mind, workspace or ".", path, MAX_MIND_FILE_BYTES)
        except SandboxError:
            raise
        except ValueError:
            raise
        if len(data) > MAX_MIND_FILE_BYTES:
            raise ValueError("file is larger than 32MB")
        return os.path.basename(path) or "file", data
    path = host_workspace_file(source, workspace)
    if os.path.islink(path) or not os.path.isfile(path):
        raise ValueError(f"not a file: {source}")
    size = os.path.getsize(path)
    if size > MAX_MIND_FILE_BYTES:
        raise ValueError("file is larger than 32MB")
    with open(path, "rb") as handle:
        data = handle.read()
    return os.path.basename(path) or "file", data


def container_workspace_file(source: str) -> str:
    path = to_container_path(source)
    if path.startswith("~"):
        raise ValueError(f"path is outside /workspace: {source}")
    if path != _WORKSPACE and not path.startswith(_WORKSPACE + "/"):
        raise ValueError(f"path is outside /workspace: {source}")
    if path == _WORKSPACE:
        raise ValueError("not a file: /workspace")
    return path


def host_workspace_file(source: str, workspace: str | None) -> str:
    raw = source[7:] if source.startswith("file://") else source
    if raw.startswith("~"):
        raise ValueError(f"path is outside /workspace: {source}")
    root = os.path.abspath(workspace or os.getcwd())
    if raw == _WORKSPACE or raw.startswith(_WORKSPACE + "/"):
        rel = raw[len(_WORKSPACE):].lstrip("/")
        path = os.path.abspath(os.path.join(root, rel))
    elif os.path.isabs(raw):
        path = os.path.abspath(raw)
    else:
        path = os.path.abspath(os.path.join(root, raw))
    real_root = os.path.realpath(root)
    real_path = os.path.realpath(path)
    if real_path != real_root and not real_path.startswith(real_root + os.sep):
        raise ValueError(f"path is outside /workspace: {source}")
    if path != root and not path.startswith(root + os.sep):
        raise ValueError(f"path is outside /workspace: {source}")
    return path


def workspace_dest_path(
    workspace: str,
    *,
    sender: str,
    filename: str,
    dest_path: str | None,
) -> tuple[str, str]:
    """Host path and the /workspace path shown to the mind.

    dest_path is workspace-relative, or an absolute /workspace path.
    The default is /workspace/inbox/<sender>/<safe_filename>.
    """
    safe = safe_filename(filename)
    sender_dir = safe_filename(sender) or "mind"
    if dest_path is None or str(dest_path).strip() == "":
        rel = os.path.join("inbox", sender_dir, safe)
        shown = f"{_WORKSPACE}/inbox/{sender_dir}/{safe}"
    else:
        raw = str(dest_path).strip().strip("\"'`")
        if raw.startswith("file://"):
            raw = raw[7:]
        if raw.startswith("~"):
            raise ValueError(f"path is outside /workspace: {dest_path}")
        if raw == _WORKSPACE or raw.startswith(_WORKSPACE + "/"):
            rel = raw[len(_WORKSPACE):].lstrip("/")
        elif os.path.isabs(raw):
            root = os.path.abspath(workspace)
            abs_path = os.path.abspath(raw)
            if abs_path != root and not abs_path.startswith(root + os.sep):
                raise ValueError(f"path is outside /workspace: {dest_path}")
            rel = os.path.relpath(abs_path, root)
        else:
            rel = raw
        rel = rel.replace("\\", "/").lstrip("/")
        if not rel or rel in (".", "..") or rel.endswith("/"):
            # A directory destination keeps the original filename.
            rel = os.path.join(rel.rstrip("/"), safe) if rel not in ("", ".", "..") else safe
        parts = [p for p in rel.split("/") if p not in ("", ".")]
        if any(p == ".." for p in parts):
            raise ValueError(f"path is outside /workspace: {dest_path}")
        if not parts:
            raise ValueError(f"path is outside /workspace: {dest_path}")
        rel = os.path.join(*parts)
        shown = _WORKSPACE + "/" + "/".join(parts)
    host = os.path.abspath(os.path.join(workspace, rel))
    root = os.path.abspath(workspace)
    if host != root and not host.startswith(root + os.sep):
        raise ValueError(f"path is outside /workspace: {dest_path or shown}")
    return host, shown


def write_workspace_file(workspace: str, host_path: str, data: bytes) -> str:
    """Write bytes into this mind's workspace. Refuses a symlink escape."""
    root = os.path.realpath(workspace)
    parent = os.path.dirname(host_path)
    os.makedirs(parent, exist_ok=True)
    real_parent = os.path.realpath(parent)
    if real_parent != root and not real_parent.startswith(root + os.sep):
        raise ValueError("path is outside /workspace")
    if os.path.lexists(host_path) and os.path.islink(host_path):
        raise ValueError("destination is a symlink")
    if os.path.isdir(host_path):
        raise ValueError("destination is a directory")
    tmp = host_path + ".tmp-" + secrets.token_hex(4)
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
        os.replace(tmp, host_path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    real_written = os.path.realpath(host_path)
    if real_written != root and not real_written.startswith(root + os.sep):
        try:
            os.remove(host_path)
        except OSError:
            pass
        raise ValueError("path is outside /workspace")
    try:
        os.chmod(host_path, 0o666)
    except OSError:
        pass
    return host_path


def normalize_file_paths(raw) -> list[str]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("file_paths must be a path or a list of paths")
    if len(items) > MAX_MIND_FILES:
        raise ValueError(f"at most {MAX_MIND_FILES} files")
    out = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("each file path must be a non-empty string")
        out.append(item.strip().strip("\"'`"))
    return out


def _unique_name(name: str, used: set[str]) -> str:
    if name not in used:
        return name
    stem, ext = os.path.splitext(name)
    n = 2
    while True:
        candidate = f"{stem}-{n}{ext}"
        if candidate not in used:
            return candidate
        n += 1


def _make_readonly(path: str) -> None:
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    except OSError:
        pass


def _make_readonly_dir(path: str) -> None:
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    except OSError:
        pass


def _force_remove_tree(path: str) -> None:
    if not os.path.isdir(path):
        return
    for dirpath, dirnames, filenames in os.walk(path):
        try:
            os.chmod(dirpath, 0o755)
        except OSError:
            pass
        for name in filenames:
            target = os.path.join(dirpath, name)
            try:
                os.chmod(target, 0o644)
            except OSError:
                pass
            try:
                os.remove(target)
            except OSError:
                pass
    try:
        os.rmdir(path)
    except OSError:
        pass
