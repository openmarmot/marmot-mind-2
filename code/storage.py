#!/usr/bin/env python3
"""Per-mind SQLite storage.

Everything for one mind lives under data/minds/{username}/:
mind.db (config, notes, this chat), memory/topics/, and workspace/.
workspace/ is the only directory mounted into that mind's container.
Chat uploads are files in workspace/uploads/, so the container sees them
at /workspace/uploads. Each store has its own lock so minds do not block
each other.
"""

import os
import re
import json
import secrets
import shutil
import sqlite3
import threading
from contextlib import contextmanager

from clock import utcnow_iso


def auto_wake_enabled(store) -> bool:
    """True unless this mind turned automatic wake off. A missing value is on."""
    value = store.get_config("auto_wake")
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    return True


def safe_filename(name: str) -> str:
    base = os.path.basename(name or "") or "file"
    base = re.sub(r"[^\w.\- ]+", "_", base, flags=re.UNICODE).strip(" .") or "file"
    return base[:120]


# Text columns that may quote an upload path. Attachment rows are updated
# separately so the chat UI still receives a host path it can open.
_TEXT_COLUMNS = (
    ("messages", "text", "id"),
    ("observations", "note", "id"),
    ("activity", "detail", "id"),
    ("mind_state", "value", "key"),
    ("config", "value", "key"),
)


def _plain_upload_name(name: str) -> bool:
    if not name or name in (".", ".."):
        return False
    return os.sep not in name and "/" not in name and "\\" not in name


def _same_bytes(left: str, right: str) -> bool:
    try:
        if os.path.getsize(left) != os.path.getsize(right):
            return False
        with open(left, "rb") as a, open(right, "rb") as b:
            while True:
                chunk_a = a.read(1024 * 1024)
                chunk_b = b.read(1024 * 1024)
                if chunk_a != chunk_b:
                    return False
                if not chunk_a:
                    return True
    except OSError:
        return False


def rewrite_legacy_upload_text(
    text: str,
    *,
    old_prefix: str,
    container_prefix: str,
    conflicts: set[str],
    exact: list[tuple[str, str]],
) -> str:
    """Point stored text at /workspace/uploads/<file>.

    `exact` is the list of attachment paths being moved, including a path
    recorded before the data directory itself was moved. `old_prefix` covers
    every other mention of this machine's old uploads directory. A name in
    `conflicts` is still at the old path, so those mentions stay.
    """
    if not text:
        return text or ""
    for old, new in exact:
        if not old or old == new or old not in text:
            continue
        if os.path.basename(old) in conflicts:
            continue
        text = text.replace(old, new)
    if old_prefix and old_prefix in text:
        text = _replace_upload_prefix(text, old_prefix, container_prefix, conflicts)
    return text


def _replace_upload_prefix(
    text: str, old_prefix: str, container_prefix: str, conflicts: set[str]
) -> str:
    if not conflicts:
        return text.replace(old_prefix, container_prefix)
    parts: list[str] = []
    i = 0
    while True:
        j = text.find(old_prefix, i)
        if j < 0:
            parts.append(text[i:])
            break
        rest = text[j + len(old_prefix):]
        if _rest_is_conflict(rest, conflicts):
            parts.append(text[i:j + len(old_prefix)])
            i = j + len(old_prefix)
            continue
        parts.append(text[i:j])
        parts.append(container_prefix)
        i = j + len(old_prefix)
    return "".join(parts)


def _rest_is_conflict(rest: str, conflicts: set[str]) -> bool:
    for name in conflicts:
        if not rest.startswith(name):
            continue
        after = rest[len(name):]
        if after == "" or after[0] in " \n\t\r\"'`<>()[]{}|,;":
            return True
    return False


class MindStore:
    def __init__(self, data_root: str, username: str):
        self.username = username
        self.dir = os.path.join(data_root, username)
        os.makedirs(self.dir, exist_ok=True)
        self.db_path = os.path.join(self.dir, "mind.db")
        # The container bind-mounts only this directory. mind.db stays beside it,
        # on the host, and is not visible inside the container.
        self.workspace_dir = os.path.join(self.dir, "workspace")
        os.makedirs(self.workspace_dir, exist_ok=True)
        try:
            os.chmod(self.workspace_dir, 0o777)
        except OSError:
            pass
        self.tool_calls_dir = self.workspace_dir
        # Inside the mount, so the container reads these at /workspace/uploads.
        # The directory stays writable by the mind. The chat UI reads this
        # same host folder.
        self.uploads_dir = os.path.join(self.workspace_dir, "uploads")
        os.makedirs(self.uploads_dir, exist_ok=True)
        try:
            os.chmod(self.uploads_dir, 0o777)
        except OSError:
            pass
        self.memory_dir = os.path.join(self.dir, "memory")
        self.topics_dir = os.path.join(self.memory_dir, "topics")
        os.makedirs(self.topics_dir, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()
        self._migrate_legacy_uploads()

    @contextmanager
    def _connect(self):
        with self._lock:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self):
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS config (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS mind_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    note TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    author TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS attachments (
                    id TEXT PRIMARY KEY,
                    message_id INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    mime TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    path TEXT NOT NULL,
                    bytes INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS activity (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    detail TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS mind_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    direction TEXT NOT NULL,
                    peer TEXT NOT NULL,
                    sender TEXT NOT NULL,
                    recipient TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    attachments TEXT NOT NULL,
                    wake INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    read_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_attachments_message
                    ON attachments(message_id);
                CREATE INDEX IF NOT EXISTS idx_mind_messages_peer
                    ON mind_messages(peer, id);
                CREATE INDEX IF NOT EXISTS idx_mind_messages_thread
                    ON mind_messages(thread_id, id);
                CREATE INDEX IF NOT EXISTS idx_mind_messages_unread
                    ON mind_messages(direction, read_at, id);
                """
            )

    # ----- config / state -----
    def get_config(self, key: str, default=None):
        return self._get("config", key, default)

    def set_config(self, key: str, value):
        self._set("config", key, value)

    def get_state(self, key: str, default=None):
        return self._get("mind_state", key, default)

    def set_state(self, key: str, value):
        self._set("mind_state", key, value)

    def _get(self, table: str, key: str, default=None):
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT value FROM {table} WHERE key = ?", (key,)
            ).fetchone()
        if not row:
            return default
        try:
            return json.loads(row["value"])
        except Exception:
            return row["value"]

    def _set(self, table: str, key: str, value):
        raw = json.dumps(value)
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO {table} (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, raw),
            )

    def bump(self, key: str, n: int = 1) -> int:
        with self._lock:
            cur = int(self.get_state(key) or 0) + int(n)
            self.set_state(key, cur)
            return cur

    def add_uptime(self, seconds: float) -> float:
        try:
            extra = float(seconds)
        except (TypeError, ValueError):
            extra = 0.0
        if extra < 0:
            extra = 0.0
        with self._lock:
            total = float(self.get_state("uptime_seconds") or 0) + extra
            total = round(total, 3)
            self.set_state("uptime_seconds", total)
            return total

    # ----- observations -----
    def add_observation(self, note: str, max_keep: int = 50):
        note = (note or "").strip()
        if not note:
            return
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO observations (ts, note) VALUES (?, ?)",
                (utcnow_iso(), note),
            )
            conn.execute(
                """
                DELETE FROM observations WHERE id NOT IN (
                    SELECT id FROM observations ORDER BY id DESC LIMIT ?
                )
                """,
                (max_keep,),
            )

    def recent_observations(self, limit: int = 15) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT ts, note FROM observations ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"ts": r["ts"], "note": r["note"]} for r in reversed(rows)]

    # ----- activity (what the loop has been doing) -----
    def add_activity(self, kind: str, detail: str, max_keep: int = 40):
        detail = (detail or "").strip()
        kind = (kind or "").strip() or "note"
        if not detail:
            return
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO activity (ts, kind, detail) VALUES (?, ?, ?)",
                (utcnow_iso(), kind, detail[:500]),
            )
            conn.execute(
                """
                DELETE FROM activity WHERE id NOT IN (
                    SELECT id FROM activity ORDER BY id DESC LIMIT ?
                )
                """,
                (max_keep,),
            )

    def recent_activity(self, limit: int = 12) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT ts, kind, detail FROM activity ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"ts": r["ts"], "kind": r["kind"], "detail": r["detail"]} for r in rows]

    # ----- durable memory (markdown topics) -----
    def write_topic(self, title: str, body: str) -> dict | None:
        title = (title or "").strip()
        body = (body or "").strip()
        slug = _topic_slug(title)
        if not slug or not title:
            return None
        low = body.lower()
        if not body or low in ("none", "n/a", "nothing significant"):
            return None
        text = _topic_file_text(title, body)
        path = os.path.join(self.topics_dir, slug + ".md")
        with self._lock:
            os.makedirs(self.topics_dir, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text if text.endswith("\n") else text + "\n")
            self._write_memory_index()
        return {"title": title, "slug": slug}

    def read_topic(self, title: str) -> dict | None:
        slug = _topic_slug(title)
        if not slug:
            return None
        with self._lock:
            hit = self._topic_from_slug(slug)
            if hit:
                return hit
            want = (title or "").strip().lower()
            for item in self._list_topics_unlocked():
                if item["title"].lower() == want:
                    return item
        return None

    def delete_topic(self, title: str) -> dict | None:
        found = self.read_topic(title)
        if not found:
            return None
        path = os.path.join(self.topics_dir, found["slug"] + ".md")
        with self._lock:
            if os.path.isfile(path):
                os.remove(path)
            self._write_memory_index()
        return {"title": found["title"], "slug": found["slug"]}

    def list_topics(self) -> list[dict]:
        with self._lock:
            return self._list_topics_unlocked()

    def messages_from(self, author: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE author = ? ORDER BY id ASC",
                (author,),
            ).fetchall()
            return self._hydrate(conn, rows)

    def oldest_message(self, author: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM messages WHERE author = ? ORDER BY id ASC LIMIT 1",
                (author,),
            ).fetchone()
            if not row:
                return None
            return self._hydrate(conn, [row])[0]

    def memory_prompt(self) -> str:
        """Whole pages for the think loop.

        Smallest pages go in first, so a short credential page is not pushed
        out by a long status dump. A page is included whole or not at all.
        A cut first line was being copied as if it were the token.
        """
        topics = self.list_topics()
        if not topics:
            return ""
        selected = []
        omitted = []
        used = 0
        for topic in sorted(topics, key=lambda t: (len(t["body"]), t["title"].lower())):
            body = _page_body(topic["body"], topic["title"])
            block = f"### {topic['title']}\n{body}" if body else f"### {topic['title']}"
            extra = len(block) + (2 if selected else 0)
            if used + extra <= _MEMORY_PROMPT_CHARS:
                selected.append((topic["title"], block))
                used += extra
            else:
                omitted.append(topic["title"])
        selected.sort(key=lambda item: item[0].lower())
        lines = [
            "Pages are the whole text. remember with the same title replaces a page. "
            "forget deletes one."
        ]
        if selected:
            lines.append("\n\n".join(block for _, block in selected))
        if omitted:
            lines.append(
                "These pages did not fit. read_memory opens one:\n"
                + "\n".join(f"- {title}" for title in sorted(omitted, key=str.lower))
            )
        return "\n\n".join(lines)

    def _topic_from_slug(self, slug: str) -> dict | None:
        path = os.path.join(self.topics_dir, slug + ".md")
        if not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8") as f:
            text = f.read()
        title, summary = _parse_topic(text, slug)
        return {"title": title, "slug": slug, "summary": summary, "body": text}

    def _list_topics_unlocked(self) -> list[dict]:
        if not os.path.isdir(self.topics_dir):
            return []
        out = []
        for name in os.listdir(self.topics_dir):
            if not name.endswith(".md") or name.startswith("."):
                continue
            slug = name[:-3]
            item = self._topic_from_slug(slug)
            if item:
                out.append(item)
        out.sort(key=lambda t: t["title"].lower())
        return out

    def _write_memory_index(self) -> None:
        os.makedirs(self.memory_dir, exist_ok=True)
        topics = self._list_topics_unlocked()
        lines = [
            "# Memory",
            "",
            "> Generated. Use remember / forget; do not edit this file.",
            "",
        ]
        if topics:
            lines.append("## Topics")
            lines.append("")
            for t in topics:
                summary = t["summary"]
                line = f"- **{t['title']}**"
                if summary:
                    line += f" — {summary}"
                line += f" (`topics/{t['slug']}.md`)"
                lines.append(line)
            lines.append("")
        else:
            lines.append("No topics yet.")
            lines.append("")
        path = os.path.join(self.memory_dir, "MEMORY.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    # ----- legacy uploads (data/minds/{name}/uploads -> workspace/uploads) -----
    def _migrate_legacy_uploads(self) -> None:
        """Move the old uploads directory into the workspace and fix mind.db.

        Idempotent. Files already at the new path with the same bytes are
        dropped from the old directory. A different file with the same name
        is left where it is, and references to that name are not rewritten.
        Attachment paths become the new host path so the chat UI can read
        them. Other text that named the old directory becomes
        /workspace/uploads/<file>.
        """
        old_dir = os.path.join(self.dir, "uploads")
        if os.path.realpath(old_dir) == os.path.realpath(self.uploads_dir):
            return
        conflicts = self._move_legacy_upload_files(old_dir)
        self._rewrite_legacy_upload_refs(old_dir, conflicts)

    def _move_legacy_upload_files(self, old_dir: str) -> set[str]:
        """Move plain files. Returns names left behind because the new file differs."""
        conflicts: set[str] = set()
        if not os.path.isdir(old_dir) or os.path.islink(old_dir):
            return conflicts
        for name in os.listdir(old_dir):
            if not _plain_upload_name(name):
                continue
            src = os.path.join(old_dir, name)
            if os.path.islink(src) or not os.path.isfile(src):
                continue
            dst = os.path.join(self.uploads_dir, name)
            if os.path.lexists(dst):
                if os.path.isfile(dst) and not os.path.islink(dst) and _same_bytes(src, dst):
                    try:
                        os.remove(src)
                    except OSError:
                        pass
                else:
                    conflicts.add(name)
                continue
            try:
                os.replace(src, dst)
            except OSError:
                try:
                    shutil.move(src, dst)
                except OSError:
                    conflicts.add(name)
                    continue
        try:
            os.rmdir(old_dir)
        except OSError:
            pass
        return conflicts

    def _rewrite_legacy_upload_refs(self, old_dir: str, conflicts: set[str]) -> None:
        old_prefix = os.path.abspath(old_dir) + os.sep
        container = "/workspace/uploads/"
        exact: list[tuple[str, str]] = []
        with self._connect() as conn:
            rows = conn.execute("SELECT id, path FROM attachments").fetchall()
            for row in rows:
                path = row["path"] or ""
                name = self._legacy_upload_name(path, old_prefix)
                if not name or name in conflicts:
                    continue
                new_path = os.path.abspath(os.path.join(self.uploads_dir, name))
                root = os.path.realpath(self.uploads_dir)
                if os.path.realpath(os.path.dirname(new_path)) != root:
                    continue
                if path != new_path:
                    conn.execute(
                        "UPDATE attachments SET path = ? WHERE id = ?",
                        (new_path, row["id"]),
                    )
                    exact.append((path, container + name))
            transform = lambda text: rewrite_legacy_upload_text(
                text,
                old_prefix=old_prefix,
                container_prefix=container,
                conflicts=conflicts,
                exact=exact,
            )
            for table, column, key in _TEXT_COLUMNS:
                stored = conn.execute(f"SELECT {key}, {column} FROM {table}").fetchall()
                for row in stored:
                    old = row[column] or ""
                    new = transform(old)
                    if new != old:
                        conn.execute(
                            f"UPDATE {table} SET {column} = ? WHERE {key} = ?",
                            (new, row[key]),
                        )
        self._rewrite_memory_texts(transform)

    def _legacy_upload_name(self, path: str, old_prefix: str) -> str | None:
        """Filename if path points at the old uploads directory, else None.

        A path already under workspace/uploads is not legacy. A path from a
        data directory that has since moved still matches /{name}/uploads/<file>.
        """
        if not path:
            return None
        new_prefix = os.path.abspath(self.uploads_dir) + os.sep
        if path.startswith(new_prefix):
            return None
        if path.startswith(old_prefix):
            rel = path[len(old_prefix):]
        else:
            suffix = f"{os.sep}{self.username}{os.sep}uploads{os.sep}"
            idx = path.rfind(suffix)
            if idx < 0:
                return None
            rel = path[idx + len(suffix):]
        if not _plain_upload_name(rel):
            return None
        return rel

    def _rewrite_memory_texts(self, transform) -> None:
        """Same path rewrite in memory pages. Those are not in mind.db."""
        if not os.path.isdir(self.memory_dir):
            return
        changed = False
        for dirpath, dirnames, filenames in os.walk(self.memory_dir):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and not os.path.islink(os.path.join(dirpath, d))]
            for name in filenames:
                if not name.endswith(".md") or name.startswith("."):
                    continue
                path = os.path.join(dirpath, name)
                if os.path.islink(path) or not os.path.isfile(path):
                    continue
                try:
                    with open(path, encoding="utf-8") as handle:
                        text = handle.read()
                except OSError:
                    continue
                new = transform(text)
                if new == text:
                    continue
                try:
                    with open(path, "w", encoding="utf-8") as handle:
                        handle.write(new)
                except OSError:
                    continue
                changed = True
        if changed:
            self._write_memory_index()

    # ----- chat -----
    def save_upload(self, data: bytes, name: str, *, kind: str, mime: str) -> dict:
        fid = secrets.token_hex(8)
        safe = safe_filename(name)
        path = os.path.abspath(os.path.join(self.uploads_dir, f"{fid}_{safe}"))
        with open(path, "wb") as f:
            f.write(data)
        return {
            "id": fid,
            "name": safe,
            "mime": mime,
            "kind": kind,
            "path": path,
            "bytes": len(data),
        }

    def add_message(self, author: str, text: str, attachments: list | None = None) -> dict:
        author = (author or "").strip()
        if author not in ("human", "mind"):
            raise ValueError("author must be human or mind")
        text = text or ""
        attachments = list(attachments or [])
        if not text.strip() and not attachments:
            raise ValueError("empty message")
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO messages (author, text, created_at) VALUES (?, ?, ?)",
                (author, text, utcnow_iso()),
            )
            mid = int(cur.lastrowid)
            for att in attachments:
                conn.execute(
                    """
                    INSERT INTO attachments
                        (id, message_id, name, mime, kind, path, bytes)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        att["id"],
                        mid,
                        att.get("name") or "file",
                        att.get("mime") or "application/octet-stream",
                        att.get("kind") or "file",
                        att.get("path") or "",
                        int(att.get("bytes") or 0),
                    ),
                )
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (mid,)).fetchone()
            return self._hydrate(conn, [row])[0]

    def clear_messages(self) -> int:
        with self._connect() as conn:
            paths = [
                r["path"]
                for r in conn.execute("SELECT path FROM attachments").fetchall()
            ]
            count = conn.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"]
            conn.execute("DELETE FROM attachments")
            conn.execute("DELETE FROM messages")
        for path in paths:
            self._remove_upload(path)
        self.set_state("last_seen_message_id", 0)
        return int(count)

    def _remove_upload(self, path: str) -> None:
        if not path:
            return
        real = os.path.realpath(path)
        root = os.path.realpath(self.uploads_dir)
        if real != root and not real.startswith(root + os.sep):
            return
        try:
            os.remove(real)
        except OSError:
            pass

    def message_count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"])

    def latest_message_id(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(id) AS n FROM messages").fetchone()
        return int(row["n"] or 0)

    def oldest_message_id(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT MIN(id) AS n FROM messages").fetchone()
        return int(row["n"] or 0)

    def count_human_after(self, after_id: int) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE id > ? AND author = 'human'",
                (int(after_id or 0),),
            ).fetchone()
        return int(row["n"])

    def recent_messages(self, limit: int = 50) -> list[dict]:
        limit = max(1, min(int(limit or 50), 200))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            rows = list(reversed(rows))
            return self._hydrate(conn, rows)

    def messages_after(self, after_id: int, limit: int = 100) -> list[dict]:
        limit = max(1, min(int(limit or 100), 200))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE id > ? ORDER BY id ASC LIMIT ?",
                (int(after_id or 0), limit),
            ).fetchall()
            return self._hydrate(conn, rows)

    def unseen_human(self, after_id: int, limit: int = 80) -> list[dict]:
        """Newest human messages after id, returned oldest-first."""
        limit = max(1, min(int(limit or 80), 200))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE id > ? AND author = 'human'
                ORDER BY id DESC LIMIT ?
                """,
                (int(after_id or 0), limit),
            ).fetchall()
            rows = list(reversed(rows))
            return self._hydrate(conn, rows)

    def transcript_snapshot(self, last_seen: int, limit: int = 80) -> dict:
        """Read initial transcript state from one consistent SQLite snapshot."""
        limit = max(1, min(int(limit or 80), 200))
        seen = int(last_seen or 0)
        with self._connect() as conn:
            latest = int(conn.execute("SELECT MAX(id) AS n FROM messages").fetchone()["n"] or 0)
            oldest = int(conn.execute("SELECT MIN(id) AS n FROM messages").fetchone()["n"] or 0)
            unseen_count = int(
                conn.execute(
                    "SELECT COUNT(*) AS n FROM messages WHERE id > ? AND author = 'human'",
                    (seen,),
                ).fetchone()["n"]
            )
            unseen_rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE id > ? AND author = 'human'
                ORDER BY id DESC LIMIT ?
                """,
                (seen, limit),
            ).fetchall()
            recent_rows = conn.execute(
                "SELECT * FROM messages ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return {
                "latest_id": latest,
                "oldest_id": oldest,
                "unseen_count": unseen_count,
                "unseen": self._hydrate(conn, list(reversed(unseen_rows))),
                "recent": self._hydrate(conn, list(reversed(recent_rows))),
            }

    def messages_before(self, before_id: int | None, limit: int = 40) -> list[dict]:
        limit = max(1, min(int(limit or 40), 200))
        with self._connect() as conn:
            if before_id is not None:
                rows = conn.execute(
                    "SELECT * FROM messages WHERE id < ? ORDER BY id DESC LIMIT ?",
                    (int(before_id), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM messages ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            rows = list(reversed(rows))
            return self._hydrate(conn, rows)

    def search_messages(self, query: str, limit: int = 20) -> list[dict]:
        q = (query or "").strip()
        if not q:
            return []
        limit = max(1, min(int(limit or 20), 50))
        needle = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE text LIKE ? ESCAPE '\\'
                ORDER BY id DESC LIMIT ?
                """,
                (needle, limit),
            ).fetchall()
            rows = list(reversed(rows))
            return self._hydrate(conn, rows)

    def get_attachment(self, fid: str) -> dict | None:
        fid = (fid or "").strip()
        if not fid:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM attachments WHERE id = ?", (fid,)
            ).fetchone()
        if not row:
            return None
        return self._public_attachment(row)

    def latest_preview(self) -> dict | None:
        msgs = self.recent_messages(1)
        if not msgs:
            return None
        m = msgs[-1]
        text = " ".join((m.get("text") or "").split())
        if not text:
            atts = m.get("attachments") or []
            if atts:
                kind = "Image" if atts[0].get("kind") == "image" else "File"
                text = f"{kind}: {atts[0].get('name') or ''}".strip()
            else:
                text = ""
        return {
            "text": text[:160],
            "at": m.get("created_at"),
            "author": m.get("author"),
            "id": m.get("id"),
        }

    def _hydrate(self, conn, rows) -> list[dict]:
        if not rows:
            return []
        ids = [r["id"] for r in rows]
        marks = ",".join("?" * len(ids))
        atts = conn.execute(
            f"SELECT * FROM attachments WHERE message_id IN ({marks}) ORDER BY rowid",
            ids,
        ).fetchall()
        by_msg: dict[int, list] = {}
        for a in atts:
            by_msg.setdefault(a["message_id"], []).append(self._public_attachment(a))
        return [self._public_message(r, by_msg.get(r["id"], [])) for r in rows]

    def _public_attachment(self, row) -> dict:
        return {
            "id": row["id"],
            "name": row["name"],
            "mime": row["mime"],
            "kind": row["kind"],
            "path": row["path"],
            "bytes": int(row["bytes"] or 0),
            "url": f"/api/minds/{self.username}/files/{row['id']}",
        }

    def _public_message(self, row, attachments: list) -> dict:
        return {
            "id": int(row["id"]),
            "author": row["author"],
            "text": row["text"] or "",
            "created_at": row["created_at"],
            "attachments": attachments,
        }

    # ----- mind-to-mind inbox (separate from the human chat) -----
    def add_mind_message(
        self,
        *,
        direction: str,
        peer: str,
        sender: str,
        recipient: str,
        thread_id: str,
        text: str,
        attachments: list | None = None,
        wake: bool = True,
        read_at: str | None = None,
    ) -> dict:
        direction = (direction or "").strip()
        if direction not in ("in", "out"):
            raise ValueError("direction must be in or out")
        peer = (peer or "").strip()
        sender = (sender or "").strip()
        recipient = (recipient or "").strip()
        thread_id = (thread_id or "").strip()
        if not peer or not sender or not recipient or not thread_id:
            raise ValueError("mind message is missing a peer, sender, recipient, or thread")
        payload = json.dumps(list(attachments or []), ensure_ascii=False)
        created = utcnow_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO mind_messages
                    (direction, peer, sender, recipient, thread_id, text,
                     attachments, wake, created_at, read_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    direction,
                    peer,
                    sender,
                    recipient,
                    thread_id,
                    text or "",
                    payload,
                    1 if wake else 0,
                    created,
                    read_at,
                ),
            )
            mid = int(cur.lastrowid)
            row = conn.execute(
                "SELECT * FROM mind_messages WHERE id = ?", (mid,)
            ).fetchone()
        return self._public_mind_message(row)

    def get_mind_message(self, message_id: int) -> dict | None:
        try:
            mid = int(message_id)
        except (TypeError, ValueError):
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM mind_messages WHERE id = ?", (mid,)
            ).fetchone()
        if not row:
            return None
        return self._public_mind_message(row)

    def list_mind_messages(
        self,
        *,
        with_mind: str | None = None,
        thread_id: str | None = None,
        limit: int = 20,
        before_id: int | None = None,
    ) -> list[dict]:
        limit = max(1, min(int(limit or 20), 200))
        clauses = []
        args: list = []
        peer = (with_mind or "").strip()
        if peer:
            clauses.append("lower(peer) = ?")
            args.append(peer.lower())
        thread = (thread_id or "").strip()
        if thread:
            clauses.append("thread_id = ?")
            args.append(thread)
        if before_id is not None:
            clauses.append("id < ?")
            args.append(int(before_id))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        args.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM mind_messages{where} ORDER BY id DESC LIMIT ?",
                args,
            ).fetchall()
        return [self._public_mind_message(row) for row in reversed(rows)]

    def unread_incoming_mind_messages(self, limit: int = 40) -> list[dict]:
        limit = max(1, min(int(limit or 40), 200))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM mind_messages
                WHERE direction = 'in' AND read_at IS NULL
                ORDER BY id ASC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._public_mind_message(row) for row in rows]

    def unread_mind_message_count(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS n FROM mind_messages
                WHERE direction = 'in' AND read_at IS NULL
                """
            ).fetchone()
        return int(row["n"] or 0)

    def mind_message_count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM mind_messages").fetchone()
        return int(row["n"] or 0)

    def mark_mind_messages_read(self, ids: list[int]) -> int:
        wanted = []
        for item in ids or []:
            try:
                wanted.append(int(item))
            except (TypeError, ValueError):
                continue
        if not wanted:
            return 0
        now = utcnow_iso()
        marks = ",".join("?" * len(wanted))
        with self._connect() as conn:
            cur = conn.execute(
                f"""
                UPDATE mind_messages
                SET read_at = ?
                WHERE id IN ({marks}) AND direction = 'in' AND read_at IS NULL
                """,
                [now, *wanted],
            )
            return int(cur.rowcount or 0)

    def _public_mind_message(self, row) -> dict:
        raw = row["attachments"] or "[]"
        try:
            attachments = json.loads(raw)
        except Exception:
            attachments = []
        if not isinstance(attachments, list):
            attachments = []
        cleaned = []
        for item in attachments:
            if not isinstance(item, dict):
                continue
            name = item.get("filename") or item.get("name") or "file"
            cleaned.append({
                "filename": name,
                "name": name,
                "bytes": int(item.get("bytes") or 0),
                "mime": item.get("mime") or "application/octet-stream",
                "transfer_id": item.get("transfer_id") or "",
                "stored_name": item.get("stored_name") or name,
            })
        return {
            "id": int(row["id"]),
            "direction": row["direction"],
            "peer": row["peer"],
            "sender": row["sender"],
            "recipient": row["recipient"],
            "thread_id": row["thread_id"],
            "text": row["text"] or "",
            "attachments": cleaned,
            "wake": bool(row["wake"]),
            "created_at": row["created_at"],
            "read_at": row["read_at"],
        }


def _topic_slug(title: str) -> str:
    s = (title or "").strip().lower()
    s = re.sub(r"[^\w]+", "-", s, flags=re.UNICODE).strip("-")
    s = s.replace("_", "-")
    return s[:80]


def _topic_file_text(title: str, body: str) -> str:
    body = (body or "").strip()
    heading = f"# {title}"
    if body.startswith("# "):
        first = body.split("\n", 1)[0][2:].strip()
        if first.lower() == title.lower():
            return body if body.endswith("\n") else body + "\n"
    if body:
        return f"{heading}\n\n{body}\n"
    return heading + "\n"


# Whole pages in the think-loop notes, until this many characters. A page
# that does not fit is named and left closed. 24k is a handful of status
# dumps, and it leaves a 260k window for the chat.
_MEMORY_PROMPT_CHARS = 24_000


def _page_body(text: str, title: str) -> str:
    """Page text without a repeated top heading."""
    lines = (text or "").splitlines()
    if lines and lines[0].startswith("# "):
        heading = lines[0][2:].strip()
        if heading.lower() == (title or "").strip().lower():
            lines = lines[1:]
            while lines and not lines[0].strip():
                lines = lines[1:]
    return "\n".join(lines).strip()


def _parse_topic(text: str, slug: str) -> tuple[str, str]:
    lines = (text or "").splitlines()
    title = slug.replace("-", " ")
    i = 0
    if lines and lines[0].startswith("# "):
        title = lines[0][2:].strip() or title
        i = 1
    summary = ""
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        summary = line
        break
    if len(summary) > 160:
        summary = summary[:157].rstrip() + "…"
    return title, summary


def list_usernames(data_root: str) -> list[str]:
    if not os.path.isdir(data_root):
        return []
    names = []
    for name in sorted(os.listdir(data_root)):
        path = os.path.join(data_root, name)
        if ".deleting-" in name:
            continue
        if os.path.isdir(path) and os.path.isfile(os.path.join(path, "mind.db")):
            names.append(name)
    return names
