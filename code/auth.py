"""Password hash, in-memory sessions, and login rate limiting.

The hash lives in a config directory outside the repository. Sessions never
touch disk. A blocked login is rejected before scrypt runs.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import time

SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_KEYLEN = 32
SCRYPT_SALT_LEN = 16
SCRYPT_MAXMEM = 64 * 1024 * 1024

MIN_PASSWORD = 8
MAX_PASSWORD = 1024

SESSION_TTL_SEC = 12 * 60 * 60
SESSION_COOKIE = "mm_session"

PASSWORD_FILENAME = "auth.json"

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".config", "marmot-mind-2")


class AuthError(ValueError):
    """A password, config path, or password file that the server will not use."""


def default_config_dir() -> str:
    return os.environ.get("MARMOT_CONFIG_DIR") or DEFAULT_CONFIG_DIR


def password_file_path(config_dir: str) -> str:
    return os.path.join(config_dir, PASSWORD_FILENAME)


def _nearest_existing(target: str) -> str:
    cur = os.path.abspath(target)
    while not os.path.exists(cur):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    try:
        return os.path.realpath(cur)
    except OSError:
        return cur


def _is_inside(parent: str, child: str) -> bool:
    parent = os.path.abspath(parent)
    child = os.path.abspath(child)
    try:
        rel = os.path.relpath(child, parent)
    except ValueError:
        return False
    return rel == os.curdir or (rel != os.pardir and not rel.startswith(os.pardir + os.sep))


def assert_outside_repo(target: str, label: str) -> str:
    """Refuse a path that resolves inside this repository, including via symlink."""
    resolved = os.path.abspath(os.path.expanduser(target))
    real = resolved
    try:
        real = os.path.realpath(resolved)
    except OSError:
        ancestor = _nearest_existing(resolved)
        rest = os.path.relpath(resolved, ancestor) if resolved != ancestor else ""
        try:
            ancestor_real = os.path.realpath(_nearest_existing(resolved))
        except OSError:
            ancestor_real = ancestor
        real = os.path.join(ancestor_real, rest) if rest and rest != os.curdir else ancestor_real
    repo = os.path.realpath(REPO_ROOT)
    if _is_inside(repo, resolved) or _is_inside(repo, real):
        raise AuthError(
            f"Refusing to use {label} inside the repository ({resolved}). "
            "Put it in ~/.config/marmot-mind-2 or pass a path outside the repo."
        )
    return resolved


def resolve_config_dir(config_dir: str | None = None) -> str:
    return assert_outside_repo(config_dir or default_config_dir(), "the config directory")


def ensure_private_dir(path: str) -> None:
    os.makedirs(path, mode=0o700, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def assert_password_policy(password: str) -> None:
    if not isinstance(password, str):
        raise AuthError(f"Password must be {MIN_PASSWORD} to {MAX_PASSWORD} characters.")
    if len(password) < MIN_PASSWORD or len(password) > MAX_PASSWORD:
        raise AuthError(f"Password must be {MIN_PASSWORD} to {MAX_PASSWORD} characters.")


def _b64decode(value: str) -> bytes:
    try:
        return base64.b64decode(value.encode("ascii"), validate=True)
    except Exception as exc:
        raise AuthError("Unsupported password file.") from exc


def _derive(password: str, salt: bytes, n: int, r: int, p: int, keylen: int) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        dklen=keylen,
        maxmem=SCRYPT_MAXMEM,
    )


def atomic_write(path: str, data: bytes, mode: int = 0o600) -> None:
    directory = os.path.dirname(path)
    ensure_private_dir(directory)
    fd, tmp = tempfile.mkstemp(prefix=".auth-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
        os.chmod(path, mode)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_password_file(path: str, password: str) -> None:
    assert_password_policy(password)
    salt = secrets.token_bytes(SCRYPT_SALT_LEN)
    digest = _derive(password, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_KEYLEN)
    body = {
        "version": 1,
        "algorithm": "scrypt",
        "N": SCRYPT_N,
        "r": SCRYPT_R,
        "p": SCRYPT_P,
        "keylen": SCRYPT_KEYLEN,
        "salt": base64.b64encode(salt).decode("ascii"),
        "hash": base64.b64encode(digest).decode("ascii"),
    }
    payload = (json.dumps(body, indent=2) + "\n").encode("utf-8")
    atomic_write(path, payload, 0o600)


def load_password_file(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            parsed = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise AuthError("Unsupported password file.") from exc
    if not isinstance(parsed, dict):
        raise AuthError("Unsupported password file.")
    if parsed.get("algorithm") != "scrypt" or parsed.get("version") != 1:
        raise AuthError("Unsupported password file.")
    n = parsed.get("N")
    r = parsed.get("r")
    p = parsed.get("p")
    keylen = parsed.get("keylen")
    salt = parsed.get("salt")
    digest = parsed.get("hash")
    if (
        n != SCRYPT_N
        or r != SCRYPT_R
        or p != SCRYPT_P
        or keylen != SCRYPT_KEYLEN
        or not isinstance(salt, str)
        or not isinstance(digest, str)
    ):
        raise AuthError("Refusing password file with unexpected scrypt parameters.")
    salt_bytes = _b64decode(salt)
    hash_bytes = _b64decode(digest)
    if len(salt_bytes) != SCRYPT_SALT_LEN or len(hash_bytes) != SCRYPT_KEYLEN:
        raise AuthError("Refusing password file with unexpected scrypt parameters.")
    return {
        "N": n,
        "r": r,
        "p": p,
        "keylen": keylen,
        "salt": salt_bytes,
        "hash": hash_bytes,
    }


def verify_password(path: str, password: str) -> bool:
    stored = load_password_file(path)
    if not isinstance(password, str):
        password = ""
    candidate = password[:MAX_PASSWORD] if len(password) > MAX_PASSWORD else password
    actual = _derive(
        candidate,
        stored["salt"],
        stored["N"],
        stored["r"],
        stored["p"],
        stored["keylen"],
    )
    expected = stored["hash"]
    if len(actual) != len(expected):
        return False
    match = hmac.compare_digest(actual, expected)
    if len(password) > MAX_PASSWORD:
        return False
    return match


class SessionStore:
    """Random session tokens kept only in this process."""

    def __init__(self, ttl_sec: int = SESSION_TTL_SEC):
        self.ttl_sec = ttl_sec
        self._sessions: dict[str, dict] = {}

    def create(self, now: float | None = None) -> str:
        now = time.time() if now is None else now
        token = secrets.token_urlsafe(32)
        self._sessions[token] = {
            "created_at": now,
            "expires_at": now + self.ttl_sec,
        }
        return token

    def get(self, token: str | None, now: float | None = None) -> dict | None:
        if not token or not isinstance(token, str):
            return None
        if not (20 <= len(token) <= 128):
            return None
        if any(ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_" for ch in token):
            return None
        session = self._sessions.get(token)
        if session is None:
            return None
        now = time.time() if now is None else now
        if session["expires_at"] <= now:
            self._sessions.pop(token, None)
            return None
        return session

    def delete(self, token: str | None) -> None:
        if token:
            self._sessions.pop(token, None)

    def delete_all(self) -> None:
        self._sessions.clear()


class LoginLimiter:
    """After 5 failures, wait 2s, 4s, 8s, … capped at 15 minutes.

    A blocked attempt does not run scrypt and does not extend the window.
    """

    def __init__(self, max_before_block: int = 5, cap_sec: float = 15 * 60):
        self.max_before_block = max_before_block
        self.cap_sec = cap_sec
        self._buckets: dict[str, dict] = {}

    def check(self, ip: str, now: float | None = None) -> tuple[bool, int]:
        now = time.time() if now is None else now
        bucket = self._buckets.get(ip)
        if not bucket or bucket["blocked_until"] <= now:
            return True, 0
        retry = max(1, int((bucket["blocked_until"] - now) + 0.999))
        return False, retry

    def fail(self, ip: str, now: float | None = None) -> int | None:
        now = time.time() if now is None else now
        self._trim()
        bucket = self._buckets.get(ip) or {"fails": 0, "blocked_until": 0.0}
        bucket["fails"] += 1
        blocked = None
        if bucket["fails"] >= self.max_before_block:
            exp = bucket["fails"] - (self.max_before_block - 1)
            delay = min(self.cap_sec, 2 ** exp)
            bucket["blocked_until"] = now + delay
            blocked = max(1, int(delay + 0.999))
        self._buckets[ip] = bucket
        return blocked

    def success(self, ip: str) -> None:
        self._buckets.pop(ip, None)

    def _trim(self) -> None:
        if len(self._buckets) <= 10000:
            return
        first = next(iter(self._buckets), None)
        if first is not None:
            self._buckets.pop(first, None)


def client_ip(remote_addr: str | None) -> str:
    addr = remote_addr or "unknown"
    if addr.startswith("::ffff:"):
        return addr[7:]
    return addr
