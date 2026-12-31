"""Request checks and response headers for the password-protected UI."""

from __future__ import annotations

from urllib.parse import urlparse

SECURITY_HEADERS = {
    # The UI is one HTML file with inline CSS and script. A script-src policy
    # would break it, so CSP only carries frame-ancestors.
    "Content-Security-Policy": "frame-ancestors 'none'",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    # same-origin, not no-referrer. The login form is a navigation. no-referrer
    # makes the browser send Origin: null on that POST, and the origin check
    # then rejects a correct password.
    "Referrer-Policy": "same-origin",
    "Cache-Control": "no-store",
}

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def origin_matches(origin_header: str | None, host_header: str | None, tls: bool) -> bool:
    if not origin_header or not host_header:
        return False
    if origin_header == "null":
        return False
    try:
        origin = urlparse(origin_header)
    except Exception:
        return False
    if origin.username or origin.password:
        return False
    if origin.scheme != ("https" if tls else "http"):
        return False
    host = host_header.strip().lower()
    if not host or any(ch in host for ch in " @\\/"):
        return False
    origin_host = (origin.netloc or "").lower()
    if origin_host == host:
        return True
    name = (origin.hostname or "").lower()
    if not origin.port and tls and host == f"{name}:443":
        return True
    if not origin.port and not tls and host == f"{name}:80":
        return True
    return False


def origin_ok(origin_header: str | None, host_header: str | None, fetch_site: str | None, tls: bool) -> bool:
    if fetch_site and fetch_site not in ("same-origin", "none"):
        return False
    return origin_matches(origin_header, host_header, tls)


def apply_security_headers(response):
    for key, value in SECURITY_HEADERS.items():
        response.headers.setdefault(key, value)
    return response


def is_loopback_host(host: str) -> bool:
    value = (host or "").strip().lower()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    return value in {"127.0.0.1", "::1", "localhost"}
