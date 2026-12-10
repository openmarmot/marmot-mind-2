import base64
import json
import os
import re

import requests

from sandbox import to_container_path

_FETCH_TIMEOUT = 20
# Stop a runaway download. The picture is scaled down after this, so the
# model never sees the original bytes.
_FETCH_MAX_BYTES = 48 * 1024 * 1024

_MIME_FROM_MAGIC = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
)


_LOOK_AT_IMAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "look_at_image",
        "description": (
            "Load an image from an http(s) URL, a workspace path, or an upload path from the chat "
            "so you can see it. Relative paths are in your workspace (/workspace on Fedora). "
            "Pixels are attached on the next turn."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "http(s) URL or local file path (png/jpeg/gif/webp/bmp).",
                },
                "focus": {
                    "type": "string",
                    "description": "Optional: what to pay attention to in the image.",
                },
            },
            "required": ["source"],
        },
    },
}


def host_upload_path(ctx, source: str) -> str | None:
    """A file under this mind's uploads directory, or None.

    The chat names those host paths. They are not mounted into the container.
    The harness may read them after realpath stays inside the uploads directory.
    Anything else, including mind.db, is not opened on the host.
    """
    store = getattr(ctx, "store", None) if ctx else None
    if store is None:
        return None
    path = source[7:] if isinstance(source, str) and source.startswith("file://") else source
    if not isinstance(path, str) or not path.startswith("/"):
        return None
    real = os.path.realpath(os.path.expanduser(path))
    root = os.path.realpath(store.uploads_dir)
    if real != root and not real.startswith(root + os.sep):
        return None
    if not os.path.isfile(real):
        return None
    return real


def _content_type_mime(ctype: str) -> str | None:
    mime = (ctype or "").split(";")[0].strip().lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    if mime in ("image/jpeg", "image/png", "image/gif", "image/webp", "image/bmp"):
        return mime
    return None


def _read_host_file(path: str, limit: int, too_big: str) -> bytes:
    size = os.path.getsize(path)
    if size == 0:
        raise ValueError("empty file")
    if size > limit:
        raise ValueError(too_big)
    with open(path, "rb") as handle:
        return handle.read()


def load_for_tool(ctx, source: str, *, image: bool) -> tuple[bytes, str, str]:
    """Load bytes for look_at_image or attach_file.

    With a sandbox, workspace paths and URLs are read inside the container.
    This mind's own uploads are read on the host. Without a sandbox, the
    historical host read is used.
    """
    sandbox = getattr(ctx, "sandbox", None) if ctx else None
    workspace = getattr(ctx, "tool_calls_dir", None) if ctx else None
    if sandbox is None:
        if image or source.startswith(("http://", "https://", "data:")):
            return _load_image(source, workspace)
        from .attach_file import _load_any
        return _load_any(source, workspace)

    if source.startswith("data:"):
        return _load_image(source, None)

    upload = host_upload_path(ctx, source)
    if upload is not None:
        if image:
            return _load_path(upload, None)
        data = _read_host_file(upload, 32 * 1024 * 1024, "file is larger than 32MB")
        return data, "application/octet-stream", upload

    mind = getattr(ctx, "mind_name", "") or ""
    if not mind:
        raise ValueError("sandbox has no mind to read files in")
    limit = _FETCH_MAX_BYTES if image else 32 * 1024 * 1024
    if source.startswith(("http://", "https://")):
        status, ctype, data = sandbox.http_get(
            mind,
            workspace or ".",
            source,
            headers={"User-Agent": "marmot-mind-2/look_at_image"},
            limit=limit,
            timeout=_FETCH_TIMEOUT,
        )
        if status != 200:
            raise ValueError(f"HTTP {status} fetching image" if image else f"HTTP {status}")
        if not data:
            raise ValueError("empty file")
        if image:
            mime = _mime_from_bytes(data) or _content_type_mime(ctype)
            if not mime:
                raise ValueError("URL did not return a recognized image (png/jpeg/gif/webp/bmp)")
            return data, mime, source
        return data, "application/octet-stream", source

    path = to_container_path(source)
    data = sandbox.read_file(mind, workspace or ".", path, limit)
    if image:
        mime = _mime_from_bytes(data)
        if not mime:
            raise ValueError("file is not a recognized image (png/jpeg/gif/webp/bmp)")
        return data, mime, source
    return data, "application/octet-stream", source


def execute_look_at_image(ctx, source: str, focus: str = "") -> str:
    src = _clean_source(source)
    if not src:
        return json.dumps({"status": "error", "message": "empty source"})
    try:
        if getattr(ctx, "sandbox", None) is not None:
            data, mime, label = load_for_tool(ctx, src, image=True)
        else:
            data, mime, label = _load_image(src, ctx.tool_calls_dir if ctx else None)
        from images import prepare_for_model
        data, mime = prepare_for_model(data)
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e), "source": src})

    data_url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    if ctx is not None:
        ctx.pending_images.append({
            "source": label,
            "mime": mime,
            "nbytes": len(data),
            "data_url": data_url,
            "focus": (focus or "").strip(),
        })
    return json.dumps({
        "status": "ok",
        "message": "Image attached in the following message. You can see it.",
        "source": label,
        "mime": mime,
        "bytes": len(data),
        "focus": (focus or "").strip() or None,
    }, ensure_ascii=False)


def _clean_source(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip().strip("\"'`")
    md = re.match(r"!\[.*?\]\((.*?)\)", s)
    if md:
        s = md.group(1).strip()
    if s.startswith("<") and s.endswith(">"):
        s = s[1:-1].strip()
    return s


def _load_image(source: str, workspace: str | None) -> tuple[bytes, str, str]:
    if source.startswith("data:image/"):
        return _load_data_url(source)
    if source.startswith(("http://", "https://")):
        return _load_url(source)
    return _load_path(source, workspace)


def _load_data_url(source: str) -> tuple[bytes, str, str]:
    header, _, payload = source.partition(",")
    mime = "image/jpeg"
    m = re.match(r"data:(image/[a-zA-Z0-9.+-]+)", header)
    if m:
        mime = m.group(1).lower()
        if mime == "image/jpg":
            mime = "image/jpeg"
    if ";base64" not in header.lower():
        raise ValueError("data URL must be base64")
    try:
        data = base64.b64decode(payload, validate=False)
    except Exception as e:
        raise ValueError(f"invalid base64 data URL: {e}") from e
    if not data:
        raise ValueError("empty data URL")
    detected = _mime_from_bytes(data)
    if detected:
        mime = detected
    elif mime not in ("image/jpeg", "image/png", "image/gif", "image/webp", "image/bmp"):
        raise ValueError(f"unsupported image type: {mime}")
    return data, mime, "data-url"


def _load_url(url: str) -> tuple[bytes, str, str]:
    try:
        r = requests.get(
            url,
            timeout=_FETCH_TIMEOUT,
            stream=True,
            headers={"User-Agent": "marmot-mind-2/look_at_image"},
        )
    except requests.Timeout as e:
        raise ValueError(f"timed out after {_FETCH_TIMEOUT}s") from e
    except requests.RequestException as e:
        raise ValueError(f"fetch failed: {e}") from e
    buf = bytearray()
    try:
        if r.status_code != 200:
            raise ValueError(f"HTTP {r.status_code} fetching image")
        for chunk in r.iter_content(65536):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > _FETCH_MAX_BYTES:
                raise ValueError("image download is too large to process")
    finally:
        r.close()
    data = bytes(buf)
    mime = _mime_from_bytes(data)
    if not mime:
        ctype = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype == "image/jpg":
            ctype = "image/jpeg"
        if ctype in ("image/jpeg", "image/png", "image/gif", "image/webp", "image/bmp"):
            mime = ctype
    if not mime:
        raise ValueError("URL did not return a recognized image (png/jpeg/gif/webp/bmp)")
    return data, mime, url


def _load_path(source: str, workspace: str | None) -> tuple[bytes, str, str]:
    path = source
    if path.startswith("file://"):
        path = path[7:]
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        root = workspace or os.getcwd()
        path = os.path.join(root, path)
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise ValueError(f"not a file: {path}")
    size = os.path.getsize(path)
    if size == 0:
        raise ValueError("empty file")
    if size > _FETCH_MAX_BYTES:
        raise ValueError("image is too large to process")
    with open(path, "rb") as f:
        data = f.read()
    mime = _mime_from_bytes(data)
    if not mime:
        raise ValueError("file is not a recognized image (png/jpeg/gif/webp/bmp)")
    return data, mime, path


def _mime_from_bytes(data: bytes) -> str | None:
    for magic, mime in _MIME_FROM_MAGIC:
        if data.startswith(magic):
            return mime
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None
