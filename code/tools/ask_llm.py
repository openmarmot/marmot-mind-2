"""One-shot LLM call. No tools, no loop, no mind state."""

import json
import os

import requests

from context_budget import estimate_messages, estimate_tokens
from sandbox import SandboxError, to_container_path
from .run_terminal import _INLINE_LIMIT, _PREVIEW, _write_output

_ASK_TIMEOUT = 300
_DEFAULT_SYSTEM = (
    "You are a focused assistant. Follow the instruction and reply with the result only."
)
_DEFAULT_MAX_TOKENS = 8192
_MIN_MAX_TOKENS = 16
_MAX_MAX_TOKENS = 32768
_MAX_FILES = 8
_MAX_FILE_BYTES = 1024 * 1024
_DEFAULT_CONTEXT = 32768
_WORKSPACE = "/workspace"

_ASK_LLM_TOOL = {
    "type": "function",
    "function": {
        "name": "ask_llm",
        "description": (
            "Ask a separate one-shot completion for focused text work: summarize a "
            "spilled terminal file, extract fields, classify, or rewrite. The call "
            "has no tools and does not see this chat. Pass file_paths for text files "
            "in /workspace so the raw file stays out of this conversation. "
            "input_text is optional inline text. The reply is the completion text."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Instruction or question for the one-shot completion.",
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Optional role or system instruction. A brief neutral default is used when omitted.",
                },
                "file_paths": {
                    "description": (
                        "Optional text file, or list of files, in /workspace to include "
                        "as input. Relative paths are under /workspace."
                    ),
                    "anyOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                },
                "input_text": {
                    "type": "string",
                    "description": "Optional inline text payload, separate from prompt.",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Optional reply length. Clamped to a safe range.",
                },
            },
            "required": ["prompt"],
        },
    },
}


def execute_ask_llm(ctx, args: dict) -> str:
    if not isinstance(args, dict):
        return _error("arguments must be an object")
    prompt = args.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return _error("prompt is required")
    prompt = prompt.strip()

    system = args.get("system_prompt")
    if system is None or system == "":
        system = _DEFAULT_SYSTEM
    elif not isinstance(system, str):
        return _error("system_prompt must be a string")
    else:
        system = system.strip() or _DEFAULT_SYSTEM

    input_text = args.get("input_text")
    if input_text is None:
        input_text = ""
    elif not isinstance(input_text, str):
        return _error("input_text must be a string")

    try:
        paths = _normalize_file_paths(args.get("file_paths"))
    except ValueError as exc:
        return _error(str(exc))

    try:
        llm = _resolve_llm(ctx)
    except ValueError as exc:
        return _error(str(exc))

    max_context = _context_window(llm.get("max_context"))
    max_tokens = _clamp_max_tokens(args.get("max_tokens"), max_context)

    files = []
    try:
        for raw in paths:
            shown, text = _read_text_file(ctx, raw)
            files.append((shown, text))
    except (ValueError, SandboxError) as exc:
        return _error(str(exc))

    user, truncated, trunc_note = _build_user_message(
        prompt, input_text, files, system, max_context, max_tokens
    )
    if user is None:
        return _error(trunc_note or "input is too large for the context window")

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    payload = {
        "model": llm["llm_model"],
        "messages": messages,
        "max_tokens": max_tokens,
    }
    try:
        response = requests.post(
            f"{llm['llm_base_url']}/chat/completions",
            json=payload,
            timeout=_ASK_TIMEOUT,
        )
    except Exception as exc:
        return _error(f"LLM call failed: {exc}")
    if response.status_code != 200:
        detail = (response.text or "")[:250]
        return _error(f"LLM HTTP {response.status_code}: {detail}".rstrip())
    try:
        data = response.json()
    except Exception as exc:
        return _error(f"LLM response was not JSON: {exc}")
    text, err = _completion_text(data)
    if err:
        return _error(err)
    return _present(ctx, text, truncated, trunc_note, llm.get("llm_model") or "")


def _error(message: str) -> str:
    return json.dumps({"status": "error", "message": message}, ensure_ascii=False)


def _normalize_file_paths(raw) -> list[str]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("file_paths must be a path or a list of paths")
    if len(items) > _MAX_FILES:
        raise ValueError(f"at most {_MAX_FILES} files")
    out = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("each file path must be a non-empty string")
        out.append(item.strip().strip("\"'`"))
    return out


def _clamp_max_tokens(raw, max_context: int) -> int:
    if raw is None or raw == "":
        n = _DEFAULT_MAX_TOKENS
    else:
        try:
            n = int(raw)
        except (TypeError, ValueError):
            n = _DEFAULT_MAX_TOKENS
    n = max(_MIN_MAX_TOKENS, min(_MAX_MAX_TOKENS, n))
    room = max(_MIN_MAX_TOKENS, max_context // 2)
    return min(n, room, _MAX_MAX_TOKENS)


def _context_window(raw) -> int:
    try:
        n = int(raw)
    except (TypeError, ValueError):
        n = 0
    return n if n > 0 else _DEFAULT_CONTEXT


def _resolve_llm(ctx) -> dict:
    resolver = getattr(ctx, "llm_resolver", None) if ctx else None
    chosen = None
    if callable(resolver):
        try:
            chosen = resolver()
        except Exception as exc:
            raise ValueError(f"LLM resolver failed: {exc}") from exc
        if not chosen:
            raise ValueError("no healthy auto provider")
    elif ctx is not None and isinstance(getattr(ctx, "llm", None), dict):
        chosen = ctx.llm
    elif ctx is not None and getattr(ctx, "store", None) is not None:
        store = ctx.store
        chosen = {
            "llm_base_url": store.get_config("llm_base_url") or "",
            "llm_model": store.get_config("llm_model") or "",
            "max_context": store.get_config("max_context"),
        }
    if not isinstance(chosen, dict):
        raise ValueError("llm_base_url / llm_model not configured")
    base = (chosen.get("llm_base_url") or "").rstrip("/")
    model = chosen.get("llm_model") or ""
    if not isinstance(base, str):
        base = ""
    if not isinstance(model, str):
        model = ""
    base = base.strip().rstrip("/")
    model = model.strip()
    if not base or not model:
        raise ValueError("llm_base_url / llm_model not configured")
    return {
        "llm_base_url": base,
        "llm_model": model,
        "max_context": chosen.get("max_context"),
    }


def _read_text_file(ctx, source: str) -> tuple[str, str]:
    sandbox = getattr(ctx, "sandbox", None) if ctx else None
    workspace = getattr(ctx, "tool_calls_dir", None) if ctx else None
    if sandbox is not None:
        path = _container_workspace_path(source)
        mind = getattr(ctx, "mind_name", "") or ""
        if not mind:
            raise ValueError("sandbox has no mind to read files in")
        data = sandbox.read_file(mind, workspace or ".", path, _MAX_FILE_BYTES)
        return path, _decode_text(data, path)
    path = _host_workspace_path(source, workspace)
    shown = path
    if not os.path.isfile(path):
        raise ValueError(f"not a file: {shown}")
    size = os.path.getsize(path)
    if size == 0:
        raise ValueError(f"empty file: {shown}")
    if size > _MAX_FILE_BYTES:
        raise ValueError(f"file is too large: {shown}")
    with open(path, "rb") as handle:
        data = handle.read()
    return shown, _decode_text(data, shown)


def _container_workspace_path(source: str) -> str:
    path = to_container_path(source)
    if path.startswith("~"):
        raise ValueError(f"path is outside /workspace: {source}")
    if path != _WORKSPACE and not path.startswith(_WORKSPACE + "/"):
        raise ValueError(f"path is outside /workspace: {source}")
    if path == _WORKSPACE:
        raise ValueError("not a file: /workspace")
    return path


def _host_workspace_path(source: str, workspace: str | None) -> str:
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
    if path != root and not path.startswith(root + os.sep):
        raise ValueError(f"path is outside /workspace: {source}")
    return path


def _decode_text(data: bytes, label: str) -> str:
    if not data:
        raise ValueError(f"empty file: {label}")
    if b"\x00" in data:
        raise ValueError(f"binary file: {label}")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"binary file: {label}") from exc


def _fits(system: str, user: str, max_context: int, max_tokens: int) -> bool:
    """True when prompt plus reply still fit, with the think-loop slack."""
    used = estimate_messages([
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ])
    slack = max(256, used // 5)
    return used + max_tokens + slack <= max_context


def _build_user_message(prompt, input_text, files, system, max_context, max_tokens):
    body = _assemble_user(prompt, input_text, files, truncated=False)
    if _fits(system, body, max_context, max_tokens):
        return body, False, ""

    prompt_only = _assemble_user(prompt, "", [], truncated=False)
    if not _fits(system, prompt_only, max_context, max_tokens):
        return None, False, (
            "prompt is too large for the context window; shorten the instruction"
        )
    attached = _assemble_user("", input_text, files, truncated=False)
    if not attached.strip():
        return None, False, (
            "prompt is too large for the context window; shorten the instruction"
        )

    # Keep the instruction. Clip attached input until the call fits.
    lo, hi = 0, estimate_tokens(attached)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        clipped = _clip_to_tokens(attached, max(1, mid))
        user = prompt + "\n\n" + clipped
        if _fits(system, user, max_context, max_tokens):
            best = user
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        return None, False, (
            "input is too large for the context window; pass a smaller file or less text"
        )
    return best, True, "Input was truncated to fit the context window."


def _assemble_user(prompt: str, input_text: str, files: list, *, truncated: bool) -> str:
    parts = []
    if prompt:
        parts.append(prompt)
    if input_text:
        parts.append("Input:\n" + input_text)
    for path, text in files:
        parts.append(f"File {path}:\n{text}")
    if truncated:
        parts.append("[input truncated to fit context]")
    return "\n\n".join(parts)


def _clip_to_tokens(text: str, limit: int) -> str:
    note = "\n…[truncated to fit context]"
    if estimate_tokens(text) <= limit:
        return text
    if limit <= estimate_tokens(note):
        return note.strip()
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid] + note) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + note


def _completion_text(data) -> tuple[str, str | None]:
    if not isinstance(data, dict):
        return "", "response body is not a JSON object"
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        err = data.get("error")
        if err:
            return "", f"error payload without choices: {str(err)[:200]}"
        return "", "missing or empty choices"
    first = choices[0]
    if not isinstance(first, dict):
        return "", "choices[0] is not an object"
    raw_msg = first.get("message")
    if not isinstance(raw_msg, dict):
        return "", "choices[0].message is missing or not an object"
    text = _message_text(raw_msg.get("content"))
    if not text:
        return "", "empty completion"
    return text, None


def _message_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text") or "")
        return "\n".join(parts).strip()
    return str(content).strip()


def _present(ctx, text: str, truncated: bool, trunc_note: str, model: str) -> str:
    workdir = (getattr(ctx, "tool_calls_dir", None) if ctx else None) or "."
    payload = {
        "status": "ok",
        "text": text,
        "model": model,
    }
    if truncated:
        payload["truncated"] = True
        payload["message"] = trunc_note
    if len(text) <= _INLINE_LIMIT:
        return json.dumps(payload, ensure_ascii=False)
    name = _write_output("ask-llm", text, workdir, "txt")
    shown = name
    sandbox = getattr(ctx, "sandbox", None) if ctx else None
    if sandbox is not None:
        shown = f"/workspace/{name}"
    else:
        shown = os.path.join(os.path.abspath(workdir), name)
    payload["text"] = text[:_PREVIEW]
    payload["saved_to"] = shown
    payload["message"] = (
        (trunc_note + " " if truncated else "")
        + f"Completion is {len(text)} characters, saved to {shown}. "
        f"First {_PREVIEW} characters are in text."
    )
    return json.dumps(payload, ensure_ascii=False)
