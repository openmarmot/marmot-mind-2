import json
import re
from typing import Callable, Dict

from .run_terminal import _RUN_TERMINAL_TOOL, execute_run_terminal
from .web_search import _WEB_SEARCH_TOOL, execute_web_search
from .look_at_image import _LOOK_AT_IMAGE_TOOL, execute_look_at_image
from .attach_file import _ATTACH_FILE_TOOL, execute_attach_file
from .ask_llm import _ASK_LLM_TOOL, execute_ask_llm
from .chat_history import (
    _READ_CHAT_TOOL,
    _SEARCH_CHAT_TOOL,
    execute_read_chat,
    execute_search_chat,
)
from .mind_mail import (
    _LIST_MINDS_TOOL,
    _SEND_MIND_MESSAGE_TOOL,
    _READ_MIND_MESSAGES_TOOL,
    _SAVE_MIND_FILE_TOOL,
    execute_list_minds,
    execute_send_mind_message,
    execute_read_mind_messages,
    execute_save_mind_file,
)
from .mind_tools import (
    _SET_FOCUS_TOOL,
    _LOG_OBSERVATION_TOOL,
    _PLAN_WAKE_TOOL,
    _WRITE_NEXT_STEPS_TOOL,
    _UPDATE_GOALS_TOOL,
    _UPDATE_PERSONALITY_TOOL,
    _REMEMBER_TOOL,
    _READ_MEMORY_TOOL,
    _FORGET_TOOL,
    execute_set_focus,
    execute_log_observation,
    execute_plan_next_wake,
    execute_write_next_steps,
    execute_update_goals,
    execute_update_personality,
    execute_remember,
    execute_read_memory,
    execute_forget,
)
from .context import ToolContext

BASE_TOOLS = [
    _ATTACH_FILE_TOOL,
    _LOOK_AT_IMAGE_TOOL,
    _READ_CHAT_TOOL,
    _SEARCH_CHAT_TOOL,
    _RUN_TERMINAL_TOOL,
    _ASK_LLM_TOOL,
    _PLAN_WAKE_TOOL,
    _SET_FOCUS_TOOL,
    _LOG_OBSERVATION_TOOL,
    _WRITE_NEXT_STEPS_TOOL,
    _UPDATE_GOALS_TOOL,
    _UPDATE_PERSONALITY_TOOL,
    _REMEMBER_TOOL,
    _READ_MEMORY_TOOL,
    _FORGET_TOOL,
    _LIST_MINDS_TOOL,
    _SEND_MIND_MESSAGE_TOOL,
    _READ_MIND_MESSAGES_TOOL,
    _SAVE_MIND_FILE_TOOL,
]
WEB_SEARCH_TOOL = _WEB_SEARCH_TOOL

_TOOL_EXECUTORS: Dict[str, Callable] = {
    "attach_file": lambda ctx, args: execute_attach_file(ctx, args.get("source", "")),
    "run_terminal": lambda ctx, args: execute_run_terminal(ctx, args.get("command", "")),
    "ask_llm": lambda ctx, args: execute_ask_llm(ctx, args),
    "look_at_image": lambda ctx, args: execute_look_at_image(
        ctx, args.get("source", ""), args.get("focus", "")
    ),
    "read_chat": lambda ctx, args: execute_read_chat(
        ctx, args.get("before_id"), args.get("limit")
    ),
    "search_chat": lambda ctx, args: execute_search_chat(
        ctx, args.get("query", ""), args.get("limit")
    ),
    "web_search": lambda ctx, args: execute_web_search(
        ctx, args.get("query", ""), args.get("max_results", 5)
    ),
    "set_focus": lambda ctx, args: execute_set_focus(args.get("text", "")),
    "log_observation": lambda ctx, args: execute_log_observation(args.get("note", "")),
    "plan_next_wake": lambda ctx, args: execute_plan_next_wake(
        args.get("delay_seconds"), args.get("reason", ""), args.get("at", "")
    ),
    "write_next_steps": lambda ctx, args: execute_write_next_steps(args.get("steps", "")),
    "update_goals": lambda ctx, args: execute_update_goals(args.get("goals", "")),
    "update_personality": lambda ctx, args: execute_update_personality(args.get("text", "")),
    "remember": lambda ctx, args: execute_remember(
        ctx, args.get("title", ""), args.get("body", "")
    ),
    "read_memory": lambda ctx, args: execute_read_memory(ctx, args.get("title", "")),
    "forget": lambda ctx, args: execute_forget(ctx, args.get("title", "")),
    "list_minds": lambda ctx, args: execute_list_minds(ctx),
    "send_mind_message": lambda ctx, args: execute_send_mind_message(ctx, args),
    "read_mind_messages": lambda ctx, args: execute_read_mind_messages(ctx, args),
    "save_mind_file": lambda ctx, args: execute_save_mind_file(ctx, args),
}


# Muse-Glimmer writes tool calls as ATEM markup. TensorFold turns that into
# OpenAI tool_calls only when the model addresses a tool channel. Markup that
# lands in the user-facing message is returned as content, and the loop would
# post it as chat. Every block is removed. The tool is the invoke name, or the
# part before the dot when that part is a known tool. Any other name is passed
# through so the loop can return an unknown-tool error.
_ATEM_BLOCK_RE = re.compile(
    r"<atem:function_calls\b[^>]*>.*?</atem:function_calls>",
    re.IGNORECASE | re.DOTALL,
)
_ATEM_INVOKE_RE = re.compile(
    r"<atem:invoke\b([^>]*)>(.*?)</atem:invoke>",
    re.IGNORECASE | re.DOTALL,
)
_ATEM_NAME_ATTR_RE = re.compile(
    r"""\bname\s*=\s*(?:"([^"]+)"|'([^']+)')""",
    re.IGNORECASE,
)
_ATEM_PARAM_RE = re.compile(
    r"""<atem:parameter\b[^>]*\bname\s*=\s*(?:"([^"]+)"|'([^']+)')[^>]*>(.*?)</atem:parameter>""",
    re.IGNORECASE | re.DOTALL,
)


def _atem_attr(match: re.Match, group: int) -> str:
    return (match.group(group) or match.group(group + 1) or "").strip()


def _decode_atem_value(raw: str):
    """Decode a number. Leave every other value as the text the model wrote.

    limit and delay_seconds need integers. A command whose text is valid JSON,
    such as true, null, or an object, must stay text or run_terminal reports
    an empty command.
    """
    text = raw.strip()
    if text == "":
        return ""
    try:
        value = json.loads(text)
    except Exception:
        return text
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return text
    return value


def canonicalize_tool_name(name: str) -> str:
    """Return the known tool this name refers to, or the name unchanged.

    run_terminal, run_terminal.run_terminal, and run_terminal.run are all
    run_terminal. A name that is not a known tool is left as written.
    """
    if not isinstance(name, str):
        return ""
    cleaned = name.strip()
    if not cleaned:
        return ""
    return _normalize_atem_name(cleaned) or cleaned


def _normalize_atem_name(name: str) -> str | None:
    if name in _TOOL_EXECUTORS:
        return name
    head, sep, _tail = name.partition(".")
    if sep and head in _TOOL_EXECUTORS:
        return head
    return None


def _append_atem_call(calls: list, name: str, args: dict, id_prefix: str = "call_atem"):
    calls.append({
        "id": f"{id_prefix}_{len(calls) + 1}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False),
        },
    })


def _invoke_args(body: str) -> dict:
    args = {}
    for param in _ATEM_PARAM_RE.finditer(body or ""):
        args[_atem_attr(param, 1)] = _decode_atem_value(param.group(3))
    return args


def _record_invoke(calls: list, attrs: str, body: str):
    name_match = _ATEM_NAME_ATTR_RE.search(attrs or "")
    raw = _atem_attr(name_match, 1) if name_match else ""
    name = _normalize_atem_name(raw) if raw else None
    _append_atem_call(calls, name or raw, _invoke_args(body))


def _consume_atem_block(calls: list, block: str) -> str:
    invokes = list(_ATEM_INVOKE_RE.finditer(block))
    if not invokes:
        _append_atem_call(calls, "", {})
        return ""
    for inv in invokes:
        _record_invoke(calls, inv.group(1) or "", inv.group(2) or "")
    return ""


def promote_atem_tool_calls(content: str) -> tuple[str, list]:
    """Remove ATEM function-call markup from assistant text.

    Returns the text with those blocks removed, and OpenAI-shaped tool calls.
    A known tool name, including a suffix after a dot, is that tool. Any other
    name is kept as written so the caller gets an unknown-tool error. A block
    with no invoke still becomes a call, and that call has no tool name.
    """
    if not content or "<atem:" not in content.lower():
        return content, []
    calls = []
    cleaned = _ATEM_BLOCK_RE.sub(lambda m: _consume_atem_block(calls, m.group(0)), content)
    cleaned = _ATEM_INVOKE_RE.sub(lambda m: _consume_atem_block(calls, m.group(0)), cleaned)
    unclosed = re.search(r"<atem:(?:function_calls|invoke)\b", cleaned, re.IGNORECASE)
    if unclosed:
        tail = cleaned[unclosed.start():]
        name_match = _ATEM_NAME_ATTR_RE.search(tail)
        raw = _atem_attr(name_match, 1) if name_match else ""
        name = _normalize_atem_name(raw) if raw else None
        _append_atem_call(calls, name or raw, _invoke_args(tail))
        cleaned = cleaned[:unclosed.start()]
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, calls


# Inkling writes a tool call as one object in the reply text:
# {"name":"plan_next_wake","args":{"delay_seconds":180*60,"reason":"..."}}
# The product is not JSON. A known tool is lifted and the object is not
# posted. An unknown name stays in the text. A value that is still not JSON
# after that product, such as an unquoted id, stays too.
_INLINE_CALL_RE = re.compile(
    r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"args"\s*:'
)


def _in_json_string(text: str, index: int) -> bool:
    in_str = False
    esc = False
    for c in text[:index]:
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
    return in_str


def _scan_json_object(text: str, start: int) -> int | None:
    """End index after the object that starts at `{`, or None when it is open."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _relax_bare_products(fragment: str) -> str:
    """Replace a bare N * M value with its product. Text inside strings stays."""
    out = []
    i = 0
    in_str = False
    esc = False
    while i < len(fragment):
        c = fragment[i]
        if in_str:
            out.append(c)
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        match = re.match(r"(\d+)\s*\*\s*(\d+)", fragment[i:])
        if match:
            out.append(str(int(match.group(1)) * int(match.group(2))))
            i += match.end()
            continue
        out.append(c)
        i += 1
    return "".join(out)


def promote_inline_json_tool_calls(content: str) -> tuple[str, list]:
    """Lift {"name","args"} objects whose name is a known tool.

    Returns the reply with those objects removed, and OpenAI-shaped tool
    calls. An unknown name is left where it was written. delay_seconds may
    be an integer or N * 60, with spaces around the star. Prose around the
    object stays.
    """
    if not content or '"name"' not in content or '"args"' not in content:
        return content, []
    calls = []
    pieces = []
    pos = 0
    for match in _INLINE_CALL_RE.finditer(content):
        start = match.start()
        if start < pos or _in_json_string(content, start):
            continue
        end = _scan_json_object(content, start)
        if end is None:
            continue
        name = _normalize_atem_name(match.group(1))
        if not name:
            continue
        try:
            obj = json.loads(_relax_bare_products(content[start:end]))
        except Exception:
            continue
        args = obj.get("args") if isinstance(obj, dict) else None
        if not isinstance(args, dict):
            continue
        pieces.append(content[pos:start])
        _append_atem_call(calls, name, args, id_prefix="call_json")
        pos = end
    if not calls:
        return content, []
    pieces.append(content[pos:])
    cleaned = re.sub(r"\n{3,}", "\n\n", "".join(pieces)).strip()
    return cleaned, calls


def _call_signature(call: dict) -> str:
    fn = call.get("function") or {}
    name = canonicalize_tool_name(fn.get("name") or "")
    raw = fn.get("arguments")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except Exception:
            parsed = raw
    elif raw is None:
        parsed = {}
    else:
        parsed = raw
    if isinstance(parsed, dict):
        try:
            args = json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            args = str(parsed)
    else:
        args = str(parsed)
    return name + "\n" + args


def merge_promoted_tool_calls(existing, lifted: list) -> list:
    """Keep server tool calls. Add markup calls that are not the same call.

    An exact duplicate is skipped so a tool the server already parsed does not
    run twice. A different tool, or the same tool with different arguments,
    still runs.
    """
    if not existing:
        return list(lifted)
    seen = {_call_signature(call) for call in existing}
    merged = list(existing)
    for call in lifted:
        sig = _call_signature(call)
        if sig in seen:
            continue
        seen.add(sig)
        merged.append(call)
    return merged


def parse_tool_args(raw) -> tuple[dict | None, str | None]:
    """Parse tool_call.function.arguments into a dict, or return (None, error)."""
    if raw is None:
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    if not isinstance(raw, str):
        return None, "arguments must be a JSON object"
    if not raw.strip():
        return {}, None
    try:
        args = json.loads(raw)
    except Exception as e:
        return None, f"invalid JSON arguments: {e}"
    if not isinstance(args, dict):
        return None, "arguments must be a JSON object"
    return args, None


def execute_tool(ctx: ToolContext, tool_call: dict) -> str:
    if not isinstance(tool_call, dict):
        return json.dumps({"status": "error", "message": "malformed tool call"})
    fn = tool_call.get("function")
    if not isinstance(fn, dict):
        return json.dumps({"status": "error", "message": "malformed tool call"})
    name = fn.get("name") or ""
    if not isinstance(name, str) or not name.strip():
        return json.dumps({"status": "error", "message": "missing tool name"})
    name = canonicalize_tool_name(name)
    args, err = parse_tool_args(fn.get("arguments"))
    if err is not None:
        return json.dumps({"status": "error", "message": err})
    executor = _TOOL_EXECUTORS.get(name)
    if not executor:
        return f"Error: unknown tool {name}"
    try:
        return executor(ctx, args)
    except Exception as e:
        return json.dumps({"status": "error", "message": f"tool {name} failed: {e}"})


def get_tools(web_search_enabled: bool = False) -> list:
    tools = list(BASE_TOOLS)
    if web_search_enabled:
        tools.append(WEB_SEARCH_TOOL)
    return tools
