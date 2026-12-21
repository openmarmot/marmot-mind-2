import json
import re
from typing import Callable, Dict

from .run_terminal import _RUN_TERMINAL_TOOL, execute_run_terminal
from .web_search import _WEB_SEARCH_TOOL, execute_web_search
from .look_at_image import _LOOK_AT_IMAGE_TOOL, execute_look_at_image
from .attach_file import _ATTACH_FILE_TOOL, execute_attach_file
from .chat_history import (
    _READ_CHAT_TOOL,
    _SEARCH_CHAT_TOOL,
    execute_read_chat,
    execute_search_chat,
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
    _PLAN_WAKE_TOOL,
    _SET_FOCUS_TOOL,
    _LOG_OBSERVATION_TOOL,
    _WRITE_NEXT_STEPS_TOOL,
    _UPDATE_GOALS_TOOL,
    _UPDATE_PERSONALITY_TOOL,
    _REMEMBER_TOOL,
    _READ_MEMORY_TOOL,
    _FORGET_TOOL,
]
WEB_SEARCH_TOOL = _WEB_SEARCH_TOOL

_TOOL_EXECUTORS: Dict[str, Callable] = {
    "attach_file": lambda ctx, args: execute_attach_file(ctx, args.get("source", "")),
    "run_terminal": lambda ctx, args: execute_run_terminal(ctx, args.get("command", "")),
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
}


# Muse-Glimmer writes tool calls as ATEM markup. TensorFold turns that into
# OpenAI tool_calls only when the model addresses a tool channel. Markup that
# lands in the user-facing message is returned as content, and the loop would
# post it as chat. These blocks are the call. A doubled name such as
# run_terminal.run_terminal is the bare tool run_terminal.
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
    text = raw.strip()
    if text == "":
        return ""
    try:
        return json.loads(text)
    except Exception:
        return text


def _normalize_atem_name(name: str) -> str | None:
    if name in _TOOL_EXECUTORS:
        return name
    head, sep, tail = name.partition(".")
    if sep and head == tail and head in _TOOL_EXECUTORS:
        return head
    return None


def promote_atem_tool_calls(content: str) -> tuple[str, list]:
    """Lift known ATEM invokes out of assistant text.

    Returns the text with those blocks removed, and OpenAI-shaped tool calls.
    A block that names anything other than a known tool is left in the text.
    """
    if not content or "<atem:invoke" not in content.lower():
        return content, []
    calls = []

    def replace(match: re.Match) -> str:
        block = match.group(0)
        found = []
        invokes = list(_ATEM_INVOKE_RE.finditer(block))
        if not invokes:
            return block
        for inv in invokes:
            name_match = _ATEM_NAME_ATTR_RE.search(inv.group(1) or "")
            if name_match is None:
                return block
            name = _normalize_atem_name(_atem_attr(name_match, 1))
            if name is None:
                return block
            args = {}
            for param in _ATEM_PARAM_RE.finditer(inv.group(2) or ""):
                args[_atem_attr(param, 1)] = _decode_atem_value(param.group(3))
            found.append((name, args))
        for name, args in found:
            calls.append({
                "id": f"call_atem_{len(calls) + 1}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            })
        return ""

    cleaned = _ATEM_BLOCK_RE.sub(replace, content)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, calls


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
    if not isinstance(name, str) or not name:
        return json.dumps({"status": "error", "message": "missing tool name"})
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
