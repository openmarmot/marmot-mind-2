import json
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
