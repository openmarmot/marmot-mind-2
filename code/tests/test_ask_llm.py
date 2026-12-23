"""One-shot ask_llm tool: routing, workspace files, and safety edges."""

import json
import os
import tempfile
import unittest
from unittest import mock

from llm_auto import resolve_auto_llm
from tools import execute_tool, get_tools
from tools.ask_llm import (
    _DEFAULT_MAX_TOKENS,
    _DEFAULT_SYSTEM,
    _MAX_FILE_BYTES,
    _MAX_MAX_TOKENS,
    execute_ask_llm,
)
from tools.context import ToolContext


def _fake_response(status_code=200, payload=None, text=""):
    resp = mock.MagicMock()
    resp.status_code = status_code
    resp.text = text or (json.dumps(payload) if payload is not None else "")
    resp.json.return_value = payload
    return resp


def _ok(text="summary"):
    return _fake_response(200, {
        "choices": [{"message": {"role": "assistant", "content": text}}],
    })


class FakeSandbox:
    def __init__(self, files=None):
        self.files = dict(files or {})
        self.reads = []

    def read_file(self, mind, workspace, path, limit, timeout=60):
        self.reads.append((mind, path, limit))
        if path not in self.files:
            raise ValueError(f"not a file: {path}")
        data = self.files[path]
        if not data:
            raise ValueError("empty file")
        if len(data) > limit:
            raise ValueError("file is too large")
        return data


class AskLlmTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = self.tmp.name
        self.ctx = ToolContext(self.workspace)
        self.ctx.mind_name = "ada"
        self.ctx.llm = {
            "llm_base_url": "http://llm.example/v1",
            "llm_model": "test-model",
            "max_context": 32000,
        }

    def _call(self, args, response=None, post=None):
        captured = []

        def fake_post(url, json=None, timeout=None):
            captured.append({"url": url, "json": json, "timeout": timeout})
            if post is not None:
                return post(url, json, timeout)
            return response if response is not None else _ok()

        with mock.patch("tools.ask_llm.requests.post", side_effect=fake_post):
            out = execute_ask_llm(self.ctx, args)
        return out, captured

    def test_registered_as_builtin_tool(self):
        names = [tool["function"]["name"] for tool in get_tools()]
        self.assertIn("ask_llm", names)

    def test_normal_one_shot_call(self):
        out, captured = self._call({"prompt": "Summarize the log."})
        body = json.loads(out)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["text"], "summary")
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["url"], "http://llm.example/v1/chat/completions")
        payload = captured[0]["json"]
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["max_tokens"], _DEFAULT_MAX_TOKENS)
        self.assertNotIn("tools", payload)
        self.assertNotIn("tool_choice", payload)
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][0]["content"], _DEFAULT_SYSTEM)
        self.assertEqual(payload["messages"][1]["content"], "Summarize the log.")

    def test_system_prompt_and_input_text(self):
        out, captured = self._call({
            "prompt": "Extract the id.",
            "system_prompt": "Reply with JSON only.",
            "input_text": "order 42 shipped",
            "max_tokens": 128,
        })
        body = json.loads(out)
        self.assertEqual(body["status"], "ok")
        payload = captured[0]["json"]
        self.assertEqual(payload["messages"][0]["content"], "Reply with JSON only.")
        user = payload["messages"][1]["content"]
        self.assertIn("Extract the id.", user)
        self.assertIn("order 42 shipped", user)
        self.assertEqual(payload["max_tokens"], 128)
        self.assertNotIn("tools", payload)

    def test_max_tokens_is_clamped(self):
        _out, captured = self._call({"prompt": "Hi", "max_tokens": 999999})
        self.assertEqual(captured[0]["json"]["max_tokens"], min(_MAX_MAX_TOKENS, 16000))
        _out, captured = self._call({"prompt": "Hi", "max_tokens": 1})
        self.assertEqual(captured[0]["json"]["max_tokens"], 16)

    def test_reads_workspace_files_through_sandbox(self):
        sandbox = FakeSandbox({
            "/workspace/a.txt": b"alpha",
            "/workspace/notes/b.txt": b"beta",
        })
        self.ctx.sandbox = sandbox
        out, captured = self._call({
            "prompt": "Combine these.",
            "file_paths": ["/workspace/a.txt", "notes/b.txt"],
        })
        body = json.loads(out)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(
            [item[1] for item in sandbox.reads],
            ["/workspace/a.txt", "/workspace/notes/b.txt"],
        )
        user = captured[0]["json"]["messages"][1]["content"]
        self.assertIn("File /workspace/a.txt:\nalpha", user)
        self.assertIn("File /workspace/notes/b.txt:\nbeta", user)
        self.assertNotIn("tools", captured[0]["json"])

    def test_single_file_path_string(self):
        path = os.path.join(self.workspace, "spill.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("long terminal output")
        out, captured = self._call({
            "prompt": "Summarize.",
            "file_paths": "spill.txt",
        })
        self.assertEqual(json.loads(out)["status"], "ok")
        self.assertIn("long terminal output", captured[0]["json"]["messages"][1]["content"])

    def test_missing_file(self):
        self.ctx.sandbox = FakeSandbox()
        out, captured = self._call({
            "prompt": "Read it.",
            "file_paths": ["/workspace/gone.txt"],
        })
        body = json.loads(out)
        self.assertEqual(body["status"], "error")
        self.assertIn("not a file", body["message"])
        self.assertEqual(captured, [])

    def test_path_outside_workspace(self):
        sandbox = FakeSandbox({"/etc/passwd": b"root"})
        self.ctx.sandbox = sandbox
        out, captured = self._call({
            "prompt": "Read it.",
            "file_paths": ["/workspace/../etc/passwd"],
        })
        body = json.loads(out)
        self.assertEqual(body["status"], "error")
        self.assertIn("outside /workspace", body["message"])
        self.assertEqual(sandbox.reads, [])
        self.assertEqual(captured, [])

        out, captured = self._call({
            "prompt": "Read it.",
            "file_paths": ["/etc/passwd"],
        })
        self.assertEqual(json.loads(out)["status"], "error")
        self.assertEqual(sandbox.reads, [])

    def test_host_path_outside_workspace_when_sandbox_off(self):
        outside = os.path.join(os.path.dirname(self.workspace), "secret.txt")
        with open(outside, "w", encoding="utf-8") as handle:
            handle.write("nope")
        self.addCleanup(lambda: os.path.exists(outside) and os.remove(outside))
        out, captured = self._call({
            "prompt": "Read it.",
            "file_paths": [outside],
        })
        body = json.loads(out)
        self.assertEqual(body["status"], "error")
        self.assertIn("outside /workspace", body["message"])
        self.assertEqual(captured, [])

    def test_binary_file(self):
        self.ctx.sandbox = FakeSandbox({
            "/workspace/blob.bin": b"abc\x00def",
        })
        out, captured = self._call({
            "prompt": "Read it.",
            "file_paths": ["/workspace/blob.bin"],
        })
        body = json.loads(out)
        self.assertEqual(body["status"], "error")
        self.assertIn("binary file", body["message"])
        self.assertEqual(captured, [])

    def test_oversized_file(self):
        self.ctx.sandbox = FakeSandbox({
            "/workspace/huge.txt": b"x" * (_MAX_FILE_BYTES + 1),
        })
        out, captured = self._call({
            "prompt": "Read it.",
            "file_paths": ["/workspace/huge.txt"],
        })
        body = json.loads(out)
        self.assertEqual(body["status"], "error")
        self.assertIn("too large", body["message"])
        self.assertEqual(captured, [])

    def test_truncates_input_to_fit_context(self):
        self.ctx.llm["max_context"] = 4000
        blob = "word " * 4000
        out, captured = self._call({
            "prompt": "Summarize.",
            "input_text": blob,
            "max_tokens": 64,
        })
        body = json.loads(out)
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body.get("truncated"))
        user = captured[0]["json"]["messages"][1]["content"]
        self.assertIn("Summarize.", user)
        self.assertIn("truncated to fit context", user)
        self.assertLess(len(user), len(blob))

    def test_llm_http_error(self):
        out, _captured = self._call(
            {"prompt": "Hi"},
            response=_fake_response(503, text="unavailable"),
        )
        body = json.loads(out)
        self.assertEqual(body["status"], "error")
        self.assertIn("LLM HTTP 503", body["message"])

    def test_llm_exception(self):
        def boom(url, json, timeout):
            raise RuntimeError("connection reset")

        out, _captured = self._call({"prompt": "Hi"}, post=boom)
        body = json.loads(out)
        self.assertEqual(body["status"], "error")
        self.assertIn("connection reset", body["message"])

    def test_auto_resolver_failover_picks_healthy_provider(self):
        settings = {
            "auto_providers": [
                {
                    "llm_base_url": "http://one.example/v1",
                    "llm_model": "model-one",
                    "max_context": 8000,
                    "health_check_url": "http://one.example/health",
                },
                {
                    "llm_base_url": "http://two.example/v1",
                    "llm_model": "model-two",
                    "max_context": 9000,
                    "health_check_url": "http://two.example/health",
                },
            ],
        }

        def fake_get(url, timeout=None):
            resp = mock.MagicMock()
            if "one.example" in url:
                resp.status_code = 503
                resp.json.return_value = {}
                return resp
            resp.status_code = 200
            resp.json.return_value = {"status": "ok"}
            return resp

        self.ctx.llm_resolver = lambda: resolve_auto_llm(settings)
        with mock.patch("llm_auto.requests.get", side_effect=fake_get):
            out, captured = self._call({"prompt": "Hi"})
        body = json.loads(out)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(captured[0]["url"], "http://two.example/v1/chat/completions")
        self.assertEqual(captured[0]["json"]["model"], "model-two")
        self.assertNotIn("tools", captured[0]["json"])

    def test_resolver_with_no_healthy_provider(self):
        self.ctx.llm_resolver = lambda: None
        out, captured = self._call({"prompt": "Hi"})
        body = json.loads(out)
        self.assertEqual(body["status"], "error")
        self.assertIn("no healthy auto provider", body["message"])
        self.assertEqual(captured, [])

    def test_execute_tool_dispatches_ask_llm(self):
        with mock.patch("tools.ask_llm.requests.post", return_value=_ok("done")):
            out = execute_tool(self.ctx, {
                "function": {
                    "name": "ask_llm",
                    "arguments": json.dumps({"prompt": "Say done."}),
                },
            })
        self.assertEqual(json.loads(out)["text"], "done")

    def test_no_tools_even_if_model_returns_tool_calls(self):
        payload = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "plain answer",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "run_terminal", "arguments": "{}"},
                    }],
                },
            }],
        }
        out, captured = self._call({"prompt": "Hi"}, response=_fake_response(200, payload))
        body = json.loads(out)
        self.assertEqual(body["text"], "plain answer")
        self.assertNotIn("tools", captured[0]["json"])
        self.assertNotIn("tool_choice", captured[0]["json"])


if __name__ == "__main__":
    unittest.main()
