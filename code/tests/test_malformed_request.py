"""QuietRequestHandler must survive a request that fails during parsing."""

import os
import socket
import tempfile
import threading
import unittest

from werkzeug.serving import make_server

from app import QuietRequestHandler, create_app
from auth_support import prepare_config_dir


class MalformedRequestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.config.cleanup)
        previous = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"
        self.addCleanup(
            lambda: os.environ.__setitem__("MARMOT_SANDBOX", previous)
            if previous is not None
            else os.environ.pop("MARMOT_SANDBOX", None)
        )
        prepare_config_dir(self.config.name)
        self.app = create_app(self.tmp.name, config_dir=self.config.name)
        self.errors = []
        self.server = make_server(
            "127.0.0.1",
            0,
            self.app,
            request_handler=QuietRequestHandler,
        )
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop)

    def _serve(self):
        try:
            self.server.serve_forever()
        except Exception as exc:
            self.errors.append(exc)

    def _stop(self):
        try:
            self.server.shutdown()
        except Exception:
            pass
        self.thread.join(timeout=3)

    def _raw(self, payload: bytes) -> bytes:
        with socket.create_connection(("127.0.0.1", self.port), timeout=3) as sock:
            sock.sendall(payload)
            sock.shutdown(socket.SHUT_WR)
            chunks = []
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
        return b"".join(chunks)

    def test_malformed_request_returns_an_error_without_crashing(self):
        handler_errors = []
        original = QuietRequestHandler.log_request

        def wrapped(self_handler, code="-", size="-"):
            try:
                return original(self_handler, code, size)
            except Exception as exc:
                handler_errors.append(exc)
                raise

        QuietRequestHandler.log_request = wrapped
        self.addCleanup(lambda: setattr(QuietRequestHandler, "log_request", original))

        response = self._raw(b"NOT A VALID HTTP REQUEST\r\n\r\n")
        self.assertTrue(response, "server closed without an error response")
        status_line = response.split(b"\r\n", 1)[0]
        self.assertIn(b"400", status_line)
        self.assertEqual(handler_errors, [])
        self.assertEqual(self.errors, [])

        follow = self._raw(b"GET /login HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        self.assertTrue(follow.startswith(b"HTTP/1."))
        self.assertIn(b"200", follow.split(b"\r\n", 1)[0])
