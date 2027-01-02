"""Malformed HTTP must not crash QuietRequestHandler.log_request."""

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
        self.addCleanup(self.tmp.cleanup)
        self.config = tempfile.TemporaryDirectory()
        self.addCleanup(self.config.cleanup)
        previous = os.environ.get("MARMOT_SANDBOX")
        os.environ["MARMOT_SANDBOX"] = "off"

        def restore():
            if previous is None:
                os.environ.pop("MARMOT_SANDBOX", None)
            else:
                os.environ["MARMOT_SANDBOX"] = previous

        self.addCleanup(restore)
        prepare_config_dir(self.config.name)
        self.app = create_app(self.tmp.name, config_dir=self.config.name)
        self.errors = []
        self.server = make_server(
            "127.0.0.1",
            0,
            self.app,
            request_handler=QuietRequestHandler,
        )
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
        self.thread.join(timeout=2)

    def test_malformed_request_gets_an_error_response(self):
        host, port = self.server.server_address
        sock = socket.create_connection((host, port), timeout=2)
        self.addCleanup(sock.close)
        sock.sendall(b"NOT A VALID REQUEST\r\n\r\n")
        sock.settimeout(2)
        chunks = []
        try:
            while True:
                piece = sock.recv(4096)
                if not piece:
                    break
                chunks.append(piece)
        except socket.timeout:
            pass
        body = b"".join(chunks)
        self.assertTrue(body, "server closed without an error response")
        self.assertIn(b"400", body.split(b"\r\n", 1)[0])
        self.assertEqual(self.errors, [])
        self.assertTrue(self.thread.is_alive())
