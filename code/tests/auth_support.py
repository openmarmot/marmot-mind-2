"""Helpers so existing API tests can log in against a temp config dir."""

import os
import tempfile

from app import create_app
from auth import password_file_path, write_password_file

TEST_PASSWORD = "marmot-test-password"
TEST_ORIGIN = "http://localhost"


class OriginClient:
    """Adds a matching Origin on state-changing requests."""

    def __init__(self, inner, origin=TEST_ORIGIN):
        self._inner = inner
        self.origin = origin

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _inject(self, kwargs):
        headers = dict(kwargs.get("headers") or {})
        headers.setdefault("Origin", self.origin)
        kwargs["headers"] = headers
        return kwargs

    def post(self, *args, **kwargs):
        return self._inner.post(*args, **self._inject(kwargs))

    def put(self, *args, **kwargs):
        return self._inner.put(*args, **self._inject(kwargs))

    def patch(self, *args, **kwargs):
        return self._inner.patch(*args, **self._inject(kwargs))

    def delete(self, *args, **kwargs):
        return self._inner.delete(*args, **self._inject(kwargs))


def prepare_config_dir(config_dir, password=TEST_PASSWORD):
    os.makedirs(config_dir, exist_ok=True)
    write_password_file(password_file_path(config_dir), password)
    return config_dir


def login_client(client, password=TEST_PASSWORD):
    wrapped = client if isinstance(client, OriginClient) else OriginClient(client)
    response = wrapped.post("/login", data={"password": password})
    if response.status_code not in (302, 303):
        raise AssertionError(
            f"login failed: {response.status_code} {response.get_data(as_text=True)}"
        )
    return wrapped


def make_authed_app(data_dir, config_dir=None, password=TEST_PASSWORD):
    owned = None
    if config_dir is None:
        owned = tempfile.TemporaryDirectory(prefix="marmot-config-")
        config_dir = owned.name
    prepare_config_dir(config_dir, password)
    flask = create_app(data_dir, config_dir=config_dir)
    flask.config["TESTING"] = True
    client = login_client(flask.test_client(), password)
    return flask, client, owned
