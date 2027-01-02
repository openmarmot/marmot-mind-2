#!/usr/bin/env python3
"""Marmot Mind — one process, one private chat per mind.

The human uses the web UI. Each mind reads and replies in its own transcript
and wakes on a new message or on the schedule it set.
"""

import argparse
import getpass
import json
import os
import sys
import threading

from flask import Flask, jsonify, redirect, render_template, request, send_file
from werkzeug.serving import WSGIRequestHandler

from attachments import MAX_IMAGE_BYTES, discard_uploads, store_uploads
from auth import (
    SESSION_COOKIE,
    SESSION_TTL_SEC,
    AuthError,
    LoginLimiter,
    SessionStore,
    assert_outside_repo,
    client_ip,
    ensure_private_dir,
    password_file_path,
    resolve_config_dir,
    verify_password,
    write_password_file,
)
from clock import zone_label, zone_name
from groups import (
    assign_mind,
    create_group,
    delete_group,
    group_id_for,
    prune_mind_groups,
    public_groups,
    rename_group,
    reorder_groups,
    unassign_mind,
)
from llm_auto import (
    apply_legacy_llm_fields,
    auto_llm_mode,
    check_providers_health,
    first_configured_provider,
    migrate_settings,
    parse_auto_llm_mode,
    parse_providers_payload,
    public_auto_settings,
)
from mind_mail import parse_messaging_scope, set_messaging_scope
from minds import MindManager, valid_username
from sandbox import describe_sandbox, mind_container_status
from security import SAFE_METHODS, apply_security_headers, is_loopback_host, origin_ok

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, "data")
PROMPT_PATH = os.path.join(BASE_DIR, "prompts", "system_prompt.txt")
DEFAULT_PORT = int(os.environ.get("MARMOT_PORT", "5050"))
MAX_TEXT = 16000

_minds: MindManager | None = None
_settings_path: str | None = None
_settings_lock = threading.Lock()


def _load_system_prompt() -> str:
    try:
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            return content
    except Exception as e:
        print("Warning: could not load system prompt:", e)
    return (
        "You are a mind with your own private chat. "
        "The message you write when you are done with tools is delivered to the human."
    )


def _fix_url(u: str) -> str:
    u = (u or "").strip()
    if u and not u.startswith(("http://", "https://")):
        u = "http://" + u
    return u.rstrip("/")


def _read_settings_file() -> dict:
    try:
        with open(_settings_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def _read_settings() -> dict:
    raw = _read_settings_file()
    data, changed = migrate_settings(raw)
    if changed and _settings_path and os.path.isfile(_settings_path):
        try:
            _write_settings(data)
        except Exception:
            pass
    return data


def _write_settings(data: dict) -> None:
    os.makedirs(os.path.dirname(_settings_path), exist_ok=True)
    tmp = _settings_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, _settings_path)


def _mutate_settings(mutator):
    """Read, change, and write settings.json under one lock."""
    with _settings_lock:
        data = _read_settings()
        result = mutator(data)
        _write_settings(data)
        return result, data


def _public_max_context(value):
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _parse_max_context(value):
    """Positive token count, or None to clear. Raises ValueError on garbage."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("max_context must be a positive number of tokens")
    if isinstance(value, str):
        value = value.strip().replace(",", "").replace("_", "")
        if not value:
            return None
    if isinstance(value, float) and not value.is_integer():
        raise ValueError("max_context must be a whole number of tokens")
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError("max_context must be a positive number of tokens")
    if n <= 0:
        return None
    if n > 2_000_000:
        raise ValueError("max_context must be at most 2000000")
    return n


def _display_name(data: dict | None = None) -> str:
    data = _read_settings() if data is None else data
    name = (data.get("display_name") or "").strip()
    return name[:40] or "You"


def _public_settings(data: dict | None = None) -> dict:
    data = _read_settings() if data is None else data
    auto = public_auto_settings(data)
    return {
        "display_name": _display_name(data),
        "auto_llm_mode": auto["auto_llm_mode"],
        "auto_providers": auto["auto_providers"],
        "llm_base_url": auto["llm_base_url"],
        "llm_model": auto["llm_model"],
        "max_context": auto["max_context"],
        "brave_api_key_set": bool(data.get("brave_api_key")),
        "time_zone": zone_name(),
        "time_zone_label": zone_label(),
    }


def _sync_legacy_llm_keys(data: dict) -> None:
    primary = first_configured_provider(data)
    if primary:
        data["llm_base_url"] = primary["llm_base_url"]
        data["llm_model"] = primary["llm_model"]
        if primary.get("max_context"):
            data["max_context"] = primary["max_context"]
        else:
            data.pop("max_context", None)
    else:
        data.pop("llm_base_url", None)
        data.pop("llm_model", None)
        data.pop("max_context", None)


def _parse_llm_mode(value):
    """'auto' or 'manual'. Raises ValueError on anything else."""
    if not isinstance(value, str):
        raise ValueError("llm_mode must be 'auto' or 'manual'")
    mode = value.strip().lower()
    if mode not in ("auto", "manual"):
        raise ValueError("llm_mode must be 'auto' or 'manual'")
    return mode


def _apply_llm_fields(setter, body: dict, *, include_llm: bool = True) -> None:
    """Persist non-blank LLM fields. A blank brave key clears it when the key is present.

    With include_llm False (a mind on auto), the LLM fields are skipped: auto
    minds read the system-wide settings live. The Brave key is per-mind and
    still applies.
    """
    if include_llm:
        if "llm_base_url" in body:
            url = _fix_url(body.get("llm_base_url") or "")
            if url:
                setter("llm_base_url", url)
        if "llm_model" in body:
            model = (body.get("llm_model") or "").strip()
            if model:
                setter("llm_model", model)
        if "max_context" in body:
            setter("max_context", _parse_max_context(body.get("max_context")))
    if "brave_api_key" in body:
        key = (body.get("brave_api_key") or "").strip()
        setter("brave_api_key", key or None)


def _mind_or_404(username: str):
    rt = _minds.get(username) if _minds else None
    if rt is None:
        return None, (jsonify({"error": "unknown mind"}), 404)
    return rt, None


def _sorted_minds(settings: dict | None = None) -> list:
    settings = _read_settings() if settings is None else settings
    rows = []
    for rt in _minds.all():
        snap = rt.snapshot()
        snap["group_id"] = group_id_for(settings, snap["username"])
        preview = snap.get("preview") or {}
        stamp = preview.get("at") or snap.get("created_at") or ""
        rows.append((stamp, snap["username"].lower(), snap))
    dated = [item for item in rows if item[0]]
    undated = [item for item in rows if not item[0]]
    dated.sort(key=lambda item: item[0], reverse=True)
    undated.sort(key=lambda item: item[1])
    return [item[2] for item in dated + undated]


def _groups_payload(settings: dict | None = None) -> dict:
    settings = _read_settings() if settings is None else settings
    names = _minds.usernames() if _minds else []
    if prune_mind_groups(settings, names):
        try:
            with _settings_lock:
                latest = _read_settings()
                if prune_mind_groups(latest, names):
                    _write_settings(latest)
                settings = latest
        except Exception:
            pass
    return {
        "groups": public_groups(settings),
        "minds": _sorted_minds(settings),
    }


def _mind_with_group(rt, settings: dict | None = None) -> dict:
    settings = _read_settings() if settings is None else settings
    snap = rt.snapshot()
    snap["group_id"] = group_id_for(settings, snap["username"])
    return snap


def _tls_enabled(app: Flask) -> bool:
    return bool(app.config.get("MARMOT_TLS"))


def _session_token() -> str | None:
    return request.cookies.get(SESSION_COOKIE)


def _authed(app: Flask) -> bool:
    store: SessionStore = app.config["MARMOT_SESSIONS"]
    return store.get(_session_token()) is not None


def _set_session_cookie(response, token: str, tls: bool, max_age: int):
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=max_age,
        httponly=True,
        samesite="Strict",
        path="/",
        secure=tls,
    )
    return response


def _clear_session_cookie(response, tls: bool):
    return _set_session_cookie(response, "", tls, 0)


def _wants_json() -> bool:
    path = request.path or ""
    if path.startswith("/api/"):
        return True
    accept = (request.headers.get("Accept") or "").lower()
    return "application/json" in accept and "text/html" not in accept


def _unauthorized():
    if _wants_json() or request.path.startswith("/api/") or request.path == "/health":
        return jsonify({"error": "Unauthorized"}), 401
    if request.method in ("GET", "HEAD"):
        return redirect("/login")
    return jsonify({"error": "Unauthorized"}), 401


def _origin_rejected():
    if _wants_json() or (request.path or "").startswith("/api/"):
        return jsonify({"error": "Origin rejected"}), 403
    return "Origin rejected\n", 403, {"Content-Type": "text/plain; charset=utf-8"}


def _login_page(error: str | None = None, status: int = 200, retry_after: int | None = None):
    from flask import make_response

    body = make_response(render_template("login.html", error=error), status)
    if retry_after:
        body.headers["Retry-After"] = str(retry_after)
    return body


def _read_login_password() -> str:
    if request.is_json:
        body = request.get_json(silent=True) or {}
        password = body.get("password") if isinstance(body, dict) else ""
        return password if isinstance(password, str) else ""
    return request.form.get("password") or ""


def create_app(
    data_dir: str | None = None,
    config_dir: str | None = None,
    *,
    tls: bool = False,
) -> Flask:
    global _minds, _settings_path
    data_dir = data_dir or DEFAULT_DATA_DIR
    os.makedirs(data_dir, exist_ok=True)
    mind_root = os.path.join(data_dir, "minds")
    os.makedirs(mind_root, exist_ok=True)
    _settings_path = os.path.join(data_dir, "settings.json")
    shared_root = os.path.join(data_dir, "shared", "transfers")
    os.makedirs(shared_root, exist_ok=True)
    _minds = MindManager(
        mind_root,
        _load_system_prompt(),
        _read_settings,
        shared_root=shared_root,
    )
    _minds.load_existing()

    resolved_config = resolve_config_dir(config_dir)
    auth_file = password_file_path(resolved_config)

    app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
    app.config["JSON_SORT_KEYS"] = False
    app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
    app.config["MARMOT_TLS"] = bool(tls)
    app.config["MARMOT_CONFIG_DIR"] = resolved_config
    app.config["MARMOT_AUTH_FILE"] = auth_file
    app.config["MARMOT_SESSIONS"] = SessionStore()
    app.config["MARMOT_LIMITER"] = LoginLimiter()

    @app.before_request
    def _guard_request():
        if request.method not in SAFE_METHODS:
            if not origin_ok(
                request.headers.get("Origin"),
                request.headers.get("Host"),
                request.headers.get("Sec-Fetch-Site"),
                _tls_enabled(app),
            ):
                return _origin_rejected()
        path = request.path or ""
        if path in ("/login", "/logout"):
            return None
        if _authed(app):
            return None
        return _unauthorized()

    @app.after_request
    def _security_headers(response):
        return apply_security_headers(response)

    @app.get("/login")
    def login_get():
        if _authed(app):
            return redirect("/")
        return _login_page()

    @app.post("/login")
    def login_post():
        limiter: LoginLimiter = app.config["MARMOT_LIMITER"]
        ip = client_ip(request.remote_addr)
        allowed, retry_after = limiter.check(ip)
        if not allowed:
            return _login_page(
                f"Too many attempts. Try again in {retry_after}s.",
                status=429,
                retry_after=retry_after,
            )
        password = _read_login_password()
        try:
            ok = verify_password(app.config["MARMOT_AUTH_FILE"], password)
        except AuthError:
            return _login_page("The password file cannot be read.", status=500)
        if not ok:
            blocked = limiter.fail(ip)
            if blocked:
                return _login_page(
                    f"Too many attempts. Try again in {blocked}s.",
                    status=429,
                    retry_after=blocked,
                )
            return _login_page("Wrong password.", status=401)
        limiter.success(ip)
        token = app.config["MARMOT_SESSIONS"].create()
        response = redirect("/")
        return _set_session_cookie(response, token, _tls_enabled(app), SESSION_TTL_SEC)

    @app.post("/logout")
    def logout():
        token = _session_token()
        if token:
            app.config["MARMOT_SESSIONS"].delete(token)
        response = redirect("/login")
        return _clear_session_cookie(response, _tls_enabled(app))

    @app.post("/api/password")
    def api_password():
        limiter: LoginLimiter = app.config["MARMOT_LIMITER"]
        ip = client_ip(request.remote_addr)
        allowed, retry_after = limiter.check(ip)
        if not allowed:
            response = jsonify({"error": f"Too many attempts. Try again in {retry_after}s."})
            response.status_code = 429
            response.headers["Retry-After"] = str(retry_after)
            return response
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "JSON object body required"}), 400
        current = body.get("current") if isinstance(body.get("current"), str) else ""
        nxt = body.get("next") if isinstance(body.get("next"), str) else ""
        if len(nxt) < 8 or len(nxt) > 1024:
            return jsonify({"error": "New password must be 8 to 1024 characters."}), 400
        try:
            ok = verify_password(app.config["MARMOT_AUTH_FILE"], current)
        except AuthError:
            return jsonify({"error": "Password file unreadable"}), 500
        if not ok:
            blocked = limiter.fail(ip)
            if blocked:
                response = jsonify({"error": f"Too many attempts. Try again in {blocked}s."})
                response.status_code = 429
                response.headers["Retry-After"] = str(blocked)
                return response
            return jsonify({"error": "Wrong current password."}), 401
        try:
            write_password_file(app.config["MARMOT_AUTH_FILE"], nxt)
        except AuthError as e:
            return jsonify({"error": str(e)}), 400
        limiter.success(ip)
        sessions: SessionStore = app.config["MARMOT_SESSIONS"]
        sessions.delete_all()
        token = sessions.create()
        response = jsonify({"ok": True})
        return _set_session_cookie(response, token, _tls_enabled(app), SESSION_TTL_SEC)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        running = [rt for rt in _minds.all() if rt.snapshot()["loop_running"]]
        return jsonify({
            "status": "ok",
            "service": "marmot-mind-2",
            "minds": len(_minds.usernames()),
            "minds_running": len(running),
        })

    @app.get("/api/settings")
    def api_settings_get():
        return jsonify(_public_settings())

    @app.post("/api/settings")
    def api_settings_post():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "JSON object body required"}), 400
        try:
            def mutate(data):
                migrated, _ = migrate_settings(data)
                data.clear()
                data.update(migrated)
                if "auto_llm_mode" in body:
                    data["auto_llm_mode"] = parse_auto_llm_mode(body.get("auto_llm_mode"))
                else:
                    data["auto_llm_mode"] = auto_llm_mode(data)
                if "auto_providers" in body:
                    data["auto_providers"] = parse_providers_payload(
                        body.get("auto_providers"),
                        parse_context=_parse_max_context,
                    )
                elif any(key in body for key in ("llm_base_url", "llm_model", "max_context")):
                    apply_legacy_llm_fields(data, body, parse_context=_parse_max_context)
                if "brave_api_key" in body:
                    key = (body.get("brave_api_key") or "").strip()
                    if key:
                        data["brave_api_key"] = key
                    else:
                        data.pop("brave_api_key", None)
                if "display_name" in body:
                    name = (body.get("display_name") or "").strip()[:40]
                    data["display_name"] = name or "You"
                _sync_legacy_llm_keys(data)
                return data

            _, data = _mutate_settings(mutate)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"ok": True, "settings": _public_settings(data)})

    @app.get("/api/settings/providers/health")
    def api_settings_providers_health():
        data = _read_settings()
        return jsonify({
            "auto_llm_mode": auto_llm_mode(data),
            "providers": check_providers_health(data),
        })

    @app.get("/api/minds")
    def api_minds():
        return jsonify(_groups_payload())

    @app.get("/api/groups")
    def api_groups():
        payload = _groups_payload()
        return jsonify({"groups": payload["groups"]})

    @app.post("/api/groups")
    def api_groups_create():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "JSON object body required"}), 400
        try:
            group, data = _mutate_settings(lambda settings: create_group(settings, body.get("name")))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except FileExistsError as e:
            return jsonify({"error": str(e)}), 409
        return jsonify({"ok": True, "group": group, "groups": public_groups(data)}), 201

    @app.post("/api/groups/reorder")
    def api_groups_reorder():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "JSON object body required"}), 400
        try:
            groups, data = _mutate_settings(lambda settings: reorder_groups(settings, body.get("ids")))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"ok": True, "groups": groups or public_groups(data)})

    @app.post("/api/groups/<group_id>")
    def api_groups_rename(group_id):
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "JSON object body required"}), 400
        try:
            group, data = _mutate_settings(
                lambda settings: rename_group(settings, group_id, body.get("name"))
            )
        except FileNotFoundError:
            return jsonify({"error": "unknown group"}), 404
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except FileExistsError as e:
            return jsonify({"error": str(e)}), 409
        return jsonify({"ok": True, "group": group, "groups": public_groups(data)})

    @app.delete("/api/groups/<group_id>")
    def api_groups_delete(group_id):
        try:
            deleted, data = _mutate_settings(lambda settings: delete_group(settings, group_id))
        except FileNotFoundError:
            return jsonify({"error": "unknown group"}), 404
        payload = _groups_payload(data)
        return jsonify({
            "ok": True,
            "id": deleted["id"],
            "groups": payload["groups"],
            "minds": payload["minds"],
        })

    @app.post("/api/minds")
    def api_minds_create():
        body = request.get_json(silent=True) or {}
        username = (body.get("username") or "").strip()
        err = valid_username(username)
        if err:
            return jsonify({"error": err if username else "name required"}), 400
        settings = _read_settings()
        primary = first_configured_provider(settings) or {}
        try:
            rt = _minds.create(
                username,
                llm_base_url=primary.get("llm_base_url") or None,
                llm_model=primary.get("llm_model") or None,
                brave_api_key=settings.get("brave_api_key") or None,
                max_context=_public_max_context(primary.get("max_context")),
            )
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except FileExistsError as e:
            return jsonify({"error": str(e)}), 409
        started = False
        warning = None
        if body.get("start"):
            try:
                rt.start()
                started = True
            except Exception as e:
                warning = str(e)
        return jsonify({
            "ok": True,
            "started": started,
            "warning": warning,
            "mind": _mind_with_group(rt),
        }), 201

    @app.get("/api/minds/<username>/container")
    def api_mind_container(username):
        rt, err = _mind_or_404(username)
        if err:
            return err
        return jsonify(mind_container_status(rt.username))

    @app.get("/api/minds/<username>")
    def api_mind_get(username):
        rt, err = _mind_or_404(username)
        if err:
            return err
        return jsonify(_mind_with_group(rt))

    @app.post("/api/minds/<username>/config")
    def api_mind_config(username):
        rt, err = _mind_or_404(username)
        if err:
            return err
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "JSON object body required"}), 400
        try:
            mode = rt.llm_mode()
            if "llm_mode" in body:
                mode = _parse_llm_mode(body.get("llm_mode"))
                rt.store.set_config("llm_mode", mode)
            # Auto never writes llm_base_url / llm_model / max_context. Those
            # stay the mind's manual copy, even if the client sent the live
            # system-wide values while switching over.
            _apply_llm_fields(rt.store.set_config, body, include_llm=(mode == "manual"))
            if "mind_messaging_scope" in body:
                set_messaging_scope(rt.store, parse_messaging_scope(body.get("mind_messaging_scope")))
            elif "mind_messaging_enabled" in body:
                flag = body.get("mind_messaging_enabled")
                if not isinstance(flag, bool):
                    raise ValueError("mind_messaging_enabled must be true or false")
                set_messaging_scope(rt.store, "all" if flag else "none")
            if "auto_wake" in body:
                flag = body.get("auto_wake")
                if not isinstance(flag, bool):
                    raise ValueError("auto_wake must be true or false")
                previous = rt.store.get_config("auto_wake")
                rt.store.set_config("auto_wake", flag)
                if previous != flag and rt.loop_running and not rt.thinking:
                    rt.loop_wake.set()
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"ok": True, "mind": _mind_with_group(rt)})

    @app.post("/api/minds/<username>/group")
    def api_mind_group(username):
        rt, err = _mind_or_404(username)
        if err:
            return err
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "JSON object body required"}), 400
        if "group_id" not in body:
            return jsonify({"error": "group_id required"}), 400
        try:
            _, data = _mutate_settings(
                lambda settings: assign_mind(settings, rt.username, body.get("group_id"))
            )
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except FileNotFoundError:
            return jsonify({"error": "unknown group"}), 404
        return jsonify({
            "ok": True,
            "mind": _mind_with_group(rt, data),
            "groups": public_groups(data),
        })

    @app.post("/api/minds/<username>/start")
    def api_mind_start(username):
        rt, err = _mind_or_404(username)
        if err:
            return err
        try:
            rt.start()
        except Exception as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"ok": True, "mind": _mind_with_group(rt)})

    @app.post("/api/minds/<username>/stop")
    def api_mind_stop(username):
        rt, err = _mind_or_404(username)
        if err:
            return err
        rt.stop()
        return jsonify({"ok": True, "mind": _mind_with_group(rt)})

    @app.post("/api/minds/<username>/tick")
    def api_mind_tick(username):
        rt, err = _mind_or_404(username)
        if err:
            return err
        try:
            status = rt.tick_once()
        except RuntimeError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        return jsonify({"status": status, "mind": _mind_with_group(rt)})

    @app.delete("/api/minds/<username>")
    def api_mind_delete(username):
        try:
            name = _minds.delete(username)
        except FileNotFoundError:
            return jsonify({"error": "unknown mind"}), 404
        try:
            _mutate_settings(lambda settings: unassign_mind(settings, name))
        except Exception:
            pass
        return jsonify({"ok": True, "username": name})

    @app.get("/api/minds/<username>/messages")
    def api_messages(username):
        rt, err = _mind_or_404(username)
        if err:
            return err
        limit = request.args.get("limit", 50)
        try:
            limit_n = max(1, min(int(limit), 200))
        except (TypeError, ValueError):
            limit_n = 50
        after = request.args.get("after")
        before = request.args.get("before")
        store = rt.store
        if after not in (None, ""):
            try:
                messages = store.messages_after(int(after), limit_n)
            except (TypeError, ValueError):
                return jsonify({"error": "after must be an integer"}), 400
        elif before not in (None, ""):
            try:
                messages = store.messages_before(int(before), limit_n)
            except (TypeError, ValueError):
                return jsonify({"error": "before must be an integer"}), 400
        else:
            messages = store.recent_messages(limit_n)
        oldest = store.oldest_message_id()
        has_earlier = bool(messages) and int(messages[0]["id"]) > oldest
        return jsonify({
            "messages": messages,
            "latest_id": store.latest_message_id(),
            "count": store.message_count(),
            "has_earlier": has_earlier,
        })

    @app.post("/api/minds/<username>/messages")
    def api_messages_post(username):
        rt, err = _mind_or_404(username)
        if err:
            return err
        if request.is_json:
            body = request.get_json(silent=True) or {}
            text = body.get("text") or ""
            blobs = []
        else:
            text = request.form.get("text") or ""
            blobs = []
            for f in request.files.getlist("files"):
                if f is None or not (f.filename or "").strip():
                    continue
                data = f.read(MAX_IMAGE_BYTES + 1)
                if len(data) > MAX_IMAGE_BYTES:
                    return jsonify({"error": "file is too large"}), 400
                blobs.append((data, f.filename))
        text = str(text)
        if len(text) > MAX_TEXT:
            return jsonify({"error": f"message is longer than {MAX_TEXT} characters"}), 400
        if not text.strip() and not blobs:
            return jsonify({"error": "empty message"}), 400
        saved = []
        try:
            if blobs:
                saved = store_uploads(rt.store, blobs)
            msg = rt.store.add_message("human", text.strip(), saved)
        except ValueError as e:
            discard_uploads(rt.store, saved)
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            discard_uploads(rt.store, saved)
            return jsonify({"error": str(e)}), 500
        _minds.notify(rt.username)
        return jsonify({"ok": True, "message": msg}), 201

    @app.post("/api/minds/<username>/clear")
    def api_clear(username):
        rt, err = _mind_or_404(username)
        if err:
            return err
        cleared = rt.store.clear_messages()
        return jsonify({"ok": True, "cleared": cleared, "latest_id": 0, "count": 0})

    @app.get("/api/minds/<username>/mind-messages")
    def api_mind_messages(username):
        rt, err = _mind_or_404(username)
        if err:
            return err
        limit = request.args.get("limit", 50)
        try:
            limit_n = max(1, min(int(limit), 200))
        except (TypeError, ValueError):
            limit_n = 50
        with_mind = request.args.get("with") or request.args.get("with_mind")
        thread_id = request.args.get("thread_id")
        before = request.args.get("before")
        before_id = None
        if before not in (None, ""):
            try:
                before_id = int(before)
            except (TypeError, ValueError):
                return jsonify({"error": "before must be an integer"}), 400
        messages = _minds.public_mind_messages(
            rt.username,
            with_mind=with_mind,
            thread_id=thread_id,
            limit=limit_n,
            before_id=before_id,
        )
        return jsonify({
            "messages": messages,
            "count": rt.store.mind_message_count(),
            "unread": rt.store.unread_mind_message_count(),
            "mind_messaging_scope": rt.snapshot()["config"]["mind_messaging_scope"],
            "mind_messaging_enabled": rt.snapshot()["config"]["mind_messaging_enabled"],
        })

    @app.get("/api/minds/<username>/mind-files/<int:message_id>/<path:filename>")
    def api_mind_file(username, message_id, filename):
        rt, err = _mind_or_404(username)
        if err:
            return err
        found = _minds.transfer_file_for_message(rt.username, message_id, filename)
        if not found:
            return jsonify({"error": "not found"}), 404
        path, att = found
        return send_file(
            path,
            mimetype=att.get("mime") or "application/octet-stream",
            download_name=att.get("filename") or "file",
            as_attachment=True,
            conditional=True,
        )

    @app.get("/api/minds/<username>/files/<fid>")
    def api_file(username, fid):
        rt, err = _mind_or_404(username)
        if err:
            return err
        rec = rt.store.get_attachment(fid)
        if not rec:
            return jsonify({"error": "not found"}), 404
        path = os.path.realpath(rec.get("path") or "")
        root = os.path.realpath(rt.store.uploads_dir)
        if not path.startswith(root + os.sep) or not os.path.isfile(path):
            return jsonify({"error": "not found"}), 404
        return send_file(
            path,
            mimetype=rec.get("mime") or "application/octet-stream",
            download_name=rec.get("name") or "file",
            as_attachment=rec.get("kind") != "image",
            conditional=True,
        )

    return app


class QuietRequestHandler(WSGIRequestHandler):
    def log_request(self, code="-", size="-"):
        path = (getattr(self, "path", None) or "").split("?", 1)[0]
        if "/files/" in path:
            return
        if path in ("/api/minds", "/api/groups", "/health") and str(code).startswith("2"):
            return
        if path.endswith("/messages") and str(code).startswith("2"):
            return
        if path.endswith("/mind-messages") and str(code).startswith("2"):
            return
        if "/mind-files/" in path:
            return
        super().log_request(code, size)


def _prompt_password() -> str:
    if not sys.stdin.isatty():
        print("Password setup needs an interactive terminal. Run ./start.sh from a shell.")
        sys.exit(1)
    while True:
        password = getpass.getpass("Password (min 8 characters): ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("Passwords do not match.")
            continue
        try:
            from auth import assert_password_policy
            assert_password_policy(password)
        except AuthError as e:
            print(e)
            continue
        return password


def _read_stdin_password() -> str:
    data = sys.stdin.buffer.read()
    if data.endswith(b"\n"):
        data = data[:-1]
        if data.endswith(b"\r"):
            data = data[:-1]
    return data.decode("utf-8")


def _set_password(config_dir: str, password: str) -> str:
    resolved = resolve_config_dir(config_dir)
    ensure_private_dir(resolved)
    path = password_file_path(resolved)
    write_password_file(path, password)
    return path


def main():
    parser = argparse.ArgumentParser(description="Marmot Mind — one chat per mind")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default=os.environ.get("MARMOT_HOST", "0.0.0.0"))
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--config-dir", default=None, help="Password hash directory (default ~/.config/marmot-mind-2)")
    parser.add_argument("--set-password", action="store_true", help="Set or change the server password, then exit")
    parser.add_argument("--set-password-stdin", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cert", default=os.environ.get("MARMOT_TLS_CERT") or None, help="TLS certificate (outside the repo)")
    parser.add_argument("--key", default=os.environ.get("MARMOT_TLS_KEY") or None, help="TLS private key (outside the repo)")
    parser.add_argument("--create", metavar="NAME", help="Create a mind, then serve")
    parser.add_argument("--llm-url", default=None, help="Default LLM base URL (also applied to --create)")
    parser.add_argument("--llm-model", default=None, help="Default LLM model (also applied to --create)")
    parser.add_argument("--max-context", type=int, default=None, help="Default context window in tokens")
    parser.add_argument("--start-loop", action="store_true", help="Start the --create mind's think loop")
    args = parser.parse_args()

    try:
        config_dir = resolve_config_dir(args.config_dir)
    except AuthError as e:
        print(e)
        sys.exit(2)

    if args.set_password or args.set_password_stdin:
        try:
            password = _read_stdin_password() if args.set_password_stdin else _prompt_password()
            path = _set_password(config_dir, password)
        except AuthError as e:
            print(e)
            sys.exit(2)
        print(f"Password saved in {path}")
        return

    if args.start_loop and not args.create:
        print("--start-loop requires --create NAME")
        sys.exit(2)

    auth_file = password_file_path(config_dir)
    if not os.path.isfile(auth_file):
        print(f"No password is set ({auth_file}). Run ./start.sh and it will ask for one.")
        sys.exit(1)
    try:
        from auth import load_password_file
        load_password_file(auth_file)
    except AuthError as e:
        print(e)
        sys.exit(1)

    cert = args.cert
    key = args.key
    if bool(cert) != bool(key):
        print("TLS needs both a certificate and a key.")
        sys.exit(2)
    tls = False
    ssl_context = None
    if cert and key:
        try:
            cert = assert_outside_repo(cert, "the TLS certificate")
            key = assert_outside_repo(key, "the TLS private key")
        except AuthError as e:
            print(e)
            sys.exit(2)
        if not os.path.isfile(cert) or not os.path.isfile(key):
            print(f"TLS file not found: {cert} / {key}")
            sys.exit(2)
        tls = True
        ssl_context = (cert, key)

    app = create_app(args.data_dir, config_dir=config_dir, tls=tls)

    if args.llm_url or args.llm_model or args.max_context:
        data = _read_settings()
        fields = {}
        if args.llm_url:
            fields["llm_base_url"] = args.llm_url
        if args.llm_model:
            fields["llm_model"] = args.llm_model
        if args.max_context:
            fields["max_context"] = args.max_context
        try:
            apply_legacy_llm_fields(data, fields, parse_context=_parse_max_context)
        except ValueError as e:
            print(e)
            sys.exit(2)
        data["auto_llm_mode"] = auto_llm_mode(data)
        _sync_legacy_llm_keys(data)
        _write_settings(data)

    if args.create:
        settings = _read_settings()
        primary = first_configured_provider(settings) or {}
        try:
            rt = _minds.create(
                args.create,
                llm_base_url=primary.get("llm_base_url") or None,
                llm_model=primary.get("llm_model") or None,
                brave_api_key=settings.get("brave_api_key") or None,
                max_context=_public_max_context(primary.get("max_context")),
            )
        except (ValueError, FileExistsError) as e:
            print(e)
            sys.exit(1)
        if args.start_loop:
            try:
                rt.start()
            except Exception as e:
                print(f"Could not start loop: {e}")
                sys.exit(1)

    import logging
    logging.getLogger("werkzeug").setLevel(logging.WARNING)

    scheme = "https" if tls else "http"
    print()
    print("🐹 Marmot Mind")
    print(f"   Web UI : {scheme}://127.0.0.1:{args.port}/")
    print(f"   Data   : {args.data_dir}")
    print(f"   Config : {config_dir}")
    print(f"   Sandbox: {describe_sandbox()}")
    print(f"   Minds  : {', '.join(_minds.usernames()) or '(none yet)'}")
    if not tls and not is_loopback_host(args.host):
        print("   WARNING: TLS is off and the server is not bound to loopback.")
        print("   The password and session cookie cross the network in cleartext.")
    print()
    app.run(
        host=args.host,
        port=args.port,
        threaded=True,
        request_handler=QuietRequestHandler,
        use_reloader=False,
        ssl_context=ssl_context,
    )


if __name__ == "__main__":
    main()
