"""System-wide Auto LLM providers, health checks, and first-healthy routing.

Auto minds read these settings live. Manual minds keep their own endpoint.
Health checks are for routing and the settings UI; listing minds does not
call them.
"""

from __future__ import annotations

import requests

HEALTH_TIMEOUT = 2.5
DEFAULT_AUTO_LLM_MODE = "first_healthy"
AUTO_LLM_MODES = {
    "first_healthy": "First healthy (fallback)",
}
HEALTHY_STATUSES = ("ok", "healthy", "ready", "up")
NO_HEALTHY_PROVIDER = "no healthy auto provider"


def fix_url(value) -> str:
    url = value.strip() if isinstance(value, str) else ""
    if url and not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url.rstrip("/")


def coerce_max_context(value) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def parse_auto_llm_mode(value) -> str:
    if value is None or value == "":
        return DEFAULT_AUTO_LLM_MODE
    if not isinstance(value, str):
        raise ValueError("auto_llm_mode must be a known routing mode")
    mode = value.strip().lower()
    if mode not in AUTO_LLM_MODES:
        known = ", ".join(AUTO_LLM_MODES)
        raise ValueError(f"auto_llm_mode must be one of: {known}")
    return mode


def auto_llm_mode(data: dict | None) -> str:
    data = data or {}
    try:
        return parse_auto_llm_mode(data.get("auto_llm_mode"))
    except ValueError:
        return DEFAULT_AUTO_LLM_MODE


def empty_provider() -> dict:
    return {
        "llm_base_url": "",
        "llm_model": "",
        "max_context": None,
        "health_check_url": "",
        "enabled": True,
    }


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def parse_enabled(value) -> bool:
    """True when omitted. Raises ValueError for anything other than a bool."""
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    raise ValueError("enabled must be true or false")


def provider_enabled(provider: dict | None) -> bool:
    if not isinstance(provider, dict):
        return False
    try:
        return parse_enabled(provider.get("enabled"))
    except ValueError:
        return True


def normalize_provider(raw, *, parse_context=None) -> dict:
    """One provider object. Raises ValueError when max_context or enabled is garbage."""
    if not isinstance(raw, dict):
        raise ValueError("each auto provider must be an object")
    provider = empty_provider()
    provider["llm_base_url"] = fix_url(raw.get("llm_base_url") or "")
    provider["llm_model"] = _text(raw.get("llm_model"))
    provider["health_check_url"] = fix_url(raw.get("health_check_url") or "")
    if "max_context" in raw:
        if parse_context is not None:
            provider["max_context"] = parse_context(raw.get("max_context"))
        else:
            provider["max_context"] = coerce_max_context(raw.get("max_context"))
    if "enabled" in raw:
        provider["enabled"] = parse_enabled(raw.get("enabled"))
    return provider


def public_provider(raw) -> dict:
    try:
        return normalize_provider(raw if isinstance(raw, dict) else {})
    except ValueError:
        provider = empty_provider()
        if isinstance(raw, dict):
            provider["llm_base_url"] = fix_url(raw.get("llm_base_url") or "")
            provider["llm_model"] = _text(raw.get("llm_model"))
            provider["health_check_url"] = fix_url(raw.get("health_check_url") or "")
            if isinstance(raw.get("enabled"), bool):
                provider["enabled"] = raw.get("enabled")
        return provider


def provider_complete(provider: dict | None) -> bool:
    if not isinstance(provider, dict):
        return False
    return bool(_text(provider.get("llm_base_url")) and _text(provider.get("llm_model")))


def provider_routable(provider: dict | None) -> bool:
    return provider_complete(provider) and provider_enabled(provider)


def _legacy_provider(data: dict) -> dict | None:
    url = fix_url(data.get("llm_base_url") or "")
    model = _text(data.get("llm_model"))
    health = fix_url(data.get("health_check_url") or "")
    context = coerce_max_context(data.get("max_context")) if "max_context" in data else None
    if not url and not model and context is None and not health:
        return None
    return {
        "llm_base_url": url,
        "llm_model": model,
        "max_context": context,
        "health_check_url": health,
        "enabled": True,
    }


def settings_need_migration(data: dict | None) -> bool:
    data = data or {}
    if "auto_providers" in data:
        return False
    return _legacy_provider(data) is not None or "llm_base_url" in data or "llm_model" in data or "max_context" in data


def providers_from_settings(data: dict | None) -> list[dict]:
    """Ordered providers. Legacy top-level LLM fields become a one-item list."""
    data = data or {}
    raw = data.get("auto_providers")
    if isinstance(raw, list):
        out = []
        for item in raw:
            if isinstance(item, dict):
                out.append(public_provider(item))
        return out
    legacy = _legacy_provider(data)
    return [legacy] if legacy else []


def configured_providers(data: dict | None) -> list[dict]:
    return [p for p in providers_from_settings(data) if provider_routable(p)]


def first_configured_provider(data: dict | None) -> dict | None:
    found = configured_providers(data)
    return found[0] if found else None


def auto_llm_ready(data: dict | None) -> bool:
    return first_configured_provider(data) is not None


def public_auto_settings(data: dict | None) -> dict:
    data = data or {}
    providers = providers_from_settings(data)
    primary = first_configured_provider(data)
    if primary is None:
        complete = [p for p in providers if provider_complete(p)]
        primary = empty_provider() if complete else (providers[0] if providers else empty_provider())
    return {
        "auto_llm_mode": auto_llm_mode(data),
        "auto_providers": providers,
        "llm_base_url": primary.get("llm_base_url") or "",
        "llm_model": primary.get("llm_model") or "",
        "max_context": primary.get("max_context"),
    }


def migrate_settings(data: dict | None) -> tuple[dict, bool]:
    """Return settings with auto_providers filled in. Second value is True if changed."""
    data = dict(data or {})
    changed = False
    if "auto_providers" not in data:
        data["auto_providers"] = providers_from_settings(data)
        changed = True
    elif not isinstance(data.get("auto_providers"), list):
        data["auto_providers"] = providers_from_settings({"auto_providers": []})
        changed = True
    else:
        normalized = [public_provider(item) for item in data["auto_providers"] if isinstance(item, dict)]
        if normalized != data["auto_providers"]:
            data["auto_providers"] = normalized
            changed = True
    mode = auto_llm_mode(data)
    if data.get("auto_llm_mode") != mode:
        data["auto_llm_mode"] = mode
        changed = True
    primary = first_configured_provider(data)
    if primary:
        if data.get("llm_base_url") != primary["llm_base_url"]:
            data["llm_base_url"] = primary["llm_base_url"]
            changed = True
        if data.get("llm_model") != primary["llm_model"]:
            data["llm_model"] = primary["llm_model"]
            changed = True
        if primary.get("max_context"):
            if data.get("max_context") != primary["max_context"]:
                data["max_context"] = primary["max_context"]
                changed = True
        elif "max_context" in data:
            data.pop("max_context", None)
            changed = True
    else:
        for key in ("llm_base_url", "llm_model", "max_context"):
            if key in data:
                data.pop(key, None)
                changed = True
    return data, changed


def parse_providers_payload(raw, *, parse_context) -> list[dict]:
    if not isinstance(raw, list):
        raise ValueError("auto_providers must be a list")
    return [normalize_provider(item, parse_context=parse_context) for item in raw]


def apply_legacy_llm_fields(data: dict, body: dict, *, parse_context) -> None:
    """Update the first provider from legacy top-level LLM fields.

    A blank endpoint or model is left as it is. A blank context window clears
    the limit. Used by POST /api/settings and the CLI flags.
    """
    providers = providers_from_settings(data)
    if not providers:
        providers = [empty_provider()]
    first = dict(providers[0])
    if "llm_base_url" in body:
        url = fix_url(body.get("llm_base_url") or "")
        if url:
            first["llm_base_url"] = url
    if "llm_model" in body:
        model = _text(body.get("llm_model"))
        if model:
            first["llm_model"] = model
    if "max_context" in body:
        first["max_context"] = parse_context(body.get("max_context"))
    providers[0] = first
    data["auto_providers"] = providers


def _json_body(response):
    try:
        return response.json()
    except Exception:
        return None


def interpret_health_response(status_code: int, payload) -> dict:
    """Map an HTTP health response to a compact state.

    HTTP 2xx is healthy unless JSON explicitly says otherwise: warming is
    True, or status is a string outside ok/healthy/ready/up.
    """
    if not (200 <= int(status_code) < 300):
        return {
            "healthy": False,
            "state": "unhealthy",
            "detail": f"HTTP {status_code}",
        }
    if isinstance(payload, dict):
        if payload.get("warming") is True:
            return {
                "healthy": False,
                "state": "warming",
                "detail": "warming",
            }
        status = payload.get("status")
        if isinstance(status, str) and status.strip().lower() not in HEALTHY_STATUSES:
            return {
                "healthy": False,
                "state": "unhealthy",
                "detail": status.strip() or "unhealthy",
            }
    return {
        "healthy": True,
        "state": "healthy",
        "detail": "ok",
    }


def check_provider_health(provider: dict | None, *, timeout: float = HEALTH_TIMEOUT) -> dict:
    """Health of one provider. Empty health URL is unverified but still usable."""
    provider = public_provider(provider or {})
    base = {
        "llm_base_url": provider["llm_base_url"],
        "llm_model": provider["llm_model"],
        "max_context": provider["max_context"],
        "health_check_url": provider["health_check_url"],
        "enabled": provider_enabled(provider),
    }
    if not provider_enabled(provider):
        return {**base, "healthy": False, "state": "disabled", "detail": "disabled"}
    if not provider_complete(provider):
        return {**base, "healthy": False, "state": "unchecked", "detail": "incomplete"}
    url = provider["health_check_url"]
    if not url:
        return {**base, "healthy": True, "state": "unverified", "detail": "no health check URL"}
    try:
        response = requests.get(url, timeout=timeout)
    except requests.Timeout:
        return {**base, "healthy": False, "state": "unhealthy", "detail": "timeout"}
    except requests.RequestException as exc:
        return {**base, "healthy": False, "state": "unhealthy", "detail": str(exc) or "connection error"}
    except Exception as exc:
        return {**base, "healthy": False, "state": "unhealthy", "detail": str(exc) or "connection error"}
    result = interpret_health_response(response.status_code, _json_body(response))
    return {**base, **result}


def check_providers_health(data: dict | None, *, timeout: float = HEALTH_TIMEOUT) -> list[dict]:
    rows = []
    for index, provider in enumerate(providers_from_settings(data)):
        row = check_provider_health(provider, timeout=timeout)
        row["index"] = index
        rows.append(row)
    return rows


def resolve_first_healthy(data: dict | None, *, timeout: float = HEALTH_TIMEOUT) -> dict | None:
    """First complete provider that passes its health check, in list order."""
    for provider in configured_providers(data):
        health = check_provider_health(provider, timeout=timeout)
        if health.get("healthy"):
            return {
                "llm_base_url": provider["llm_base_url"],
                "llm_model": provider["llm_model"],
                "max_context": provider["max_context"],
            }
    return None


def resolve_auto_llm(data: dict | None, *, timeout: float = HEALTH_TIMEOUT) -> dict | None:
    """Pick a provider for an Auto call. Unknown modes fall back to first_healthy."""
    mode = auto_llm_mode(data)
    if mode == "first_healthy":
        return resolve_first_healthy(data, timeout=timeout)
    return resolve_first_healthy(data, timeout=timeout)


def effective_auto_llm(data: dict | None) -> dict:
    """Configured Auto LLM without a live health check, for snapshots and llm_ready."""
    primary = first_configured_provider(data)
    providers = configured_providers(data)
    if primary is None:
        listed = providers_from_settings(data)
        partial = listed[0] if listed else empty_provider()
        return {
            "llm_base_url": partial.get("llm_base_url") or "",
            "llm_model": partial.get("llm_model") or "",
            "max_context": partial.get("max_context"),
            "auto_llm_mode": auto_llm_mode(data),
            "provider_count": 0,
        }
    return {
        "llm_base_url": primary["llm_base_url"],
        "llm_model": primary["llm_model"],
        "max_context": primary["max_context"],
        "auto_llm_mode": auto_llm_mode(data),
        "provider_count": len(providers),
    }
