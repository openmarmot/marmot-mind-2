"""Sidebar groups for organizing minds.

Groups live in data/settings.json as an ordered list of {id, name}.
Membership is a map of lowercase username to group id. A missing or
unknown group id means ungrouped. Deleting a group never deletes minds.
Existing minds with no assignment stay ungrouped, so there is no
migration step.
"""

from __future__ import annotations

import secrets

MAX_GROUP_NAME = 40
MAX_GROUPS = 40
GROUP_ID_PREFIX = "g_"


def parse_group_name(value) -> str:
    if not isinstance(value, str):
        raise ValueError("name must be text")
    name = " ".join(value.split())
    if not name:
        raise ValueError("name required")
    if len(name) > MAX_GROUP_NAME:
        raise ValueError(f"name must be at most {MAX_GROUP_NAME} characters")
    return name


def new_group_id() -> str:
    return GROUP_ID_PREFIX + secrets.token_hex(6)


def groups_from_settings(data: dict | None) -> list[dict]:
    raw = (data or {}).get("groups")
    if not isinstance(raw, list):
        return []
    out = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        gid = item.get("id")
        if not isinstance(gid, str):
            continue
        gid = gid.strip()
        if not gid or gid in seen_ids:
            continue
        try:
            name = parse_group_name(item.get("name"))
        except ValueError:
            continue
        key = name.lower()
        if key in seen_names:
            continue
        seen_ids.add(gid)
        seen_names.add(key)
        out.append({"id": gid, "name": name})
        if len(out) >= MAX_GROUPS:
            break
    return out


def mind_groups_from_settings(data: dict | None) -> dict[str, str]:
    raw = (data or {}).get("mind_groups")
    if not isinstance(raw, dict):
        return {}
    known = {group["id"] for group in groups_from_settings(data)}
    out: dict[str, str] = {}
    for name, gid in raw.items():
        if not isinstance(name, str) or not isinstance(gid, str):
            continue
        key = name.strip().lower()
        gid = gid.strip()
        if not key or gid not in known:
            continue
        out[key] = gid
    return out


def public_groups(data: dict | None) -> list[dict]:
    return groups_from_settings(data)


def group_id_for(data: dict | None, username: str) -> str | None:
    key = (username or "").strip().lower()
    if not key:
        return None
    return mind_groups_from_settings(data).get(key)


def _write_groups(data: dict, groups: list[dict], mind_groups: dict[str, str]) -> None:
    data["groups"] = [{"id": group["id"], "name": group["name"]} for group in groups]
    cleaned = {}
    known = {group["id"] for group in groups}
    for name, gid in mind_groups.items():
        key = (name or "").strip().lower()
        if key and gid in known:
            cleaned[key] = gid
    if cleaned:
        data["mind_groups"] = cleaned
    else:
        data.pop("mind_groups", None)
    if not groups:
        data.pop("groups", None)


def _name_taken(groups: list[dict], name: str, *, skip_id: str | None = None) -> bool:
    key = name.lower()
    for group in groups:
        if skip_id and group["id"] == skip_id:
            continue
        if group["name"].lower() == key:
            return True
    return False


def find_group(data: dict | None, group_id: str) -> dict | None:
    want = (group_id or "").strip()
    if not want:
        return None
    for group in groups_from_settings(data):
        if group["id"] == want:
            return group
    return None


def create_group(data: dict, name) -> dict:
    groups = groups_from_settings(data)
    parsed = parse_group_name(name)
    if len(groups) >= MAX_GROUPS:
        raise ValueError(f"at most {MAX_GROUPS} groups")
    if _name_taken(groups, parsed):
        raise FileExistsError("a group with that name already exists")
    group = {"id": new_group_id(), "name": parsed}
    groups.append(group)
    _write_groups(data, groups, mind_groups_from_settings(data))
    return group


def rename_group(data: dict, group_id: str, name) -> dict:
    groups = groups_from_settings(data)
    found = None
    for group in groups:
        if group["id"] == (group_id or "").strip():
            found = group
            break
    if found is None:
        raise FileNotFoundError("unknown group")
    parsed = parse_group_name(name)
    if _name_taken(groups, parsed, skip_id=found["id"]):
        raise FileExistsError("a group with that name already exists")
    found["name"] = parsed
    _write_groups(data, groups, mind_groups_from_settings(data))
    return found


def delete_group(data: dict, group_id: str) -> dict:
    groups = groups_from_settings(data)
    want = (group_id or "").strip()
    kept = [group for group in groups if group["id"] != want]
    if len(kept) == len(groups):
        raise FileNotFoundError("unknown group")
    mapping = {
        name: gid
        for name, gid in mind_groups_from_settings(data).items()
        if gid != want
    }
    _write_groups(data, kept, mapping)
    return {"id": want}


def reorder_groups(data: dict, ids) -> list[dict]:
    if not isinstance(ids, list):
        raise ValueError("ids must be a list of group ids")
    groups = groups_from_settings(data)
    by_id = {group["id"]: group for group in groups}
    ordered = []
    seen: set[str] = set()
    for item in ids:
        if not isinstance(item, str):
            raise ValueError("each id must be text")
        gid = item.strip()
        if gid not in by_id:
            raise ValueError("unknown group")
        if gid in seen:
            raise ValueError("duplicate group id")
        seen.add(gid)
        ordered.append(by_id[gid])
    if len(ordered) != len(groups):
        raise ValueError("ids must include every group")
    _write_groups(data, ordered, mind_groups_from_settings(data))
    return ordered


def assign_mind(data: dict, username: str, group_id) -> str | None:
    key = (username or "").strip().lower()
    if not key:
        raise ValueError("username required")
    mapping = mind_groups_from_settings(data)
    if group_id in (None, ""):
        mapping.pop(key, None)
        _write_groups(data, groups_from_settings(data), mapping)
        return None
    if not isinstance(group_id, str):
        raise ValueError("group_id must be text or null")
    gid = group_id.strip()
    if not gid:
        mapping.pop(key, None)
        _write_groups(data, groups_from_settings(data), mapping)
        return None
    if find_group(data, gid) is None:
        raise FileNotFoundError("unknown group")
    mapping[key] = gid
    _write_groups(data, groups_from_settings(data), mapping)
    return gid


def unassign_mind(data: dict, username: str) -> bool:
    key = (username or "").strip().lower()
    if not key:
        return False
    mapping = mind_groups_from_settings(data)
    if key not in mapping:
        return False
    mapping.pop(key, None)
    _write_groups(data, groups_from_settings(data), mapping)
    return True


def prune_mind_groups(data: dict, usernames: list[str]) -> bool:
    """Drop assignments for minds that no longer exist. True if settings changed."""
    known = {(name or "").strip().lower() for name in usernames if (name or "").strip()}
    before = mind_groups_from_settings(data)
    after = {name: gid for name, gid in before.items() if name in known}
    raw = data.get("mind_groups")
    dirty = after != before or (isinstance(raw, dict) and raw != after) or (
        not after and "mind_groups" in data
    )
    if not dirty:
        # Also rewrite if stored groups themselves were sanitized.
        stored = data.get("groups")
        clean = groups_from_settings(data)
        if stored != clean and not (stored in (None, []) and not clean):
            dirty = True
    if not dirty:
        return False
    _write_groups(data, groups_from_settings(data), after)
    return True
