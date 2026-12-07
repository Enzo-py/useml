"""DIFFERENTIAL PUSHES: the agent sends what changed since the dashboard's copy, not the
whole snapshot.

The agent keeps a MIRROR: exactly what the dashboard holds for its machine, in the keyed
form below. Each push is a patch from the mirror to the new snapshot; the dashboard
applies it if its copy is the one the patch was made from (same revision), else it
answers "resync" and the agent sends a whole snapshot. Both sides apply patches with the
same rules (`apply`), so the mirror never drifts.

KEYED FORM: `experiences` becomes a dict by name (a patch then touches one experience,
not a list position), their order travels in `experience_order`.

A PATCH is a list of operations on paths (lists of keys):

    ["set", path, value]     replace (or create) the value at path; [] = everything
    ["del", path]            remove the key at path
    ["add", path, items]     append items to the list at path (a log, a metric curve)

The dashboard's copy of this module lives in `space/app.py` (the Space never installs
useml); `tests/test_monitor_delta.py` checks both agree.
"""
from __future__ import annotations

import copy
import json

HEAVY = ("results", "figures", "configs")     # an experience's fields sent on full pushes only


def keyed(snapshot: dict) -> dict:
    """The snapshot in keyed form, JSON-normalised (what the dashboard will hold)."""
    out = json.loads(json.dumps(snapshot, default=str))
    experiences = out.pop("experiences", []) or []
    order, by_name = [], {}
    for experience in experiences:
        name = str(experience.get("name"))
        while name in by_name:                     # never seen, but never lose one
            name += "'"
        by_name[name] = experience
        order.append(name)
    out["experiences"] = by_name
    out["experience_order"] = order
    return out


def unkeyed(state: dict) -> dict:
    """Keyed form → the snapshot as the page reads it (experiences as a list, in order)."""
    out = {key: value for key, value in state.items() if key != "experience_order"}
    by_name = state.get("experiences") or {}
    order = [name for name in state.get("experience_order") or [] if name in by_name]
    order += [name for name in by_name if name not in order]
    out["experiences"] = [by_name[name] for name in order]
    return out


def lighten(state: dict) -> dict:
    """A keyed state without what only full pushes carry."""
    out = {key: value for key, value in state.items() if key != "setup"}
    out["experiences"] = {name: {k: v for k, v in experience.items() if k not in HEAVY}
                          for name, experience in (state.get("experiences") or {}).items()}
    return out


def diff(old, new, path: tuple = ()) -> list:
    """The patch that turns `old` into `new`."""
    if old == new:
        return []
    if isinstance(old, dict) and isinstance(new, dict):
        ops: list = [["del", [*path, key]] for key in old if key not in new]
        for key, value in new.items():
            if key not in old:
                ops.append(["set", [*path, key], value])
            else:
                ops.extend(diff(old[key], value, (*path, key)))
        return ops
    if isinstance(old, list) and isinstance(new, list) and old and len(new) > len(old) \
            and new[:len(old)] == old:
        return [["add", list(path), new[len(old):]]]
    return [["set", list(path), new]]


class PatchError(ValueError):
    """A patch that does not fit the state it is applied to."""


def apply(state, patch: list):
    """`state` with `patch` applied (a new object; `state` is left as it was)."""
    state = copy.deepcopy(state)
    for operation in patch:
        if not isinstance(operation, list) or len(operation) < 2 or not isinstance(operation[1], list):
            raise PatchError(f"not an operation: {operation!r:.80}")
        kind, path = operation[0], operation[1]
        if not path:                       # the whole value
            if kind == "set":
                state = copy.deepcopy(operation[2])
            elif kind == "add" and isinstance(state, list):
                state.extend(copy.deepcopy(operation[2]))
            else:
                raise PatchError(f"{kind} needs a path")
            continue
        parent = state
        for key in path[:-1]:
            if not isinstance(parent, dict) or key not in parent:
                raise PatchError(f"no {path!r:.80}")
            parent = parent[key]
        if not isinstance(parent, dict):
            raise PatchError(f"not a dict at {path[:-1]!r:.80}")
        last = path[-1]
        if kind == "set":
            parent[last] = copy.deepcopy(operation[2])
        elif kind == "del":
            parent.pop(last, None)
        elif kind == "add":
            if not isinstance(parent.get(last), list):
                raise PatchError(f"no list at {path!r:.80}")
            parent[last].extend(copy.deepcopy(operation[2]))
        else:
            raise PatchError(f"unknown operation {kind!r:.20}")
    return state
