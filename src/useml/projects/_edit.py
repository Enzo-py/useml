"""Changing the declaration without opening the file."""
from __future__ import annotations

from pathlib import Path
from ..errors import ProjectError

from ._common import PHASE_KEYS
from ._declaration import _check_name, _require, declared, project_file


def set_field(field: str, value, start=None) -> Path:
    """`name`, `description` or `focus` of the project (None removes it)."""
    from .._settings import edit_file

    if field not in ("name", "description", "focus"):
        raise ProjectError(f"unknown field {field!r}")
    path, prefix = project_file(start)
    if field == "focus" and value is not None:
        project = _require(start)
        if value not in project["methods"]:
            raise ProjectError(f"no method {value!r}; known: {sorted(project['methods'])}. "
                               f"Add it first: useml project method add {value}")
    return edit_file(path, f"{prefix}project", field, value, remove=value is None)


def add_method(name: str, *, description: str = "", status: str = "",
               experiences: list | None = None, result: str | None = None,
               start=None) -> Path:
    from .._settings import edit_file

    _check_name(name, "method")
    path, prefix = project_file(start)
    project = declared(start)
    if project and name in project["methods"]:
        raise ProjectError(f"method {name!r} exists: useml project method set {name} …")
    table = f"{prefix}project.methods.{name}"
    edit_file(path, table, "description", description)
    if status:
        edit_file(path, table, "status", status)
    if experiences:
        edit_file(path, table, "experiences", list(experiences))
    if result:
        edit_file(path, table, "result", result)
    return path


def set_method(name: str, *, description: str | None = None, status: str | None = None,
               experiences: list | None = None, result: str | None = None,
               start=None) -> Path:
    """Change what is given; an empty status or list removes the key."""
    from .._settings import edit_file

    project = _require(start)
    if name not in project["methods"]:
        raise ProjectError(f"no method {name!r}: useml project method add {name}")
    path, prefix = project_file(start)
    table = f"{prefix}project.methods.{name}"
    if description is not None:
        edit_file(path, table, "description", description)
    if status is not None:
        edit_file(path, table, "status", status or None, remove=not status)
    if experiences is not None:
        edit_file(path, table, "experiences", list(experiences) or None, remove=not experiences)
    if result is not None:
        edit_file(path, table, "result", result or None, remove=not result)
    return path


def remove_method(name: str, start=None) -> Path:
    """Remove the method's table (its runs stay; they become unassigned). Clears the focus
    if it pointed at it."""
    from .._settings import remove_table

    project = _require(start)
    path, prefix = project_file(start)
    if not remove_table(path, f"{prefix}project.methods.{name}"):
        raise ProjectError(f"no table [{prefix}project.methods.{name}] in {path.name}")
    if project.get("focus") == name:
        set_field("focus", None, start)
    return path


def set_phase(phase: str, globs: list, start=None) -> Path:
    """`[project.phases] <phase> = [globs]`: steps (by name or `module:function`) put in a
    phase, whatever their names say. An empty list removes the line."""
    from .._settings import edit_file

    if phase not in PHASE_KEYS:
        raise ProjectError(f"unknown phase {phase!r}; phases: {', '.join(PHASE_KEYS)}")
    path, prefix = project_file(start)
    return edit_file(path, f"{prefix}project.phases", phase, list(globs) or None, remove=not globs)


def set_datasets(add=(), remove=(), start=None) -> Path:
    from .._settings import edit_file

    project = declared(start) or {"datasets": []}
    current = list(project["datasets"])
    updated = [d for d in current if d not in set(remove)]
    for name in add:
        if name not in updated:
            updated.append(_check_name(name, "dataset"))
    path, prefix = project_file(start)
    return edit_file(path, f"{prefix}project", "datasets", updated or None, remove=not updated)
