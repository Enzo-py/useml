"""Project settings: `useml.toml` at the project root, or `[tool.useml]` in pyproject.toml.

    # useml.toml                         # pyproject.toml
    [config]                             [tool.useml.config]
    root = "configs"                     root = "configs"
    [exp]                                [tool.useml.exp]
    root = "experiences"                 root = "experiences"

The nearest folder above the current one holding either file is the project. Paths in it
are relative to that folder. A repository can hold several projects: a sub-folder with its
own useml.toml is a project of its own, and takes from the folders above it the tables it
does not declare (`[config]`, say).
"""
from __future__ import annotations

import sys
from pathlib import Path


def _toml(path: Path) -> dict:
    if sys.version_info >= (3, 11):
        import tomllib
    else:                                         # pragma: no cover
        import tomli as tomllib
    with open(path, "rb") as file:
        return tomllib.load(file)


def settings(start=None) -> tuple[Path | None, dict]:
    """(project folder, {"config": {...}, "exp": {...}}) — the nearest useml settings above
    `start`, or (None, {})."""
    start = Path(start or Path.cwd()).resolve()
    for folder in (start, *start.parents):
        own = folder / "useml.toml"
        if own.is_file():
            return folder, _toml(own)
        pyproject = folder / "pyproject.toml"
        if pyproject.is_file():
            found = _toml(pyproject).get("tool", {}).get("useml")
            if found is not None:
                return folder, found
    return None, {}


def section(name: str, start=None) -> tuple[Path | None, dict | None]:
    """(folder, table) of the nearest settings above `start` that hold `[name]`. A project
    inside another one (a sub-folder with its own useml.toml) uses what it declares, and
    its parent's tables for the rest (the parent's configs, say)."""
    folder, found = settings(start)
    while folder is not None:
        if name in found:
            return folder, found.get(name)
        if folder.parent == folder:
            break
        folder, found = settings(folder.parent)
    return None, None


def projects_under(root) -> list[Path]:
    """The folders under `root` that hold useml settings (several projects in one
    repository), nearest first; hidden folders, virtual environments and experiences are
    skipped."""
    root = Path(root).resolve()
    skip = {".git", ".venv", "venv", "node_modules", "__pycache__", "experiences", "site",
            "build", "dist"}
    out = []
    for path in sorted(root.rglob("*"), key=lambda p: (len(p.parts), p)):
        if path.name not in ("useml.toml", "pyproject.toml") or not path.is_file():
            continue
        parts = path.relative_to(root).parts[:-1]
        if any(part in skip or part.startswith(".") for part in parts):
            continue
        if path.name == "pyproject.toml" and "useml" not in _toml(path).get("tool", {}):
            continue
        if path.parent not in out:
            out.append(path.parent)
    return out


def outermost(start=None) -> Path | None:
    """The highest folder above `start` that holds useml settings: the repository's main
    project when there are several."""
    folder, _ = settings(start)
    top = folder
    while folder is not None and folder.parent != folder:
        folder, _ = settings(folder.parent)
        if folder is not None:
            top = folder
    return top
