"""The projects of this machine: the folders the daemon looks after.

    useml daemon add [folder]      # default: the project of the current folder
    useml daemon remove <folder>
    useml daemon ls

Kept in `<home>/daemon/projects.json`. A project is a folder; its experiences are where
its own settings put them (`[tool.useml.exp] root`, default `experiences/`). A project
is also added the first time one of its experiences runs (`[daemon] auto_add = false`
in the machine config turns that off).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .._log import logger, read_json
from ..errors import UsageError

log = logger("daemon")


def _file() -> Path:
    from .. import paths

    return paths.directory("daemon") / "projects.json"


def _load() -> list[dict]:
    found = read_json(_file(), {}, meaning="no project is registered until it is fixed or removed")
    entries = found.get("projects") if isinstance(found, dict) else None
    return [e for e in entries or [] if isinstance(e, dict) and isinstance(e.get("folder"), str)]


def _save(entries: list[dict]) -> None:
    path = _file()
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps({"projects": entries}, indent=1))
    os.replace(temporary, path)


def project_folder(start=None) -> Path:
    """The project above `start` (its useml.toml / pyproject.toml with [tool.useml]), else
    `start` itself."""
    from .._project import settings

    start = Path(start or Path.cwd()).expanduser().resolve()
    folder, _ = settings(start)
    return folder or start


def experiences_of(folder: Path) -> Path:
    """Where the experiences of the project in `folder` are written."""
    from .._project import section

    found, exp = section("exp", folder)
    if found is not None and exp is not None:
        return found / exp.get("root", "experiences")
    return Path(folder) / "experiences"


def add(folder=None) -> dict:
    """Register a project folder (idempotent). Returns its entry."""
    folder = project_folder(folder)
    if not folder.is_dir():
        raise UsageError(f"{folder} is not a folder")
    entries = _load()
    for entry in entries:
        if entry["folder"] == str(folder):
            return {**entry, "already": True}
    entry = {"folder": str(folder), "added": time.time()}
    _save([*entries, entry])
    log.info("project added: %s", folder)
    return entry


def remove(folder) -> bool:
    """Forget a project folder (its files are not touched). False if it was not known."""
    wanted = str(Path(folder).expanduser().resolve())
    entries = _load()
    kept = [e for e in entries if e["folder"] != wanted and e["folder"] != str(folder)]
    if len(kept) == len(entries):
        return False
    _save(kept)
    return True


def listing() -> list[dict]:
    """[{folder, name, experiences, exists}] of the registered projects."""
    from .. import projects

    out = []
    for entry in _load():
        folder = Path(entry["folder"])
        exists = folder.is_dir()
        name = folder.name
        if exists:
            try:
                declared = projects.declared(folder)
            except (OSError, ValueError) as error:
                log.warning("%s: its declaration cannot be read (%s)", folder, error)
                declared = None
            if declared and declared.get("name"):
                name = declared["name"]
        out.append({"folder": str(folder), "name": name, "exists": exists,
                    "experiences": str(experiences_of(folder)), "added": entry.get("added")})
    return out


def experience_roots() -> list[Path]:
    """The experiences folders of the registered projects that exist."""
    return [Path(p["experiences"]) for p in listing() if p["exists"]]


def auto_add(folder) -> None:
    """Called when an experience starts in `folder`: register its project, unless
    `[daemon] auto_add = false`. Never fails a run."""
    from .. import paths

    try:
        if not (paths.config().get("daemon") or {}).get("auto_add", True):
            return
        from .._project import settings

        target, _ = settings(folder)              # a useml project only, not any folder
        if target is not None and str(target) not in {e["folder"] for e in _load()}:
            add(target)
    except (OSError, ValueError) as error:
        log.debug("auto_add %s: %s", folder, error)
