"""The useml skill for AI coding assistants: `useml skill install [--user]`.

useml ships a SKILL.md (in its docs folder) that tells an assistant how to work with useml:
which guide to read, which commands exist. Claude Code (and the assistants that read the
same layout) load skills from two places:

    <project>/.claude/skills/useml/SKILL.md     this project only (can be committed)
    ~/.claude/skills/useml/SKILL.md             every project of this user (--user)

The copy is written with a marker line that names the useml version. `useml check` says
when a copy differs from the SKILL.md of the useml installed, and how to refresh it.
"""
from __future__ import annotations

import re
from pathlib import Path

MARKER = "<!-- written by `useml skill install` (useml {version}); run it again after an upgrade -->"
_MARKER_RE = re.compile(r"^<!-- written by `useml skill install` \(useml [^)]*\);.*-->\n?", re.M)


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("useml")
    except PackageNotFoundError:                                 # a source checkout
        return "unknown"


def source() -> str:
    """The SKILL.md shipped with this useml."""
    return (Path(__file__).resolve().parent / "docs" / "SKILL.md").read_text()


def _with_marker(text: str) -> str:
    # The marker goes right after the front matter, which must stay first in the file.
    marker = MARKER.format(version=_version()) + "\n"
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            cut = end + len("\n---\n")
            return text[:cut] + marker + text[cut:]
    return marker + text


def _body(text: str) -> str:
    return _MARKER_RE.sub("", text)


def project_folder(start=None) -> Path:
    """The project: the nearest folder with useml settings, else the git repository, else
    the current folder."""
    from ._project import settings

    start = Path(start or Path.cwd()).resolve()
    folder, _ = settings(start)
    if folder is not None:
        return folder
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return start


def target(*, user: bool = False, start=None) -> Path:
    base = Path.home() if user else project_folder(start)
    return base / ".claude" / "skills" / "useml" / "SKILL.md"


def state(path: Path) -> str:
    """"missing", "current" (same text as this useml's SKILL.md) or "outdated"."""
    if not path.is_file():
        return "missing"
    try:
        return "current" if _body(path.read_text()) == source() else "outdated"
    except OSError:
        return "outdated"


def install(*, user: bool = False, start=None) -> tuple[Path, str]:
    """Write the skill; returns (path, "installed" | "updated" | "unchanged")."""
    path = target(user=user, start=start)
    before = state(path)
    if before == "current":
        return path, "unchanged"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_with_marker(source()))
    return path, "installed" if before == "missing" else "updated"


def copies(start=None) -> list[dict]:
    """The copies that exist: [{"scope": "project"|"user", "path", "state"}]."""
    out = []
    for scope, user in (("project", False), ("user", True)):
        path = target(user=user, start=start)
        found = state(path)
        if found != "missing":
            out.append({"scope": scope, "path": path, "state": found})
    return out
