"""The cards of a project's datasets, read from their drivers, for the dashboard.

The agent that reports to the dashboard often runs in its own environment (`uv tool`),
where the project's drivers cannot be imported. So the cards are written by the
project's OWN environment into `<project>/.useml/cards.json`:

    useml project cards              # now, by hand
    (and at the end of each experience run, when the file is older than MAX_AGE)

and the agent reads that file. The file records the Python that wrote it (and each
experience records its own): the agent runs `<that python> -m useml.datasets._cards
<project folder>` itself, in the background, when the file is older than MAX_AGE. For each dataset of the project (declared in
`[project] datasets`, or registered by its driver packages):

    {"made": <time>, "cards": {"captions": {
        "card": {"title", "description", "fields", "kind", "use", "size", "url",
                 "license", "citation", "source": "driver"},
        "examples": [{"hash": "3f9a…", "preview": {"fields": [...]}}, ...]}}}

The text of a card goes to the dashboard with the project (group "projects"); the
examples are data of the dataset: they leave the machine with the group "examples" (on
by default; `useml monitor examples off` keeps them here), each once.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from .._log import logger

log = logger("datasets.cards")

FILE = Path(".useml") / "cards.json"
MAX_AGE = 3600              # seconds: an experience refreshes an older file
MAX_EXAMPLES = 3


def example_hash(preview: dict) -> str:
    return hashlib.sha256(json.dumps(preview, sort_keys=True).encode()).hexdigest()[:12]


def _card_text(card) -> dict:
    out = {"title": card.title, "description": card.summary, "kind": card.kind, "use": card.use,
           "size": card.size, "url": card.url, "license": card.license, "citation": card.citation,
           "fields": {str(k): str(v) for k, v in (card.fields or {}).items()}}
    return {k: v for k, v in out.items() if v} | {"source": "driver"}


def collect(start=None) -> dict:
    """{dataset: {"card", "examples"}} for the project's datasets that have a driver."""
    from ..projects import declared
    from ._driver import _REGISTRY, discover, driver
    from ._preview import preview

    project = declared(start)
    if project is None:
        return {}
    folder = Path(project["folder"])
    try:
        discover(folder)
    except Exception as error:                                  # noqa: BLE001 - a broken package
        log.debug("collect: %s: %s", type(error).__name__, error)
        return {"_error": {"error": f"driver packages: {type(error).__name__}: {error}"[:300]}}
    names = list(dict.fromkeys([*project.get("datasets", []), *_REGISTRY]))
    out = {}
    for name in names:
        if name not in _REGISTRY:
            continue
        try:
            card = driver(name, start=folder).full_card()
        except Exception as error:                              # noqa: BLE001 - one driver
            out[name] = {"error": f"{type(error).__name__}: {error}"[:300]}
            continue
        examples = []
        for record in list(card.examples)[:MAX_EXAMPLES]:
            shown = preview(record, card.fields)
            examples.append({"hash": example_hash(shown), "preview": shown})
        out[name] = {"card": _card_text(card), "examples": examples}
    return out


def write(start=None) -> Path | None:
    from ..projects import declared

    project = declared(start)
    if project is None:
        return None
    path = Path(project["folder"]) / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps({"made": time.time(), "python": sys.executable,
                                     "cards": collect(start)}))
    os.replace(temporary, path)
    return path


def refresh(start=None) -> None:
    """Write the file if it is missing or older than MAX_AGE; never fails."""
    try:
        from ..projects import declared

        project = declared(start)
        if project is None:
            return
        path = Path(project["folder"]) / FILE
        if path.exists() and time.time() - path.stat().st_mtime < MAX_AGE:
            return
        write(start)
    except Exception as error:                                           # noqa: BLE001 - best effort
        log.debug("refresh: %s: %s", type(error).__name__, error)


_read_cache: dict = {}


def python_of(folder) -> str | None:
    """The Python that last wrote the cards of this project folder (None if none)."""
    try:
        value = json.loads((Path(folder) / FILE).read_text()).get("python")
    except (OSError, ValueError, AttributeError):
        return None
    return value if isinstance(value, str) else None


def age(folder) -> float | None:
    """Seconds since the cards file was written (None: there is none)."""
    try:
        return time.time() - (Path(folder) / FILE).stat().st_mtime
    except OSError:
        return None


def read(folder) -> dict:
    """The cards file of a project folder ({} when there is none), read again only when it
    changed."""
    path = Path(folder) / FILE
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return {}
    cached = _read_cache.get(str(path))
    if cached and cached[0] == stamp:
        return cached[1]
    try:
        value = json.loads(path.read_text()).get("cards") or {}
    except (OSError, ValueError, AttributeError):
        value = {}
    _read_cache[str(path)] = (stamp, value)
    return value


def main(argv=None) -> int:
    """`python -m useml.datasets._cards <project folder>`: write its cards (for the agent)."""
    argv = sys.argv[1:] if argv is None else argv
    folder = Path(argv[0]) if argv else Path.cwd()
    path = write(folder)
    print(f"cards: {path}" if path else f"no [project] in {folder}")
    return 0 if path else 1


if __name__ == "__main__":
    sys.exit(main())
