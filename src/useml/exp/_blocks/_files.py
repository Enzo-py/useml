"""blocks.json: written per step, read back; the examples and sources it keeps."""
from __future__ import annotations

import json
from pathlib import Path
from ..._log import read_json

from ._common import FORMAT


# ── written per step, read back ───────────────────────────────────────────────

def write(found: dict, folder: Path) -> Path | None:
    """`blocks.json`: {"format", "blocks": {name: {class, code, settings, calls, inside, role,
    tools, repeat, example: {"input": hash, "output": hash}}}, "flow": [{from, to, label,
    inside, count}], "code": {hash: {class, module, line, lines, source}}, "examples": {hash:
    preview}}. Nothing is written for a step without blocks."""
    from .._architecture import MAX_SOURCE_BYTES

    if not found["blocks"]:
        return None
    kept, size = {}, 0
    for digest, source in found["code"].items():
        size += len(source["source"])
        if size > MAX_SOURCE_BYTES:
            break
        kept[digest] = source
    path = Path(folder) / "blocks.json"
    path.write_text(json.dumps({**found, "code": kept}, default=str))
    return path


def read(folder: Path) -> dict | None:
    """The `blocks.json` of a step folder, or None."""
    from .._architecture import MAX_SOURCE_BYTES

    path = Path(folder) / "blocks.json"
    if not path.exists() or path.stat().st_size > MAX_SOURCE_BYTES * 3:
        return None
    value = read_json(path, None, meaning="the blocks of this step are not shown")
    return value if isinstance(value, dict) and value.get("format") == FORMAT else None


_example_index: dict = {}     # path of a blocks.json -> (its mtime, the hashes of its examples)


def examples(folder: Path, skip: set | frozenset = frozenset()) -> dict:
    """{hash: preview} of the examples a step's blocks kept (empty if none). The file is read
    only when one of its hashes is not in `skip` (the ones already sent): the agent asks at
    every push."""
    path = Path(folder) / "blocks.json"
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return {}
    known = _example_index.get(str(path))
    if known and known[0] == stamp and known[1] <= set(skip):
        return {}
    found = read(folder)
    value = (found or {}).get("examples")
    value = dict(value) if isinstance(value, dict) else {}
    _example_index[str(path)] = (stamp, frozenset(value))
    return value


def sources(folder: Path) -> dict:
    """{hash: source} of a step's blocks (empty if none)."""
    found = read(folder)
    return dict((found or {}).get("code") or {})
