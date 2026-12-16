"""Where a value read from the store comes from, while an experience's step runs.

A step that writes to the store signs its entries: `meta["_by"] = {experience, step,
commit, at}`. A step that READS an entry it did not compute notes it: the step's
`done.json` gets `"cached": [{space, digest, created, version, by}]`, kept in the run's
record. So a number of a table read from the cache still says "computed on <date>, by
<experience>/<step>, commit <sha>". Outside a step nothing is noted and nothing is signed.

One step runs at a time in a run process (`exp._runtime.execute`): a module-level slot is
enough; reads from other threads of that step count too.
"""
from __future__ import annotations

import json
import threading
import time

MAX_NOTED = 200            # entries noted per step (a loop over a dataset reads thousands)

_lock = threading.Lock()
_step: dict | None = None


def begin(experience: str, step: str, commit: str | None = None) -> None:
    """A step starts: what it writes is signed, what it reads is noted."""
    global _step
    with _lock:
        _step = {"experience": experience, "step": step, "commit": commit, "seen": {},
                 "more": 0}


def end() -> list[dict]:
    """The step ended: the entries it read and did not write itself (at most MAX_NOTED)."""
    global _step
    with _lock:
        current, _step = _step, None
    if not current:
        return []
    return list(current["seen"].values())


def signature() -> dict | None:
    """`meta["_by"]` of an entry written now; None outside a step."""
    current = _step
    if not current:
        return None
    return {"experience": current["experience"], "step": current["step"],
            "commit": current["commit"], "at": round(time.time(), 1)}


def active() -> bool:
    return _step is not None


def note(space: str, digest: str, created, version, meta_json) -> None:
    """A read of an entry during a step (a hit): kept unless the step wrote it itself."""
    current = _step
    if not current:
        return
    try:
        by = (json.loads(meta_json) or {}).get("_by") if meta_json else None
    except ValueError:
        by = None
    if by and by.get("experience") == current["experience"] and by.get("step") == current["step"]:
        return                                   # its own value, written earlier in the step
    with _lock:
        if _step is not current or (space, digest) in current["seen"]:
            return
        if len(current["seen"]) >= MAX_NOTED:
            current["more"] += 1
            return
        current["seen"][(space, digest)] = {
            "space": space, "digest": digest[:16], "created": created, "version": version,
            **({"by": {k: by.get(k) for k in ("experience", "step", "commit", "at")}}
               if isinstance(by, dict) else {})}
