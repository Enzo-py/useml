"""The daemon's duties: the upkeep of the machine, between two exchanges with the dashboard.

Each duty runs at its own pace, in the daemon's one thread, and never stops the daemon (an
error is logged and the duty tries again at its next turn):

    runs     every minute    a run that died without a word (the machine rebooted, its
                             supervisor was killed too) is marked `died` and announced with
                             the machine's `[exp] notify` command, once
    store    every hour      the cache store beyond its budget (`[store] max_size`) is
                             collected down to it, cheapest to recompute first; pinned
                             entries and precious spaces are never touched

The cards of the projects' datasets are kept fresh by the monitor agent (they are only
read by the dashboard). Each duty can be turned off: `[daemon] watch_runs = false`,
`[daemon] store_gc = false`.
"""
from __future__ import annotations

import platform
import time
from pathlib import Path

from .._log import logger

log = logger("daemon.duties")

RUNS_EVERY = 60.0
STORE_EVERY = 3600.0


def _setting(name: str, default=True):
    from .. import paths

    return (paths.config().get("daemon") or {}).get(name, default)


def _state_files(roots: list[Path]):
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("state.json"):
            if "steps" not in path.relative_to(root).parts:
                yield path


def watch_runs(roots: list[Path] | None = None) -> str:
    """Mark and announce the runs of this machine that died without a word."""
    from ..exp._launch import live_status
    from ..exp._runtime import DIED, RUNNING, read_state, write_state
    from ..exp._supervise import _notify

    if roots is None:
        from ._registry import experience_roots

        roots = experience_roots()
    here, found = platform.node(), []
    for path in _state_files(roots):
        folder = path.parent
        state = read_state(folder)
        if state.get("status") != RUNNING or state.get("host") not in (None, here):
            continue
        if live_status(folder, state) != DIED:
            continue
        last = state.get("supervisor_heartbeat") or state.get("updated")
        message = ("the run and its supervisor are gone without a word (the machine "
                   "restarted, or both were killed); noticed by the useml daemon"
                   + (f"; last sign of life {time.strftime('%Y-%m-%d %H:%M', time.localtime(last))}"
                      if last else ""))
        write_state(folder, status=DIED, finished=time.time(), error=message,
                    died_noticed=time.time())
        name = state.get("name") or folder.name
        log.warning("%s died: %s", name, message)
        _notify(folder, DIED, message)
        found.append(name)
    return f"{len(found)} died: {', '.join(found)}" if found else "no run died"


def collect_store() -> str:
    """The store collected down to its budget, if it has one and exceeds it."""
    from .. import store as stores
    from ..store import budget, collect_garbage, garbage_plan, human

    limit = budget()
    if limit is None:
        return "no budget ([store] max_size)"
    root = stores.default_root()
    if not (root / "index.sqlite").exists():
        return "no store"
    store = stores.open(root, strict=False)
    total = store.total_bytes()
    if total <= limit:
        return f"{human(total)} of {human(limit)}"
    plan = garbage_plan(store, max_bytes=limit)
    freed = collect_garbage(store, plan)
    log.info("store over its budget (%s > %s): %d entries removed, %s freed", human(total),
             human(limit), len(plan), human(freed))
    return f"{len(plan)} entries removed, {human(freed)} freed"


class Duties:
    """When each duty last ran, what it said, and running those whose time has come."""

    def __init__(self) -> None:
        self.table = [("runs", "watch_runs", RUNS_EVERY, watch_runs),
                      ("store", "store_gc", STORE_EVERY, collect_store)]
        self.last: dict = {}           # name -> {"at", "result" | "error"}

    def due(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        for name, setting, every, duty in self.table:
            if not _setting(setting):
                self.last[name] = {"at": now, "result": "off"}
                continue
            done = self.last.get(name)
            if done and done.get("result") != "off" and now - done["at"] < every:
                continue                         # (a duty runs at once when the daemon starts)
            try:
                self.last[name] = {"at": now, "result": duty()}
            except Exception as error:                              # noqa: BLE001 - never stops the daemon
                log.warning("the %s duty failed: %s: %s", name, type(error).__name__, error)
                self.last[name] = {"at": now, "error": f"{type(error).__name__}: {error}"[:300]}

    def summary(self) -> dict:
        return dict(self.last)
