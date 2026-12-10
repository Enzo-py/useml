"""useml daemon — one useml per machine, in the background.

    useml daemon add [folder]     register a project (default: the current one)
    useml daemon ls | remove <folder>
    useml daemon start | stop | restart | status | logs
    useml daemon install          start it with the machine (systemd --user / launchd)
    useml daemon uninstall

The daemon is ONE process with ONE thread that opens no port. Today it runs the monitor
agent for every registered project (the dashboard sees all the experiences of the
machine, wherever they were launched from); it is where the jobs that belong to the
machine, not to a notebook, will go.

A project is registered the first time one of its experiences runs, or by hand with
`useml daemon add`. See `useml docs daemon`.
"""
from __future__ import annotations

from ._boot import install, installed, uninstall
from ._process import pid, start, status, stop
from ._registry import add, experience_roots, listing, remove


def restart() -> dict:
    stop()
    return start()


__all__ = ["add", "remove", "listing", "experience_roots", "start", "stop", "restart",
           "status", "pid", "install", "uninstall", "installed"]
