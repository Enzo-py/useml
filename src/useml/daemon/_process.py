"""Running the daemon: one process per machine, in tmux, detached, or under the service
manager of the system when `useml daemon install` registered it.

    <home>/daemon/useml.pid      its pid while it runs
    <home>/daemon/status.json    what it does (written by it, read by `useml daemon status`)
    <home>/logs/daemon.log       what it says
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .._log import logger, read_json

log = logger("daemon")

TMUX_SESSION = "useml"
ENTRY = "import sys; from useml.daemon._loop import main; sys.exit(main())"


def pid_file() -> Path:
    from .. import paths

    return paths.directory("daemon") / "useml.pid"


def status_file() -> Path:
    from .. import paths

    return paths.directory("daemon") / "status.json"


def log_file() -> Path:
    from .. import paths

    return paths.directory("logs") / "daemon.log"


def pid() -> int | None:
    """The pid of the running daemon, or None."""
    from ..exp._launch import alive

    try:
        found = int(pid_file().read_text().strip())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        log.warning("%s is unreadable (%s): the daemon is taken as stopped", pid_file(), error)
        return None
    return found if alive(found) else None


def command() -> list[str]:
    return [sys.executable, "-c", ENTRY]


def start() -> dict:
    """Start the daemon (once per machine): through the system's service manager when it
    is installed there, else in tmux (session `useml`), else detached."""
    from . import _boot
    from ..exp._launch import tmux_available

    running = pid()
    if running:
        return {"already": True, "pid": running}
    _stop_agent_of_useml2()
    if _boot.installed():
        _boot.start()
        return {"backend": _boot.manager(), "pid": _wait_for_pid(10.0)}
    if tmux_available():
        subprocess.run(["tmux", "kill-session", "-t", f"={TMUX_SESSION}"], capture_output=True)
        result = subprocess.run(["tmux", "new-session", "-d", "-s", TMUX_SESSION, "-c",
                                 os.getcwd(), " ".join(shlex.quote(p) for p in command())],
                                capture_output=True, text=True)
        if result.returncode == 0:
            return {"backend": "tmux", "session": TMUX_SESSION, "pid": _wait_for_pid(5.0)}
        log.warning("tmux could not start the daemon (%s): starting it detached",
                    result.stderr.strip()[:200])
    process = subprocess.Popen(command(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, start_new_session=True, cwd=os.getcwd())
    import threading

    threading.Thread(target=process.wait, daemon=True).start()        # reap it if it dies
    deadline = time.time() + 10
    while time.time() < deadline and not pid() and process.poll() is None:
        time.sleep(0.1)
    return {"backend": "detached", "pid": process.pid}


def _stop_agent_of_useml2() -> None:
    """A monitor agent started by useml 2 would report this machine twice."""
    from .. import paths
    from ..exp._launch import alive

    old = paths.directory("monitor") / "agent.pid"
    try:
        found = int(old.read_text().strip())
    except (OSError, ValueError):
        return
    if alive(found):
        log.warning("stopping the monitor agent of useml 2 (pid %s): the daemon replaces it", found)
        os.kill(found, signal.SIGTERM)
    if shutil.which("tmux"):
        subprocess.run(["tmux", "kill-session", "-t", "=useml-monitor"], capture_output=True)


def _wait_for_pid(seconds: float) -> int | None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        found = pid()
        if found:
            return found
        time.sleep(0.1)
    return None


def stop(timeout: float = 15.0) -> bool:
    """Stop the daemon and wait until it is gone (so that `start` right after works)."""
    from . import _boot

    running = pid()
    if not running:
        return False
    if _boot.installed():
        _boot.stop()                        # else the service manager would start it again
    else:
        os.kill(running, signal.SIGTERM)
    deadline = time.time() + timeout
    while pid() and time.time() < deadline:
        time.sleep(0.2)
    if pid():
        os.kill(running, signal.SIGKILL)
        time.sleep(0.2)
    return True


def write_status(fields: dict) -> None:
    path = status_file()
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(fields, default=str))
    os.replace(temporary, path)


def status() -> dict:
    """What the daemon says it does, and whether it runs."""
    from . import _boot, _registry

    running = pid()
    said = read_json(status_file(), {}) if running else {}
    return {"running": bool(running), "pid": running, **(said if isinstance(said, dict) else {}),
            "service": _boot.manager() if _boot.installed() else None,
            "projects": _registry.listing(), "log": str(log_file())}
