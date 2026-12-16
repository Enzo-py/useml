"""The daemon's loop: one thread, one process, nothing listening.

What it does, in turn:
- the monitor agent, when a dashboard is set up (`useml monitor deploy`): one held
  request to it at a time (see monitor/_agent: 50 s when nobody watches, 1.5 s when
  someone does), reporting the experiences of every registered project;
- without a dashboard: it waits, and checks the settings again every minute;
- between two exchanges: the upkeep of the machine (`_duties`: runs that died without a
  word, the store beyond its budget), each at its own pace;
- after each round: a status line in `<home>/daemon/status.json` (`useml daemon status`).

It reads the settings again at each round: `useml settings set monitor.…`,
`useml daemon add <folder>` apply without a restart.
"""
from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time

from .._log import logger
from ..errors import UsemlError
from . import _process
from ._duties import Duties

log = logger("daemon")

NO_DASHBOARD_WAIT = 60.0
STATUS_EVERY = 5.0


class Daemon:
    def __init__(self) -> None:
        self.running = True
        self.started = time.time()
        self.agent = None
        self._status_at = 0.0
        self.duties = Duties()
        self.note = None                       # why there is no agent

    def upkeep(self) -> None:
        """The duties whose time has come, then the status line."""
        self.duties.due()
        self.status()

    def status(self, *, force: bool = False, **fields) -> None:
        if not force and time.time() - self._status_at < STATUS_EVERY:
            return
        self._status_at = time.time()
        agent = self.agent
        out = {"pid": os.getpid(), "started": self.started, "updated": time.time(),
               "python": sys.executable, "duties": self.duties.summary()}
        if agent is not None:
            out.update(dashboard=agent.url, machine=agent.alias,
                       pace="live" if agent.watched else "idle",
                       last_push=agent.last_push or None, pushes=dict(agent.pushes),
                       roots=[str(r) for r in agent.roots()])
        elif self.note:
            out.update(dashboard=None, note=self.note)
        out.update(fields)
        try:
            _process.write_status(out)
        except OSError as error:
            log.warning("cannot write %s: %s", _process.status_file(), error)

    def run(self) -> None:
        if threading.current_thread() is threading.main_thread():
            def stop_now(*_):
                self.running = False
                if self.agent is not None:
                    self.agent.running = False
                raise SystemExit(0)
            signal.signal(signal.SIGTERM, stop_now)
        log.info("useml daemon started (pid %s)", os.getpid())
        try:
            while self.running:
                self._round()
        finally:
            self.status(force=True, stopped=time.time())
            log.info("useml daemon stopped")

    def _round(self) -> None:
        from ..monitor._agent import Agent

        try:
            self.agent = Agent()
            self.note = None
        except UsemlError as error:            # no dashboard, no token, a bad setting
            self.agent = None
            self.note = str(error)
            self.status(force=True)
            self._sleep(NO_DASHBOARD_WAIT)
            return
        self.agent.after_step = self.upkeep
        self.status(force=True)
        self.agent.run()                       # until stopped

    def _sleep(self, seconds: float) -> None:
        end = time.time() + seconds
        while self.running and time.time() < end:
            self.upkeep()
            time.sleep(max(0.0, min(1.0, end - time.time())))


def _log_to_file() -> None:
    root = logging.getLogger("useml")
    if any(getattr(h, "_useml_daemon", False) for h in root.handlers):
        return
    form = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers = [logging.StreamHandler(sys.stdout)]
    try:
        handlers.append(logging.FileHandler(_process.log_file()))
    except OSError as error:
        log.warning("%s cannot be written (%s): messages go to the terminal only",
                    _process.log_file(), error)
    for handler in handlers:
        handler.setFormatter(form)
        handler._useml_daemon = True
        root.addHandler(handler)
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)


def main() -> int:
    import useml  # noqa: F401  - paths and download policy

    _log_to_file()
    if _process.pid():
        log.warning("a useml daemon already runs on this machine (pid %s)", _process.pid())
        return 1
    _process.pid_file().write_text(str(os.getpid()))
    try:
        Daemon().run()
    finally:
        try:
            if _process.pid_file().read_text().strip() == str(os.getpid()):
                _process.pid_file().unlink()
        except FileNotFoundError:
            pass
    return 0
