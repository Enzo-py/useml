"""The AGENT: one process per machine, talking to the dashboard through OUTGOING requests.

    useml monitor start        # in tmux when available, else detached; survives logout
    useml monitor status
    useml monitor stop

ONE CONNECTION, ONE THREAD, NO PORT. The agent keeps a single HTTPS connection to the
dashboard (`_link`) and repeats one request, `POST /agent/sync`: it carries what changed
on this machine (a patch, `_delta`) and the dashboard holds it until it has something to
say, at most `hold` seconds. Two paces:

    nobody watches   hold ≈ 50 s: one exchange a minute, a sign of life, and the changes
                     of that minute if there were any
    someone watches  hold = `[monitor] live_interval` (1.5 s): every change on disk (a
                     step, a log line, a metric) reaches the page within a second or two

The dashboard switches the pace: an agent waiting the long way is released at once when
a page opens. A held request the network cuts is not an error: the agent asks for a
shorter hold.

The agent ACCEPTS NO COMMAND but "refresh": nothing the dashboard says can make it run,
stop or change anything. Errors back off (5 s → 5 min) and are written to
`<home>/logs/monitor.log`; the agent never dies of a network problem.

It runs in its own process, outside every experience: its connection never competes
with a run's downloads, and the one-thread download policy holds.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import _delta
from ._link import DashboardError, Link
from ._share import settings as load_settings
from ._snapshot import experience_roots, pending, pending_examples, project_pythons, snapshot

log = logging.getLogger("useml.monitor")

CARDS_TIMEOUT = 600.0          # seconds a project's Python may take to write its cards
IDLE_HOLD = 50.0               # seconds the dashboard holds a request when nobody watches
SHORTEST_HOLD = 20.0           # what a network that cuts long requests still allows
LIVE_HEARTBEAT = 5.0           # while watched: the machine's numbers (GPU, RAM) this often
EXTRAS_EVERY = 30.0            # records, examples and cards: looked for this often at most
DISCOVER_EVERY = 30.0          # experience folders: listed again this often


def _cards_log() -> Path:
    from .. import paths

    return paths.directory("monitor") / "cards.log"


def space_url(space: str) -> str:
    """`owner/name` → `https://owner-name.hf.space` (Hugging Face's rule)."""
    host = space.replace("/", "-").replace("_", "-").replace(".", "-").lower()
    return f"https://{host}.hf.space"


def dashboard_url(config: dict) -> str:
    if config.get("url"):
        return str(config["url"]).rstrip("/")
    if config.get("space"):
        return space_url(config["space"])
    from ..errors import MonitorError

    raise MonitorError("no dashboard: run `useml monitor deploy`, or set [monitor] url")


def hub_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    try:
        from huggingface_hub import get_token

        token = get_token()
    except ImportError:
        token = None
    if not token:
        from ..errors import MonitorError

        raise MonitorError("no Hugging Face token on this machine: run `hf auth login`")
    return token


def _log_to_file() -> None:
    """The agent's messages go to `<home>/logs/monitor.log` (and the terminal of tmux)."""
    from .. import paths

    if any(getattr(h, "_useml_agent", False) for h in log.handlers):
        return
    form = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers = [logging.StreamHandler(sys.stdout)]
    try:
        handlers.append(logging.FileHandler(paths.directory("logs") / "monitor.log"))
    except OSError as error:
        log.warning("monitor.log cannot be written (%s): messages go to the terminal only", error)
    for handler in handlers:
        handler.setFormatter(form)
        handler._useml_agent = True
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


class Agent:
    def __init__(self, *, url: str | None = None, token: str | None = None,
                 config: dict | None = None) -> None:
        self.config = config or load_settings()
        self.url = (url or dashboard_url(self.config)).rstrip("/")
        self.token = token or hub_token()
        self.alias = self.config["machine"]
        headers = {"X-Useml-Token": self.token, "User-Agent": "useml-agent"}
        if not self.url.startswith(("http://127.0.0.1", "http://localhost")):
            headers["Authorization"] = f"Bearer {self.token}"   # private Space access
        self.link = Link(self.url, headers)
        self.running = True
        self.watched = False               # the dashboard says a page is open
        self.asked: str | None = None      # "full" / "light": a refresh the page asked for
        self.mirror: dict | None = None    # what the dashboard holds for this machine
        self.rev: int | None = None        # its revision of it
        self.last_push = 0.0
        self.last_signature = None
        self.max_hold = IDLE_HOLD
        self.pushes = {"whole": 0, "patch": 0, "bytes": 0}
        self.sent = self._load_sent()          # ids of run records the dashboard has kept
        self.examples_sent: set = set()        # hashes of dataset examples sent by this agent
        self._cards_tried: dict = {}           # project folder -> when its cards were last asked for
        self._cards_job = None
        self._extras_at = 0.0
        self._folders: list = []
        self._folders_at = 0.0
        self.history_retry = 0.0               # when to offer records again to a dashboard
                                               # that keeps no history

    # ── settings and side jobs ───────────────────────────────────────────────

    def _reload_share(self) -> None:
        """`useml monitor code|examples on|off` apply without restarting the agent."""
        try:
            fresh = load_settings()
        except (OSError, ValueError) as error:           # keep the settings it runs with
            log.warning("cannot read the settings again, keeping the current ones: %s", error)
            return
        self.config = {**self.config, "share": fresh["share"], "redact": fresh["redact"]}

    def _refresh_cards(self) -> None:
        """The cards of the projects' datasets, written by each project's own Python (its
        drivers import there, not here) when they are older than an hour: in the background,
        one project at a time, at most CARDS_TIMEOUT seconds."""
        from ..datasets import _cards

        if self._cards_job is not None:
            job, folder, started = self._cards_job
            if job.poll() is None:
                if time.time() - started > CARDS_TIMEOUT:
                    job.kill()
                    log.warning("cards of %s: stopped after %.0f s", folder, CARDS_TIMEOUT)
                else:
                    return
            elif job.returncode:
                log.warning("cards of %s: failed (%s); see %s", folder, job.returncode, _cards_log())
            self._cards_job = None
        if "projects" not in self.config["share"]:
            return
        for folder, python in sorted(project_pythons(self.config).items()):
            seen = _cards.age(folder)
            if seen is not None and seen < _cards.MAX_AGE:
                continue
            if self._cards_tried.get(folder, 0) > time.time() - _cards.MAX_AGE:
                continue                                      # failed lately: not at every push
            self._cards_tried[folder] = time.time()
            try:
                with open(_cards_log(), "ab") as output:
                    job = subprocess.Popen([python, "-m", "useml.datasets._cards", folder],
                                           cwd=folder, stdout=output, stderr=output,
                                           stdin=subprocess.DEVNULL, start_new_session=True)
            except OSError as error:
                log.warning("cards of %s: cannot start %s: %s", folder, python, error)
                continue
            self._cards_job = (job, folder, time.time())
            return

    def _extras(self, *, force: bool) -> dict:
        """Run records, block sources and dataset examples not sent yet; at most every
        EXTRAS_EVERY seconds (they mean reading every ended run)."""
        if not force and time.time() - self._extras_at < EXTRAS_EVERY:
            return {}
        self._extras_at = time.time()
        self._reload_share()
        out: dict = {}
        try:
            self._refresh_cards()
        except (OSError, ValueError) as error:
            log.warning("cannot refresh the dataset cards: %s", error)
        self._reload_sent()
        if time.time() >= self.history_retry:
            try:
                records, code = pending(self.config, self.sent)
            except (OSError, ValueError, KeyError) as error:
                log.warning("cannot describe a finished run: %s", error)
                records, code = [], {}
            if records:
                out["records"] = records
            if code:
                out["code"] = code
        try:
            examples = pending_examples(self.config, self.examples_sent)
        except (OSError, ValueError, KeyError) as error:
            log.warning("cannot read the dataset examples: %s", error)
            examples = {}
        if examples:
            out["examples"] = examples
        return out

    # ── the run records already kept ─────────────────────────────────────────

    @staticmethod
    def _sent_file() -> Path:
        from .. import paths

        return paths.directory("monitor") / "recorded.json"

    def _reload_sent(self) -> None:
        """`useml monitor resend` empties the file: read it again when it changed."""
        try:
            stamp = self._sent_file().stat().st_mtime
        except FileNotFoundError:
            stamp = None
        if stamp != getattr(self, "_sent_stamp", None):
            self._sent_stamp = stamp
            self.sent = self._load_sent()

    def _load_sent(self) -> set:
        path = self._sent_file()
        if not path.exists():
            return set()
        try:
            return set(json.loads(path.read_text()).get("ids", []))
        except (OSError, ValueError, AttributeError) as error:
            log.warning("%s is unreadable (%s): every run record will be offered again", path, error)
            return set()

    def _save_sent(self) -> None:
        path = self._sent_file()
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"ids": sorted(self.sent)}))
        os.replace(temporary, path)
        self._sent_stamp = path.stat().st_mtime

    # ── change detection ─────────────────────────────────────────────────────

    def _experience_folders(self) -> list[Path]:
        if time.time() - self._folders_at >= DISCOVER_EVERY:
            found = []
            for root in experience_roots(self.config):
                if root.is_dir():
                    found += [spec.parent for spec in root.rglob("experience.json")
                              if "steps" not in spec.parent.relative_to(root).parts]
            self._folders, self._folders_at = sorted(found), time.time()
        return self._folders

    def signature(self) -> tuple:
        """What the page shows changed when this changes: the state, log, metrics and
        checkpoints of every experience (their sizes and times), and the folders."""
        marks = []
        for folder in self._experience_folders():
            paths = [folder / "state.json", folder / "run.log",
                     *folder.glob("steps/*/metrics.jsonl"),
                     *folder.glob("steps/*/checkpoints/index.json"),
                     *folder.glob("steps/*/done.json")]
            for path in paths:
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                marks.append((str(path), stat.st_mtime_ns, stat.st_size))
        return tuple(marks)

    # ── one exchange ─────────────────────────────────────────────────────────

    def _payload(self, *, full: bool) -> dict:
        """What this sync carries: a patch from the mirror, or the whole snapshot."""
        new = _delta.keyed(snapshot(full=full, config=self.config))
        if self.mirror is None or self.rev is None:
            self._pending_mirror = new
            return {"whole": new}
        base = self.mirror if full else _delta.lighten(self.mirror)
        patch = _delta.diff(base, new)
        if not full:
            # a light snapshot says nothing of the heavy fields: they stay as they are
            patch = [op for op in patch if not (op[0] == "del" and _is_heavy(op[1]))]
        self._pending_mirror = _delta.apply(self.mirror, patch)
        return {"patch": patch, "base": self.rev}

    def step(self) -> str:
        """One exchange with the dashboard. Returns what it sent: "whole", "patch",
        "nothing"."""
        now = time.time()
        signature = self.signature()
        changed = signature != self.last_signature
        heartbeat = LIVE_HEARTBEAT if self.watched else self.config["heartbeat"]
        full = self.asked == "full" or self.mirror is None
        due = full or self.asked is not None or changed or now - self.last_push >= heartbeat
        body: dict = {"machine": self.alias, "hold": self._hold()}
        sent = "nothing"
        if due:
            body.update(self._payload(full=full))
            body["full"] = full
            body.update(self._extras(force=full))
            sent = "whole" if "whole" in body else "patch"
        started = time.time()
        try:
            answer = self.link.request("POST", "/agent/sync", body, timeout=body["hold"] + 90)
        except DashboardError as error:
            self._shorten_hold(error, time.time() - started)
            raise
        if due:
            self._after_push(body, answer, signature)
        self.watched = bool(answer.get("watched"))
        command = answer.get("command")
        self.asked = ("full" if answer.get("full", True) is not False else "light") \
            if command == "refresh" else None
        return sent

    def push(self, *, full: bool = True) -> str:
        """Send now, without waiting: the snapshot (`full`: with its heavy parts) and the
        run records, block sources and examples not sent yet."""
        self.asked = "full" if full else "light"
        self._extras_at = 0.0
        return self.step()

    def _hold(self) -> float:
        if self.asked or self.mirror is None:
            return 0.0                      # something to send right away: no wait
        return float(self.config["live_interval"]) if self.watched else self.max_hold

    def _shorten_hold(self, error: DashboardError, waited: float) -> None:
        """A network that cuts requests held long (a proxy, a gateway): ask for less."""
        if error.status in (0, 502, 504) and waited >= SHORTEST_HOLD - 1 \
                and self.max_hold > SHORTEST_HOLD:
            self.max_hold = SHORTEST_HOLD
            log.info("a request held %.0f s was cut by the network: holding %.0f s from now on",
                     waited, SHORTEST_HOLD)

    def _after_push(self, body: dict, answer: dict, signature) -> None:
        if answer.get("resync"):
            self.mirror = self.rev = None          # the dashboard lost or moved: whole next
            return
        self.mirror, self.rev = self._pending_mirror, answer.get("rev")
        self.last_push, self.last_signature = time.time(), signature
        kind = "whole" if "whole" in body else "patch"
        self.pushes[kind] += 1
        self.pushes["bytes"] += len(json.dumps(body.get("whole") or body.get("patch"), default=str))
        examples = body.get("examples") or {}
        self.examples_sent |= set(examples)                 # each example once per agent run
        if body.get("records"):
            stored = set(answer.get("stored") or [])
            if stored:
                self.sent |= stored
                self._save_sent()
            if not answer.get("history"):
                self.history_retry = time.time() + 3600      # ask again in an hour

    def run(self) -> None:
        import threading

        if threading.current_thread() is threading.main_thread():
            # Only the main thread may set a handler; inside `serve` the agent is a thread
            # and stops with the process.
            def stop_now(*_):
                # Leave at once, even in the middle of a held request.
                self.running = False
                raise SystemExit(0)
            signal.signal(signal.SIGTERM, stop_now)
        log.info("agent %s → %s (sharing: %s)", self.alias, self.url, ", ".join(self.config["share"]))
        delay = 5.0
        try:
            while self.running:
                try:
                    self.step()
                    delay = 5.0
                except DashboardError as error:
                    if error.status in (401, 403):
                        log.warning("refused by the dashboard (%s): is the token the Space "
                                    "owner's? retrying in %.0f s", error.status, delay)
                    elif error.status == 404:
                        log.warning("the dashboard is older than this agent: run `useml monitor "
                                    "deploy` to update it; retrying in %.0f s", delay)
                    else:
                        log.warning("%s; retrying in %.0f s", error, delay)
                    self._sleep(delay)
                    delay = min(delay * 2, 300.0)
        finally:
            self.link.close()
            log.info("agent stopped")

    def _sleep(self, seconds: float) -> None:
        end = time.time() + seconds
        while self.running and time.time() < end:
            time.sleep(min(1.0, end - time.time()))


def _is_heavy(path: list) -> bool:
    return path == ["setup"] or (len(path) == 3 and path[0] == "experiences"
                                 and path[2] in _delta.HEAVY)


# ── running it detached ───────────────────────────────────────────────────────

def _pid_file() -> Path:
    from .. import paths

    return paths.directory("monitor") / "agent.pid"


def agent_pid() -> int | None:
    from ..exp._launch import alive

    try:
        pid = int(_pid_file().read_text().strip())
    except (OSError, ValueError):
        return None
    return pid if alive(pid) else None


def start() -> dict:
    """Start the agent in tmux (session `useml-monitor`) or detached; once per machine."""
    import shlex
    import subprocess

    from ..exp._launch import tmux_available

    running = agent_pid()
    if running:
        return {"already": True, "pid": running}
    load_settings()                                     # fail now on a bad config
    entry = ("import sys; from useml.monitor._agent import main; sys.exit(main())")
    command = [sys.executable, "-c", entry]
    if tmux_available():
        subprocess.run(["tmux", "kill-session", "-t", "=useml-monitor"], capture_output=True)
        result = subprocess.run(["tmux", "new-session", "-d", "-s", "useml-monitor", "-c",
                                 os.getcwd(), " ".join(shlex.quote(p) for p in command)],
                                capture_output=True, text=True)
        if result.returncode == 0:
            for _ in range(50):
                if agent_pid():
                    break
                time.sleep(0.1)
            return {"backend": "tmux", "session": "useml-monitor", "pid": agent_pid()}
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, start_new_session=True,
                               cwd=os.getcwd())
    import threading

    threading.Thread(target=process.wait, daemon=True).start()
    for _ in range(100):                     # until it says it runs (its pid file), ≤ 10 s
        if agent_pid() or process.poll() is not None:
            break
        time.sleep(0.1)
    return {"backend": "detached", "pid": process.pid}


def resend() -> int:
    """Forget which run records were kept: the agent sends them all again (a dozen per
    push), and the dashboard replaces those that changed — e.g. to add the numbers of
    reports an older useml could not read. Returns how many were forgotten."""
    from .. import paths

    path = paths.directory("monitor") / "recorded.json"
    try:
        count = len(json.loads(path.read_text()).get("ids", []))
    except (OSError, ValueError, AttributeError):
        count = 0
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"ids": []}))
    os.replace(temporary, path)
    return count


def stop(timeout: float = 15.0) -> bool:
    """Stop the agent and wait until it is gone (so that `start` right after works)."""
    pid = agent_pid()
    if not pid:
        return False
    os.kill(pid, signal.SIGTERM)
    deadline = time.time() + timeout
    while agent_pid() and time.time() < deadline:
        time.sleep(0.2)
    if agent_pid():
        os.kill(pid, signal.SIGKILL)
        time.sleep(0.2)
    return True


def main() -> int:
    import useml  # noqa: F401  - paths and download policy

    _log_to_file()
    _pid_file().write_text(str(os.getpid()))
    try:
        Agent().run()
    finally:
        try:
            if _pid_file().read_text().strip() == str(os.getpid()):
                _pid_file().unlink()
        except OSError:
            pass
    return 0
