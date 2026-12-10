"""useml 3: the daemon — one useml per machine, its projects, its process, its service."""
from __future__ import annotations

import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

TESTS = Path(__file__).parent
sys.path.insert(0, str(TESTS))

import exp_steps as steps  # noqa: E402
from useml import config, daemon, exp, monitor  # noqa: E402
from useml.daemon import _boot, _process  # noqa: E402


def _project(folder: Path, name: str, exp_root: str = "experiences") -> Path:
    folder.mkdir(parents=True)
    (folder / "pyproject.toml").write_text(textwrap.dedent(f"""
        [tool.useml.exp]
        root = "{exp_root}"
        [tool.useml.project]
        name = "{name}"
    """))
    return folder


@pytest.fixture(autouse=True)
def machine(tmp_path, monkeypatch):
    monkeypatch.setenv("USEML_NO_AUTO", "1")
    monkeypatch.setenv("USEML_NO_TMUX", "1")
    monkeypatch.setenv("USEML_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("USEML_CONFIG", str(tmp_path / "machine.toml"))
    monkeypatch.setenv("PYTHONPATH", str(TESTS) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setattr(config, "_DEFAULT", None)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_projects_are_registered_once_and_forgotten_without_touching_files(machine):
    vision = _project(machine / "vision", "vision", exp_root="runs")
    entry = daemon.add(vision / "src")                    # anywhere inside: its project
    assert entry["folder"] == str(vision.resolve())
    assert daemon.add(vision)["already"] is True
    listed = daemon.listing()
    assert [(p["name"], p["experiences"]) for p in listed] == [("vision", str(vision.resolve() / "runs"))]
    assert daemon.remove(vision) is True and daemon.listing() == [] and vision.exists()
    assert daemon.remove(vision) is False


def test_a_project_registers_itself_when_an_experience_runs(machine, monkeypatch):
    nlp = _project(machine / "nlp", "nlp")
    monkeypatch.chdir(nlp)
    with exp.experience("first", detach=False) as e:
        e.step(steps.answer, 1, name="answer")
    assert [p["folder"] for p in daemon.listing()] == [str(nlp.resolve())]
    (machine / "machine.toml").write_text("[daemon]\nauto_add = false\n")
    other = _project(machine / "other", "other")
    monkeypatch.chdir(other)
    with exp.experience("second", detach=False) as e:
        e.step(steps.answer, 1, name="answer")
    assert len(daemon.listing()) == 1                      # off: not added


def test_the_agent_reports_every_registered_project(machine, monkeypatch):
    for name in ("vision", "nlp"):
        folder = _project(machine / name, name)
        monkeypatch.chdir(folder)
        with exp.experience(f"{name}-run", detach=False) as e:
            e.step(steps.answer, 1, name="answer")
    monkeypatch.chdir(machine)                             # the daemon runs from anywhere
    names = {e["name"] for e in monitor.snapshot(full=False)["experiences"]}
    assert names == {"vision-run", "nlp-run"}
    found = {e["name"]: e.get("project") for e in monitor.snapshot(full=False)["experiences"]}
    assert found == {"vision-run": "vision", "nlp-run": "nlp"}


def test_start_status_stop(machine):
    _project(machine / "p", "p")
    daemon.add(machine / "p")
    assert daemon.status()["running"] is False
    started = daemon.start()
    try:
        assert started["backend"] == "detached"
        deadline = time.time() + 20
        while not (daemon.pid() and _process.status_file().exists()) and time.time() < deadline:
            time.sleep(0.1)
        found = daemon.status()
        assert found["running"] and found["pid"] == daemon.pid()
        assert found["dashboard"] is None and "useml monitor deploy" in found["note"]
        assert [p["name"] for p in found["projects"]] == ["p"]
        assert daemon.start()["already"] is True             # once per machine
    finally:
        assert daemon.stop() is True
    assert daemon.pid() is None and daemon.stop() is False
    assert "useml daemon stopped" in _process.log_file().read_text()


def test_the_service_files_run_this_python_with_useml_placed(machine, monkeypatch):
    unit = _boot.systemd_unit()
    assert sys.executable in unit and "useml.daemon._loop" in unit and "Restart=on-failure" in unit
    assert f'Environment="USEML_ROOT={machine / "root"}"' in unit
    import plistlib

    plist = plistlib.loads(_boot.launchd_plist())
    assert plist["Label"] == "io.useml.daemon" and plist["ProgramArguments"][0] == sys.executable
    assert plist["EnvironmentVariables"]["USEML_CONFIG"] == str(machine / "machine.toml")
    monkeypatch.setattr(_boot, "manager", lambda: None)
    assert _boot.installed() is False
    from useml.errors import UsageError

    with pytest.raises(UsageError, match="useml daemon start"):
        _boot.install()


def test_cli(machine, capsys):
    from useml.cli import main

    folder = _project(machine / "cli-project", "cli-project")
    assert main(["daemon", "add", str(folder)]) == 0
    assert main(["daemon", "ls"]) == 0
    assert "cli-project" in capsys.readouterr().out
    assert main(["daemon", "status"]) == 0
    out = capsys.readouterr().out
    assert "stopped" in out and "projects    1" in out
    assert main(["monitor", "status"]) == 0 and "useml daemon" in capsys.readouterr().out


# ── the duties: upkeep of the machine ────────────────────────────────────────

def _dead_run(root: Path, name: str, **state) -> Path:
    import json
    import platform

    folder = root / name
    folder.mkdir(parents=True)
    (folder / "state.json").write_text(json.dumps(
        {"status": "running", "host": platform.node(), "name": name, "pid": 999_999_999,
         "launched": time.time() - 3600, "supervisor_heartbeat": time.time() - 600, **state}))
    return folder


def test_watch_runs_marks_and_announces_a_dead_run_once(machine):
    from useml.daemon._duties import watch_runs
    from useml.exp._runtime import read_state

    said = machine / "notified.txt"
    (machine / "machine.toml").write_text(
        f'[exp]\nnotify = "echo $USEML_EXP_NAME $USEML_EXP_STATUS >> {said}"\n')
    root = machine / "exps"
    dead = _dead_run(root, "vision/a")
    _dead_run(root, "elsewhere", host="another-machine")        # cannot be checked from here
    alive = _dead_run(root, "alive", pid=os.getpid())
    assert watch_runs([root]) == "1 died: vision/a"
    assert read_state(dead)["status"] == "died" and "daemon" in read_state(dead)["error"]
    assert read_state(alive)["status"] == "running"
    assert read_state(root / "elsewhere")["status"] == "running"
    assert said.read_text().split() == ["vision/a", "died"]
    assert watch_runs([root]) == "no run died"                 # announced once
    assert said.read_text().count("died") == 1


def test_store_duty_collects_down_to_the_budget(machine):
    from useml import store as stores
    from useml.daemon._duties import collect_store

    assert collect_store() == "no budget ([store] max_size)"
    (machine / "machine.toml").write_text('[store]\nmax_size = "3KB"\n')
    assert collect_store() == "no store"
    store = stores.open()
    store.declare("cache/cheap", cost="cheap")
    store.declare("cache/kept", cost="precious")
    for index in range(4):
        store.put("cache/cheap", index, "x" * 2000)
    store.put("cache/kept", 0, "y" * 1500)
    said = collect_store()
    assert "entries removed" in said
    assert store.total_bytes() <= 3000 and store.get("cache/kept", 0) is not None


def test_duties_run_at_their_pace_and_never_stop_the_daemon(machine, monkeypatch):
    from useml.daemon import _duties

    calls = []
    monkeypatch.setattr(_duties, "watch_runs", lambda: calls.append("runs") or "ok")
    monkeypatch.setattr(_duties, "collect_store", lambda: 1 / 0)
    duties = _duties.Duties()
    duties.due(now=1000.0)
    duties.due(now=1010.0)                                     # too early for both
    assert calls == ["runs"]
    assert duties.summary()["store"]["error"].startswith("ZeroDivisionError")
    duties.due(now=1000.0 + _duties.RUNS_EVERY)
    assert calls == ["runs", "runs"]
    (machine / "machine.toml").write_text("[daemon]\nwatch_runs = false\n")
    duties.due(now=5000.0)
    assert duties.summary()["runs"]["result"] == "off" and calls == ["runs", "runs"]


def test_install_with_systemd_and_a_refusal(machine, monkeypatch):
    import subprocess

    from useml.errors import UsageError

    monkeypatch.setenv("XDG_CONFIG_HOME", str(machine / "xdg"))
    monkeypatch.setattr(_boot, "manager", lambda: "systemd")
    monkeypatch.setattr(_boot, "linger_off", lambda: False)
    monkeypatch.setattr(_process, "_wait_for_pid", lambda seconds: 4242)
    calls, refuse = [], {}

    def run(*command):
        calls.append(command[2:])
        code = 1 if command[2] in refuse else 0
        return subprocess.CompletedProcess(command, code, "", refuse.get(command[2], ""))

    monkeypatch.setattr(_boot, "_run", run)
    out = _boot.install()
    assert out["pid"] == 4242 and _boot.installed()
    assert calls == [("daemon-reload",), ("enable", "--now", "useml.service")]
    assert "network-online" not in _boot.service_file().read_text()  # a system target
    assert _boot.uninstall() is True and not _boot.installed()
    refuse["daemon-reload"] = "Failed to connect to bus: No medium found"
    with pytest.raises(UsageError, match="enable-linger"):
        _boot.install()
    assert not _boot.installed()                    # no half-installed service


def test_install_with_launchd_loads_again_an_older_install(machine, monkeypatch):
    import subprocess

    monkeypatch.setattr(_boot, "manager", lambda: "launchd")
    monkeypatch.setattr(_boot, "service_file", lambda: machine / "agents" / "io.useml.daemon.plist")
    monkeypatch.setattr(_process, "_wait_for_pid", lambda seconds: 7)
    calls, answers = [], [1, 0, 0]                 # bootstrap refused (loaded), bootout, again

    def run(*command):
        calls.append(command[1])
        return subprocess.CompletedProcess(command, answers.pop(0), "", "5: Input/output error")

    monkeypatch.setattr(_boot, "_run", run)
    assert _boot.install()["manager"] == "launchd"
    assert calls == ["bootstrap", "bootout", "bootstrap"] and _boot.installed()
