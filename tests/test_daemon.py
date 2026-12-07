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
