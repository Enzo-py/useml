"""Starting the daemon with the machine: the service manager of the system runs it.

    useml daemon install       # Linux: a systemd user service; macOS: a launchd agent
    useml daemon uninstall

Linux: `~/.config/systemd/user/useml.service`, enabled and started with
`systemctl --user`. It starts at login; for it to start at boot and survive logout (a
server reached over ssh), lingering must be on: `loginctl enable-linger $USER` (useml
says so when it is off).

macOS: `~/Library/LaunchAgents/io.useml.daemon.plist`, loaded with `launchctl`: started
at login, started again if it stops on an error.

Either way the service runs the Python useml was installed with, and keeps the
variables that place useml (`USEML_ROOT`, `USEML_CONFIG`, `HF_HOME`, `HF_TOKEN_PATH`).
"""
from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

from .._log import logger
from ..errors import UsageError
from . import _process

log = logger("daemon")

UNIT = "useml.service"
LABEL = "io.useml.daemon"
KEPT_VARIABLES = ("USEML_ROOT", "USEML_CONFIG", "HF_HOME", "HF_TOKEN_PATH", "PATH")


def manager() -> str | None:
    if sys.platform == "darwin" and shutil.which("launchctl"):
        return "launchd"
    if sys.platform.startswith("linux") and shutil.which("systemctl"):
        return "systemd"
    return None


def service_file() -> Path:
    if manager() == "launchd":
        return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return config / "systemd" / "user" / UNIT


def installed() -> bool:
    return manager() is not None and service_file().exists()


def _environment() -> dict:
    return {name: os.environ[name] for name in KEPT_VARIABLES if os.environ.get(name)}


def systemd_unit() -> str:
    environment = "".join(f'Environment="{k}={v}"\n' for k, v in _environment().items())
    python = " ".join(f'"{part}"' if " " in part or ";" in part else part
                      for part in _process.command())
    return (
        "[Unit]\n"
        "Description=useml daemon: this machine's projects and its dashboard agent\n\n"
        "[Service]\n"
        f"ExecStart={python}\n"
        f"{environment}"
        "Restart=on-failure\n"
        "RestartSec=30\n"
        "Nice=10\n\n"
        "[Install]\n"
        "WantedBy=default.target\n")


def launchd_plist() -> bytes:
    return plistlib.dumps({
        "Label": LABEL,
        "ProgramArguments": _process.command(),
        "EnvironmentVariables": _environment(),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ProcessType": "Background",
        "StandardOutPath": str(_process.log_file()),
        "StandardErrorPath": str(_process.log_file()),
    })


def _run(*command: str) -> subprocess.CompletedProcess:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        log.warning("%s: %s", " ".join(command), (result.stderr or result.stdout).strip()[:300])
    return result


def linger_off() -> bool:
    """Linux: True when the user's services stop at logout (no lingering)."""
    if manager() != "systemd" or not shutil.which("loginctl"):
        return False
    user = os.environ.get("USER") or ""
    result = subprocess.run(["loginctl", "show-user", user, "--property=Linger"],
                            capture_output=True, text=True)
    return result.returncode == 0 and result.stdout.strip() == "Linger=no"


def _failed(path: Path, result: subprocess.CompletedProcess, hint: str):
    path.unlink(missing_ok=True)          # not installed: `status` must not say it is
    said = (result.stderr or result.stdout).strip().splitlines()
    raise UsageError(f"the service could not be installed: {said[-1] if said else 'error'}. "
                     f"{hint} Meanwhile `useml daemon start` runs it in tmux.")


def install() -> dict:
    """Write the service, then enable and start it. Stops a daemon started by hand first.
    Raises (and leaves no service file) when the service manager refuses."""
    kind = manager()
    if kind is None:
        raise UsageError("no service manager here (systemd --user or launchd): "
                         "`useml daemon start` runs it in tmux instead")
    _process.stop()
    path = service_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "systemd":
        path.write_text(systemd_unit())
        reloaded = _run("systemctl", "--user", "daemon-reload")
        if reloaded.returncode:
            _failed(path, reloaded, "There is no systemd user session here (common over ssh): "
                    "`loginctl enable-linger $USER`, log in again, and retry.")
        enabled = _run("systemctl", "--user", "enable", "--now", UNIT)
        if enabled.returncode:
            _failed(path, enabled, f"`journalctl --user -u {UNIT}` says why.")
    else:
        path.write_bytes(launchd_plist())
        domain = f"gui/{os.getuid()}"
        loaded = _run("launchctl", "bootstrap", domain, str(path))
        if loaded.returncode:                    # loaded already (an older install): again
            _run("launchctl", "bootout", f"{domain}/{LABEL}")
            loaded = _run("launchctl", "bootstrap", domain, str(path))
        if loaded.returncode:
            _failed(path, loaded, f"`launchctl print {domain}/{LABEL}` says why.")
    return {"manager": kind, "file": str(path), "pid": _process._wait_for_pid(10.0),
            "linger_off": linger_off()}


def uninstall() -> bool:
    """Stop the service and remove it. False when it was not installed."""
    if not installed():
        return False
    path = service_file()
    if manager() == "systemd":
        _run("systemctl", "--user", "disable", "--now", UNIT)
        path.unlink()
        _run("systemctl", "--user", "daemon-reload")
    else:
        _run("launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}")
        path.unlink()
    return True


def start() -> None:
    if manager() == "systemd":
        _run("systemctl", "--user", "start", UNIT)
    else:
        _run("launchctl", "kickstart", f"gui/{os.getuid()}/{LABEL}")


def stop() -> None:
    if manager() == "systemd":
        _run("systemctl", "--user", "stop", UNIT)
    else:
        # KeepAlive starts it again after an error only: a clean SIGTERM keeps it stopped
        _run("launchctl", "kill", "SIGTERM", f"gui/{os.getuid()}/{LABEL}")
