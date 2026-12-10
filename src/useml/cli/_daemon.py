"""`useml daemon ...`: one useml per machine, in the background."""
from __future__ import annotations

import time


def _ago(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 90:
        return f"{seconds} s ago"
    if seconds < 5400:
        return f"{seconds // 60} min ago"
    return f"{seconds // 3600} h ago"


def started_text(result: dict) -> str:
    if result.get("already"):
        return f"the useml daemon already runs (pid {result['pid']})"
    backend = result.get("backend")
    where = {"tmux": f"in tmux (session {result.get('session')})",
             "systemd": "by systemd (useml.service)",
             "launchd": "by launchd (io.useml.daemon)"}.get(backend, f"detached, pid {result.get('pid')}")
    return f"useml daemon started {where}"


def _status() -> int:
    from .. import daemon

    found = daemon.status()
    if not found["running"]:
        print("useml daemon: stopped" + ("  (installed: starts with the machine)"
                                         if found["service"] else "  → useml daemon start"))
    else:
        print(f"useml daemon: running, pid {found['pid']}, since "
              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(found.get('started') or time.time()))}"
              + (f", managed by {found['service']}" if found["service"] else ""))
        if found.get("dashboard"):
            pace = "live (a page is open)" if found.get("pace") == "live" else "idle (a sign of life a minute)"
            pushed = f", last push {_ago(time.time() - found['last_push'])}" if found.get("last_push") else ""
            print(f"  dashboard   {found['dashboard']} as {found.get('machine')}: {pace}{pushed}")
        else:
            print(f"  dashboard   none ({found.get('note') or 'useml monitor deploy'})")
    projects = found["projects"]
    print(f"  projects    {len(projects)}" + ("" if projects else "  → useml daemon add <folder>"))
    for project in projects:
        print(f"    {project['name']:<24} {project['folder']}" + ("" if project["exists"] else "  (missing)"))
    duties = found.get("duties") or {}
    if found["running"] and duties:
        print("  duties")
        for name, last in sorted(duties.items()):
            said = last.get("result") or f"failed: {last.get('error')}"
            print(f"    {name:<8} {said}  ({_ago(time.time() - last['at'])})")
    print(f"  log         {found['log']}")
    return 0


def _daemon(args) -> int:
    from .. import daemon

    command = args.daemon_command
    if command == "add":
        entry = daemon.add(args.folder)
        print(("already registered: " if entry.get("already") else "registered: ") + entry["folder"])
        return 0
    if command == "remove":
        print("removed" if daemon.remove(args.folder) else f"not registered: {args.folder}")
        return 0
    if command == "ls":
        for project in daemon.listing():
            print(f"{project['name']:<24} {project['folder']}  → {project['experiences']}"
                  + ("" if project["exists"] else "  (missing)"))
        return 0
    if command == "start":
        print(started_text(daemon.start()))
        return 0
    if command == "stop":
        print("useml daemon stopped" if daemon.stop() else "the useml daemon was not running")
        return 0
    if command == "restart":
        print(started_text(daemon.restart()))
        return 0
    if command == "status":
        return _status()
    if command == "logs":
        from ..daemon._process import log_file

        path = log_file()
        lines = path.read_text(errors="replace").splitlines()[-args.lines:] if path.exists() else []
        print("\n".join(lines) if lines else f"nothing in {path} yet")
        return 0
    if command == "install":
        result = daemon.install()
        print(f"installed: {result['file']} ({result['manager']}); it starts with the machine"
              + (f", running now (pid {result['pid']})" if result.get("pid") else ""))
        if result.get("linger_off"):
            print("⚠ lingering is off: it stops at logout and starts only at login. "
                  "For a server: loginctl enable-linger $USER")
        return 0
    if command == "uninstall":
        print("uninstalled" if daemon.uninstall() else "it was not installed")
        return 0
    return 1
