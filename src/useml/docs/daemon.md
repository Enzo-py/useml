# The useml daemon

One useml per machine, in the background. It knows the projects of the machine and does
for them what no notebook should have to: today, reporting every experience to the
dashboard ([monitor.md](monitor.md)), whichever folder it was launched from.

```bash
useml daemon add                   # register the current project (or: add <folder>)
useml daemon ls                    # the projects of this machine
useml daemon start                 # once per machine: in tmux, else detached
useml daemon status                # running? dashboard? live or idle? which projects?
useml daemon logs                  # the end of its log
useml daemon stop                  # or: restart
```

## Projects

A project is a folder with useml settings (`useml.toml`, or `[tool.useml]` in
`pyproject.toml`). Its experiences are where its settings put them (`[tool.useml.exp]
root`, default `experiences/`).

A project registers itself the first time one of its experiences runs: nothing to do in
general. To turn that off, in the machine config:

```toml
[daemon]
auto_add = false
```

`useml daemon remove <folder>` forgets a project; its files are not touched. The list is
kept in `<useml home>/daemon/projects.json`.

`[monitor] roots`, when set, still wins: the agent then reports those folders only.

## Starting it with the machine

```bash
useml daemon install               # Linux: systemd --user; macOS: launchd
useml daemon uninstall
```

Linux: `~/.config/systemd/user/useml.service`, enabled and started. It starts at login;
to start at boot and survive logout (a server reached over ssh), turn lingering on once:
`loginctl enable-linger $USER` (`install` says so when it is off). macOS:
`~/Library/LaunchAgents/io.useml.daemon.plist`, started at login.

The service runs the Python useml was installed with, and keeps `USEML_ROOT`,
`USEML_CONFIG`, `HF_HOME`, `HF_TOKEN_PATH` and `PATH` as they were at `install`. After
moving useml to another Python, run `install` again. Once installed, `useml daemon
start | stop` go through the service manager.

## What it is, and what it is not

- ONE process, ONE thread, no port. Its only network traffic is the monitor's single
  outgoing HTTPS connection, when a dashboard is set up: one exchange a minute when
  nobody watches, every 1.5 s while a page is open.
- Without a dashboard it waits, and looks at the settings again every minute.
- It never runs, stops or changes an experience; nothing the dashboard says can make it.
- Files: `<useml home>/daemon/useml.pid`, `status.json` (what `status` shows), and
  `<useml home>/logs/daemon.log`.
