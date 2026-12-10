# The useml daemon

One useml per machine, in the background. It knows the projects of the machine and does
for them what no notebook should have to: reporting every experience to the dashboard
([monitor.md](monitor.md)), whichever folder it was launched from, and the upkeep of the
machine (runs that died, the store over its budget).

```bash
useml daemon add                   # register the current project (or: add <folder>)
useml daemon ls                    # the projects of this machine
useml daemon start                 # once per machine: in tmux, else detached
useml daemon status                # running? dashboard? live or idle? projects? duties?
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

## Its duties

Between two exchanges with the dashboard, each at its own pace (with or without a
dashboard):

| Duty | Every | What it does |
|---|---|---|
| runs | minute | A run of this machine shown as running whose processes are all gone (the machine restarted, its supervisor was killed too) is marked `died`, and announced once with the machine's `[exp] notify` command. |
| store | hour | Beyond `[store] max_size`, the store is collected down to it, cheapest to recompute first, least recently read first. Pinned entries and `precious` spaces are never removed. Without `max_size`, nothing. |

`useml daemon status` shows what each did last. To turn one off:

```toml
[daemon]
watch_runs = false      # the runs duty
store_gc = false        # the store duty
```

A run that ends normally, fails, or is killed while its supervisor lives is announced by
the supervisor itself (`useml docs exp`); the daemon only catches the deaths no process
saw. The cards of the projects' datasets are kept fresh by the monitor agent.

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

If the service manager refuses (no systemd user session, common over ssh before
lingering), `install` says why and leaves no service file behind; `useml daemon start`
runs it in tmux meanwhile.

## What it is, and what it is not

- ONE process, ONE thread, no port. Its only network traffic is the monitor's single
  outgoing HTTPS connection, when a dashboard is set up: one exchange a minute when
  nobody watches, every 1.5 s while a page is open.
- Without a dashboard it waits, and looks at the settings again every minute.
- It never runs or stops an experience, and changes one only to mark it `died` when every
  process of it is gone; nothing the dashboard says can make it do more.
- Files: `<useml home>/daemon/useml.pid`, `status.json` (what `status` shows), and
  `<useml home>/logs/daemon.log`.
