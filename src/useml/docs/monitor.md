# The monitor: your experiments from anywhere

A private dashboard, hosted in a Hugging Face Space, fed by a small agent on each machine.
Nothing to open on the machines: no port, no firewall rule, no VPN.

```text
your phone / laptop ── HTTPS ──▶ private Space ◀── HTTPS (outgoing) ── useml agent (each machine)
```

## How it works, in four terms

- The **dashboard** is a web page served by a private Space. Hugging Face only lets you (and
  your organisation) open it.
- The **agent** is one process per machine. It keeps asking the dashboard "anything for me?"
  through an outgoing connection, like a browser would.
- A **snapshot** is what the agent sends: the state of the machine's experiences and
  resources, filtered by your settings.
- **Refresh**: the page asks every agent for a snapshot now. The agent is already
  waiting, so the answer comes back in about a second plus the network time.

The page is **live**: what changes on a machine (a step, a log line, a point of a curve,
the progress bar) shows up within a second or two, without reloading. It works in two
paces, chosen by the dashboard:

- **someone watches** (a page is open and its tab visible): each agent checks its
  experiences every `live_interval` seconds (1.5) and sends what changed, only that;
- **nobody watches**: each agent sends a sign of life once a minute, with the changes
  of that minute if there were any. Opening a page switches every agent to the live
  pace at once.

Either way an agent holds ONE outgoing HTTPS connection and makes one request at a time:
no port, no second thread, nothing that looks like a scan. What travels is a patch of
what changed (a new log line, the new points of a curve), not the whole snapshot; the
whole snapshot is sent only when the dashboard lost its copy (a restart).

Live updates are light: status, progress, steps, curves, log and machine resources,
without results, figures, configs and setup. The **Refresh** button (or the `R` key)
asks for everything. The menu next to it pauses live updates; a hidden tab pauses them
too. A machine that stops talking for 3 minutes is shown as **no signal**: you see it even if the whole machine died.

## Reading the dashboard

The page has four tabs:

- **Home** (the default): a summary that leads to the rest. The runs that need attention
  (failed, died, or no signal), most recent first, with why they stopped; the 3 projects
  with the most recent runs; each machine with its GPUs and the state of its setup.
- **Live**: every experience of every machine, described below.
- **Projects**: runs grouped by project and method (see [Projects](#projects)).
- **Docs**: this documentation, read from the useml package itself. Deploying sends the
  package's pages to the Space as they are; `useml monitor serve` reads them in place.
  The page addresses (`#/docs/monitor`) can be bookmarked.

The Live tab:

- **The counters** at the top: running, need attention (failed, died, or no signal),
  done, machines online. A click filters the list below. The browser tab shows the same
  (`▶ 2 · ⚠ 1`).
- **In progress**: one card per running experience, with the current step, its progress
  (`i / n`, the label your code gives), the last values of its curves, and the last log
  line. Failures of the last 24 h and **pinned** experiences (☆) stay there too.
- **Time left** (`~12 min left · ends at 14:05`), on the card, the row and the panel of
  a running experience. The current step counts from its progress bar: its speed over
  the last 20 s or more, times what remains. Without a bar, it uses the time this step
  took last run. Each later step adds the time it took last run. When a later step has
  never run, the estimate is a minimum: `≥ 2 min left · ends after 14:05`.
- **Machines**: GPU use and memory, RAM, disk, load. Bars turn orange above 75 % and red
  above 90 %.
- **All experiences**: filters, and a search on names, steps and machines (`/` to type).
- A click on an experience opens its panel: why it stopped (the step is marked), steps,
  curves (hover for values), results and figures, configs, log. Its address
  (`#/exp/<machine>/<name>`) can be bookmarked or sent to your phone.

**Naming a machine.** The pencil next to a machine renames it in this browser at once,
and gives the command that names it everywhere:

```bash
useml settings set monitor.label 'GPU server'
```

`label` is only the name shown; `machine` stays the machine's identifier. Without
`machine`, the identifier is a hash of the computer's hardware id (the platform UUID on
macOS, /etc/machine-id on Linux): it does not change with the network, and reveals
nothing. A machine that
was shut down for good can be removed with **Forget** (it only leaves the dashboard's
memory; a running agent comes back).

## Set up

```bash
pip install -U "useml[monitor]"
hf auth login                      # once per machine (a write token to create the Space)
useml monitor snapshot             # read what would leave this machine
useml monitor deploy               # creates <you>/useml-monitor, PRIVATE
useml daemon start                 # the daemon runs the agent; survives logout
useml daemon install               # or: start it with the machine (systemd / launchd)
```

`deploy` refuses to upload into an existing Space that is public. It records the Space in
the machine config (`[monitor] space`). It also creates the private dataset where the
dashboard keeps the history of projects, and prints the two steps that let the Space write
there (a token you create, a secret you add); `--no-history` skips it. See
[projects.md](projects.md). On other machines, add the same line, log in to
Hugging Face, and run `useml daemon start`. The agent reports the experiences of every
project registered with the daemon (see [daemon.md](daemon.md)).

```bash
useml daemon status                # running? which dashboard? which projects? live or idle?
useml daemon stop
```

The daemon's log is `<useml home>/logs/daemon.log` (`useml daemon logs`). `useml monitor
start | stop | status` still work: they are the same commands.

## Choose what leaves the machine

```toml
# ~/.config/useml/config.toml
[monitor]
space = "<you>/useml-monitor"
machine = "gpu-a"                  # identifier; default: a hash, never the hostname
label = "GPU server"               # the name shown (any text); default: the identifier
share = ["status", "steps", "progress", "errors", "log", "metrics",
         "results", "figures", "configs", "data", "machine", "setup", "projects"]
experiences = ["*"]                # e.g. ["vision/*"] to report only some
roots = []                         # experiences folders (default: the current project's)
log_lines = 30
redact = []                        # more strings to mask, e.g. a project name
heartbeat = 60                     # nobody watching: one sign of life a minute
live_interval = 1.5                # a page open: changes reach it this fast (0.5 to 10)
```

| Group | What it sends |
|---|---|
| `status` | name, status, steps done / total, current step, last update (always on) |
| `steps` | each step: name, function as `module:name` (never its code), done, duration, output kind |
| `progress` | the current step's `i / n` and label |
| `errors` | why a run stopped: the cause (signal, OOM…) and the end of the Python error |
| `log` | the last `log_lines` lines of `run.log` |
| `metrics` | curves: checkpoint metrics, `ctx.metric(...)` values, and what tqdm bars and printed lines show (see below) |
| `results` | JSON outputs of finished steps (up to 64 KB each; a bigger report: its numbers) |
| `figures` | PNG figures of finished steps (up to 6, 400 KB each) |
| `configs` | configs the steps read: name, hash, overrides, YAML |
| `data` | names of the datasets and processed data the steps read |
| `machine` | GPUs (name, use, memory), RAM, free disk, load |
| `projects` | the project and method of each experience and its factors; when a run ends, its record (factors, numbers, curves, configs), kept in the dashboard's private dataset — see [projects.md](projects.md) |
| `code` | **off by default** — the source of the blocks declared with `@useml.block` (see below) |
| `examples` | **on by default** (`[monitor] examples = false` to stop) — a few real records of each dataset, as its driver's card shows them (see below) |
| `setup` | useml itself: version, settings (masked; `exp.notify` shown as `<set>`), the checks of `useml check` with their fixes, store size and budget, processed tables, datasets, downloads, caches left in the home, download policy — sent on Refresh only |

**Never sent**, whatever the settings: the code snapshots, the installed packages,
environment variables, tokens. There is no group for them.

### The code of the blocks (off by default)

The blocks you declare with `@useml.block` (the parts of a method, see "Blocks" in
[projects.md](projects.md)) are recorded with a hash of their source. The hash says which
blocks changed between runs; it reveals nothing of the code. The source itself, to read
the blocks' logic on the dashboard, is sent only if this machine allows it:

```bash
useml monitor code on        # off, or status
useml monitor resend         # the runs already sent get their sources too
```

No restart needed: the agent reads the setting again at its next push. This is
code, not personal data, but it is then stored by Hugging Face in your private dataset:
choose per machine, per what the code is allowed to do. What is sent, and what it costs:

- each block once per version: the dashboard writes `code/<hash>.json` in its private
  dataset only if it does not have it, in the same commit as the run records (no extra
  commit); a block is cut at 300 lines, a step's blocks at 200 KB, a push at 2 MB;
- masked like every text (paths, hostname, user name, `redact`);
- read back only when a block is opened: a restarted dashboard lists the sources (one
  request), it does not download them.

Turning it off stops sending; the sources already kept stay in the dataset (delete its
`code/` folder on Hugging Face to remove them).

### Real records of the datasets (on by default)

The card of a dataset with a driver shows a few of its records (see "The card" in
[datasets.md](datasets.md)): an image as a JPEG thumbnail (320 pixels on its long side,
60 KB at most), a text cut at 600 characters, a list with its first 8 items, an array as
its type and shape — never its values. These are data of the dataset; they are sent unless this machine says no:

```bash
useml monitor examples off   # on, or status; [monitor] examples = false in the machine config
```

The agent applies it at its next push, without a restart (the same for `useml monitor
code on|off`). The cards themselves are kept fresh by the agent: it runs the project's
own Python (the one its last experience ran with, or the one of `useml project cards`) to
read them again when they are more than an hour old — in the background, one project at
a time, its output in `<useml>/monitor/cards.log`. What is sent: 3 records per dataset by default, each once
(`examples/<hash>.json` in the private dataset, in the same commit as the run records, a
push carrying 2 MB at most); texts masked like the rest; read back only when a card is
drawn. Turning it off stops sending; delete the `examples/` folder of the dataset on
Hugging Face to remove what was kept.

**Masked in every text** (log, errors, configs, results): the home folder becomes `~`,
project folders `<project>`, useml and data folders `<useml>` / `<data>`, the hostname
`<host>`, your user name `<user>`, and every string of `redact` `<redacted>`.

`useml monitor snapshot` prints the exact JSON that would be sent. The log is the field to
remove first on a sensitive project: it holds whatever your code prints.

## useml setup, and changing a setting

Each machine card has a **useml setup** button, which also says the machine's health
(`✓ setup OK`, `! 2 to look at`, `✕ 1 to fix`). It opens:

- **Health**: the result of `useml check` on that machine — config keys, folders (writable,
  free space, not left in the home), caches, store budget, datasets, experiences that
  died, tmux — each problem with the command that fixes it, and a copy button;
- **State**: the version, the store and its budget, processed tables, datasets,
  downloads, caches left in the home folder, the download policy.

Below, the **settings** of the machine. Click one (or type a key), give a new value: the
page writes the command to run **on the machine**, with a copy button:

```bash
useml settings set monitor.log_lines 50
```

The dashboard never changes anything by itself: it only composes the command. Nothing is
sent to the machine.

## Projects

The **Projects** tab groups runs by project and method, keeps them after machines are
off, and shows versions, an ablation map, correlations and curves side by side:
[projects.md](projects.md).

## Curves while a step runs

Nothing to add when the step already shows its numbers: the postfix of a tqdm bar
(`bar.set_postfix(loss=loss)`) and printed lines such as `epoch=3 loss=0.23` or
`Epoch 3/10 - loss: 0.2310 - accuracy: 0.9120` become curves, and the outermost tqdm bar
is the progress ([exp.md](exp.md), "Curves and progress without ctx"). To choose exactly
what is drawn:

```python
def train(dataset, model, epochs: int, *, ctx):
    for epoch in range(epochs):
        ...
        ctx.metric(epoch, loss=loss, val_accuracy=accuracy)   # only these are drawn
```

Runs started before useml 1.4 have no curves unless they called `ctx.metric`: the
numbers were never written down.

## Security

- **Who can open the dashboard**: Hugging Face checks it — the Space is private.
- **Who can feed it**: agents send their Hugging Face token; the dashboard checks once
  with Hugging Face that it belongs to the Space's owner (or the owner's organisation),
  then keeps only a hash of it in memory for 10 minutes.
- **Changing a setting**: the page shows a command; you run it on the machine. No action
  travels from the dashboard to a machine.
- **What the page keeps**: names given with the pencil, pins and the refresh interval stay
  in your browser (local storage); nothing about them is sent anywhere.
- **What the dashboard can make an agent do**: only send a snapshot (full or light). There is no command
  to run, stop or change anything: even someone controlling the Space could not act on
  your machines.
- **What is stored**: the live state is not: it lives in the Space's memory, and agents
  send it again within a minute after a restart. The records of finished runs of a
  project are, in a private dataset that only the Space writes to, with a token limited
  to it ([projects.md](projects.md)).
- **Downloads policy**: the agent is its own process with a single connection; it never
  competes with an experiment's downloads.

## The Space's dashboard, without signing in (for you or an AI assistant)

```bash
useml monitor view                         # http://127.0.0.1:8790/?token=…, read only
useml monitor view --html path/index.html  # a page being written, on the real data
```

`view` serves the page on this computer and fetches its data from your private Space
with the Hugging Face token this machine already has (the agent's). The token stays in
that process: the page, and an assistant driving a browser, never see it. Read only: it
passes on "ask every machine now" and refuses the rest (forgetting a machine). Like
`serve`, the address holds a random key; another program or page of this computer
cannot read through it. An AI assistant with a browser (Claude Code's, for instance)
opens the printed address to look at the dashboard the way you see it.

## Without Hugging Face

```bash
useml monitor serve                # the same dashboard on 127.0.0.1, with this machine's agent
ssh -L 8765:127.0.0.1:8765 <server>   # then open the printed URL on your laptop
```

`serve` prints a URL with a one-time token; nothing leaves the machine.
