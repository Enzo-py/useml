# Changelog

What changed in each version of useml, the most recent first. Each version is also a git
tag (`v2.7.0`) and a release on [PyPI](https://pypi.org/project/useml/#history).

"To do" lists what a version asks of you after `pip install -U "useml[monitor]"`.

## 3.0.0 (in progress) — first step

A live dashboard that costs nothing when nobody looks, and a code base without silent
failures. Breaking changes are allowed in 3.0; each one is listed here.

Projects and runs (the last ATIA needs)
- One step, N models × M benchmarks: `{model}` in a score pattern
  (`evaluate.{model}.{benchmark}.{metric}`) makes each model a row of the tables (rows
  `<run>~<model>`; a declared method's name gives the row that method). No run per model.
- Where a value read from the store comes from: entries written by a step are signed
  (`meta["_by"]`: experience, step, commit); entries a step reads without computing them
  are listed in its `done.json` and in the run's record (`cached`). Shown by
  `useml info run` and on the dashboard ("Read from the store").
- Tables drawn as images keep their numbers: a figure with `ax.table` is saved with
  `<name>.table.json`; `exp.record` copies the `.json` written beside a PNG/SVG; both join
  the run's results. A pandas DataFrame returned by a step is saved as JSON and read back.
- A model's card on the dashboard: the Modeling page's catalogue links each config to its
  card (display name, role, description, paper, URL, licence, BibTeX to copy, what it reads
  and who reads it, best scores, runs).

Monitor
- A look of its own, "Figure": the dashboard reads like a paper's figure page. White (or
  near black in dark mode), tables drawn as booktabs (a rule above, under the head, at the
  end), curves with real axes and ticks, blue for what runs, vermilion only for what
  needs you. Titles in Inter Tight, text in Inter, values in Roboto Mono, carried inside
  the page (static/fonts.css, SIL OFL): no request to a font service.
- Home opens on its content (it stayed empty until another tab was clicked).
- The charts of a project (evolution, curves, factor scatters) have their axes, and keep
  their text at its size on wide screens.
- The page is live: a change on a machine (a step, a log line, a point of a curve, the
  progress bar) shows within a second or two, without reloading. The page asks
  `/api/watch?since=<rev>`, held until something changes, and gets only the machines
  that changed.
- Two paces, chosen by the dashboard. Someone watching: each agent checks its
  experiences every `live_interval` s (1.5) and sends what changed. Nobody watching: one
  exchange a minute, a sign of life. Opening a page switches every agent at once.
- One connection per machine: the agent keeps ONE outgoing HTTPS connection open
  (keep-alive, through `HTTPS_PROXY` if set) and repeats one request, `POST /agent/sync`.
  No port, no second thread. A network that cuts long requests is detected: the agent
  asks for shorter holds.
- Differential pushes: a patch of what changed since the dashboard's copy (a new log
  line, the new points of a curve), not the whole snapshot. The whole snapshot only when
  the dashboard lost its copy (a restart).
- The page's source is split: `index.html`, `static/monitor.css` and ten scripts by
  subject. The dashboard still sends it as one document.
- Breaking: `[monitor] min_interval` is gone; `live_interval` (seconds, 0.5 to 10)
  replaces it. The auto-refresh menu (5 s … 1 min) becomes live / paused.
- Agents of useml 2 keep working with a 3.0 dashboard (`/agent/wait`, `/agent/push`).

Daemon (`useml daemon`, see `useml docs daemon`)
- One useml per machine, in the background: one process, one thread, no port. It runs
  the monitor agent for EVERY project of the machine, wherever an experience was
  launched from (before: the projects under the folder the agent was started in).
- Projects register themselves the first time one of their experiences runs
  (`[daemon] auto_add = false` to turn off), or by hand: `useml daemon add | remove | ls`.
- `useml daemon start | stop | restart | status | logs`; `status` says whether a page
  is watching (live) or not (idle), the last push and the projects.
- `useml daemon install`: started with the machine by systemd (user service) or launchd.
  When the service manager refuses (no systemd user session over ssh), `install` says why
  and leaves nothing half-installed.
- Its duties, each at its own pace: every minute, a run whose processes are all gone (a
  reboot, a killed supervisor) is marked `died` and announced with `[exp] notify`, once;
  every hour, the store beyond `[store] max_size` is collected down to it (pinned entries
  and precious spaces kept). `useml daemon status` shows what each did last;
  `[daemon] watch_runs = false` / `store_gc = false` turn them off.
- Breaking: with `[store] max_size` set and the daemon running, the store is now collected
  automatically (before: only by `useml store gc`).
- Breaking: `useml monitor start | stop | status` are now the daemon's; its log is
  `<home>/logs/daemon.log` (was monitor.log), its pid `<home>/daemon/useml.pid`, its tmux
  session `useml` (was `useml-monitor`).

Errors and logs
- Every error useml raises on purpose is a `useml.UsemlError` (`useml.errors`): `UsageError`,
  `NotFoundError`, `ExperienceError`, `DataError`, `DownloadError`, `StoreError`,
  `MonitorError`, `ConfigError`, `DatasetError`… Each keeps its former built-in type, so
  `except ValueError` / `KeyError` / `RuntimeError` still catch it.
- The `useml` command prints such an error as one line (exit code 2) instead of a
  traceback; `USEML_DEBUG=1` shows the traceback, and the debug lines of the library.
- No silent failure: a file useml wrote that exists but cannot be read (state.json,
  done.json, checkpoints/index.json, blocks.json…) gives a warning that names it and says
  what useml does instead. Every `except Exception` that swallowed an error now logs it.
- The library speaks through `logging` (logger `useml`), no longer through `print`
  (the CLI's own output, run logs and progress lines stay as they are).
- A half-written last line of `metrics.jsonl` no longer drops the whole curve.

Runs made elsewhere (the migration of an existing project)
- `exp.record(name, results=, factors=, figures=, step=)`: a run made by hand in a
  notebook or a script, kept like any run. The notebook's code (or the script) is
  fingerprinted and the git state recorded.
- `exp.adopt(folder, outputs=, config=, loader=)`: a folder of the former system read
  as a useml experience (`legacy/<name>`), without changing or copying it. `exp.get`
  loads its files by suffix, with your loader, or into the model a config builds.
- `useml exp import` (`exp.import_legacy()`): every former experience adopted at once,
  dated and with its commit when it says them; `--store SPACE` (`exp.import_store`)
  brings the JSON cells of a store space as one run.
- A run's record says where it came from: `origin` (recorded, adopted, imported),
  `imported` (date, commit) and `source` (the notebook). The dashboard shows them.

Configs
- `{exp: "experience/step"}` in a config: the output of an experience (a trained
  encoder, an adopted checkpoint).
- `calls:` in a config: methods called once the object is built
  (`use_edge_model: {exp: …}`).
- `config.catalogue()` / `useml config catalogue`: every config, run or not, with its
  constructors, what it reads and who reads it. The dashboard's Modeling page lists it.
- `meta:` accepts the fields of a model card: `description`, `role`, `paper`, `url`,
  `license`.
- Breaking: `calls` and `exp` are reserved words in a config (a constructor parameter of
  that name must be renamed, or passed through a nested node).

Paper and projects
- Paper tables: runs tagged `paper="tab3"` (with `label`, `cite`) make a table of the
  paper; `useml project paper [tab3] [--latex|--markdown]` lists them and writes the table
  (best in bold, second underlined); the dashboard's project page shows them, a row
  opening its run.
- Anonymous exports: `--anonymous` (and a checkbox on the dashboard) drops cites and
  internal names (our methods become "Ours"); `useml project export --anonymous` too.
- Several projects in one repository: a sub-folder with its own `useml.toml` is a
  project, and takes what it does not declare from the folders above (configs…).
  `useml project ls` lists them.

Fixes
- The time left no longer says "should end any moment" when a step has already run longer
  than last time (its bar at 53 %): no estimate then.
- `exp.bundle` of an adopted experience copies the files it points to into the bundle.
- The latest runs of a project show each run's own main result when it lacks the
  method's (a run recorded by hand).

Code
- Documentation site: `mkdocs.yml` and a GitHub Pages workflow (`.github/workflows/docs.yml`)
  built from the same files as `useml docs`. `uv.lock` is committed.
- `cli.py`, `info.py`, `projects.py` and `exp/_blocks.py` are packages of small modules;
  their public names are unchanged.
- Tests pass on any machine (pytest's /tmp, running as root, short host names); the
  `test` extra installs what the suite imports. CI on GitHub Actions: Python 3.10 to 3.12,
  Linux and macOS, plus a job with PyTorch.

To do (when released): `useml monitor deploy` (the dashboard), then on each machine
stop the old agent (`tmux kill-session -t useml-monitor`, or kill the pid in
`<home>/monitor/agent.pid`) and `useml daemon start` (or `useml daemon install`); replace `min_interval` by
`live_interval` in `[monitor]` if you set it.

## 2.9.6 — 2026-12-04

When a running experience should end.

- Dashboard: a running experience shows its time left and the clock time it should end
  (`~12 min left · ends at 14:05`), on its card, its row and its panel. `useml info`
  shows it too.
- The current step counts from its progress bar (its speed over 20 s or more), or else
  from the time it took last run; each later step adds the time it took last run. When a
  later step has never run, the time is a minimum (`≥ 2 min left`).

To do: `useml monitor deploy` (the page), then `useml monitor stop && useml monitor start`
on each machine. Runs started before the update show no estimate.

## 2.9.5 — 2026-12-02

An opened block drawn as a paper draws it.

- An input of an opened block that was drawn outside it (a tensor named, a slice, a part
  of a split) keeps its slab, under its name.
- An output object (a dict) of an opened block lists all its fields, also the ones the
  block only passes on; those come straight from their input.
- The arrows that go around the boxes take their lanes in the order of their targets: two
  of them no longer cross.

To do: `useml monitor deploy` (the page). Nothing to run again: it works on the runs
already kept.

## 2.9.4 — 2026-12-02

A Home and a Docs tab in the dashboard; figures closer to a paper's.

- Dashboard: a **Home** tab, the default: the runs that need attention, the 3 projects
  with the most recent runs, the machines. The Live view moves to `#/live`.
- Dashboard: a **Docs** tab shows useml's documentation, read from the package itself
  (deploy sends its pages to the Space as they are).
- New `useml.figure.tensor(x, "Z")`: draws a value as a slab with its name and shape; the
  arrows to the blocks that use it leave from it. Nothing is computed.
- New `useml.example(..., truth=...)`: the ground truth, drawn under the outputs, outside
  the model: what the task asks for.
- An output made of several fields (a dict) is drawn as one object, its fields in rows;
  several values from one block to another travel on one arrow.
- A block that returns a tuple draws each of its outputs from what made it inside (a
  block, a slice). Needs a new run to show.
- The step's example shows the ends of the step only, and goes to the first input drawn
  (not a hidden input, not a mask). A block's `hidden=` inputs stay hidden when it is
  opened.
- A slice shows the part left (grey) next to the part kept, and says "keeps 8 of 9".
- Arrows that go back to a block on the left go around over the top; arrows between small
  boxes inside a box go under them. No arrow crosses a name.

To do: `useml monitor deploy` (the dashboard and its docs), then `useml skill install`
again where it is installed, and restart each agent (`useml monitor stop && useml monitor
start`).

## 2.9.3 — 2026-12-02

What the data becomes between the blocks, drawn; a figure easier to read.

- New `useml.figure`: `split`, `pool`, `concat`, `regions`, `op`. Each returns what the plain
  code returns and names the operation for the figure: a tensor drawn as a slab cut into
  coloured parts, a pool as a slab flattened, an image with its regions framed (a real
  image, shared only with the group "examples").
- With PyTorch, the operations between blocks are seen without writing anything, while a
  step traces its first calls: a slice, a split, a cat, a mean over a dimension, `a + b`
  between two blocks' outputs. `relu`, `.float()`, `reshape` let the arrow through.
  `USEML_FIGURE_WATCH=0` turns it off. An operation is drawn, never versioned.
- A value given to three blocks or more (a mask) is named once under the figure;
  `@block(hidden=("mask",))` leaves an argument out of a block's arrows.
- An arrow that skips columns goes around the boxes instead of through them.
- The protocol table ends with an "oracle baseline" row: on each column, the best score of
  the reference methods.
- The dashboard no longer loses a click made while it refreshes, and shows a bar while a
  click waits for data.
- Fixed: a private Space opened on huggingface.co stayed empty in a browser that blocks
  third-party cookies (the page now sends its signed key with each request).
- Fixed: `useml monitor view` dropped requests (useml's network guard allows one
  connection at a time); they now go one after the other.
- The skill has a step-by-step section on the figure: blocks, roles, tools, examples,
  `useml.figure`, how to check it.

To do: `useml monitor deploy` (the page), then `useml skill install` again where it is
installed. The operations appear in the runs made with this version.

## 2.9.2 — 2026-12-02

The figure draws the model alone, like a paper.

- New figure choice `draw`: the whole step, or one model alone. Alone, what comes from
  the step's other blocks becomes the model's inputs, and the model is drawn in its frame.
  The Modeling page opens on the model alone.
- The inputs that configure a call (a random generator, a device, a plain number or word,
  a list of numbers) are left out of the figure. The option `all inputs` shows them.
- A block made of PyTorch layers names them under its attribute: `head · MLP
  128→128→1`, `embed · Linear → LayerNorm`.
- Fixed: a dict returned by a block and read later by another one was labelled with the
  name of its first key. It now carries the name of the block's output.

To do: the label fix applies to the runs made with this version; runs already kept keep
their old label.

## 2.9.1 — 2026-12-02

The dashboard seen without signing in; every number of a report kept.

- `useml monitor view`: the private Space's dashboard on 127.0.0.1, read only, with this
  machine's Hugging Face token (the page never sees it). For you, or an AI assistant with
  a browser. `--html FILE` serves a page being written, on the real data.
- Fixed: a run kept only the first 400 numbers of its reports, silently. It now keeps up
  to 5 000 (all steps together), and says how many more there were (`useml info run`,
  the run's page).
- The skill tells assistants about `useml monitor view`.

To do: `useml monitor resend` on each machine, so that runs already kept get their
missing numbers; `useml skill install` again where it is installed.

## 2.9.0 — 2026-12-02

A model drawn like a paper's figure; useml's skill for AI assistants.

- The Modeling page opens on the figure of the model: the step where data goes through
  its blocks, ready for a paper. The PyTorch modules come under it, as details.
- New figure option `layers` (on by default): each block shows its parameter count and
  its layers as small boxes, in the order of the code (`Conv2d 3→32 k8 → Encoder layer
  ×6`), taken from the PyTorch module of the same class. Nothing to declare.
- In the model panel, each declared block shows its doc, what it takes and gives (with
  shapes), its settings, its tools and the functions it calls; its PyTorch modules are
  listed three levels deep, a click draws them as boxes.
- `useml skill install` writes useml's skill (SKILL.md) in `.claude/skills/useml/` of the
  project, `--user` in your home; `useml skill status` says where it is and whether it is
  current; `useml check` flags a copy older than the useml installed.
- Convolutions read `3→32 k8` instead of `3`.

To do: after an upgrade, `useml skill install` again where it is installed (`useml check`
says so).

## 2.8.1 — 2026-12-02

The model panel knows the blocks; the baselines next to the ablation table.

- The model panel (the PyTorch modules a step returned) draws a module whose class is a
  declared block under the block's name, with its role, `×N`, `shared`, and its doc on
  hover. The plain PyTorch modules inside it stay folded until clicked. A link leads to
  the figure of the blocks.
- Under the ablation table, one row per reference method (a method whose `status` says
  "reference" or "baseline"): its best score on each column, from any of its runs. It is
  kept in the LaTeX and Markdown copies.
- Fixed: on a Mac trackpad, a sideways swipe in a wide table went back in the browser's
  history instead of scrolling the table.

## 2.8.0 — 2026-12-01

Steps run again when you say so; dicts followed again.

- `revision=` on an experience (`exp.experience(name, revision=2)`) or on a step
  (`e.step(train, model, revision=2)`) is part of the fingerprint: raise it after a change
  of code that matters, and those steps (and the steps that read them) run again, once.
  Without it, fingerprints are unchanged.
- `useml exp rerun <name> [step]` (or `exp.open(name).rerun(step)`): a step and the steps
  that read it run again, once, even if the declaration did not change. Former folders
  are set aside as `steps/<name>.stale-<date>`, never deleted.
- When a finished step is skipped although its function's code changed, the log says how
  to run it again.
- Fixed (since 2.7.0): a dict returned by a block was no longer followed, so a list of
  records made by a block (`collate([prepare(x) for x in batch])` with dicts) drew no
  arrow. The error was dropped silently; useml's tests now run with
  `USEML_STRICT_BLOCKS=1`, which raises such errors instead.

## 2.7.0 — 2026-12-01

Data followed through lists and dicts, examples from a step, shared repeats.

- A block that returns a dict (or a tuple) made of what its inner blocks returned:
  `return {"hidden": h, "score": self.scorer(h)}` draws an arrow from each inner block to
  the block's output, labelled with its key. Those values are no longer outputs of the
  step. A value taken out of that dict later comes from the block that returned it.
- A list (or a dict) of values made by a block, given at once to another block, is
  followed: `collate([prepare(x) for x in batch])` draws `prepare → collate`.
- `useml.example(input=..., output=...)`, called in a step, shows what the blocks'
  arguments do not hold (the truth next to the prediction) at the ends of the figure.
- In a graph example, a node `{"label": "Bob", "ok": False}` or an edge
  `(0, 1, "follows", True)` is drawn green (right) or red (wrong).
- `@useml.block(repeat=3, shared=True)`: the same weights applied again, drawn as one box
  with a loop, instead of a stack of distinct layers.
- Fixed: the settings of a block inside another one counted in the step that called
  them, not in the step that built their parent (`train.encoder.layers` next to
  `build.network.encoder_layers`). They now count where their parent was built.
- Fixed: two runs of one declaration with different block code were merged into one row
  "×2"; the figure could show the older one. The options of `block` (`role`, `repeat`,
  the `example` function…) are now part of its version, and the figure shows the latest
  run.
- The figure fits the width of the page; its export keeps its real size.

To do: the options of a block change its version once (the figure's options only).

## 2.6.0 — 2026-12-01

A figure of the blocks, ready for a paper.

- Each step's declared blocks are drawn as a figure: inputs on the left, blocks in the
  order the data goes through them, outputs on the right, the main path in bold, the
  name and shape of each value on its arrow. A block that holds all the others is opened
  and drawn as a frame. Export as SVG or PNG, and a caption to copy.
- New options of `@useml.block`: `role` (colour and tag), `tools` (a tray of tools under
  the block), `repeat` (a stack marked ×N, or the name of the setting that holds N),
  `example` (a real input and output at both ends), `figure=False`.
- Previews show image tensors (3×H×W, H×W×3, or a batch: the first one) as thumbnails,
  and graphs (`{"nodes": [...], "edges": [...]}`) as graphs.
- The examples kept by blocks travel like dataset examples: only with the share group
  `examples`, each once.

## 2.5.0 — 2026-12-01

Examples on by default, cards refreshed by the agent.

- The agent reads its share settings again at each push: `useml monitor examples|code
  on|off` apply without a restart.
- Real records of the datasets are sent by default; `useml monitor examples off` keeps
  them on the machine.
- The agent reads the dataset cards again, in the project's own Python, when they are
  more than an hour old.

To do: restart the agent once (`useml monitor stop`, then `useml monitor start`).

## 2.4.0 — 2026-12-01

Declared score patterns.

- `useml project scores add "report.{benchmark}/{task}.{metric}"` says which result keys
  are benchmark scores instead of guessing. Other `{names}` become settings of the score;
  a key no pattern fits is not a score. `useml project scores check` shows what each
  pattern takes and what is left.
- The patterns apply to the runs already kept.

## 2.3.0 — 2026-11-30

A benchmark holds its tasks.

- Scores `news/search` and `news/topic` are the benchmark `news` with two tasks: one tile
  per benchmark, its tasks listed with their best score, a page with one row per model.
- `useml info bench <p> <benchmark>` puts its tasks side by side.

## 2.2.0 — 2026-11-30

A dataset's card lives in its driver, with real records.

- `ds.load(name).card` returns the driver's card, completed with its size and a few real
  records. `ds.Card` gains `kind`, `use`, `size` and `examples`.
- `useml project cards` writes the cards of the project's datasets for the dashboard.
- Real records become small previews (thumbnails, short texts, array shapes) and leave
  the machine only with the share group `examples`, each once.

## 2.1.0 — 2026-11-30

Cards for datasets and benchmarks.

- `useml project card <name>`: what a dataset or a benchmark is (description, use, kind,
  size, example, task, main metric, licence). The dashboard draws them in colour.
- `useml project not-bench add <glob>` sets apart result groups that are not benchmarks.

## 2.0.0 — 2026-11-29

The blocks of a method, declared in the code.

- `@useml.block` on a class or a function declares a part of the method. useml records,
  per step, how values flow between blocks, their types, each block's `__init__`
  settings (as factors), its doc and the hash of its source.
- The dashboard draws the flow, a block's versions with the best score of each mix of
  versions, and its source and diff. The source leaves a machine only with
  `useml monitor code on` (off by default).
- Declared protocols: every model evaluated alike, in one table.
- `useml info protocol`, `useml info code`; MCP tools `useml_protocol`, `useml_code`.

Breaking: a model's classes are no longer hashed one by one; declare the parts that
matter with `@useml.block`.

## 1.9.1 — 2026-11-28

- Benchmarks as a grid of tiles; a step's components as tiles; a model drawn as nested
  blocks, its width following its size.

## 1.9.0 — 2026-11-28

- When a step returns a PyTorch module, the run records its tree of blocks (names,
  classes, parameter counts, dimensions; repeats folded). The schema and `useml info`
  show it.

## 1.8.0 — 2026-11-28

- Method pages draw the method: data → steps and their components → benchmarks. What
  varies across runs is coloured; a chosen run fills the boxes with its values.

## 1.7.0 — 2026-11-28

- An ablation table that reads like a paper's (✓/× components, scores by benchmark and
  metric, best in bold), exported as LaTeX or Markdown.
- Benchmarks read from result keys or run names, each with its sheet.

## 1.6.1 — 2026-11-27

- A readable ablation map: runs split into families, at most 8 factor columns, identical
  columns merged.

## 1.6.0 — 2026-11-27

- A method's Evolution: each run's main result, the best so far, what each new best
  changed. Reports of any size read as a searchable table. `useml monitor resend`.

## 1.5.0 — 2026-11-27

- `useml info`: machines, runs and projects as short text, for people and AI assistants.
- `useml mcp`: the same views as read-only MCP tools.
- The machine identifier no longer changes with the network.

## 1.4.1 — 2026-11-26

- Project pages show the runs going on now. `useml monitor stop` then `start` works
  right away.

## 1.4.0 — 2026-11-26

- `useml project init` proposes a `[project]` from the experiences that exist; commands
  edit it line by line.
- Live curves without `ctx`: tqdm postfix, printed `name=value` lines.

## 1.3.0 — 2026-11-26

- Projects declared in the repository: every finished run kept with its factors and
  results; the dashboard shows versions, an ablation map, correlations and curves.
- `useml check` gives the command that fixes each problem.

## 1.2.0 — 2026-11-26

- `useml.monitor`: a private Hugging Face Space as dashboard, fed by one agent per
  machine (outgoing connections only, configurable sharing, paths masked).
- `useml settings`.

## 1.1.0 — 2026-11-18

- `useml.datasets`: dataset drivers, declared once, prepared once, loaded by name.

## 1.0.2 — 2026-11-18

- The documentation is installed with the package: `useml docs [topic]`, and a
  `SKILL.md` for AI coding assistants.

## 1.0.1 — 2026-11-18

A full rewrite: six modules that each import on their own.

- `paths`: one cache root per machine. `hub`: one gate for downloads. `store`: a
  key/value cache with a disk budget. `data`: datasets processed once, loaded by name.
  `config`: YAML trees of constructors. `exp`: experiences run in the background.
- `useml init` and `useml check`.

Breaking: the 0.x API (vault, sessions, template trainer) is gone.

## 0.0.1 – 0.3.2 — 2026-04-23 to 2026-05-11

An earlier design (a vault of code snapshots, sessions, a template trainer), replaced by
1.0. Not compatible with 1.x.
