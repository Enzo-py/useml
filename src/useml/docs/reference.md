# Reference

## Machine config: `~/.config/useml/config.toml`

(`$USEML_CONFIG` names another file; `$XDG_CONFIG_HOME` is respected.)

```toml
root = "/data/me/useml"            # the cache root of this machine

[env]                              # caches placed elsewhere than under the root
HF_HOME = "/data/shared/hf"

[hub]
parallel = false                   # true: allow parallel downloads

[store]
root = "/data/me/useml/store"      # default: <root>/store
max_size = "450GB"                 # the budget of `useml store gc`

[data]
root = "/data/me/useml/data"       # default: <root>/data
max_size = "300GB"                 # refuse to write a table beyond this

[datasets]
root = "/data/me/datasets"         # default: <root>/datasets

[monitor]
space = "<you>/useml-monitor"      # see monitor.md for every key
machine = "gpu-a"
share = ["status", "steps", "progress", "errors", "metrics"]

[exp]
root = "/data/me/experiments"      # used when the project does not set one
notify = "my-command"              # run when an experience ends or crashes
```

Sizes accept `B`, `KB`, `MB`, `GB`, `TB` (binary units): `"450GB"`, `"1.5 TB"`.

Edit it with `useml settings` rather than by hand: comments and order are kept, the
previous file is saved as `config.toml.bak`, unknown keys and wrong types are refused.

```bash
useml settings edit                            # one by one, then `useml check`
useml settings show                            # every known key, its value and meaning
useml settings get monitor.share
useml settings set monitor.share '["status", "steps", "errors"]'
useml settings set env.HF_HOME /data/shared/hf
useml settings set monitor.label 'GPU server'  # the name shown on the dashboard
useml settings unset store.max_size
```

Values are TOML (`50`, `true`, `"text"`, `["a", "b"]`); a bare word is a string.

## Project settings

Either `useml.toml` at the project root:

```toml
[config]
root = "configs"
packages = ["mypkg"]
kinds = {model = "models"}
default_kind = "model"
pythonpath = ["."]

[datasets]
packages = ["mypkg.drivers"]       # where dataset drivers are registered
root = "data"                      # optional

[exp]
root = "experiences"
```

or the same tables under `[tool.useml.config]` and `[tool.useml.exp]` in
`pyproject.toml`. Paths are relative to the file. The nearest file above the current
folder wins.

## Environment variables

| Variable | Effect |
|---|---|
| `USEML_ROOT` | the cache root (overrides `root`) |
| `USEML_CONFIG` | the machine config file |
| `USEML_NO_AUTO=1` | `import useml` changes nothing (call `paths.apply()` and `hub.apply_configured_policy()` yourself) |
| `USEML_STORE_ROOT` | the store folder |
| `USEML_DATA_ROOT` | the processed-data folder |
| `USEML_DATASETS_ROOT` | the datasets folder |
| `USEML_EXP_ROOT` | the experiences folder |
| `USEML_CONFIG_ROOT` | the config folder (no type package) |
| `USEML_NO_TMUX=1` | never start runs in tmux |

`USEML_NO_AUTO_METRICS=1` turns off reading curves and progress from tqdm bars and
printed lines ([exp.md](exp.md)).

## Commands

| Command | What it does |
|---|---|
| `useml init [--root DIR] [--store DIR] [--yes] [--no-machine] [--no-project]` | set up the machine and the project; adds, never overwrites |
| `useml check [--measure] [--json]` | check that everything is in place; each problem with the command that fixes it |
| `useml docs [topic] [--path]` | read this documentation |
| `useml settings show` / `get <key>` / `set <key> <value>` / `unset <key>` | read and edit the machine config, keeping comments |
| `useml settings edit [section]` | walk the settings one by one, then check the machine |
| `useml paths` | every cache variable, before and after |
| `useml hub ls [--refresh] [--json]` | recorded downloads |
| `useml hub get <uri> [--dest DIR] [--extract] [--refresh]` | download, print the path |
| `useml hub status` | which layers of the download policy hold |
| `useml hub scan [--move] [--apply]` | caches left in the home folder |
| `useml hub watch [--pid N] [--max-connections N] [--interval S] [--sustained N] [--no-kill] [-- command]` | the external network monitor |
| `useml store info` / `spaces` / `usage [--days N]` | store size, spaces, daily hits |
| `useml store check [--deep] [--repair]` | inconsistencies |
| `useml store gc [--max-size S] [--older-than DAYS] [--space S] [--include-pinned] [--include-precious] [--apply]` | clean |
| `useml store move <dest> [--delete-source]` | move the store |
| `useml store unpin <owner>` | release pins |
| `useml data ls` / `tables` / `info <name>` / `jobs` / `follow <job>` / `rm <name> [--table]` | processed datasets |
| `useml datasets ls` / `info <name> [--split S]` / `prepare <name> [--force]` / `check <name>` | datasets and their drivers |
| `useml monitor snapshot [--light]` / `serve [--port N]` / `deploy [--space ID] [--no-history]` / `start` / `stop` / `status` | the private dashboard and its agent |
| `useml project show` / `runs` / `export [--format md\|json] [--anonymous]` | this project: methods, datasets, runs (`--anonymous`: no names, for a double-blind submission) |
| `useml project ls` | the projects of this repository (one per `useml.toml`) |
| `useml project paper [TABLE] [--latex\|--markdown\|--json] [--anonymous] [--results K,…]` | the runs tagged `paper=TABLE`, and the table written back |
| `useml info code <project> <block> [--against HASH]` | a block declared with `@useml.block`: its versions across runs, its source, a diff |
| `useml info protocol <project> <protocol>` | a protocol's table: every model at its best run, evaluated alike |
| `useml info [project <name> [-m M] \| run <ref> [--code] \| exp <machine>:<name> \| machine <m>] [--local] [--json]` | runs, projects, machines in few words; read only ([info.md](info.md)) |
| `useml mcp` | the same views as MCP tools for AI assistants |
| `useml monitor view [--port N] [--html FILE]` | the private Space's dashboard on 127.0.0.1, read only, without signing in to Hugging Face in the browser |
| `useml skill install [--user]` / `status` | write useml's skill for AI coding assistants in `.claude/skills/useml/` of this project (or of your home, `--user`); `useml check` says when a copy is older than useml |
| `useml monitor code on\|off\|status` | send the source of the declared blocks to the private dashboard (off by default) |
| `useml monitor resend` | send every run record of this machine again (fills records kept by an older useml) |
| `useml project init [--yes] [--name N]` | propose a `[project]` from the experiences that exist; `--yes` writes it (additions only) |
| `useml project describe <text>` / `focus <method>` | the description, the method you work on |
| `useml project method add\|set <name> [-d TEXT] [-s STATUS] [-e GLOB…] [-r RESULT]` / `method rm <name>` | the methods (`-r`: the result its runs are ranked by) |
| `useml project dataset add\|rm <name>…` | the datasets of the project |
| `useml project card <name> [--title --description --use --kind --size --task --metric --dataset --example --image --url --license] [--rm]` | describe a dataset or a benchmark for the dashboard; without options, show its card |
| `useml project cards` | read the cards of the project's datasets from their drivers, with a few real records, for the dashboard (run it in the project's environment) |
| `useml monitor examples on\|off\|status` | send those real records to the private dashboard (on by default; applied at the next push) |
| `useml project scores [list\|add <pattern>…\|rm <n>\|check]` | which result keys are benchmark scores (`report.{benchmark}/{task}.{metric}`; other `{names}` are settings); `check` shows what each pattern takes on the kept runs |
| `useml project not-bench add\|rm <glob>…` | result keys that are not benchmarks (`train*`, `splits`) |
| `useml project protocol show` / `add\|set <name> [-f MODULE:FUNCTION] [-k evaluation\|processing] [-a KEY=VALUE…] [-m METRIC…] [-b GLOB…] [-d TEXT]` / `rm <name>` | protocols: one way to evaluate or process data for every model; `projects.protocol(name)` is the step |
| `useml project phase <phase> [GLOB…]` | put steps in a phase (datasets, processing, modeling, training, evaluation, custom); no glob: back to the guess |
| `useml config ls` / `describe <name>` / `show <name> [k=v ...]` / `find <hash>` | configs |
| `useml exp ls` / `show` / `follow` / `log [-n N]` / `run [--no-follow]` / `stop [--now]` / `why` / `attach` / `stack` `<name>` | experiences |
| `useml exp rerun <name> [step] [--no-follow]` | run a step and the steps that read it again (all steps without a name); former folders set aside |
| `useml exp bundle <name> [-o DIR] [--data auto\|rows\|none] [--archive] [--checkpoints] [--partial]` | standalone archive |
| `useml exp verify <bundle>` | check a bundle's checksums |

`python -m useml ...` works the same as `useml ...`.

## Python API at a glance

```python
import useml
from useml import paths, hub, store, data, config, exp
from useml import datasets as ds

paths.root(); paths.home(); paths.apply(); paths.diagnose()
hub.get(uri, dest=None, allow=None, ignore=None, extract_archive=False, refresh=False)
hub.adopt(uri, path); hub.ls(); hub.scan(); hub.move(path, apply=False)
hub.sequential(); hub.allow_parallel(); hub.status()

cache = store.open(); space = cache.declare("family/name", cost="expensive")
space.put(key, value); space.get(key); space.put_file(key, write, extension=".png")

data.processor(name, version=1, batch_size=32, dtype="float16", ignore=("device", "batch_size"), workers=4, load=None)
data.process(source, processor, name=None, batch_size=None, detach=False, dry_run=False, **params)
data.load(name); data.ls(); data.tables(); data.rm(name, table=False); data.jobs()

ds.load(name, split=None); ds.prepare(name, force=False); ds.ls(); ds.register(DriverClass)
config.load(name, kind=None, reload=False, overrides=None, **overrides)
config.load_raw(...); config.describe(name); config.find(hash)
config.create(name, obj); config.get_config(obj); config.diff(a, b)
config.use(root, packages=[...]); config.register(cls)
config.catalogue(kinds=None, resolve=False)    # every config, run or not

exp.experience(name, note="", run=True, detach=True, follow=True, gpu=None, method=None, tags=None, revision=None)
e.step(fn, *args, name=None, revision=None, **kwargs)
exp.open(name).rerun(step=None)                 # the step and what reads it, again
exp.get("experience/step"); exp.open(name); exp.ls(); exp.running()
exp.bundle(name, destination=None, data="auto", checkpoints=False, archive=False)
exp.record(name, results=None, factors=None, figures=None, step="record", method=None, note="", tags=None, source=None)
exp.adopt(folder, name=None, outputs=None, config=None, loader=None, results=None, method=None)
exp.import_legacy(folder=None, prefix="legacy", again=False, dry_run=False); exp.import_store(space, name=None)

@useml.block(name=None, doc=None, outputs=None, methods=None,
             role=None, tools=None, repeat=None, shared=False, example=None, figure=True, hidden=())
useml.example(input=None, output=None, truth=None)   # in a step: the ends of its figure; truth under the outputs
# between the blocks, drawn in the figure; each returns what the plain code returns
useml.figure.tensor(x, name, doc=None)                               # -> x itself, drawn as a slab named `name`
useml.figure.split(x, sizes, dim=-1, names=None, name=None)          # -> tuple of parts
useml.figure.pool(x, how="mean", dim=1, name=None)                    # mean|max|sum|min|first|last
useml.figure.concat(xs, dim=-1, names=None, name=None, stack=False)   # xs: list or {name: value}
useml.figure.regions(image, name=None, example=True, **boxes)         # box: (x0, y0, x1, y1)
useml.figure.op(kind, inputs, output, names=None, name=None, doc=None)
# USEML_FIGURE_WATCH=0: do not watch the PyTorch operations between blocks
```
