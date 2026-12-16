---
name: useml
description: Use when a project uses (or should use) the `useml` Python package — caches and downloads (useml.paths, useml.hub), the cache store (useml.store), dataset drivers (useml.datasets), datasets processed once and loaded by name (useml.data), YAML configs (useml.config), experiences run in the background (useml.exp), the parts of a method and its paper-style figure (useml.block, useml.figure: blocks, roles, tools, what the data becomes between blocks), `useml init` / `useml check`, or a run that crashed. Read before writing code that calls useml or before diagnosing a useml run.
---

# Working with useml

useml's full documentation is installed with it. Read the relevant guide before writing
code, instead of guessing the API:

```bash
useml docs              # list the guides and their folder
useml docs exp          # print one guide: quickstart, adopt, paths-and-hub, store, data, datasets,
                        # config, exp, monitor, troubleshooting, reference, faq
```

## First steps in a project

0. To know what runs, what failed and what each attempt gave, read `useml info` first
   (or the `useml_overview` MCP tool), then `useml info project <name> -m <method>`,
   `useml info run <id>`, `useml info exp <machine>:<name>`: short, read only, from every
   machine. Ask the user for context only when these do not answer. To see the dashboard
   itself (figures, tables), run `useml monitor view` in the background and open the
   address it prints in your browser: read only, no Hugging Face sign-in needed.
0. A project's methods, datasets and focus live in `[project]` of useml.toml
   (`useml docs projects`): start it with `useml project init` (show its proposal before
   `--yes`), change it with `useml project method add|set|rm`, `focus`, `dataset add|rm`
   rather than by rewriting the file; when a step lands in the wrong phase (datasets,
   processing, modeling, training, evaluation, custom), `useml project phase <phase> <glob>`; evaluate models
   through a declared protocol (`useml project protocol add <name> -f module:function -a k=v`,
   then `e.step(projects.protocol("<name>"), model)`; never change its fixed arguments in a
   run meant for the table) and read the comparison with `useml info protocol <project> <name>`; give each dataset a card in
   its driver (`card = ds.Card(title, summary, fields, kind, use)`; `ds.load(name).card`
   reads it with real records; then `useml project cards`; the agent refreshes them
   hourly; never change `useml monitor examples on|off` yourself: it decides whether data
   leaves the machine), a dataset without a driver and
   each benchmark a card by command (`useml project card <name> --description … --use …
   --kind … --example …`, and `--task … --dataset …` for a benchmark; `useml info project <p> --datasets` lists
   what lacks one; describe only what the code or the user tells you, never invent a
   dataset's content), and when the benchmarks look wrong (sections or settings taken for benchmarks),
   declare the shape of the result keys: `useml project scores add
   "report.{benchmark}/{task}.{metric}"` (other `{names}` become settings), then
   `useml project scores check` until what is left holds no score; declare the parts of a
   method and draw its figure as in "The figure of a method" below; `useml info code <project>
   <block>` (and `--against <hash>`) gives a block's source and what changed (only if the
   user turned on `useml monitor code on`; never turn it on yourself: it sends code to
   their private Hugging Face dataset); declare experiences with `method=` so their runs are grouped,
   and keep step arguments plain (named values, configs with overrides): they become the
   factors of the ablation map.
1. `useml check` — see what is set up and what is broken; each problem comes with the
   command that fixes it (show it to the user before running it). Change machine settings with
   `useml settings set <key> <value>` (keeps comments, refuses typos), not by rewriting the
   TOML file. If useml is not set up, propose
   `useml init` (it prints a plan and writes nothing until confirmed; it only adds, never
   overwrites). Do not run `useml init --yes` without the user's agreement.
2. `import useml` must come before torch / transformers / open_clip in entry points.

## The figure of a method

The dashboard draws each step as a figure for a paper (CVPR, NeurIPS style), from what
ran: the parts of the method as boxes, the data between them as arrows, what the data
becomes on the way. It is one of the main things useml is for: do it well. Full guide:
`useml docs projects`, sections "Blocks", "The figure" and "Between the blocks".

1. **Find the parts.** Read the model and the step. A block is what a paper draws as a
   box: an encoder, a fusion, a head, a retriever, a loss, a tool an agent calls, the data
   preparation. Usually 3 to 10 per step, plus the class that holds them (the model).
   Never each layer (`Linear`, `LayerNorm`): useml lists them inside their block.
2. **Declare each one** on its class or function:
   `@useml.block("image encoder", role="encoder", doc="A ViT: the image to 50 tokens.")`.
   - `role`: encoder, decoder, fusion, head, loss, tool, memory, router, input…
     (it gives the colour and the tag).
   - `doc`: one sentence, from the code or the user; never invent what it does.
   - `outputs="embedding"` names what it returns (a tuple of names for a tuple).
   - Type hints on the followed methods (`forward`, or the public methods).
   - Repeated layers: `repeat="layers"` (the setting holding the count), plus `shared=True`
     when the same weights are applied again.
   - An agent's tools: `tools={"search": "finds documents"}` on the block that calls them,
     or `@useml.block("search", role="tool")` on each tool function it calls.
   - `outputs=("scores", "embedding")` for a tuple: each output is then drawn from
     the inner block (or slice) that made it.
   - Real data at the ends: `example=True` on the block that wraps the model, or
     `useml.example(input={"photo": …}, output={"predicted": …})` in the step. Add
     `truth={"true segments": …}` to show the task: the ground truth is drawn under the
     outputs, outside the model.
3. **Draw what happens between the blocks** with `useml.figure`. Each function returns
   the same value as the plain code:

   ```python
   # Example 1: one code, three uses
   z = self.encoder(image)
   pose, shape = useml.figure.split(z[:, 0], [64, 64], names=("pose", "shape"))
   summary = useml.figure.pool(z, "mean", dim=1)
   return {"pose": self.pose(pose), "shape": self.shape(shape), "class": self.classifier(summary)}

   # Example 2: region A to model 1, region B to model 2
   a, b = useml.figure.regions(image, A=(0.25, 0, 0.75, 0.4), B=(0, 0.6, 1, 1))
   code = useml.figure.concat({"A": self.model1(a), "B": self.model2(b)})
   ```

   Also `useml.figure.op("cosine", {"query": q, "document": d}, score)` for any other
   step, and `z = useml.figure.tensor(self.encoder(image), "Z")` to draw a value as a
   tensor (a slab named Z, its shape) that the arrows leave from. Never `split` or
   `stack` a value only to draw it: the figure would show an operation the code does not
   do; `tensor` draws it as it is. With PyTorch, useml already sees slices, split/chunk, cat/stack, mean/max over a
   dim, and `+`, `*`, matmul between two blocks' outputs. Use these functions when the
   figure should name them (`pose` / `shape`), for numpy code, and always for image
   regions.
4. **Keep it readable.**
   - A value given to 3 blocks or more (a mask) is named once under the figure, on its own.
   - `hidden=("mask",)` on a block leaves one argument out of its arrows.
   - Arguments that configure a call (a generator, a device, a number) are not drawn.
   - Code outside PyTorch that changes the data between blocks (a numpy collate, a PIL
     augmentation): make it a small block, or the figure shows its result as an input.
   - `figure=False` on a helper block keeps it out of the figure.
5. **Check it.** Run a short experience, then read the flow as text with `useml info
   project <p> -m <method>`. Look at the figure itself with `useml monitor view`. Look for:
   - an input that should come from another block (the code between them is not seen:
     make it a block, or use `useml.figure`);
   - an arrow named `x` or `out` (add `outputs=` or `names=`);
   - a block without `doc`.

## Rules that prevent the common mistakes

- **Step functions of an experience live in a module** (a `.py` file of the project),
  never in a notebook cell or inside another function.
- **Arguments of a step must be describable**: plain values, references returned by
  earlier `e.step(...)`, objects from `config.load(name, **overrides)`, datasets from
  `data.load(name)`, outputs from `exp.get(...)`. Never pass an object built by hand or
  modified after `config.load`; use overrides instead.
- **A finished step is not run again when its code changes** (nor when a class it imports
  changes). After a change that matters, raise `revision=` on the experience or on the
  step (kept in the code), or run `useml exp rerun <name> [step]` once; never rename the
  experience or delete its folders for that.
- **A number computed in a notebook is recorded, not copied by hand**:
  `exp.record("name", results={...}, factors={...})` keeps it as a run. Outputs of a
  former system are read with `exp.adopt(folder)` (or `useml exp import`), never copied
  into a useml experience by hand; a config reads them with `{exp: "legacy/x/model"}`.
- **The `with exp.experience(...)` block runs nothing.** Do not use a step's result inside
  the block (no `if result > x:`); read results after the run with `exp.get(...)`.
- **Process datasets with `useml.data`, outside experiences**, give them a name
  (`data.process(..., name="...")`), and load them in experiences with `data.load(name)`.
  Do not re-embed data inside an experience step.
- **Datasets are declared by drivers** (`useml docs datasets`): load them with
  `datasets.load(name, split)`; never hard-code their download or parsing in a step. A
  filtered dataset cannot be passed to an experience: declare a split instead.
- **Processor rows have a fixed shape.** Pool or pad variable-length outputs.
- **Bump a processor's `version`** when its code changes what it computes.
- **Declare a store space before writing to it**: `store.open().declare("family/name",
  cost="cheap" | "expensive" | "precious")`.
- **Downloads go through `useml.hub.get(...)`** and are sequential by default. Do not add
  thread pools for downloads; do not call `hub.allow_parallel()` unless the user asks.
- **The monitor sends data to a Hugging Face Space** (`useml docs monitor`). Before `useml monitor deploy` or
  `start`, show the user `useml monitor snapshot` and their `[monitor] share`; never widen
  `share` or remove `redact` entries on your own.
- **Never delete** caches, tables, experiences or store entries without the user's
  explicit agreement. Cleaning commands are dry runs until `--apply`.

## Diagnosing a run

```bash
useml exp ls
useml exp why <name>      # cause of a crash: signal, OOM, traceback, last log lines
useml exp stack <name>    # where a running run is (seems stuck)
useml exp log <name> -n 80
```

`SIGKILL` usually means the machine ran out of RAM; `SIGSEGV`/`SIGABRT` a native crash
(the Python stack is in run.log); `died` means the run and its supervisor vanished
(reboot, logout kill: see `loginctl enable-linger`). After a fix, `useml exp run <name>`
resumes; finished steps are skipped.

## Privacy

When writing examples, issues or anything public about a project that uses useml, use
neutral names; never copy private project names, paths, hostnames or emails.
