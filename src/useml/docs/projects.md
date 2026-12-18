# Projects: methods, datasets, every run kept

A project groups the experiments of one research question. It answers, on every
computer: what are we trying (the **methods**), on what data (the **datasets**), what are
we working on now (the **focus**), and what did each attempt give (the **runs**).

Four words, with an example:

- **method**: one way of solving the problem, e.g. `wide` = "wider blocks, same budget".
- **run**: one execution of an experience, e.g. `wide/w4-mix` trained once.
- **factor**: a choice that can differ between runs, e.g. `train.width = 4` or
  `train.augment = "mix"`. Factors are read from the declaration: the steps' plain
  arguments, the config each step reads and its overrides, the datasets, the tags.
- **result**: a number a run produced, e.g. `evaluate.accuracy = 0.83`. Results are read
  from the steps' JSON outputs, plus the last and best value of each curve
  (`train.loss.last`, `train.loss.best`).

## The phases of a project

Every step belongs to one of six phases, the order work flows in:

| Phase | For example |
|---|---|
| 1. Datasets & benchmarks | downloading, loading a dataset |
| 2. Data processing | splits, features, embeddings, caches |
| 3. Modeling | building a model (`build`, `init`…) |
| 4. Training | `train`, `fit`, fine-tuning |
| 5. Evaluation on benchmarks | `evaluate`, `test`, `report`, scores |
| 6. Custom evaluation | plots, UMAP / t-SNE of embeddings, analyses, probes |

useml finds the phase from the words of the step's function (the word that comes first
decides: `train_with_metrics` is training), else from what it writes (a step that writes
arrays or tables processes data, whatever its name), else from the step's name. When it
guesses wrong, say it once for the project:

```bash
useml project phase processing "*:split_step" "prepare_*"   # step names or module:function
useml project phase processing                               # no glob: back to the guess
```

The project page starts with **the pipeline**: six tiles, each with what its phase holds
(datasets and benchmarks; processing runs; the models recorded, with their size; training
runs, what runs now, hours of compute; benchmarks scored; custom evaluations). A tile
opens its phase: datasets and benchmark sheets; the processing steps; the models drawn
as blocks; training curves side by side; the benchmarks; **the figures** the custom
evaluations wrote (PNG files in the step's folder, fetched from the machines that still
have them). `useml info project <p>` starts with the same pipeline as text.

## Protocols: evaluate every model the same way

A protocol is one way to evaluate (or to process data), written once for the project.
For example, `standard` = the function `evals:score_on` with `split="test"` and
`limit=1000`, scored on the benchmarks `cifar*` and `svhn`, metric `accuracy`. Every run
that uses it is measured in the same conditions, so its scores can stand in one table.

```bash
useml project protocol add standard -f evals:score_on -a split=test -a limit=1000
useml project protocol set standard -m accuracy -b "cifar*" -b svhn -d "Test splits"
useml project protocol add features -k processing -f prep:embed -a batch=64
useml project protocol show            # set <name> … to change one, rm <name> to remove it
```

In the experience, the protocol is a step like any other:

```python
from useml import projects

with exp.experience("wide/w16", method="wide") as e:
    model = e.step(train, width=16)
    e.step(projects.protocol("standard"), model)     # the step is named "standard"
```

The fixed arguments come from the declaration; the call adds the others (the model). A
call that changes a fixed argument (`limit=10` for a quick try) still runs, but the run
is recorded as `changed limit`: it no longer follows the protocol.

The evaluation phase of the dashboard shows one table per protocol, like a paper's
benchmark table: one row per model at its best run (the best average of the main metric
over the benchmarks), a column per benchmark and metric, the best in bold and the second
underlined, how many benchmarks each model covers, and LaTeX or Markdown export. Runs that
are not comparable are listed apart, with the reason: an argument changed, another
definition of the protocol (it was edited since), or another version of its code. Under
the models, in italics, the **oracle baseline**: on each column, the best score of the
reference methods (status "reference" or "baseline") among their comparable runs, the
level to reach or to beat; it is dark where no other model beats it. The
same table as text: `useml info protocol <project> standard` (and the `useml_protocol`
MCP tool).

The kind sets the phase: an `evaluation` protocol is an evaluation on benchmarks, a
`processing` one is data processing (its page lists the runs that used it and its code
versions).

## Cards: what a dataset or a benchmark is

A name such as `cifar10-c` says little to whoever opens the dashboard. A **card** says
what it is: what the data holds, what it is used for, and examples.

**A dataset with a driver** (`useml.datasets`) has its card in its code: the driver's
`ds.Card`, read with `ds.load(name).card`, with a few real records (see "The card" in
[datasets.md](datasets.md)). `useml project cards`, run in the project's environment,
gives these cards to the dashboard; nothing else to write.

**A benchmark, or a dataset without a driver**, gets a card written with a command (or by
hand in `useml.toml`); a field written there also wins over the driver's:

```bash
useml project card cifar10 --title "CIFAR-10" --kind image --use both --size "60k photos" --description "Small photos (32×32) of 10 classes: plane, car, bird, cat…" --example "a 32×32 photo of a cat → label cat"
```

```bash
useml project card cifar10-c --kind image --use evaluation --description "The CIFAR-10 test photos with 19 corruptions (fog, noise, blur) at 5 strengths." --example "the cat photo under heavy fog → still cat"
```

```bash
useml project card cifar10-c.accuracy --dataset cifar10-c --task "Name the class of each corrupted photo; the score is the mean over corruptions." --metric accuracy
```

It goes to `[project.cards."<name>"]` of `useml.toml` (written by hand just as well):

| field | for | example |
|---|---|---|
| `title` | its full name | `CIFAR-10` |
| `description` | what it holds, where it comes from | `Small photos of 10 classes` |
| `use` | `training`, `evaluation` or `both` | `both` |
| `kind` | the kind of data: sets its color | `image`, `text`, `audio`, `video`, `graph`, `molecule`, `protein`, `table`, `time-series`, `synthetic` |
| `size` | how much | `60k photos` |
| `example` | one record, written out | `a photo of a cat → label cat` |
| `image` | the URL of an example image (public) | `https://…/cat.png` |
| `task` | a benchmark: what the model must do, how it is scored | `Name the class of each photo` |
| `metric` | a benchmark: its main metric | `accuracy` |
| `dataset` | a benchmark: the dataset it is measured on | `cifar10-c` |
| `url`, `license` | its page, its licence | |

Its `example` is a sentence; real records come from a driver. A benchmark's name is the
one the dashboard shows (`useml info project <p>
--benchmarks`). Without `dataset`, a benchmark borrows the dataset its name starts with
(`cifar10-c.accuracy` → `cifar10-c`). `` `text` `` in a card is shown as code. A card
travels with the project's declaration (group `projects`): write in it only what may sit
in your private dashboard; no data leaves the machine with it, except the image link.

On the dashboard, each dataset is a card colored by its kind, with its use, its
description, its real records (a thumbnail, its texts…; ‹ › for the next one), the
meaning of its fields and the benchmarks measured on it (with their best score); a
benchmark tile shows its task and its dataset; a benchmark's sheet opens on its card and
the card of its dataset. A dataset with no card says how to write one.

**Which results are scores: declared, or guessed.** Without a declaration, useml guesses:
in a result key such as `report.cifar10-c.accuracy`, the last part is the metric and what
lies between the step and the metric is the benchmark. A report that mixes sections
(`by_split`, `train`), settings (an encoder, a noise level) and benchmarks gives a mess:
`by_split.photos` and `noise.heavy.photos` become two benchmarks, an encoder becomes a
task, a seed a score. Declare the shape of your keys instead:

```bash
useml project scores add "report.by_split.{benchmark}/{encoder}.{metric}" "report.noise.{noise}.{benchmark}/{encoder}.{metric}"
```

```bash
useml project scores check
```

`scores = [...]` in `[project]` holds these patterns; the first that fits a key wins.

| in a pattern | matches | becomes |
|---|---|---|
| `{benchmark}`, `{metric}` (required), `{task}` | one part (no `.` nor `/`) | the benchmark, its metric, its task |
| `{encoder}`, any other name | one part | a setting of the score: `photos [encoder=small, noise=heavy]` |
| `{name...}` | several parts | the same, across dots |
| `{model}` | one part | the row: each model scored by the step is a row of its own |
| `*`, `{_}` | one part | nothing (dropped) |
| `{benchmark=overall}` | nothing | a fixed value |
| `… @ <pattern>` | the run's name | its parts: `report.metrics.{metric} @ baselines/{benchmark}/{task}/{model}` |

**N models × M benchmarks in one step.** A step that evaluates several models returns
one report (`{"resnet": {"coco": {"auc": 0.85}}, "ours": {...}}`); the pattern
`"evaluate.{model}.{benchmark}.{metric}"` makes each model a row of the tables: the run is
followed by `<run>~resnet`, `<run>~ours`, each with its model's scores only, the method of a
row being the model when it is a declared method (a baseline), else the run's. No run per
model is needed.

With patterns, a key that fits none is not a score (no `not_benchmarks` needed). They
apply to the runs already kept: nothing to run again. `useml project scores check` shows,
on the runs of the dashboard, what each pattern takes and what is left, grouped by its
first parts, the most frequent first. On the dashboard, the settings of a benchmark's
scores are its columns: `photos` with `[encoder=small]`, `[encoder=large]`,
`[encoder=small, noise=heavy]` side by side.

**A benchmark holds its tasks.** The tasks measured on the same benchmark stay together:
the scores `news/search` and `news/topic` (or `news.search`, `news.topic`) are the
benchmark `news` with its tasks `search` and `topic` — the part before the first `/`
(else the first `.`) names the benchmark. Its tile lists its tasks with their best score;
its page shows its card, its tasks (each with its own card: `useml project card
news/search --task …`) and one row per model with its best run on each task, ranked by
mean rank; a task opens its own sheet, with all its metrics.

Some result groups are not benchmarks (`train` holds the training loss, `splits` the
sizes): set them apart with `useml project not-bench add "train*" splits`
(`not_benchmarks` in `[project]`).

## Blocks: the parts of a method, declared in the code

A method is often a few parts that pass values to each other. For a document search: an
encoder for the query, one for the document, and a ranker that compares them. Each part
is a **block**. Declare it with `useml.block` on its class (or on a function):

```python
from useml import block

@block("query encoder")
class QueryEncoder:
    def __init__(self, dim=256, lowercase=True): ...
    def encode(self, query): ...

@block("document encoder")
class DocumentEncoder:
    def __init__(self, dim=256): ...
    def encode(self, document): ...

@block("ranker", outputs="score")
class Ranker:
    def __init__(self, temperature=0.05): ...
    def score(self, query_vector, document_vector): ...
```

Nothing else changes: build and call them as before, in the steps of an experience.
useml then records, per step:

- **the flow**: which block's output went into which block's argument. useml sees it by
  following the values: what `QueryEncoder.encode` returned is what `Ranker.score`
  received as `query_vector`, so there is an arrow `query encoder → ranker` labelled
  `query_vector`. An argument no block made is an input (`query`); a value no block took
  is an output (`score`). A block called by another block is drawn inside it;
- **the settings** of each block: the arguments of its `__init__`, defaults included
  (`dim=256`, `temperature=0.05`). They are factors of the run, named
  `<step>.<block>.<setting>` (`evaluate.ranker.temperature`): the ablation table, the
  correlations and the evolution compare them like the step arguments. A block built in
  one step and used in another counts once, in the step that built it;
- **the version** of its code: a hash of its source (12 characters). Two runs with the
  same hash ran the same code. The evolution says `code of block ranker` when a new best
  changed it;
- **its doc**: what the block does, in a sentence or two: `@block("ranker", doc="…")`, or
  else the first paragraph of the class's docstring. It travels with the run's record
  (like the block's name and settings), not with the code;
- **the types** of what goes in and out: for each argument and each returned value, the
  type seen (`str`, `list[int]×3`, `Tensor[float32, 8×512]`: kind, element type, size or
  shape) and the hint written in the code, if any (`query: str`, `-> list[int]`).

**Pick a version per block.** On the dashboard, a block whose code changed across runs
has a chip per version (`v1 0.667`, `v2 1.11`): each gives the best main result of the
runs that used that version together with the versions picked for the other blocks.
Click one to pick it: the panel then shows the best run of that mix (its settings, its
score, a link to it), or says the mix never ran. This is an ablation over versions: with
two blocks of two versions each, the four mixes, which ones ran and what they gave. As
text, `useml info project <p> -m <method>` lists the mixes that ran with their best
result.

### The figure: a drawing ready for a paper

The dashboard draws the blocks of each step as a **figure**: the inputs on the left, the
blocks in the order the data goes through them, the outputs on the right. Each arrow
carries the name and the shape of its value (`patches`, `8×64×32`). The **main path** (the
longest path from an input to an output) is drawn in bold. When one block holds all the
others (a model that wraps its parts), the figure opens it and draws a frame around its
parts, with its name on top. The buttons give the figure as **SVG** (to edit in Inkscape
or Illustrator, or to put in LaTeX) or as **PNG** (3× the size on screen), and a caption to
copy, made of the blocks' docs. Checkboxes show or hide the docs, the types, the first
settings, the layers, the example and the legend.

**The model alone.** A step that trains calls much around the model (data preparation
before, losses after). "draw: the model … alone" opens a block that holds others in
large: its parts in the order the data goes through them, what comes from outside as its
inputs (`images`, `labels`), what it returns as its outputs. The Modeling page opens the model
this way (the block of the same class as the PyTorch model a step returned).

**Layers.** Each block shows its parameter count and its layers, from the PyTorch module
of its class: `encoder · Linear → LayerNorm`, `head · MLP 128→128→1`, `Layer ×6`. Nothing
to declare.

**What configures a call is not drawn**: a random generator, a device, a plain number or
word, a list of numbers (`rng`, `device`, `mode`, `sizes`). "all inputs" shows them. A text
the model reads comes as a list of words, and is drawn.

**What many blocks receive is named once.** A value given to three blocks or more, like a
mask that says which items are real and which only fill the batch, is not drawn as one
grey arrow per block. A note under the figure names it: "mask (bool) is given to encoder,
decoder and head." The arrow stays drawn into a block that takes nothing else: that block
processes it. "all inputs" draws every arrow. `@block(hidden=("mask",))` leaves an
argument out of one block's arrows, whatever the count; it goes in the note too.

**Several values at once are one object.** When a block gives several values to the same
block, one arrow carries them, with a small box listing their names. An output made of
several fields (a dict such as a graph: nodes, edges, labels) is drawn as one object, its
fields in rows; each arrow comes into the row of its field.

**No arrow crosses a box.** An arrow that skips a column goes around in a lane above or
below. An arrow that goes back to a block on its left (a value given back, a loop) goes
around over the top. Inside a box, an arrow between two small boxes that are not
neighbours goes under the others.

Nothing is needed for a first figure. Five options of `block` make it say more:

```python
from useml import block

@block("picture encoder", role="encoder", repeat="layers")
class PictureEncoder(nn.Module):
    def __init__(self, dim=256, layers=6): ...

@block("planner", role="router", tools={"calculator": "does arithmetic", "search": "reads the web"})
class Planner(nn.Module): ...

@block("count", role="tool")
def count(patches): ...

@block("reader", example=True)
class Reader(nn.Module):
    """Answers a question about a picture."""
```

- `role`: what kind of part the block is. It gives the box its colour and a tag
  (`ENCODER`). The known roles: `input`, `encoder`, `decoder`, `fusion`, `head`, `tool`,
  `memory`, `router`, `loss`, `module`. Any other word works too, with a colour of its own.
- `tools`: what the block can call, drawn as a tray of tools under its box, linked to it
  by a dashed arrow `calls`. A list of names, or `{name: what it does}` (shown on hover).
  A block declared with `role="tool"` and called by another block goes in that block's
  tray by itself (here, `count` in the tray of `planner`).
- `repeat`: a block applied several times, drawn as a stack of boxes marked `×6`. Give a
  count (`repeat=6`) or the name of the setting that holds it (`repeat="layers"`): the
  count then follows each run's value. Add `shared=True` when it is the same weights
  applied again and again (3 iterations of one cell, not 3 distinct layers): the box is
  then drawn once, with a loop arrow and `×3 shared`.
- `example`: a real example at both ends of the figure. With `example=True`, useml keeps
  a preview of the block's first call: its arguments and what it returned. A preview is
  small: an image becomes a thumbnail (a file, a PIL image, an array or a tensor of
  shape H×W×3 or 3×H×W, or a batch of them: the first one), a text is cut at 600
  characters, any other tensor shows only its shape. To show something easier to read,
  give a function instead of `True`. It receives the arguments (a dict) and the result,
  and returns what to show:

  ```python
  def shown(inputs, output):
      return {"input": {"picture": inputs["picture"], "question": decode(inputs["question"][0])},
              "output": {"answer": ANSWERS[int(output[0].argmax())]}}

  @block("reader", example=shown)
  ```

  A graph is drawn as a graph: `{"nodes": ["Alice", "Bob"], "edges": [(0, 1, "follows")]}`
  (24 nodes and 48 edges at most). A node `{"label": "Bob", "ok": False}` or an edge
  `(0, 1, "follows", True)` is marked: green when right, red when wrong. An example is data of the dataset: it reaches the
  dashboard only with the share group `examples` (on by default; `useml monitor examples
  off` keeps it on the machine; see [monitor.md](monitor.md)). At most 8 blocks per step
  keep an example.
- `figure=False`: the block is left out of the figure (a small helper), but is still
  recorded.
- `hidden=("mask",)`: these arguments of the block are not drawn as arrows into it; a
  note under the figure names them. The arrows are still recorded. When the block is
  opened (its inside drawn), they stay hidden there too.

**An example from the step.** A block's arguments do not always hold what is worth
showing: the true answer, for instance, is often not an argument of the model. Call
`useml.example` in the step, where everything is at hand:

```python
import useml

def evaluate(model, data):
    graph = model(data.inputs)
    useml.example(input={"sentence": data.sentences[0]},
                  output={"predicted": to_graph(graph[0]), "truth": data.graphs[0]})
    ...
```

Each side is a dict of fields, shown like the previews above. This example wins over the
blocks' own at the ends of the figure. Only its first call in a step counts. A field goes
to the input (output) of the same name; the others go to the first input drawn: not one
that is hidden, and not a mask or a number (the photo goes to the image, not to the mask).
It shows the ends of the step: the whole step, or the model that holds it all. When an
inner block is opened, the figure shows that block's own example, if it has one.

**The task: the ground truth.** To say what the model must give, add `truth=`: it is
drawn under the outputs, outside the model's frame, with a dashed line "should match".
For a segmentation: the photo on the left, the predicted segments on the right, the true
segments under them.

```python
useml.example(input={"photo": photo},
              output={"segments found": painted(photo, found)},
              truth={"true segments": painted(photo, true)})
```

**Following the data between blocks.** useml follows a value by its identity: the
object a block returned is the one another block receives. Three cases are followed too:

- a list (or a dict) of values made by a block, given at once to another block:
  `collate([prepare(x) for x in batch])` draws `prepare → collate`;
- a dict (or a tuple) a block returns, made of what its inner blocks returned:
  `return {"hidden": h, "score": self.scorer(h)}` draws `encoder → prediction` labelled
  `hidden` and `scorer → prediction` labelled `score`. These are not outputs of their own.
  With `outputs=("scores", "kept", "embedding")` and
  `return scores, scores[..., :-1], embedding`, each output is drawn from what made it
  inside (the scorer, the slice, the head);
- a value taken out of that dict later (`prediction["score"]`) comes from the block that
  returned the dict.

With PyTorch, the operations made on a block's output are followed too (see "Between the
blocks" below): `relu`, `.float()`, `reshape` let the arrow through, and a slice, a split,
a pool, a concat or a sum of two blocks' outputs are drawn. Code outside PyTorch
(`np.stack`, `torch.as_tensor` of a list, an augmentation in numpy or PIL) makes a new
object: useml cannot know where it came from, and the figure shows it as an input. Make
that code a block, a small function is enough:

```python
@block("augment", role="input", doc="Flips and crops each picture.")
def augment(picture): ...

@block("batch", role="input")
def collate(pictures):
    return torch.as_tensor(np.stack(pictures))
```

A `DataLoader` with workers (`num_workers > 0`) runs them in other processes: useml does
not see those calls. Call them in the step, or use `num_workers=0` for the run that draws
the figure.

### Between the blocks: what the data becomes

A figure in a paper does not only draw the parts of a model. It shows what the data
becomes on the way: an image cut into regions, a tensor `Z` split in two, the first half
used for one thing and the second for another, `Z` averaged into one vector. Those steps
are not blocks: they are a line of code between two blocks. useml draws them, from the
code, in two ways.

**Written in the code: `useml.figure`.** Each function computes the usual result (the same
value as the plain code) and names the operation for the figure:

| function | does | drawn as |
|---|---|---|
| `useml.figure.split(z, [64, 64], names=("pose", "shape"))` | `torch.split` along `dim` (-1 by default) | the slab of `z`, cut into coloured parts; each arrow out has the colour of its part |
| `useml.figure.pool(z, "mean", dim=1)` | mean, max, sum, min, or the first / last item (a [CLS] token) | a slab flattened into a thin one |
| `useml.figure.concat({"image": a, "text": b})` | `torch.cat` along `dim` (`stack=True`: `torch.stack`) | coloured slabs glued; each arrow in has the colour of its part |
| `useml.figure.regions(image, left=(0, 0, 112, 224), right=(112, 0, 224, 224))` | crops these boxes (pixels, or fractions between 0 and 1) | the real image with the boxes framed, one colour per region |
| `useml.figure.op("cosine", {"query": q, "document": d}, (q * d).sum(-1))` | nothing: names an operation already done | a small labelled pill |

One more draws a value, not an operation:

| function | does | drawn as |
|---|---|---|
| `useml.figure.tensor(z, "Z")` | nothing: returns `z` itself | a slab named `Z`, with its shape; the arrows to the blocks that use `z` leave from it |

Use `tensor` for what a paper draws as a tensor (the latent `Z`, the tokens) when the code
neither cuts nor glues it: `split` or `stack` would draw an operation the code does not
do. What is done to `z` afterwards (a slice, a pool) starts from the slab.

They take a PyTorch tensor or a numpy array (`regions` also a PIL image). `name=` gives
the operation a title in the figure. `regions` keeps the image as an example (like
`example=True` on a block): it leaves the machine only with the share group "examples".

**Seen without writing anything (PyTorch).** While a step traces its first block calls,
useml watches the PyTorch operations made on what a block returned. It draws the glue: a
slice (`z[:, :64]`, `z[..., :-1]`: the part kept coloured, the part left grey, "keeps 8
of 9" under it), a `split` or `chunk`, a `cat` or
`stack`, a mean or a max over a dimension (a pool), `a + b` or `a * b` between two blocks'
outputs (a residual ⊕, a gate ⊗), a `matmul` or `einsum` between two of them, and any
function of two blocks' outputs (`cosine_similarity`). It keeps an operation only when its
result reaches another block, or the output of the block around it. Two kinds are left
out: what happens inside a block that holds no other block (its own computation), and
what reaches no block (a loss, a metric). `relu`, `reshape`, `.float()` and the like are
see-through: the arrow keeps going.

The watch stops with the tracing (the first 400 block calls of a step); after that,
PyTorch runs as without useml. On a small model trained 1 500 times, the whole step took 3%
longer, all of it in the first iterations. `USEML_FIGURE_WATCH=0` turns the watch off
(the written functions still work). Name what the watch sees with `useml.figure` when the
figure should say more than `slice [:, :64]`.

An operation is drawn, never versioned: it has no settings and no code hash. It makes no
factor and no new version of the method. The tab "versions and settings" looks through it:
`encoder → split → head` is listed as `encoder → head`. As text, `useml info project <p> -m
<method>` writes it in words: `split 64|64 on dim -1`, `mean over dim 1`.

**Example 1: one code, three uses.** An image is encoded into `z`; the first half of `z`
predicts the pose, the second half the shape, and the mean of `z` over its tokens feeds a
classifier.

```python
import useml
from useml import block

@block("image encoder", role="encoder", doc="A ViT: the image to 50 tokens of 128 numbers.")
class ImageEncoder(nn.Module): ...

@block("pose head", role="head", doc="The pose: 6 numbers.")
class PoseHead(nn.Module): ...

@block("shape head", role="head", doc="The shape: 10 classes.")
class ShapeHead(nn.Module): ...

@block("classifier", role="head", doc="The object class, from the whole image.")
class Classifier(nn.Module): ...

@block("model", example=True, doc="One image encoder read three ways.")
class Model(nn.Module):
    def forward(self, image):
        z = self.encoder(image)                                     # 8×50×128
        pose, shape = useml.figure.split(z[:, 0], [64, 64], names=("pose", "shape"))
        summary = useml.figure.pool(z, "mean", dim=1)               # 8×128
        return {"pose": self.pose(pose), "shape": self.shape(shape),
                "class": self.classifier(summary)}
```

The figure: the image → `image encoder` → `z`, drawn as a slab; a slice `[:, 0]` (seen by
the watch), then a slab cut in two colours, `pose` to `pose head`, `shape` to `shape head`;
and the slab of `z` flattened by the mean, to `classifier`.

**Example 2: two regions, two models.** Only two regions of the image matter: region A
goes through one model, region B through another, and their codes are glued.

```python
@block("model 1", role="encoder", doc="A CNN for the face.")
class FaceEncoder(nn.Module): ...

@block("model 2", role="encoder", doc="A CNN for the hands.")
class HandEncoder(nn.Module): ...

@block("fusion", role="fusion", doc="An MLP over both codes.")
class Fusion(nn.Module): ...

def forward(self, image):                                           # in a block "model"
    a, b = useml.figure.regions(image, A=(0.25, 0.0, 0.75, 0.4), B=(0.0, 0.6, 1.0, 1.0))
    code = useml.figure.concat({"A": self.model1(a), "B": self.model2(b)})
    return self.fusion(code)
```

The figure: the real image with region A and region B framed in two colours; A's arrow
goes to `model 1`, B's to `model 2`, in their colours; the two codes glued in one slab;
then `fusion`. The rest of the image is not drawn as used: only the boxes are.

**Which run is drawn.** The figure shows the latest run of the method (or the best run of
the versions picked, in the tab "versions and settings"). The options of `block` are part
of its version: changing `role`, `repeat` or the `example` function makes a new version,
and two runs of one declaration with different block code are two rows, not one row "×2".
A block's settings count in the step that built it; a block inside another one counts
where that one was built (the parts of a model built in `build` and called in `train`
count in `build`, even when `build` ran before they were declared).

The figure is built from what ran: change the code, run again, and the figure follows.
Click a block drawn inside another one to open it; the tab "versions and settings" shows
the same blocks with their versions, their settings across runs and their code.

Only the blocks you declare are drawn: not every layer (`LayerNorm`, `Linear`) of a
network. The methods followed are `forward` for a PyTorch module, otherwise `__call__`
and the public methods of the class (`encode`, `score`); `methods=("encode",)` chooses
them. `outputs` names what a block returns (a tuple of names for a tuple, or
`{"method": "name"}`); without it, the arrow carries the name of the argument that
receives the value.

The cost is small: the flow is traced on the first 400 block calls of a step, then the
calls are only counted. useml holds the values it follows by weak reference (lists and
dicts: the last 64 only), so it never keeps a tensor alive.

The source of the blocks stays on the machine unless it is turned on there:
`useml monitor code on` (see [monitor.md](monitor.md)). Without it, the dashboard still
draws the flow, the settings and which version each run used. As text:
`useml info project <p> -m <method>` (the flow, under each step) and
`useml info code <project> <block>` (the source, `--against <hash>` for a diff).

## Paper tables: every number back to its run

Tag the runs of a table of the paper with its name, on the experience or the record:

```python
exp.experience("eval/vit", tags={"paper": "tab1", "label": "ViT-L", "cite": "dosovitskiy2021image"})
exp.record("survey/resnet", results={...}, tags={"paper": ["tab1", "fig2"], "label": "ResNet"})
```

```bash
useml project paper                       # the tables and their runs
useml project paper tab1                  # one row per run, its results, and which run it is
useml project paper tab1 --latex          # booktabs: best in bold, second underlined
useml project paper tab1 --results eval.auc,eval.f1 --markdown
useml project paper tab1 --latex --anonymous   # double blind
```

`label` names the row (else the experience's name), `cite` adds `\cite{…}`. The columns
are the results at least half the rows have (no counts; a curve's best rather than its
last). The newest run of each experience is the row. The dashboard's project page shows
the same tables (a row opens its run) with the same LaTeX and Markdown exports.

**Anonymous** (`--anonymous`, or the dashboard's checkbox): no `\cite`, no experience or
method names; the rows of the project's own methods (the focus, or a method whose status
says ours, active, idea) are "Ours", "Ours (2)"…, the others keep their `label` or become
"Baseline A"…; `anonymous_label` sets a row's name for this mode. `useml project export
--anonymous` does the same for the whole project: methods renamed ours / baseline-a…, no
names, notes, code, machines or cites, and only the factors that are numbers.

## Several projects in one repository

A sub-folder with its own `useml.toml` (and a `[project]`) is a project of its own: its
runs, methods and dashboard page are apart. What it does not declare it takes from the
folders above it (the configs of the repository, say):

```
repo/useml.toml              [project] name = "metric"   [config] …   [exp] …
repo/generation/useml.toml   [project] name = "generation"   [exp] root = "runs"
```

Work in `generation/` (or run its notebooks from there) and you are in the generation
project. `useml project ls` lists the projects of the repository.

## Start from what exists

```bash
useml project init          # reads the experiences that exist, prints what it would add
useml project init --yes    # writes it
```

It proposes a method per first part of the experience names (`wide/w4`, `wide/w8` →
method `wide`, matched by `wide/*`), or the method an experience declares; the datasets
the experiences read; and as focus, the method of the experience changed last. It writes
in `useml.toml`, or under `[tool.useml.project]` when the project's useml settings are in
pyproject.toml. It only ADDS: nothing declared is changed, comments stay, the previous
file is kept as `.bak`. Experiences whose names have no group are listed, to name them
or to match them with a method.

## Change it with commands

```bash
useml project describe "Image classifiers that keep their accuracy on corrupted inputs."
useml project method add distill -d "Distil the wide model into a small one" -s idea -e "distill/*"
useml project method set wide -s active          # change only what is given
useml project method rm baseline                 # its runs stay; they become unassigned
useml project focus wide
useml project dataset add cifar10 cifar10-c
useml project dataset rm cifar10-c
```

Each edits one line (or one table) of the file, like `useml settings`, and refuses what
would be wrong: an unknown method as focus, a method that exists already, a name with
spaces. The dashboard's **Add a component** writes these commands for you.

## The declaration, written by hand

```toml
# useml.toml (or the same tables under [tool.useml.project] in pyproject.toml)
[project]
name = "robust-vision"
description = "Image classifiers that keep their accuracy on corrupted inputs."
focus = "wide"                         # the method you work on now
datasets = ["cifar10", "cifar10-c"]    # more are found in the runs

[project.methods.baseline]
description = "ResNet-style network, standard training."
status = "reference"                   # free text: idea, active, reference, dropped…
experiences = ["baseline/*"]           # these experiences try this method

[project.methods.wide]
description = "Wider blocks for the same compute budget."
status = "active"
```

The declaration lives with the code, so every machine that clones the repository knows
the same project. Commit it like code.

An experience belongs to a method in one of two ways:

```python
with exp.experience("wide/w4-mix", method="wide", tags={"variant": "mix"}) as e:
    trained = e.step(train, lr=3e-3, width=4, augment="mix", epochs=12, name="train")
    e.step(evaluate, trained, corruption="noise", name="evaluate")
```

or by matching the `experiences` globs of a method. Neither `method` nor `tags` changes the
fingerprint: they describe the run, they do not change what it computes.

## On one machine

```bash
useml project show                 # methods (focus first), datasets, runs per method
useml project runs                 # every ended run: method, version, first results
useml project export               # Markdown: datasets, methods, a table of runs
useml project export --format json
```

## On every machine: the Projects view of the dashboard

With the [monitor](monitor.md), each agent sends the records of finished runs, and the
dashboard keeps them. The **Projects** tab shows:

- **running now**: the runs of the project going on at this moment, with their progress,
  the last values of their curves and their last log line, updated at every refresh;
- **the methods**, the focus first: number of runs, code versions, best value of the main
  result, last run;
- **the datasets** and which methods used them;
- for a method, **its schema**: the data it loads → its steps, each with its components
  (its arguments, as a tree: `config › arch`, `data › <name> › split`) → the
  benchmarks it measures, with arrows from each step to the steps that read it. A
  component that varies across runs is colored (hover: the values tried); one set in some
  runs only is in italics. Choose a run: the boxes show its values, outlined where they
  differ from the best run, and its scores. A step whose code changed between runs says
  so. **The model itself**: when a step returns a PyTorch module (alone, or in a dict, a
  list, or as an attribute), the run records its blocks — name, class, parameters, the
  dimensions PyTorch prints (`in_features=64, out_features=10`), identical neighbours
  folded (`0–11 Block ×12`). The step's box shows this tree; a block that differs across
  runs (another class, other sizes, more repeats, added or removed) is colored, and
  outlined where the chosen run differs from the best. Only runs started with useml 1.9 or
  later have it; nothing is imported to get it, and no weight is read. A module whose
  class is a declared block is drawn under the block's name, with its role, `×N` and
  `shared`, its doc, what it takes and gives (with shapes, from the step where it ran),
  its settings, its tools and the declared functions it calls. The plain PyTorch modules
  inside it (`Sequential`, `Linear`…) are listed as short lines, three levels deep; a
  click draws them as boxes. A link leads to the figure of the blocks. **The blocks of
  the method** (useml 2.0): the parts you declare with `@useml.block` (see "Blocks" below)
  are drawn per step as a flow — inputs → blocks → outputs, each arrow labelled with the
  value it carries — with each block's settings and the version of its code; a block that
  calls other blocks opens on its inside. Its **code** button shows the source, its
  versions across runs with the best score each reached (★: the best run's), and,
  shift-clicking another version, the lines that changed. The schema draws what the steps
  receive; the blocks draw what happens inside them;
- for a method, **its evolution**: every run in order with its main result, the line of
  the best so far, and the list of each new best — by how much it beat the previous one,
  after how many other attempts, what it changed (factors `old → new`, the steps whose
  code changed) and its note. On a method's page, experience names are shown without the
  method (`wide/v2/w8` → `v2/w8`);
- for a method, **its versions**: a version is the code of the steps (a hash). Two runs
  of the same version ran the same code and differ only by their factors. The page says
  which step's code changed from one version to the next, and the git commit (`*` when
  there were uncommitted changes);
- **the ablation table**, on a method's page, laid out like a paper's: the components that
  change (✓ / × for yes / no, – when left out), then the scores grouped by benchmark and
  metric; **bold** is the best of a column, underlined the second; the best configuration
  is highlighted; rows come in blocks by their main component. Chips choose the
  benchmarks and metrics shown (by default: the main metric on every benchmark that has
  it). **Copy LaTeX** gives a booktabs table, **Copy Markdown** a Markdown one. A row per run. Runs whose names differ by
  their first part under the method (`v2/…`, `sweep/…`) are **families**, compared
  apart (chips to switch): they rarely share results or settings. Under the table, in
  italics, one row per reference method (another method whose `status` says "reference"
  or "baseline"): its best score on each column, from whichever of its runs did best (an
  oracle of the baselines; it counts only where its runs report the same benchmark and
  metric). It is kept in the LaTeX and Markdown copies. The results come first
  (green: better, red: worse,
  within each column; ↑ or ↓ says which way is better, click to switch), then the factors
  that change: at most 8 columns, those where two runs set different values first (a
  setting present in some runs only is behind "N more factors"), identical columns merged,
  long names shortened (the whole name on hover). The factors that never change are listed
  once below. Choose
  a reference run (the `ref` column) and every other row highlights what it changed;
- **correlations**: for each factor and each result, `r` (from −1 to +1) for numbers —
  green when more of the factor goes with a better result — and `η` (from 0 to 1) for
  choices among names, how much the choice explains the result. A click draws the runs.
  With few runs, read it as a hint, not a proof;
- **benchmarks**: where scores were measured. A score `report.<benchmark>.<metric>` names
  its benchmark in its key; a score `report.metrics.<metric>` takes it from the run's name
  (`baselines/<dataset>/<task>/<model>` → benchmark `<dataset>/<task>`). Each benchmark has
  a **sheet**: one row per model (each experience name) at its best run, its metrics,
  blocks by method — the baselines and the best version of each model side by side, with
  the same exports. A dataset links to the benchmarks named after it;
- **curves** of the runs side by side, the running ones included (thicker, marked
  "live", updated at every refresh): a new attempt is compared with the previous ones while
  it trains. A running run also shows its current values in the ablation map;
- a run's page: results (a report is a table, grouped, with a filter when long), factors,
  steps, configs, curves, and **New alternative**: the
  run's declaration as Python, to edit (one value) and run on a machine. It becomes a new
  row of the map;
- **Add a component**: the page writes the command that adds a method, a dataset or sets
  the focus, and the code to start it. **Export** gives Markdown or JSON.

The page writes code and settings; it never sends anything to a machine.

**An empty Projects tab** says why, machine by machine, with the fix to run there: an
older useml (projects need 1.3, curves read from tqdm and printed lines need 1.4), the
group `projects` not shared, or experiences that belong to no declared project
(`useml project init` in the repository they run from).

## Asking about it in a few words

`useml info project <name>` (and `-m <method>`) gives the same in text, short enough for
an AI assistant: [info.md](info.md). A method's main result can be declared:
`useml project method set wide --result evaluate.accuracy`.

## Where the history is kept

A record never holds code: names (`module:function`), numbers, curves (at most 120 points
each), configs (YAML), and texts masked like everything the agent sends (paths, host,
user). It is sent only when the group `projects` is shared (`[monitor] share`, on by
default).

- **Hugging Face Space**: in a private dataset, `<you>/useml-monitor-history`, created by
  `useml monitor deploy`. The Space writes there with its own token, which you create
  once:
  1. at https://huggingface.co/settings/tokens, a **Fine-grained** token with "Write
     access to contents" on that dataset only;
  2. in the Space's settings (Variables and secrets), a **secret** named
     `USEML_HISTORY_TOKEN` holding it.

  The agents keep their read-only tokens. Without this secret, the dashboard keeps runs
  in memory until it restarts, and says "history not kept".
- **`useml monitor serve`**: in `<useml home>/monitor/history/` on that machine.

An agent marks a run as kept only when the dashboard answers that it stored it; it never
sends the same run twice — unless asked: `useml monitor resend`, on a machine, sends all
its runs again and the dashboard replaces the records that changed (for example, after an
update of useml that reads more of each run).

**What a record holds of a report**: every number of the steps' JSON outputs, whatever
their size (up to 64 MB; lists longer than 20 are left out), up to 5 000 numbers per run,
all steps together: a report of 150 benchmarks × 10 metrics is 1 500. Beyond, the
others are counted, and the run says so (`useml info run`, the run's page). A curve has a "best" only
when its name says which way is better (`loss`, `error`… lower; `acc`, `f1`… higher);
for other names (`assign`), its first, last, lowest and highest values.
