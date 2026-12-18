"""Step functions and config types used by the experience tests (importable by the
detached process)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

__all__ = ["Linear"]

try:
    import torch

    class Linear(torch.nn.Linear):
        def __init__(self, in_features: int = 4, out_features: int = 2, seed: int = 0):
            torch.manual_seed(seed)
            super().__init__(in_features, out_features)
            self.seed = seed
except ImportError:                                       # pragma: no cover
    Linear = None


def _count(name: str) -> None:
    log = os.environ.get("USEML_TEST_CALLS")
    if log:
        with open(log, "a") as file:
            file.write(name + "\n")


def numbers(n: int):
    _count("numbers")
    return np.arange(n, dtype=np.float32)


def square(values, *, ctx=None):
    _count("square")
    for index in range(3):
        if ctx is not None:
            ctx.progress(index + 1, 3, "squaring")
    return values ** 2


def summary(values, label: str = "x"):
    _count("summary")
    return {"label": label, "sum": float(np.sum(values)), "count": int(len(values))}


def fail_unless(marker: str):
    _count("fail_unless")
    if not Path(marker).exists():
        raise RuntimeError("marker missing")
    return {"ok": True}


def train(model, steps: int, *, ctx):
    _count("train")
    with torch.no_grad():
        for step in range(steps):
            model.weight.add_(1.0)
            ctx.progress(step + 1, steps, "training")
    ctx.checkpoints.save({"weight": model.weight.clone()}, step=steps, metrics={"loss": 0.1})
    return model


def rows(dataset):
    _count("rows")
    return {"rows": len(dataset), "first": dataset[0].tolist()}


def slow(seconds: float, *, ctx):
    _count("slow")
    deadline = time.time() + seconds
    while time.time() < deadline:
        if ctx.should_stop():
            return {"stopped": True}
        time.sleep(0.05)
    return {"stopped": False}


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots()
    axis.plot([1, 2, 3])
    return {"plot": fig, "value": 3}


def identity(value):
    return value


def sigkill():
    import signal

    print("about to be killed", flush=True)
    os.kill(os.getpid(), signal.SIGKILL)


def segfault():
    import ctypes

    print("about to crash", flush=True)
    ctypes.string_at(0)


def boom():
    raise ValueError("a clear Python error")


def sleepy(seconds: float):
    time.sleep(seconds)
    return {"slept": seconds}


def rows_of(dataset):
    return len(list(dataset))


def train_with_metrics(steps: int, *, ctx):
    for step in range(1, steps + 1):
        ctx.metric(step, loss=1.0 / step, accuracy=step / steps)
        ctx.progress(step, steps, "training")
    print(f"trained in {ctx.dir}")                       # a path, to check the masking
    return {"final_loss": 1.0 / steps}


def tqdm_train(epochs: int):
    """Training code that never calls ctx: a tqdm bar with a postfix, and printed lines."""
    from tqdm import tqdm

    bar = tqdm(range(epochs), desc="train")
    for epoch in bar:
        bar.set_postfix(loss=1.0 / (epoch + 1), acc=f"{epoch / epochs:.2f}")
        print(f"epoch={epoch} val_loss={2.0 / (epoch + 1):.3f} lr: 0.001")
    print("seed: 3")                                      # one `name: number` alone: no metric
    return {"done": True}


def explicit_metrics(n: int, *, ctx):
    from tqdm import tqdm

    for i in tqdm(range(n)):
        ctx.metric(i, mine=float(i))
        print(f"other={i}")
    return n


def big_report(n: int):
    """A report too big to send whole (> 64 KB): its numbers still count."""
    return {"metrics": {"edge_f1": 0.42, "n_test": n}, "per_sample": [{"i": i, "score": i / n} for i in range(n)]}


def assign_curve(steps: int, *, ctx):
    for step in range(steps):
        ctx.metric(step, assign=2.0 - step / steps, val_acc=step / steps)
    return {}


try:                                                     # a small PyTorch model
    from torch import nn as _nn

    class TinyBlock(_nn.Module):
        def __init__(self, norm: bool):
            super().__init__()
            self.norm = _nn.LayerNorm(8) if norm else _nn.Identity()
            self.mlp = _nn.Sequential(_nn.Linear(8, 16), _nn.GELU(), _nn.Linear(16, 8))

        def forward(self, x):
            return x + self.mlp(self.norm(x))                     # a residual block

    class TinyNet(_nn.Module):
        def __init__(self, depth: int, norm: bool):
            super().__init__()
            self.layers = _nn.ModuleList([TinyBlock(norm) for _ in range(depth)])
            self.head = _nn.Linear(8, 2)

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return self.head(x)
except ImportError:                                      # pragma: no cover
    pass


def tiny_net(depth: int, norm: bool):
    """A step returning a model: its blocks are recorded."""
    return TinyNet(depth, norm)


def width_model(width: int):
    return {"width": width}


def score_on(model, split: str = "val", limit: int = 0):
    """Two benchmarks, one metric each: what an evaluation protocol returns."""
    return {"cifar": {"accuracy": 0.5 + model["width"] / 100},
            "svhn": {"accuracy": 0.4 + model["width"] / 200}, "split": split}


# ── declared blocks (useml.block): a small retrieval method in three parts ────
from useml import block as _block


@_block("query encoder")
class QueryEncoder:
    """Turns a query into a vector: the length of each word.

    Only this first paragraph is the block's doc."""

    def __init__(self, dim: int = 4, lowercase: bool = True):
        self.dim, self.lowercase = dim, lowercase

    def encode(self, query: str) -> list[int]:
        words = query.lower().split() if self.lowercase else query.split()
        return [len(w) for w in words][: self.dim]


@_block("document encoder")
class DocumentEncoder:
    def __init__(self, dim: int = 4):
        self.dim = dim

    def encode(self, document):
        return [len(w) for w in document.split()][: self.dim]


@_block("ranker", outputs="score", doc="Counts the equal entries, over a temperature.")
class Ranker:
    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature

    def score(self, query_vector, document_vector):
        same = sum(a == b for a, b in zip(query_vector, document_vector))
        return same / self.temperature


@_block("ranker", outputs="score")
class SharperRanker:
    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature

    def score(self, query_vector, document_vector):
        same = sum(a == b for a, b in zip(query_vector, document_vector))
        return (same / self.temperature) ** 2       # sharper


@_block("retriever")
class Retriever:
    def __init__(self, ranker=None):
        self.query = QueryEncoder()
        self.document = DocumentEncoder()
        self.ranker = ranker or Ranker()

    def __call__(self, query, document):
        return self.ranker.score(self.query.encode(query), self.document.encode(document))


def retrieve(temperature: float = 1.0, sharp: bool = False):
    retriever = Retriever((SharperRanker if sharp else Ranker)(temperature))
    pairs = [("a red cat", "a big dog"), ("two birds", "one bird")] * 3
    scores = [retriever(q, d) for q, d in pairs]
    return {"accuracy": sum(scores) / len(scores) / 10}


def two_tasks(width: int):
    """One benchmark ("news"), two tasks measured on it."""
    return {"news": {"search": {"mrr": width / 100}, "topic": {"accuracy": 0.5 + width / 200}}}


def sectioned_report(width: int):
    """A report whose keys mix sections, settings and benchmarks, as real reports do."""
    return {"by_split": {f"photos/{enc}": {"acc": 0.5 + width / 100 + i / 10} for i, enc in enumerate(("small", "large"))},
            "noise": {"heavy": {"photos/small": {"acc": 0.4 + width / 100}}},
            "train": {"steps": 100, "label_counts": {"photos": {"cat": 3}}}, "seed": 0}


# ── blocks with the options of the figure (role, tools, repeat, example) ──

@_block("lookup", role="tool")
def lookup(word: str) -> int:
    return len(word)


@_block("picture encoder", role="encoder", repeat="layers")
class PictureEncoder:
    """Averages the picture's colours, `layers` times."""
    def __init__(self, layers: int = 3):
        self.layers = layers

    def encode(self, picture):
        return picture.mean(axis=(0, 1))


@_block("planner", role="router", tools={"calculator": "does arithmetic"})
class Planner:
    def plan(self, colours, question: str):
        return {"nodes": ["picture", "question"], "edges": [(0, 1, "asks")], "weight": lookup(question)}


def _shown(inputs, output):
    return {"output": {"graph": {"nodes": ["Alice", "Bob"], "edges": [(0, 1, "follows")]}}}


@_block("reader", example=True)
class Reader:
    """Answers a question about a picture."""
    def __init__(self, layers: int = 3):
        self.encoder, self.planner, self.helper = PictureEncoder(layers), Planner(), Helper()

    def __call__(self, picture, question: str):
        return self.planner.plan(self.helper.tidy(self.encoder.encode(picture)), question)


@_block("helper", figure=False, example=_shown)
class Helper:
    def tidy(self, colours):
        return colours


def answer(layers: int = 3):
    picture = np.zeros((32, 32, 3), dtype="uint8")
    picture[8:24, 8:24] = (200, 30, 30)
    Reader(layers)(picture, "how many red squares")
    return {"accuracy": 0.5 + layers / 100}


# ── values that go through lists and dicts ──

@_block("prepare", role="input")
def prepare(item: int):
    return np.full(4, float(item))


@_block("stack", role="input")
def stack(items):
    return np.stack(items)


@_block("trunk", role="encoder", repeat=3, shared=True)
class Trunk:
    def run(self, batch):
        return batch * 2


@_block("scorer", role="head")
class Scorer:
    def run(self, hidden):
        return hidden.sum(axis=1)


@_block("network", outputs="prediction")
class Network:
    def __init__(self, width: int = 4):
        self.trunk, self.scorer = Trunk(), Scorer()

    def run(self, batch):
        hidden = self.trunk.run(batch)
        return {"hidden": hidden, "score": self.scorer.run(hidden)}


def build_network(width: int = 4):
    return Network(width)


def use_network(network):
    batch = stack([prepare(i) for i in range(3)])
    prediction = network.run(batch)
    from useml import example
    example(output={"predicted": {"nodes": [{"label": "a", "ok": True}, {"label": "b", "ok": False}],
                                  "edges": [(0, 1, "next", False)]},
                    "truth": {"nodes": ["a"], "edges": []}})
    return {"accuracy": float(prediction["score"].mean()) / 100}


@_block("prepare record", role="input")
def prepare_record(item: int):
    return {"values": np.full(4, float(item)), "label": item % 2}


@_block("batch", role="input")
def batch_records(records):
    return np.stack([r["values"] for r in records])


def use_records(n: int = 3):
    return {"total": float(batch_records([prepare_record(i) for i in range(n)]).sum())}


def counted(value: int):
    """Writes a line each time it really runs (tests count them)."""
    with open(os.environ["USEML_TEST_COUNTER"], "a") as handle:
        handle.write(f"{value}\n")
    return value


def after(value):
    with open(os.environ["USEML_TEST_COUNTER"], "a") as handle:
        handle.write("after\n")
    return value


@_block("judge", role="loss")
def judge(out: dict):
    return float(out["score"].sum())


def use_network_late(network):
    """The network's dict given to a loss after many other dicts went by (dicts are held a
    short while only): the arrow is still named after the network's output."""
    prediction = network.run(stack([prepare(i) for i in range(3)]))
    for i in range(100):
        prepare_record(i)
    return {"loss": judge(prediction)}


@_block("masked sum", hidden=("mask",))
def masked_sum(values, mask):
    return float((values * mask).sum())


def use_masked_sum():
    values, mask = np.ones((2, 3)), np.ones((2, 3), dtype=bool)
    return {"total": masked_sum(values, mask)}


# ── useml 3: the store's provenance, tables kept as numbers ─────────────────

def store_write(key: str, value: float) -> float:
    import useml

    space = useml.store.open().declare("demo/scores", cost="expensive")
    space.put(key, value)
    return value


def store_read(key: str) -> dict:
    import useml

    space = useml.store.open().declare("demo/scores", cost="expensive")
    return {"auc": space.get(key)}


def frame():
    import pandas as pd

    return pd.DataFrame({"mAP": [0.71, 0.64], "F1": [0.68, 0.62]}, index=["ours", "resnet"])


def table_figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots()
    axes.axis("off")
    axes.table(cellText=[["0.712", "0.684"], ["0.641", "0.622"]], colLabels=["mAP", "F1"],
               rowLabels=["ours", "resnet"])
    return figure
