"""`useml.figure`: what happens to the data BETWEEN the blocks, drawn in the figure.

The figure of a step draws its blocks (`useml.block`) and the values they pass to each
other. Between two blocks, the code often does something that is not a block: it cuts a
tensor in two, averages it over a dimension (a pool), glues two tensors together, adds a
block's output to another (a residual), keeps two regions of an image. A paper draws these
steps; useml draws them too, in two ways.

1. WRITTEN IN THE CODE: the functions of this module compute the usual result AND name the
   operation for the figure (they return exactly what the plain code returns):

       z = encoder(image)                                       # Tensor 8×128
       pose, shape = useml.figure.split(z, [64, 64], names=("pose", "shape"))
       g = useml.figure.pool(z, "mean", dim=1)                  # 8×50×128 → 8×128
       h = useml.figure.concat([pose, g], names=("pose", "global"))
       left, right = useml.figure.regions(image, left=(0, 0, 112, 224), right=(112, 0, 224, 224))
       y = useml.figure.op("cosine", [a, b], torch.cosine_similarity(a, b, -1))
       z = useml.figure.tensor(encoder(image), "Z")             # drawn as a slab named Z

   The figure draws `z` as a slab cut in two coloured parts, the pool as a slab flattened,
   the image with its regions framed (a real image of the data, like a block's example).

2. SEEN WITHOUT WRITING ANYTHING (PyTorch only): while a step traces its first calls,
   useml watches the PyTorch operations made on what a block returned. It keeps the glue:
   a slice (`z[:, :64]`), a split or chunk, a cat or stack, a mean or max over a dimension,
   an addition or product of two blocks' outputs (a residual, a gate), a matmul or einsum
   between two of them, any function of two blocks' outputs (`cosine_similarity`). Only
   when its result reaches another block (or the output of the block around it); the
   operations inside a block without inner blocks are its own business, not drawn. Other
   operations (`relu`, `reshape`, `.float()`) are see-through: the arrow keeps going.

   The watch stops with the tracing (the first TRACED_CALLS calls of blocks of a step):
   after that, PyTorch runs as without useml. `USEML_FIGURE_WATCH=0` turns it off.

An operation is drawn, never versioned: it has no settings and no code hash, so it makes no
factor and no new version of a method.
"""
from __future__ import annotations

import os
import sys
import weakref
from pathlib import Path

from ._blocks import MAX_EXAMPLES, MAX_TRACKED, SCALARS, TRACED_CALLS, _example_hash, _quiet, _state, _typed
from .._log import logger
from ..errors import UsageError

log = logger("exp.figure")

__all__ = ["tensor", "split", "pool", "concat", "regions", "op"]

_USEML_DIR = str(Path(__file__).resolve().parent.parent)
POOLS = ("mean", "max", "sum", "min", "first", "last")


# ── written in the code ───────────────────────────────────────────────────────

def split(x, sizes, *, dim: int = -1, names=None, name: str | None = None):
    """Cut `x` along `dim` into parts of these `sizes` (a list), or of this size each (an
    int): `torch.split` (or `numpy.split`). Returns the parts, as a tuple."""
    with _manual():
        if _is_torch(x):
            parts = tuple(x.split(sizes, dim))
        else:
            import numpy as np

            length = x.shape[dim]
            sizes_list = [sizes] * (length // sizes) + ([length % sizes] if length % sizes else []) \
                if isinstance(sizes, int) else list(sizes)
            parts = tuple(np.split(x, np.cumsum(sizes_list)[:-1], axis=dim))
    sizes_done = [int(p.shape[dim]) for p in parts]
    _mark("split", [("x", x)], _named(parts, names), name=name,
          params={"sizes": sizes_done, "dim": dim, "shape": _shape(x)})
    return parts


def pool(x, how: str = "mean", *, dim: int = 1, name: str | None = None):
    """Reduce `x` over `dim`: "mean", "max", "sum", "min", or "first" / "last" (the first
    or last item, like a [CLS] token). `x.mean(dim)`, `x.amax(dim)`, …"""
    if how not in POOLS:
        raise UsageError(f"pool: how={how!r}, expected one of {', '.join(POOLS)}")
    with _manual():
        if how in ("first", "last"):
            out = x.select(dim, 0 if how == "first" else -1) if _is_torch(x) else \
                __import__("numpy").take(x, 0 if how == "first" else -1, axis=dim)
        elif _is_torch(x):
            out = {"mean": x.mean, "max": x.amax, "sum": x.sum, "min": x.amin}[how](dim)
        else:
            import numpy as np

            out = {"mean": np.mean, "max": np.max, "sum": np.sum, "min": np.min}[how](x, axis=dim)
    _mark("pool", [("x", x)], [(None, out)], name=name or f"{how} pool",
          params={"how": how, "dim": dim, "shape": _shape(x)})
    return out


def concat(xs, *, dim: int = -1, names=None, name: str | None = None, stack: bool = False):
    """Glue these values along `dim` (`torch.cat`; `stack=True`: `torch.stack`, a new
    dimension). `xs` is a list, or a dict {name: value} whose names label the arrows."""
    items = list(xs.items()) if isinstance(xs, dict) else \
        list(zip(names or [f"x{i + 1}" for i in range(len(xs))], xs))
    values = [v for _, v in items]
    with _manual():
        if values and _is_torch(values[0]):
            import torch

            out = (torch.stack if stack else torch.cat)(values, dim)
        else:
            import numpy as np

            out = (np.stack if stack else np.concatenate)(values, axis=dim)
    _mark("stack" if stack else "concat", items, [(None, out)], name=name,
          params={"dim": dim, "sizes": [_size(v, dim) for v in values] if not stack else None,
                  "shape": _shape(out)})
    return out


def regions(image, *, name: str | None = None, example: bool = True, **boxes):
    """Keep these regions of an image, each a box (x0, y0, x1, y1) in pixels, or in
    fractions of the size when its four numbers are all between 0 and 1. Returns the
    crops, in the order given.

        top, bottom = useml.figure.regions(image, top=(0, 0, 1, .5), bottom=(0, .5, 1, 1))

    A PIL image is cropped with `.crop`; an array of shape H×W(×C) or a tensor (…×H×W) by
    slicing. With `example=True` (the default), the figure shows this image with the
    regions framed: data of the dataset, it leaves the machine only with the share group
    "examples" (like a block's example)."""
    if not boxes:
        raise UsageError("regions: give at least one box, like left=(0, 0, 112, 224)")
    width, height = _image_size(image)
    pixels = {}
    for key, box in boxes.items():
        if len(box) != 4:
            raise UsageError(f"regions: {key}={box!r} is not (x0, y0, x1, y1)")
        relative = all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in box)   # (0, .6, 1, 1): fractions
        x0, y0, x1, y1 = (box[0] * width, box[1] * height, box[2] * width, box[3] * height) if relative else box
        pixels[key] = [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))]
    with _manual():
        crops = tuple(_crop(image, b) for b in pixels.values())
    _mark("regions", [("image", image)], list(zip(pixels, crops)), name=name,
          params={"boxes": pixels, "size": [width, height]}, example=image if example else None)
    return crops


def tensor(x, name: str, *, doc: str | None = None):
    """Draw this value as a tensor: a slab with its name and its shape, from which the arrows
    to the blocks that use it leave. Returns `x` itself; nothing is computed.

        z = useml.figure.tensor(encoder(image), "Z")     # then z[:, :64], pool(z)… start from Z

    For a value that a paper draws (the latent Z, the tokens), when the code neither cuts nor
    glues it: `split` or `concat` would draw an operation the code does not do."""
    _mark("tensor", [(str(name), x)], [(str(name), x)], name=str(name),
          params={"shape": _shape(x)}, doc=doc)
    return x


def op(kind: str, inputs, output, *, names=None, name: str | None = None, doc: str | None = None):
    """Name any operation already done, for the figure: `kind` is what it is ("cosine",
    "gate", "top-k", …), `inputs` the values it used (a value, a list, or a dict {name:
    value}), `output` what it gave (returned as it is; a tuple is several outputs, named by
    `names`).

        score = useml.figure.op("cosine", {"query": q, "document": d}, (q * d).sum(-1))"""
    if isinstance(inputs, dict):
        given = list(inputs.items())
    elif isinstance(inputs, (list, tuple)):
        given = [(f"x{i + 1}", v) for i, v in enumerate(inputs)]
    else:
        given = [("x", inputs)]
    outputs = _named(output, names) if isinstance(output, tuple) else [((names or [None])[0], output)]
    _mark(str(kind)[:40], given, outputs, name=name, params={}, doc=doc)
    return output


# ── helpers of the written operations ─────────────────────────────────────────

class _manual:
    """Inside a useml.figure function: the watch does not record its own torch calls."""

    def __enter__(self):
        state = _state()
        if state is not None:
            state.manual += 1
        self.state = state

    def __exit__(self, *exc):
        if self.state is not None:
            self.state.manual -= 1
        return False


def _mark(kind, inputs, outputs, *, name=None, params=None, doc=None, example=None) -> None:
    state = _state()
    if state is None or state.traced >= TRACED_CALLS:
        return
    try:
        node = state.op(kind, name=name, site=_site(), params=_plain(params or {}), doc=doc or "", manual=True)
        node["calls"] += 1
        for label, value in inputs:
            state.take(node, label, value, _typed(value, None))
        state.op_made(node, outputs)
        if example is not None and "example" not in node:
            _example(state, node, example)
    except Exception:                                              # noqa: BLE001 - never fail user code
        _quiet()


def _example(state, node, image) -> None:
    from ..datasets._preview import preview

    if sum(1 for n in state.nodes.values() if n.get("example")) >= MAX_EXAMPLES:
        return
    seen = preview({"image": image})
    if seen["fields"]:
        digest = _example_hash(seen)
        state.examples[digest] = seen
        node["example"] = {"input": digest}


def _named(parts, names) -> list:
    names = list(names or [])
    return [(names[i] if i < len(names) else None, p) for i, p in enumerate(parts)]


def _plain(value):
    if isinstance(value, SCALARS):
        return value
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in list(value)[:32]]
    return str(value)[:60]


def _is_torch(x) -> bool:
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(x, torch.Tensor)


def _shape(x):
    shape = getattr(x, "shape", None)
    try:
        return [int(d) for d in tuple(shape)[:6]] if shape is not None else None
    except (TypeError, ValueError):
        return None


def _size(x, dim):
    shape = _shape(x)
    try:
        return shape[dim] if shape else None
    except IndexError:
        return None


def _image_size(image) -> tuple[int, int]:
    if hasattr(image, "size") and not callable(image.size) and isinstance(image.size, tuple):
        return int(image.size[0]), int(image.size[1])                  # PIL: (width, height)
    shape = _shape(image)
    if not shape or len(shape) < 2:
        raise UsageError("regions: an image is a PIL image, an array H×W(×C) or a tensor (…×H×W)")
    if not _is_torch(image) and len(shape) == 3 and shape[-1] in (1, 3, 4):
        return shape[1], shape[0]                                       # numpy H×W×C
    return shape[-1], shape[-2]


def _crop(image, box):
    x0, y0, x1, y1 = box
    if hasattr(image, "crop") and not _shape(image):
        return image.crop((x0, y0, x1, y1))
    shape = _shape(image)
    if not _is_torch(image) and len(shape) == 3 and shape[-1] in (1, 3, 4):
        return image[y0:y1, x0:x1]
    return image[..., y0:y1, x0:x1]


def _site() -> str | None:
    """file:line of the user's code that made the operation (the first frame outside useml
    and PyTorch): an operation is the same node at every iteration of a loop."""
    torch = sys.modules.get("torch")
    torch_dir = str(Path(torch.__file__).resolve().parent) if torch is not None and getattr(torch, "__file__", None) else None
    frame = sys._getframe(1)
    while frame is not None:
        file = frame.f_code.co_filename
        if not file.startswith(_USEML_DIR) and not (torch_dir and file.startswith(torch_dir)) and not file.startswith("<"):
            return f"{Path(file).name}:{frame.f_lineno}"
        frame = frame.f_back
    return None


# ── seen without writing anything: the PyTorch watch ──────────────────────────

#: PyTorch function name -> the operation drawn. "need two" operations are drawn only
#: between two different blocks' outputs (`a + b`), else they are see-through (`x * 0.5`).
KINDS = {"__getitem__": "slice",
         "split": "split", "chunk": "split", "unbind": "split", "tensor_split": "split", "split_with_sizes": "split",
         "cat": "concat", "concat": "concat", "concatenate": "concat", "hstack": "concat", "vstack": "concat",
         "stack": "stack",
         "mean": "pool", "nanmean": "pool", "sum": "pool", "amax": "pool", "max": "pool", "amin": "pool",
         "min": "pool", "logsumexp": "pool",
         "add": "add", "__add__": "add", "__radd__": "add", "__iadd__": "add", "add_": "add",
         "sub": "sub", "__sub__": "sub", "__rsub__": "sub",
         "mul": "mul", "__mul__": "mul", "__rmul__": "mul", "__imul__": "mul", "mul_": "mul",
         "matmul": "matmul", "__matmul__": "matmul", "bmm": "matmul", "einsum": "einsum"}
NEED_TWO = {"add", "sub", "mul", "matmul", "einsum"}
POOL_NAMES = {"mean": "mean", "nanmean": "mean", "sum": "sum", "amax": "max", "max": "max",
              "amin": "min", "min": "min", "logsumexp": "logsumexp"}


def watch(state) -> None:
    """Start watching PyTorch operations for this step (when PyTorch is already imported)."""
    if os.environ.get("USEML_FIGURE_WATCH", "1") == "0":
        return
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        mode = _mode_class(torch)()
        mode.__enter__()
        state.watch = mode
    except Exception:                                              # noqa: BLE001
        state.watch = None
        _quiet()


def unwatch(state) -> None:
    """Stop watching. The mode leaves PyTorch's stack only when it is on top (another mode
    entered after it stays right); otherwise it stays, and lets everything through."""
    mode, state.watch = state.watch, None
    if mode is None:
        return
    try:
        import torch.overrides

        if torch.overrides._get_current_function_mode() is mode:
            mode.__exit__(None, None, None)
    except Exception as error:                                              # noqa: BLE001
        log.debug("unwatch: %s: %s", type(error).__name__, error)


_MODE = None


def _mode_class(torch):
    global _MODE
    if _MODE is not None:
        return _MODE

    class _Watch(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            result = func(*args, **kwargs)
            state = _state()
            if state is None or state.watch is not self or state.manual or not state.values \
                    or state.traced >= TRACED_CALLS:
                return result
            try:
                _saw(state, func, args, kwargs, result)
            except Exception:                                      # noqa: BLE001 - never fail user code
                _quiet()
            return result

    _MODE = _Watch
    return _MODE


def _traced_in(state, args, kwargs, torch) -> list:
    """[(value, source)] of the arguments that are values a block (or an operation) made."""
    found = []
    for a in list(args)[:6] + list(kwargs.values())[:4]:
        items = a[:16] if isinstance(a, (list, tuple)) else (a,)
        for x in items:
            if isinstance(x, torch.Tensor):
                source = state._source(x)
                if source is not None:
                    found.append((x, source))
    return found


def _saw(state, func, args, kwargs, result) -> None:
    import torch

    found = _traced_in(state, args, kwargs, torch)
    if not found:
        return
    name = getattr(func, "__name__", "") or ""
    kind = KINDS.get(name)
    distinct = {(s[0], s[3]) for _, s in found}
    params: dict = {}
    if kind in NEED_TWO and len(distinct) < 2:
        kind = None
    if kind == "pool":
        dim = kwargs.get("dim", args[1] if len(args) > 1 and isinstance(args[1], (int, tuple, list)) else None)
        if dim is None:
            kind = None                              # a reduction to one number: a loss, a metric
        else:
            params = {"how": POOL_NAMES.get(name, name), "dim": _plain(dim)}
            if isinstance(result, tuple) and hasattr(result, "values"):
                result = result.values                # max(dim) -> (values, indices)
    if kind is None and len(distinct) >= 2 and name and not name.startswith("_") and callable(func):
        kind = name                                   # any function of two blocks' outputs
    if kind is None:
        _alias(state, result, found[0][1])
        return
    if kind == "slice":
        params = {"index": _index_text(args[1] if len(args) > 1 else None)}
    outputs = list(result) if kind == "split" and isinstance(result, (tuple, list)) else [result]
    if kind == "split":
        dim = kwargs.get("dim", args[2] if len(args) > 2 else 0)
        params = {"sizes": [int(o.shape[dim]) for o in outputs if isinstance(o, torch.Tensor)], "dim": _plain(dim)}
    if kind in ("concat", "stack"):
        dim = kwargs.get("dim", args[1] if len(args) > 1 and isinstance(args[1], int) else 0)
        params = {"dim": dim}
    if not all(isinstance(o, torch.Tensor) for o in outputs):
        return
    shape = _shape(found[0][0])
    if shape:
        params["shape"] = shape
    label = {"pool": f"{params.get('how', 'mean')} pool"}.get(kind, kind)
    node = state.op(kind, name=label, site=_site(), params=params, detail=params.get("index"))
    node["calls"] += 1
    for index, (value, source) in enumerate(found):
        state.take(node, source[1] or state._output_name(source[0], source[3]) or f"x{index + 1}", value, _typed(value, None))
    state.op_made(node, [(None, o) for o in outputs[:16]])


def _alias(state, result, source) -> None:
    """A see-through operation (relu, reshape, .float()): its result comes from the same
    block as its input."""
    import torch

    values = result if isinstance(result, (tuple, list)) and len(result) <= 8 else (result,)
    for value in values:
        if not isinstance(value, torch.Tensor) or state._source(value) is not None:
            continue                         # (an id of a value gone may be reused: then replaced)
        if len(state.values) >= MAX_TRACKED:
            state._forget_gone()
            if len(state.values) >= MAX_TRACKED:
                return
        state.values[id(value)] = (source[0], source[1], weakref.ref(value), source[3])


def _index_text(index) -> str:
    """`z[:, :64]` -> "[:, :64]"."""
    def one(i):
        if isinstance(i, slice):
            text = f"{'' if i.start is None else i.start}:{'' if i.stop is None else i.stop}"
            return text + (f":{i.step}" if i.step is not None else "")
        if i is Ellipsis:
            return "…"
        if i is None:
            return "None"
        if isinstance(i, int):
            return str(i)
        return "mask" if getattr(i, "dtype", None) is not None and "bool" in str(i.dtype) else "idx"
    items = index if isinstance(index, tuple) else (index,)
    return "[" + ", ".join(one(i) for i in items) + "]"
