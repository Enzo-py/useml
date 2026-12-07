"""Blocks: the parts of a method, declared in its code, tracked by useml alone.

A method is often a few parts that pass values to each other. For a document search:

    (query, document)
    query    ── query encoder ────▶ query_vector
    document ── document encoder ─▶ document_vector
    query_vector, document_vector ── ranker ──▶ score

Each part is a BLOCK. Declare it with `useml.block` on its class (or function):

    from useml import block

    @block("query encoder")
    class QueryEncoder:
        def __init__(self, dim=256, lowercase=True): ...
        def encode(self, query): ...

    @block("ranker", outputs="score")
    class Ranker:
        def __init__(self, temperature=0.05): ...
        def score(self, query_vector, document_vector): ...

Nothing else changes in the code. When a step of an experience runs, useml records, for
each block it builds or calls:

- its SETTINGS: the arguments of `__init__`, defaults included (`dim=256`,
  `temperature=0.05`). Plain values only; a block given to another block is named, not copied.
  They become factors of the run, `<step>.<block>.<setting>`, compared like the others;
- its VERSION: the hash of its source (12 hex characters). Two runs with the same hash ran
  the same code; the source itself leaves the machine only with `useml monitor code on`;
- the FLOW: which block's output went into which block's argument. useml sees it by
  following the objects: the value `encode` returned is the one `score` received as
  `query_vector`, so there is an arrow "query encoder → ranker", labelled `query_vector`.
  An argument no block produced is an input (`query`); a value no block took is an output
  (`score`). A block called by another block is drawn inside it.

COST. A call of a block method goes through one small wrapper. The flow is traced on the
first TRACED_CALLS calls of each step only (enough to see every path); after that the
wrapper only counts calls. Traced values are held by weak reference where Python allows
it, so a tensor is never kept alive by useml.

Which methods are followed: `forward` for a PyTorch module; otherwise `__call__` and the
public methods written in the class (`encode`, `score`, …), or the ones named in
`methods=("encode",)`. A call from a block to its own methods is not an arrow.

THE FIGURE. The dashboard draws the blocks as a figure for a paper: inputs on the left, the
blocks, outputs on the right, the main path of the data in bold, and a real example at both
ends. A few options of `block` make it say more; none is needed:

    @block("planner", role="router", tools=["search", "calculator"])
    @block("encoder", role="encoder", repeat="layers")      # "× 6": read from its setting
    @block("model", example=True)                           # a real input and output, shown

- `role`: what kind of part it is; it gives the box its colour and its tag (ROLES);
- `tools`: what the block can call, drawn as a tray of tools under it (a list of names, or
  {name: what it does}); a block declared with `role="tool"` and called by another block
  is drawn in that tray too;
- `repeat`: a count (`6`) or the name of the setting that holds it (`"layers"`): "× 6",
  drawn as a stack of distinct layers; with `shared=True`, the same weights applied again
  and again, drawn as a loop;
- `example`: `True` keeps the first call's arguments and result as a small PREVIEW (an image
  as a thumbnail, a text cut short, a tensor as its shape); or a function
  `(inputs: dict, output) -> {"input": {...}, "output": {...}}` that says what to show (decode
  token ids to words, draw a graph as {"nodes": [...], "edges": [(0, 1, "label")]}).
  A preview is data: it leaves the machine only with the share group "examples";
- `figure=False`: leave the block out of the figure (a helper);
- `hidden=("mask",)`: arguments of the block not drawn as arrows (they are named once, in
  a note under the figure). Without it, a value given to three blocks or more is already
  summed up that way, and drawn only into a block that takes nothing else.

From a step, `useml.example(input=..., output=...)` shows what the block arguments do not
hold: the prediction next to the truth, say. It wins over the blocks' examples at the
ends of the figure. In a graph, a node {"label": "Bob", "ok": False} or an edge
(0, 1, "follows", True) is drawn red (wrong) or green (right).

Written per step: `steps/<step>/blocks.json` (see `write`).
"""
from __future__ import annotations

import collections
import functools
import hashlib
import inspect
import json
import sys
import threading
import weakref
from pathlib import Path
from .._log import logger

log = logger("exp.blocks")

FORMAT = "useml-blocks/1"
TRACED_CALLS = 400            # per step: the flow is clear long before
MAX_TRACKED = 4000            # values followed at once, per step
RECENT = 64                   # dicts, lists, tuples followed at once (held, not weak)
CONTAINER_ITEMS = 32          # items of a list or dict looked into, to follow what it holds
MAX_SETTINGS = 60             # settings kept per block
MAX_BLOCKS = 200              # blocks kept per step
MAX_DOC = 400                 # characters of a block's doc
MAX_EXAMPLES = 8              # blocks whose example is kept, per step
MAX_TOOLS = 24
ROLES = ("input", "encoder", "decoder", "fusion", "head", "tool", "memory", "router", "loss", "module")
SCALARS = (bool, int, float, str, type(None))
#: The name of what an operation gives, when the code does not name it.
OP_OUTPUTS = {"pool": "pooled", "concat": "joined", "stack": "stacked", "add": "sum",
              "sub": "difference", "mul": "product", "matmul": "product"}

_local = threading.local()
_classes: dict = {}           # class or function -> {"name", "class", "code", "source", ...}


# ── declaring ─────────────────────────────────────────────────────────────────

def block(name=None, *, doc=None, outputs=None, methods=None, role=None, tools=None,
          repeat=None, shared=False, example=None, figure=True, hidden=()):
    """Declare a class or a function as a block of the method.

        @block                       # named after the class
        @block("ranker")             # a name to read in the dashboard
        @block("encoder", outputs="embedding", methods=("encode",))
        @block("ranker", doc="Scores a pair: cosine of the two vectors, over a temperature.")

    `doc`: what the block does, in a sentence or two, shown on its box; by default the first
    paragraph of the class's (or function's) docstring.

    `outputs`: the name of what the block returns (a tuple of names for a tuple); by default
    the arrow carries the name of the argument that receives it. `methods`: the methods to
    follow (default: `forward`, or `__call__` and the public methods of the class).

    For the figure (see the module's doc): `role` ("encoder", "tool", … see ROLES; any
    word is accepted), `tools` (names, or {name: doc}), `repeat` (a count, or the name of a
    setting), `example` (True, or a function `(inputs, output) -> {"input", "output"}`),
    `shared=True` when the repeats use the same weights (a loop), `figure=False` to leave
    it out, `hidden=("mask",)`: arguments not drawn as arrows into it (named in a note)."""
    figure_options = {"role": role, "tools": tools, "repeat": repeat, "shared": bool(shared),
                      "example": example, "figure": figure,
                      "hidden": [hidden] if isinstance(hidden, str) else list(hidden or ())}
    if callable(name) and not isinstance(name, str):          # bare @block
        return _declare(name, None, doc, outputs, methods, figure_options)
    return lambda target: _declare(target, name, doc, outputs, methods, figure_options)


def _tools(tools) -> dict:
    """{name: doc} of the tools a block declares (a list of names, or a dict)."""
    if not tools:
        return {}
    if isinstance(tools, str):
        tools = [tools]
    items = tools.items() if isinstance(tools, dict) else ((t, "") for t in tools)
    out = {}
    for name, doc in list(items)[:MAX_TOOLS]:
        label = getattr(name, "__name__", None) if not isinstance(name, str) else name
        out[str(label or name)[:60]] = str(doc or "")[:200]
    return out


def _declare(target, name, doc, outputs, methods, figure_options=None):
    label = str(name or getattr(target, "__name__", "block"))
    options = figure_options or {}
    _classes[target] = {"name": label, "outputs": outputs, "declared_doc": doc,
                        "role": str(options["role"]).lower()[:30] if options.get("role") else None,
                        "tools": _tools(options.get("tools")),
                        "repeat": options.get("repeat"),
                        "shared": options.get("shared") or None,
                        "example": options.get("example"),
                        "figure": options.get("figure", True) is not False,
                        "hidden": [str(h)[:60] for h in options.get("hidden") or []][:16]}
    if inspect.isclass(target):
        _wrap_init(target)
        for method in _methods_of(target, methods):
            setattr(target, method, _follow(getattr(target, method), method, target))
        return target
    return functools.wraps(target)(_follow(target, target.__name__, None))


def _methods_of(kind, methods) -> list[str]:
    if methods:
        return [m for m in methods if callable(getattr(kind, m, None))]
    torch = sys.modules.get("torch")
    if torch is not None and issubclass(kind, torch.nn.Module):
        return ["forward"]
    own = []
    for key, value in vars(kind).items():
        if isinstance(value, (staticmethod, classmethod, property)) or not callable(value):
            continue
        if key == "__call__" or not key.startswith("_"):
            own.append(key)
    return own


def _wrap_init(kind) -> None:
    original = kind.__init__

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if type(self) is kind or type(self) not in _classes:      # the declared class decides
            try:
                _born(self, kind, original, args, kwargs)
            except Exception:                                      # noqa: BLE001 - never fail user code
                _quiet()

    kind.__init__ = __init__


def _born(instance, kind, init, args, kwargs) -> None:
    try:
        bound = inspect.signature(init).bind(instance, *args, **kwargs)
        bound.apply_defaults()
        given = dict(list(bound.arguments.items())[1:])
    except (TypeError, ValueError):
        given = dict(kwargs)
    settings = {}
    for key, value in given.items():
        param = inspect.signature(init).parameters.get(key)
        if param is not None and param.kind is inspect.Parameter.VAR_KEYWORD and isinstance(value, dict):
            for k, v in value.items():
                settings[k] = _setting(v)
        elif param is not None and param.kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        else:
            settings[key] = _setting(value)
        if len(settings) >= MAX_SETTINGS:
            break
    info = {"settings": {k: v for k, v in settings.items() if v is not _SKIP}, "class": kind}
    try:
        object.__setattr__(instance, "_useml_block", info)
    except (AttributeError, TypeError):
        _orphans[id(instance)] = info
    state = _state()
    if state is not None:
        state.node(instance)["built"] = True              # built in this step: its settings are this step's


_orphans: dict = {}
_SKIP = object()


def _setting(value, depth: int = 0):
    """A setting as plain JSON: a scalar, a short list or dict of them, or a block's name."""
    if isinstance(value, SCALARS):
        return value if not isinstance(value, str) or len(value) <= 200 else value[:200] + "…"
    if isinstance(value, (list, tuple)) and len(value) <= 16 and depth < 2:
        items = [_setting(v, depth + 1) for v in value]
        return [i for i in items if i is not _SKIP]
    if isinstance(value, dict) and len(value) <= 16 and depth < 2:
        items = {str(k): _setting(v, depth + 1) for k, v in value.items()}
        return {k: v for k, v in items.items() if v is not _SKIP}
    info = _info_of(value)
    if info is not None:
        return {"$block": _classes.get(info["class"], {}).get("name", type(value).__name__)}
    if callable(value) and hasattr(value, "__qualname__"):
        return f"{getattr(value, '__module__', '')}.{value.__qualname__}".lstrip(".")
    return _SKIP


def _info_of(instance):
    try:
        info = instance.__dict__.get("_useml_block") if hasattr(instance, "__dict__") else None
    except Exception:                                              # noqa: BLE001
        info = None
    return info if info is not None else _orphans.get(id(instance))


def _class_info(target) -> dict:
    """Name, dotted class and code hash of a declared class or function (computed once)."""
    entry = _classes.setdefault(target, {"name": getattr(target, "__name__", "block"), "outputs": None})
    if "class" not in entry:
        from ._architecture import own_source

        entry["class"] = f"{target.__module__}.{target.__qualname__}"
        entry["doc"] = _doc(target, entry.get("declared_doc"))
        entry["code"] = None
        found = own_source(target)
        if found is not None:
            source, first = found
            entry["code"] = hashlib.sha256((source + _options_text(entry)).encode()).hexdigest()[:12]
            entry["source"] = {"class": entry["class"], "module": target.__module__, "line": first,
                               "lines": source.count("\n") + 1, "source": source}
    return entry


def _options_text(entry: dict) -> str:
    """The options of `block`, as text added to the source before hashing: changing one makes
    a new version, even when it is given by a variable or is a function (`example=shown`:
    its source). Empty for a block declared with a name only: its version is then the hash
    of its source alone, as before."""
    from ._architecture import own_source

    extra = {}
    for key in ("role", "tools", "repeat", "shared", "example", "figure"):     # the options of the figure
        value = entry.get(key)
        if callable(value):
            found = own_source(value)
            extra[key] = found[0] if found else getattr(value, "__qualname__", "function")
        elif value not in (None, {}, True, False, ""):
            extra[key] = value
        elif key == "figure" and value is False:
            extra[key] = False
    if not extra:
        return ""                               # no option: the version is the source's hash
    return "\n# useml block options: " + json.dumps(extra, sort_keys=True, default=str)


def _doc(target, declared) -> str:
    """The block's own words: `doc=`, else the first paragraph of its docstring (its own, not
    a parent's), on one line, MAX_DOC characters at most."""
    text = declared if declared is not None else (vars(target).get("__doc__") if inspect.isclass(target)
                                                  else getattr(target, "__doc__", None))
    if not isinstance(text, str):
        return ""
    first = inspect.cleandoc(text).split("\n\n")[0]
    first = " ".join(first.split())
    return first if len(first) <= MAX_DOC else first[: MAX_DOC - 1] + "…"


def describe(value, depth: int = 0) -> str:
    """The type of a value, short and with what matters: `Tensor[float32, 8×512]`, `str`,
    `list[int]×4`, `dict{loss, logits}`, `Document`."""
    kind = type(value)
    name = kind.__name__
    shape, dtype = getattr(value, "shape", None), getattr(value, "dtype", None)
    try:
        if shape is not None and dtype is not None and hasattr(shape, "__len__"):
            dims = "×".join(str(int(d)) for d in tuple(shape)[:6]) or "scalar"
            return f"{name}[{str(dtype).replace('torch.', '')}, {dims}]"
        if isinstance(value, (list, tuple, set, frozenset)) and depth < 2:
            inner = describe(next(iter(value)), depth + 1) if len(value) else "…"
            return f"{name}[{inner}]×{len(value)}"
        if isinstance(value, dict) and depth < 2:
            keys = [str(k) for k in list(value)[:4]]
            return "dict{" + ", ".join(keys) + (", …" if len(value) > 4 else "") + "}"
    except Exception as error:                                              # noqa: BLE001 - user objects
        log.debug("describe: %s: %s", type(error).__name__, error)
    return name


def _hint(annotation) -> str | None:
    """A type hint written in the code, as text (None when there is none)."""
    if annotation is inspect.Parameter.empty or annotation is inspect.Signature.empty:
        return None
    text = annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)
    return text[:80]


def _typed(value, hint) -> dict:
    out = {"type": describe(value)[:80]}
    if hint:
        out["hint"] = hint
    return out


# ── following the calls ───────────────────────────────────────────────────────

def _follow(function, method: str, kind):
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        signature = None

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        state = _state()
        if state is None:
            return function(*args, **kwargs)
        try:
            owner = args[0] if kind is not None and args else None
            key = owner if owner is not None else function
            if state.stack and state.stack[-1] is key:             # a block calling itself
                return function(*args, **kwargs)
            node = state.node(key)
        except Exception:                                          # noqa: BLE001
            return function(*args, **kwargs)
        node["calls"] += 1
        if not node["_placed"]:                                    # where it runs, at its first call
            node["_placed"] = True
            parent = state.nodes.get(id(state.stack[-1])) if state.stack else None
            node["inside"] = parent["name"] if parent else None
        tracing = state.traced < TRACED_CALLS
        if not tracing and (state.values or state.watch is not None):
            state.stop_tracing()                                   # release what was followed
        if tracing:
            state.traced += 1
            try:
                state.inputs(node, signature, args, kwargs, skip_self=kind is not None)
            except Exception:                                      # noqa: BLE001
                _quiet()
        state.stack.append(key)
        try:
            result = function(*args, **kwargs)
        finally:
            state.stack.pop()
        if tracing:
            try:
                state.produced(node, method, result, signature)
            except Exception:                                      # noqa: BLE001
                _quiet()
            if "example" not in node and _classes.get(node["_target"], {}).get("example"):
                try:
                    state.example(node, method, signature, args, kwargs, result, skip_self=kind is not None)
                except Exception:                                  # noqa: BLE001 - never fail user code
                    node["example"] = None
                    _quiet()
        return result

    wrapper._useml_followed = True
    return wrapper


class _Recording:
    """What the blocks did during one step."""

    def __init__(self):
        self.nodes: dict = {}         # id(key) -> node
        self.keys: dict = {}          # id(key) -> key (kept alive for the step: blocks are small)
        self.names: dict = {}         # name -> count
        self.stack: list = []
        self.traced = 0
        self.values: dict = {}        # id(value) -> (node name, label, weakref or value)
        self.edges: dict = {}         # (from, to, label, inside) -> count
        self.types: dict = {}         # (from, to, label, inside) -> {"type", "hint"} of its value
        self.taken: set = set()       # (node name, method) whose value a block took
        self.recent = collections.OrderedDict()   # containers held for a short while
        self.examples: dict = {}      # hash -> preview of a block's example input or output
        self.step_example: dict | None = None   # useml.example(...) called by the step
        self.op_keys: dict = {}       # (inside, kind, call site) -> key of an operation's node
        self.manual = 0               # > 0 inside useml.figure.*: the watch does not record twice
        self.watch = None             # the PyTorch mode that sees operations (useml.figure)

    def node(self, key) -> dict:
        found = self.nodes.get(id(key))
        if found is not None and self.keys.get(id(key)) is key:
            return found
        info = _info_of(key)
        target = info["class"] if info is not None else (key if key in _classes else type(key))
        entry = _class_info(target)
        name = entry["name"]
        count = self.names.get(name, 0) + 1
        self.names[name] = count
        if count > 1:
            name = f"{name} #{count}"
        node = {"name": name, "class": entry["class"], "code": entry.get("code"),
                "doc": entry.get("doc", ""), "inputs": {}, "outputs": {},
                **{k: entry[k] for k in ("role", "tools") if entry.get(k)},
                **({"figure": False} if entry.get("figure") is False else {}),
                **({"hidden": list(entry["hidden"])} if entry.get("hidden") else {}),
                "settings": dict((info or {}).get("settings", {})), "calls": 0,
                "built": False, "inside": None, "_target": target, "_placed": False,
                "_function": info is None}
        if len(self.nodes) < MAX_BLOCKS:
            self.nodes[id(key)] = node
            self.keys[id(key)] = key
        return node

    def example(self, node, method, signature, args, kwargs, result, *, skip_self: bool) -> None:
        """Keep a preview of this first call: its arguments, and what it returned (or what
        the block's `example` function says to show)."""
        from ..datasets._preview import preview

        if sum(1 for n in self.nodes.values() if n.get("example")) >= MAX_EXAMPLES:
            node["example"] = None
            return
        inputs = dict(_pairs(signature, args, kwargs, skip_self))
        made = node.get("_made", {}).get(method) or "out"
        chosen = _classes.get(node["_target"], {}).get("example")
        shown = chosen(inputs, result) if callable(chosen) else None
        shown = shown if isinstance(shown, dict) else {}
        sides = {"input": shown.get("input", inputs),
                 "output": shown.get("output", result if isinstance(result, dict) and not _is_graph(result)
                                     else {made: result})}
        found = {}
        for side, record in sides.items():
            if record is None:
                continue
            record = record if isinstance(record, dict) and not _is_graph(record) else {side: record}
            seen = preview(record)
            if seen["fields"]:
                digest = _example_hash(seen)
                self.examples[digest] = seen
                found[side] = digest
        node["example"] = found or None

    def _source(self, value):
        held = self.values.get(id(value))
        if held is None:
            return None
        ref = held[2]
        alive = ref() if isinstance(ref, weakref.ref) else ref
        return held if alive is value else None

    def inputs(self, node, signature, args, kwargs, *, skip_self: bool) -> None:
        pairs = _pairs(signature, args, kwargs, skip_self)
        params = signature.parameters if signature is not None else {}
        for label, value in pairs:
            if isinstance(value, (bool, int, float, type(None))):
                if node["_function"] and len(node["settings"]) < MAX_SETTINGS:
                    node["settings"].setdefault(label, value)    # a function's settings: its plain arguments
                continue                                  # a setting of the call, not data
            hint = _hint(params[label].annotation) if label in params else None
            self.take(node, label, value, _typed(value, hint))

    def take(self, node, label: str, value, typed: dict) -> bool:
        """`node` received `value` as `label`: an arrow from the block (or operation) that
        made it, else from an input of the step. True when a maker was found."""
        if len(node["inputs"]) < 16:
            node["inputs"].setdefault(label, typed)
        source = self._source(value)
        # A list (or dict) of values made by a block, given at once: `collate([prep(x)
        # for x in batch])`. Its items are followed: an arrow from the block that made them.
        sources = [source] if source is not None else self._sources_in(value)
        # A dict known by its items (dicts are held a short while only) is the whole
        # output of the block that made them: named after that output, not after the
        # key of its first item (`prediction`, not `hidden`).
        by_items = source is None and isinstance(value, dict)
        for source in sources:
            self.taken.add((source[0], source[3]))
            if source[0] != node["name"]:
                arrow = (self._output_name(source[0], source[3]) or label) if by_items \
                    else (source[1] or label)
                edge = (source[0], node["name"], arrow, node["inside"])
                self.edges[edge] = self.edges.get(edge, 0) + 1
                self.types.setdefault(edge, typed)
        if not sources:
            key = (f"input:{label}", node["name"], label, node["inside"])
            self.edges[key] = self.edges.get(key, 0) + 1
            self.types.setdefault(key, typed)
        return bool(sources)

    # ── operations between blocks (useml.figure) ──
    def op(self, kind: str, *, name=None, site=None, params=None, doc="", manual=False, detail=None) -> dict:
        """The node of an operation (split, pool, concat, …) at this place of the code, inside
        the block running now: the same one at every iteration."""
        inside_node = self.nodes.get(id(self.stack[-1])) if self.stack else None
        inside = inside_node["name"] if inside_node else None
        key_id = (inside, kind, name, site, detail)     # detail: two slices on one line differ
        key = self.op_keys.get(key_id)
        if key is not None and id(key) in self.nodes:
            return self.nodes[id(key)]
        key = object()
        label = str(name or kind)[:60]
        count = self.names.get(label, 0) + 1
        self.names[label] = count
        node = {"name": label if count == 1 else f"{label} #{count}", "class": f"op.{kind}",
                "code": None, "doc": str(doc or "")[:MAX_DOC], "op": kind, "role": "op",
                "params": params or {}, "inputs": {}, "outputs": {}, "settings": {}, "calls": 0,
                "built": False, "inside": inside, "_target": None, "_placed": True,
                "_function": False, "_manual": manual, **({"site": site} if site else {})}
        if len(self.nodes) < MAX_BLOCKS:
            self.op_keys[key_id] = key
            self.nodes[id(key)] = node
            self.keys[id(key)] = key
        return node

    def op_made(self, node, outputs: list) -> None:
        """What an operation gave: [(name or None, value)], followed like a block's output."""
        made = node.setdefault("_made", {})
        for index, (label, value) in enumerate(outputs):
            # what the arrow out of it says when nothing names it (a slice, a part of a split:
            # the argument that receives it says it better)
            label = label or OP_OUTPUTS.get(node["op"])
            method = f"{node['op']}[{index}]" if len(outputs) > 1 else node["op"]
            made[method] = label or (f"part {index + 1}" if len(outputs) > 1 else "out")
            if len(node["outputs"]) < 16:
                node["outputs"].setdefault(made[method], _typed(value, None))
            self._hold(value, node, label, method)

    def _output_name(self, name: str, method: str):
        """What the block `name` calls the value its `method` returned ("out" by default)."""
        for node in self.nodes.values():
            if node["name"] == name:
                return (node.get("_made") or {}).get(method)
        return None

    def _sources_in(self, value) -> list:
        """The distinct blocks (with what they made) whose values a list, a tuple or a dict
        holds, one level down, CONTAINER_ITEMS items at most."""
        if isinstance(value, dict):
            items = list(value.values())[:CONTAINER_ITEMS]
        elif isinstance(value, (list, tuple)):
            items = list(value)[:CONTAINER_ITEMS]
        else:
            return []
        found = {}
        for item in items:
            source = self._source(item) if not isinstance(item, SCALARS) else None
            if source is not None:
                found.setdefault((source[0], source[3]), source)
        return list(found.values())

    def _gathered(self, node, result, label: str, method: str) -> None:
        """A block that returns a dict, a list or a tuple made of what its inner blocks
        returned (`{"hidden": h, "score": self.scorer(h)}`): an arrow from each inner block
        to the block's output, labelled with its key. Those values are then not outputs of
        their own."""
        if isinstance(result, dict):
            pairs = [(str(k), v) for k, v in list(result.items())[:CONTAINER_ITEMS]]
        elif isinstance(result, (list, tuple)):
            pairs = [(f"{label}[{i}]", v) for i, v in enumerate(list(result)[:CONTAINER_ITEMS])]
        else:
            return
        inside = {n["name"]: n.get("inside") for n in self.nodes.values()}
        for key, item in pairs:
            source = self._source(item) if not isinstance(item, SCALARS) else None
            if source is None or source[0] == node["name"]:
                continue
            self.taken.add((source[0], source[3]))
            if inside.get(source[0]) == node["name"]:
                edge = (source[0], f"output:{label}", key, node["name"])
                self.edges[edge] = self.edges.get(edge, 0) + 1
                self.types.setdefault(edge, _typed(item, None))
        if isinstance(result, dict):
            for key, item in pairs:                 # used later, they come from this block
                self._hold(item, node, key, method)

    def produced(self, node, method: str, result, signature=None) -> None:
        """Follow what a call returned. `outputs` names it: a string (or a tuple of names for
        a tuple), or {method: name} when the block's methods return different things."""
        declared = _classes.get(node["_target"], {}).get("outputs")
        if isinstance(declared, dict):
            declared = declared.get(method)
        made = node.setdefault("_made", {})
        hint = _hint(signature.return_annotation) if signature is not None else None
        if isinstance(declared, (list, tuple)) and isinstance(result, tuple) and len(declared) == len(result):
            inside = {n["name"]: n.get("inside") for n in self.nodes.values()}
            for index, (label, item) in enumerate(zip(declared, result)):
                made[f"{method}[{index}]"] = label
                node["outputs"].setdefault(label, _typed(item, None))
                # made by a block (or an operation) inside this one: an arrow from it to
                # this output, as for a dict (`return scores, scores[..., :-1], embedding`)
                source = self._source(item) if not isinstance(item, SCALARS) else None
                if source is not None and source[0] != node["name"] and inside.get(source[0]) == node["name"]:
                    self.taken.add((source[0], source[3]))
                    edge = (source[0], f"output:{label}", label, node["name"])
                    self.edges[edge] = self.edges.get(edge, 0) + 1
                    self.types.setdefault(edge, _typed(item, None))
                self._hold(item, node, label, f"{method}[{index}]")
            return
        label = declared if isinstance(declared, str) else None
        made[method] = label or ("out" if method in ("forward", "__call__") else method)
        if len(node["outputs"]) < 16:
            node["outputs"].setdefault(made[method], _typed(result, hint))
        self._gathered(node, result, made[method], method)
        source = self._source(result) if not isinstance(result, SCALARS) else None
        if source is not None and source[0] != node["name"] and \
                any(n["name"] == source[0] and n.get("op") and n["inside"] == node["name"] for n in self.nodes.values()):
            self.taken.add((source[0], source[3]))         # an operation inside made what it returns
            edge = (source[0], f"output:{made[method]}", made[method], node["name"])
            self.edges[edge] = self.edges.get(edge, 0) + 1
            self.types.setdefault(edge, _typed(result, None))
        self._hold(result, node, label, method)
        if isinstance(result, tuple) and len(result) <= 8:        # its items are followed too
            for index, item in enumerate(result):
                self._hold(item, node, label and f"{label}[{index}]", method)

    def _hold(self, value, node, label, method: str) -> None:
        if isinstance(value, (bool, int, float, type(None))):
            return                          # a number is not followed: it is an output
        if len(self.values) >= MAX_TRACKED:
            self._forget_gone()
            if len(self.values) >= MAX_TRACKED:
                return
        try:
            ref = weakref.ref(value)
        except TypeError:
            # A dict, a list, a tuple: held for a short while only (the RECENT last ones),
            # so that what they hold (tensors) is not kept alive.
            ref = value
            self.recent[id(value)] = value
            while len(self.recent) > RECENT:
                old_id, _old = self.recent.popitem(last=False)
                if old_id != id(value):
                    self.values.pop(old_id, None)
        self.values[id(value)] = (node["name"], label, ref, method)

    def _forget_gone(self) -> None:
        """Drop the followed values that no longer exist (their weak reference is dead)."""
        for key, held in list(self.values.items()):
            ref = held[2]
            if isinstance(ref, weakref.ref) and ref() is None:
                del self.values[key]

    def stop_tracing(self) -> None:
        self.values.clear()
        self.recent.clear()
        from ._figure import unwatch

        unwatch(self)

    def _prune_ops(self) -> None:
        """Keep the operations that are glue: between blocks (in the step, or inside a block
        that holds other blocks) and whose result reaches a block, another kept operation,
        or the output of the block around them. Written with useml.figure: always kept."""
        holders = {n["inside"] for n in self.nodes.values() if not n.get("op") and n["inside"]}
        ops = {id_: n for id_, n in self.nodes.items() if n.get("op")}
        drop = {n["name"] for n in ops.values()
                if not n["_manual"] and n["inside"] is not None and n["inside"] not in holders}
        while True:
            used = {a for (a, b, _l, _i) in self.edges if b not in drop}
            more = {n["name"] for n in ops.values() if not n["_manual"] and n["name"] not in drop
                    and n["name"] not in used}
            if not more:
                break
            drop |= more
        for id_, n in list(ops.items()):
            if n["name"] in drop:
                del self.nodes[id_]
        for edge in list(self.edges):
            if edge[0] in drop or edge[1] in drop:
                self.edges.pop(edge)
                self.types.pop(edge, None)
        # numbered again among the ones kept: "mean pool", not "mean pool #3"
        renamed, count = {}, {}
        for n in self.nodes.values():
            if not n.get("op"):
                continue
            base = n["name"].rsplit(" #", 1)[0] if " #" in n["name"] else n["name"]
            count[base] = count.get(base, 0) + 1
            name = base if count[base] == 1 else f"{base} #{count[base]}"
            if name != n["name"]:
                renamed[n["name"]] = name
                n["name"] = name
        if renamed:
            self.edges = {(renamed.get(a, a), renamed.get(b, b), l, i): c for (a, b, l, i), c in self.edges.items()}
            self.types = {(renamed.get(a, a), renamed.get(b, b), l, i): t for (a, b, l, i), t in self.types.items()}
            self.taken = {(renamed.get(a, a), m) for (a, m) in self.taken}

    def result(self) -> dict:
        self._prune_ops()
        nodes = list(self.nodes.values())
        # A block built but never called sits inside the block it was given to.
        for node in nodes:
            if node["_placed"]:
                continue
            for other in nodes:
                if other is not node and any(isinstance(v, dict) and v.get("$block") == node["name"]
                                             for v in other["settings"].values()):
                    node["inside"] = other["name"]
                    break
        flow = [{"from": a, "to": b, "label": label, "inside": inside, "count": n,
                 **self.types.get((a, b, label, inside), {})}
                for (a, b, label, inside), n in self.edges.items()]
        for node in nodes:
            # what a block made that no block took: an output (of the step, or of its parent)
            for method, label in sorted(node.get("_made", {}).items()):
                if node.get("op") and not node["_manual"]:
                    continue                    # a part of an operation that no one used: glue, no output
                if (node["name"], method) in self.taken or (node["name"], method.split("[")[0]) in self.taken:
                    continue
                flow.append({"from": node["name"], "to": f"output:{label}", "label": label,
                             "inside": node["inside"], "count": 1, **node["outputs"].get(label, {})})
        for node in nodes:
            repeat = _classes.get(node["_target"], {}).get("repeat")
            if isinstance(repeat, str):                     # the name of a setting
                value = node["settings"].get(repeat)
                if isinstance(value, int) and not isinstance(value, bool):
                    node["repeat"] = value
                    node["repeat_from"] = repeat
            elif isinstance(repeat, int) and not isinstance(repeat, bool) and repeat > 1:
                node["repeat"] = repeat
            if node.get("repeat") and _classes.get(node["_target"], {}).get("shared"):
                node["shared"] = True
            if node.get("example") is None:
                node.pop("example", None)
        code = {}
        for node in nodes:
            entry = _classes.get(node["_target"], {})
            if node["code"] and entry.get("source"):
                code[node["code"]] = entry["source"]
        blocks = {n["name"]: {k: v for k, v in n.items() if not k.startswith("_")} for n in nodes}
        used = {h for n in nodes for h in (n.get("example") or {}).values()}
        used |= set((self.step_example or {}).values())
        examples = {h: v for h, v in self.examples.items() if h in used}
        return {"format": FORMAT, "blocks": blocks, "flow": flow, "code": code,
                **({"example": self.step_example} if self.step_example else {}),
                **({"examples": examples} if examples else {})}


def example(input=None, output=None, truth=None) -> None:
    """Show this input and output at the ends of the step's figure, instead of the ones the
    blocks kept: what the blocks' arguments do not hold, like the truth next to the
    prediction.

        useml.example(input={"picture": picture},
                      output={"predicted": predicted_graph},
                      truth={"true graph": true_graph})

    `truth` is what the task asks for (the ground truth): drawn under the outputs, outside
    the model, so that the figure says what the model must give.

    Each side is a dict of fields, shown as previews (see `block`). Only the first call of a
    step counts; outside a step of an experience, nothing is kept. The previews leave the
    machine only with the share group "examples"."""
    state = _state()
    if state is None or state.step_example is not None:
        return
    from ..datasets._preview import preview

    found = {}
    try:
        for side, record in (("input", input), ("output", output), ("truth", truth)):
            if record is None:
                continue
            record = record if isinstance(record, dict) and not _is_graph(record) else {side: record}
            seen = preview(record)
            if seen["fields"]:
                digest = _example_hash(seen)
                state.examples[digest] = seen
                found[side] = digest
    except Exception as error:                                              # noqa: BLE001 - never fail a step
        log.debug("example: %s: %s", type(error).__name__, error)
        return
    state.step_example = found


def _pairs(signature, args, kwargs, skip_self: bool) -> list:
    """[(argument name, value)] of one call, `self` left out."""
    if signature is not None:
        try:
            pairs = list(signature.bind(*args, **kwargs).arguments.items())
        except TypeError:
            pairs = [(f"arg{i}", a) for i, a in enumerate(args)] + list(kwargs.items())
    else:
        pairs = [(f"arg{i}", a) for i, a in enumerate(args)] + list(kwargs.items())
    return pairs[1:] if skip_self and pairs else pairs


def _is_graph(value) -> bool:
    return isinstance(value, dict) and "nodes" in value and "edges" in value


def _example_hash(shown: dict) -> str:
    return hashlib.sha256(json.dumps(shown, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _quiet() -> None:
    """In an `except` of the tracing: the error is dropped (the user's code never fails
    because of useml), unless USEML_STRICT_BLOCKS=1 (useml's own tests) raises it."""
    import os

    if os.environ.get("USEML_STRICT_BLOCKS") == "1":
        raise


def _state() -> _Recording | None:
    return getattr(_local, "recording", None)


class recording:
    """`with recording(step_dir):` — record the blocks of one step, write `blocks.json`."""

    def __init__(self, folder: Path | None):
        self.folder = folder
        self.state: _Recording | None = None

    def __enter__(self):
        self.state = _Recording()
        _local.recording = self.state
        try:
            from ._figure import watch

            watch(self.state)                 # the PyTorch operations between blocks
        except Exception as error:                                          # noqa: BLE001
            log.debug("__enter__: %s: %s", type(error).__name__, error)
        return self.state

    def __exit__(self, *exc):
        if self.state is not None:
            from ._figure import unwatch

            unwatch(self.state)
        _local.recording = None
        if self.folder is not None and self.state is not None:
            try:
                write(self.state.result(), Path(self.folder))
            except Exception as error:                                      # noqa: BLE001 - never fail a step
                log.warning("the blocks of this step could not be written (blocks.json): %s: %s",
                            type(error).__name__, error)
        return False


def note_output(value) -> None:
    """The blocks a step returns (built there, maybe never called) are blocks of the step."""
    state = _state()
    if state is None:
        return
    seen = 0
    stack = [value]
    while stack and seen < 200:
        item = stack.pop()
        seen += 1
        if _info_of(item) is not None:
            state.node(item)
            item_vars = getattr(item, "__dict__", {})
            stack.extend(v for k, v in list(item_vars.items())[:40] if not k.startswith("_"))
        elif isinstance(item, dict):
            stack.extend(list(item.values())[:40])
        elif isinstance(item, (list, tuple)):
            stack.extend(list(item)[:40])
        elif hasattr(item, "__dict__") and not isinstance(item, type) and seen < 20:
            stack.extend(v for k, v in list(vars(item).items())[:40] if not k.startswith("_"))


# ── written per step, read back ───────────────────────────────────────────────

def write(found: dict, folder: Path) -> Path | None:
    """`blocks.json`: {"format", "blocks": {name: {class, code, settings, calls, inside, role,
    tools, repeat, example: {"input": hash, "output": hash}}}, "flow": [{from, to, label,
    inside, count}], "code": {hash: {class, module, line, lines, source}}, "examples": {hash:
    preview}}. Nothing is written for a step without blocks."""
    from ._architecture import MAX_SOURCE_BYTES

    if not found["blocks"]:
        return None
    kept, size = {}, 0
    for digest, source in found["code"].items():
        size += len(source["source"])
        if size > MAX_SOURCE_BYTES:
            break
        kept[digest] = source
    path = Path(folder) / "blocks.json"
    path.write_text(json.dumps({**found, "code": kept}, default=str))
    return path


def read(folder: Path) -> dict | None:
    """The `blocks.json` of a step folder, or None."""
    from ._architecture import MAX_SOURCE_BYTES

    path = Path(folder) / "blocks.json"
    if not path.exists() or path.stat().st_size > MAX_SOURCE_BYTES * 3:
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) and value.get("format") == FORMAT else None


_example_index: dict = {}     # path of a blocks.json -> (its mtime, the hashes of its examples)


def examples(folder: Path, skip: set | frozenset = frozenset()) -> dict:
    """{hash: preview} of the examples a step's blocks kept (empty if none). The file is read
    only when one of its hashes is not in `skip` (the ones already sent): the agent asks at
    every push."""
    path = Path(folder) / "blocks.json"
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return {}
    known = _example_index.get(str(path))
    if known and known[0] == stamp and known[1] <= set(skip):
        return {}
    found = read(folder)
    value = (found or {}).get("examples")
    value = dict(value) if isinstance(value, dict) else {}
    _example_index[str(path)] = (stamp, frozenset(value))
    return value


def sources(folder: Path) -> dict:
    """{hash: source} of a step's blocks (empty if none)."""
    found = read(folder)
    return dict((found or {}).get("code") or {})
