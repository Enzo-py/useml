"""Declaring blocks (@useml.block): their classes, settings and docs; following their calls."""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import sys

from ._common import MAX_DOC, MAX_SETTINGS, MAX_TOOLS, SCALARS, TRACED_CALLS, _SKIP, _classes, _orphans, _quiet, _state, log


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
        from .._architecture import own_source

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
    from .._architecture import own_source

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
