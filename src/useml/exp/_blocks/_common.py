"""Limits, shared state and small helpers of the block recorder."""
from __future__ import annotations

import hashlib
import json
import threading
from ..._log import logger

from typing import TYPE_CHECKING

if TYPE_CHECKING:                                  # a type only: no import cycle
    from ._recording import _Recording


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
_orphans: dict = {}
_SKIP = object()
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
