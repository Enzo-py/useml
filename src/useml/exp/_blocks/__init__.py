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

from ._common import (  # noqa: F401 - the package's names, as before the split
    log, FORMAT, TRACED_CALLS, MAX_TRACKED, RECENT, CONTAINER_ITEMS, MAX_SETTINGS, MAX_BLOCKS, MAX_DOC, MAX_EXAMPLES, MAX_TOOLS, ROLES, SCALARS, OP_OUTPUTS, _local, _classes, _orphans, _SKIP, _pairs, _is_graph, _example_hash, _quiet, _state)
from ._declare import (  # noqa: F401 - the package's names, as before the split
    block, _tools, _declare, _methods_of, _wrap_init, _born, _setting, _info_of, _class_info, _options_text, _doc, describe, _hint, _typed, _follow)
from ._recording import (  # noqa: F401 - the package's names, as before the split
    _Recording)
from ._record import (  # noqa: F401 - the package's names, as before the split
    example, recording, note_output)
from ._files import (  # noqa: F401 - the package's names, as before the split
    write, read, _example_index, examples, sources)
