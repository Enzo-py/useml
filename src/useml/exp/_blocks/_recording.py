"""_Recording: what one step's blocks did (calls, values, examples)."""
from __future__ import annotations

import collections
import weakref

from ._common import CONTAINER_ITEMS, FORMAT, MAX_BLOCKS, MAX_DOC, MAX_EXAMPLES, MAX_SETTINGS, MAX_TRACKED, OP_OUTPUTS, RECENT, SCALARS, _classes, _example_hash, _is_graph, _pairs
from ._declare import _class_info, _hint, _info_of, _typed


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
        from ...datasets._preview import preview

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
        from .._figure import unwatch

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
