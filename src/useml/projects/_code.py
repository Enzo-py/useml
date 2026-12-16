"""A run's declaration written back as Python, and the blocks of its steps."""
from __future__ import annotations

import re

from ._results import _flatten, is_plumbing


# ── the declaration, written back as Python ──────────────────────────────────

def _python(value, steps: dict, imports: set) -> str:
    """A declared argument → the Python that declares it again."""
    if isinstance(value, dict) and len(value) == 1:
        (kind, body), = value.items()
        if kind == "$step":
            return steps.get(body, body.replace("-", "_").replace(".", "_"))
        if kind == "$config":
            imports.add("config")
            overrides = body.get("overrides") or {}
            extra = f", overrides={overrides!r}" if overrides else ""
            kind_part = f", {body['kind']!r}" if body.get("kind") else ""
            return f"config.load({body.get('name')!r}{kind_part}{extra})"
        if kind == "$dataset":
            imports.add("datasets")
            split = f", split={body['split']!r}" if body.get("split") else ""
            field = f".field({body['field']!r})" if body.get("field") else ""
            return f"datasets.load({body.get('name')!r}{split}){field}"
        if kind == "$data":
            imports.add("data")
            return f"data.load({body.get('name')!r})"
        if kind == "$path":
            imports.add("Path")
            return f"Path({body!r})"
        if kind == "$output":
            imports.add("exp")
            return f"exp.get({(body.get('experience', '') + '/' + body.get('step', '')).strip('/')!r})"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k!r}: {_python(v, steps, imports)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(_python(v, steps, imports) for v in value) + "]"
    return repr(value)


def declaration_code(spec: dict, name: str, method: str | None = None) -> str:
    """The `with exp.experience(...)` block that declares `spec` again under `name`: the
    start of an alternative (change a value, rerun). Arguments whose parameter name is
    known are written by name (`lr=0.003`), so each value says what it is."""
    steps, imports, lines, functions = {}, {"exp"}, [], {}
    for step in spec.get("steps", []):
        module, _, function = step["function"].partition(":")
        functions.setdefault(module, set()).add(function.split(".")[0])
    taken = {n for names in functions.values() for n in names} | {"e", "exp", "config", "data",
                                                                   "datasets", "Path"}
    for step in spec.get("steps", []):
        module, _, function = step["function"].partition(":")
        local = function.split(".")[-1]
        names = step.get("arg_names") or []
        values = [_python(value, steps, imports) for value in step.get("args") or []]
        # All by name when every name is known, else all by position (never a mix).
        named = len(names) == len(values) and all(n.isidentifier() for n in names)
        args = [f"{n}={v}" for n, v in zip(names, values)] if named else values
        kwargs = [f"{k}={_python(v, steps, imports)}" for k, v in (step.get("kwargs") or {}).items()]
        variable = re.sub(r"\W", "_", step["name"])
        if not variable.isidentifier() or variable in taken:
            variable = f"{variable}_out" if variable.isidentifier() else f"step_{len(steps)}"
        taken.add(variable)
        call = ", ".join([local if "." not in function else function, *args, *kwargs,
                          f"name={step['name']!r}"])
        lines.append(f"    {variable} = e.step({call})")
        steps[step["name"]] = variable
    options = [repr(name)]
    if method:
        options.append(f"method={method!r}")
    if spec.get("tags"):
        options.append(f"tags={spec['tags']!r}")
    head = []
    useml = sorted(i for i in imports if i != "Path")
    head.append(f"from useml import {', '.join(useml)}")
    if "Path" in imports:
        head.insert(0, "from pathlib import Path")
    for module, names in sorted(functions.items()):
        head.append(f"from {module} import {', '.join(sorted(names))}")
    return "\n".join(head + ["", f"with exp.experience({', '.join(options)}) as e:", *lines]) + "\n"


def _architecture(experience, step: dict) -> dict | None:
    """The block tree of the model this step returned (see exp._architecture)."""
    if not step.get("done"):
        return None
    from ..exp._architecture import read

    return read(experience.path(step["name"]))


def _blocks(experience, step: dict) -> dict | None:
    """The declared blocks of this step and their flow, without their code (see
    exp._blocks): {"blocks": {name: {class, code, settings, calls, inside}}, "flow": [...]}."""
    from ..exp._blocks import read

    found = read(experience.path(step["name"]))         # a failed step too: it ran
    if not found:
        return None
    out = {"blocks": found.get("blocks") or {}, "flow": found.get("flow") or []}
    if isinstance(found.get("example"), dict):
        out["example"] = found["example"]               # hashes; the previews travel apart
    return out


def block_factors(steps: list) -> dict:
    """{<step>.<block>.<setting>: value}: the settings of the declared blocks, as factors."""
    out: dict = {}
    # A block's settings belong to the step that built it (a model built in `model` and
    # used in `evaluate` is counted once); a block built elsewhere, to its first step. A
    # block inside another one belongs where that one does: the parts of a model count
    # with the model, even when its step ran before they were declared.
    home: dict = {}
    parent: dict = {}
    order = {step["name"]: index for index, step in enumerate(steps)}
    for step in steps:
        for name, block in ((step.get("blocks") or {}).get("blocks") or {}).items():
            if name not in home or (block.get("built") and not home[name][1].get("built")):
                home[name] = (step["name"], block)
            if block.get("inside") and name not in parent:
                parent[name] = block["inside"]
    for name in list(home):
        top, seen = name, {name}
        while parent.get(top) in home and parent[top] not in seen:
            top = parent[top]
            seen.add(top)
        if order[home[top][0]] < order[home[name][0]]:
            home[name] = (home[top][0], home[name][1])
    for name, (step_name, block) in home.items():
        for key, value in (block.get("settings") or {}).items():
            if isinstance(value, dict) and set(value) == {"$block"}:
                continue                                       # another block: drawn, not a factor
            _flatten(f"{step_name}.{name}.{key}", value, out)
    return {key: value for key, value in out.items() if not is_plumbing(key, value)}


def step_wiring(spec: dict) -> dict:
    """{step: {"reads": the steps whose output it takes, "inputs": the data it loads}} —
    what a method's schema draws as arrows."""
    from ..monitor._snapshot import _data

    out = {}
    for step in spec.get("steps", []):
        out[step["name"]] = {"reads": list(step.get("reads") or []),
                             "inputs": _data({"steps": [step]})}
    return out
