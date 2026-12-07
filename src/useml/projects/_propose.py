"""Proposing a declaration from what exists."""
from __future__ import annotations


from ._declaration import NAME, declared, method_of, project_file
from ._edit import add_method, set_datasets, set_field


# ── proposing a declaration from what exists ─────────────────────────────────

def propose(start=None) -> dict:
    """What `useml project init` would add, read from the experiences that exist: a method
    per first part of their names (`wide/w4` → method `wide`, matched by `wide/*`), or the
    method they declare; the datasets they read; the focus = the method of the experience
    changed last. Nothing already declared is changed: only what is missing is added."""
    from .. import exp
    from ..monitor._snapshot import _data

    path, prefix = project_file(start)
    existing = declared(start)
    methods: dict = {}
    unassigned, datasets, latest = [], [], (0.0, None)
    for experience in exp.ls():
        spec = experience.spec or {}
        method = method_of(experience.name, spec, existing) if existing else spec.get("method")
        explicit = bool(method)
        if not method and "/" in experience.name:
            method = experience.name.split("/")[0]
        if not method or not NAME.fullmatch(method):
            unassigned.append(experience.name)
            continue
        entry = methods.setdefault(method, {"experiences": [], "glob": False})
        entry["experiences"].append(experience.name)
        entry["glob"] |= not explicit
        for name in _data(spec):
            base = name.split("[")[0]
            if base not in datasets:
                datasets.append(base)
        try:
            changed = (experience.folder / "experience.json").stat().st_mtime
        except OSError:
            changed = 0.0
        latest = max(latest, (changed, method), key=lambda pair: pair[0])
    declared_methods = (existing or {}).get("methods", {})
    new_methods = {name: {"experiences": [f"{name}/*"] if info["glob"] else [],
                          "count": len(info["experiences"])}
                   for name, info in sorted(methods.items()) if name not in declared_methods}
    new_datasets = [d for d in datasets if d not in (existing or {}).get("datasets", [])]
    folder = path.parent
    return {"file": str(path), "prefix": prefix, "exists": existing is not None,
            "name": None if existing else folder.name,
            "focus": None if existing and existing.get("focus") else latest[1],
            "methods": new_methods, "datasets": new_datasets, "unassigned": unassigned}


def proposal_text(plan: dict) -> str:
    """The proposal as the TOML lines it would add."""
    from .._settings import format_value

    prefix, lines = plan["prefix"], []
    head = []
    if plan["name"]:
        head += [f"name = {format_value(plan['name'])}", 'description = ""']
    if plan["focus"]:
        head.append(f"focus = {format_value(plan['focus'])}")
    if plan["datasets"]:
        head.append(f"datasets = [... + {', '.join(format_value(d) for d in plan['datasets'])}]"
                    if plan["exists"] else f"datasets = {format_value(plan['datasets'])}")
    if head:
        lines += [f"[{prefix}project]", *head, ""]
    for name, info in plan["methods"].items():
        lines += [f"[{prefix}project.methods.{name}]   # {info['count']} experience(s)",
                  'description = ""']
        if info["experiences"]:
            lines.append(f"experiences = {format_value(info['experiences'])}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n" if lines else ""


def init(start=None, *, name: str | None = None) -> dict:
    """Write the proposal (only additions). Returns it."""
    plan = propose(start)
    if name:
        plan["name"] = name if not plan["exists"] else plan["name"]
    if plan["name"]:
        set_field("name", plan["name"], start)
        set_field("description", "", start)
    for method, info in plan["methods"].items():
        add_method(method, experiences=info["experiences"] or None, start=start)
    if plan["focus"]:
        set_field("focus", plan["focus"], start)
    if plan["datasets"]:
        set_datasets(add=plan["datasets"], start=start)
    return plan
