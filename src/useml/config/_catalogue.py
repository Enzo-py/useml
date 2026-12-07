"""The catalogue: every config of the library, whether it ever ran or not.

    config.catalogue()                       # [{name, kind, type, meta, tree, refs, …}]
    useml config catalogue [--kind models]   # the same, as a table

Each entry says what the file declares without building anything:

    name, kind, type, file, hash      where it is, what it builds, its fingerprint
    meta                              display_name, short_name, note, cite, tags, and the
                                      fields of a model card (role, paper, url, license…)
                                      when the library accepts them
    tree                              the constructors, nested: {type, args: {key: node}},
                                      `{ref: name}`, `{exp: "experience/step"}`; plain
                                      settings in `settings`
    refs, experiences                 the configs it reads (`ref:`) and the experience
                                      outputs it reads (`exp:`)
    used_by                           the configs that read IT: a shared component
    calls                             the methods called once built (`calls:`)
    blocks                            with `resolve=True` only: the types that are blocks
                                      (`@useml.block`), with their role and doc
    error                             a file that cannot be read: why (the others are kept)

Reading the catalogue imports nothing (types stay names), unless `resolve=True`.
"""
from __future__ import annotations

from pathlib import Path

from ._config import META, TYPE
from .._log import logger

log = logger("config.catalogue")

MAX_SETTING_TEXT = 120
MAX_DEPTH = 8


def _setting(value):
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if isinstance(value, str):
        return value if len(value) <= MAX_SETTING_TEXT else value[:MAX_SETTING_TEXT] + "…"
    if isinstance(value, list) and all(isinstance(v, (bool, int, float, str)) for v in value):
        text = repr(value)
        return value if len(text) <= MAX_SETTING_TEXT else f"[{len(value)} values]"
    return None


def tree(node, found: dict, depth: int = 0):
    """A config node → its constructors (see the module); fills found["refs" | "exp" |
    "types" | "calls"]."""
    if depth > MAX_DEPTH:
        return None
    if isinstance(node, list):
        items = [tree(v, found, depth + 1) for v in node]
        items = [i for i in items if i is not None]
        return {"list": items} if items else None
    if not isinstance(node, dict):
        return None
    if "exp" in node:
        path = str(node["exp"]) + (f"/{node['step']}" if node.get("step") else "")
        found["exp"].add(path)
        return {"exp": path}
    if "ref" in node:
        found["refs"].add(str(node["ref"]))
        overrides = {k: v for k, v in node.items() if k not in ("ref", "kind")}
        return {"ref": str(node["ref"]),
                **({"overrides": {k: s for k, v in overrides.items()
                                  if (s := _setting(v)) is not None}} if overrides else {})}
    out: dict = {}
    if TYPE in node:
        found["types"].add(str(node[TYPE]))
        out["type"] = str(node[TYPE])
    args, settings = {}, {}
    for key, value in node.items():
        if key in (TYPE, META):
            continue
        if key == "calls" and isinstance(value, dict):
            found["calls"].update(str(m) for m in value)
            out["calls"] = {str(m): tree(v, found, depth + 1) for m, v in value.items()}
            continue
        sub = tree(value, found, depth + 1)
        if sub is not None:
            args[str(key)] = sub
        elif (shown := _setting(value)) is not None or value is None:
            settings[str(key)] = shown
    if args:
        out["args"] = args
    if settings:
        out["settings"] = settings
    return out or None


def _relative(path: Path | None, library) -> str | None:
    if path is None:
        return None
    try:
        return path.relative_to(library.root.parent).as_posix()
    except ValueError:
        return str(path)


def _read(path: Path) -> dict:
    import yaml

    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"the root is a {type(raw).__name__}, not a mapping")
    if TYPE not in raw:
        raise ValueError("`type:` is missing")
    return raw


def catalogue(library=None, *, kinds=None, resolve: bool = False) -> list[dict]:
    """Every config of `library` (default: the project's) — see the module."""
    from . import library as default_library
    from ._config import Config

    library = library or default_library()
    wanted = [kinds] if isinstance(kinds, str) else kinds
    entries = []
    for kind, names in library.ls().items():
        if wanted and kind not in wanted:
            continue
        for name in names:
            path = library._file(name, kind)
            entry = {"name": name, "kind": kind, "file": _relative(path, library)}
            try:
                raw = _read(path)
            except Exception as error:                              # noqa: BLE001
                entry["error"] = f"{type(error).__name__}: {error}"[:300]
                entries.append(entry)
                continue
            found = {"refs": set(), "exp": set(), "types": set(), "calls": set()}
            meta = raw.get(META) if isinstance(raw.get(META), dict) else {}
            config = Config(name=name, kind=kind, path=path, type=str(raw[TYPE]),
                            kwargs={k: v for k, v in raw.items() if k not in (META, TYPE)},
                            meta=meta)
            entry.update({"type": config.type, "hash": config.hash,
                          "meta": {k: v for k, v in meta.items()
                                   if isinstance(v, (str, int, float, bool, list, dict))},
                          "tree": tree(raw, found),
                          "refs": sorted(found["refs"]), "experiences": sorted(found["exp"]),
                          "types": sorted(found["types"]), "calls": sorted(found["calls"])})
            entries.append(entry)
    users: dict = {}
    for entry in entries:
        for ref in entry.get("refs", []):
            users.setdefault(ref, []).append(entry["name"])
    for entry in entries:
        entry["used_by"] = sorted(set(users.get(entry["name"], [])))
        if resolve and "types" in entry:
            entry["blocks"] = _blocks(library, entry["types"])
    return entries


def _blocks(library, types: list[str]) -> list[dict]:
    from ..exp._blocks._common import _classes

    out = []
    for name in types:
        try:
            target = library.namespace.resolve(name)
        except Exception as error:                                  # noqa: BLE001
            log.debug("catalogue: %s does not resolve: %s", name, error)
            continue
        declared = _classes.get(target)
        if declared:
            doc = (getattr(target, "__doc__", "") or "").strip().split("\n\n")[0]
            out.append({"type": name, "block": declared.get("name"),
                        "role": declared.get("role"),
                        "doc": (declared.get("declared_doc") or doc)[:400]})
    return out


def for_project(folder) -> list[dict] | None:
    """The catalogue of the project in `folder`, read without importing anything; None
    when it has no config library."""
    from .._project import section
    from ._library import Library

    root, settings = section("config", folder)
    if settings is None:
        candidate = Path(folder) / "configs"
        if not candidate.is_dir():
            return None
        library = Library(candidate)
    else:
        settings = dict(settings)
        settings.pop("pythonpath", None)
        library = Library(root / settings.pop("root", "configs"),
                          **{k: v for k, v in settings.items()
                             if k in ("kinds", "packages", "default_kind", "meta_fields")})
    return catalogue(library)


def format_table(entries: list[dict]) -> str:
    """The catalogue as lines: kind, name, type, display name, what it reads."""
    if not entries:
        return "no config"
    lines = []
    for kind in sorted({e["kind"] for e in entries}):
        group = [e for e in entries if e["kind"] == kind]
        lines.append(f"{kind} ({len(group)})")
        width = max(len(e["name"]) for e in group)
        for entry in group:
            if "error" in entry:
                lines.append(f"  {entry['name']:{width}}  ! {entry['error']}")
                continue
            meta = entry.get("meta") or {}
            shown = meta.get("display_name") or ""
            reads = [f"ref:{r}" for r in entry["refs"]] + [f"exp:{x}" for x in entry["experiences"]]
            extra = []
            if meta.get("role"):
                extra.append(str(meta["role"]))
            if entry["used_by"]:
                extra.append(f"used by {len(entry['used_by'])}")
            lines.append(f"  {entry['name']:{width}}  {entry['type']:20}  {shown}"
                         + (f"  [{', '.join(extra)}]" if extra else "")
                         + (f"  reads {', '.join(reads)}" if reads else ""))
    return "\n".join(lines)
