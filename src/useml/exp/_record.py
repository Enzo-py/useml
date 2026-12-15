"""Runs that did not come from a declared experience: recorded, adopted, imported.

Three ways in, one result: a real useml experience on disk (`experience.json`, `state.json`,
`steps/<name>/done.json`), so `exp.get`, `exp.open(...).results()`, `useml project show` and
the dashboard read it like any other run.

    exp.record("atia/table3", step="siglip", factors={"res": 512},
               results={"auc": 0.91}, figures={"roc": fig})
        A run made by hand, in a notebook or a script. The notebook (or script) is
        fingerprinted and the git state recorded, as for a launched run. Recording again
        under the same name and step replaces that step (the former folder is set aside,
        never deleted); another step is added next to the others.

    exp.adopt("experiences/reb-edges-v7", outputs={"model": "best.pt"},
              config="siglip_512_map")
        A folder of ANOTHER system read as a useml experience (named `legacy/<name>` by
        default). Nothing in the folder is changed or copied: each step's output points
        to a file or a folder of it, loaded by suffix, by `loader=`, or into the model
        that `config=` builds (`exp.get("legacy/reb-edges-v7/model")`). Its numbers
        (`*result*`, `*score*`, `*metric*`, `*eval*` JSON files) become a `results` step.

    exp.import_legacy()                 # every experience of the former system, adopted
    exp.import_store("results/scores")  # the JSON cells of a store space, as one run

An adopted or imported run says so (`origin`, and `imported`: its date and the commit it
came from, when the former system wrote one).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

from .._log import logger
from ..errors import ExperienceError, NotFoundError, UsageError

log = logger("exp.record")

RECORDED, ADOPTED, IMPORTED = "recorded", "adopted", "imported"
LEGACY_PREFIX = "legacy"
#: JSON files of a former experience read as its numbers.
RESULT_WORDS = ("result", "score", "metric", "eval", "summary")
MAX_RESULT_FILE = 2 << 20
MAX_LEGACY_SPEC = 64 << 10
#: Suffixes `exp.get` knows how to read in an adopted folder, without `loader=`.
WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".safetensors")


def recorded(**factors):
    """The function a recorded step names (its factors are its arguments). Never called:
    a recorded step is done when it is written."""
    return None


def adopted(**options):
    """The function an adopted step names. Never called."""
    return None


# ── where the run came from ───────────────────────────────────────────────────

def _ipython():
    module = sys.modules.get("IPython")
    if module is None:
        return None
    try:
        return module.get_ipython()
    except Exception as error:                                  # noqa: BLE001
        log.debug("get_ipython: %s", error)
        return None


def source_of(source=None) -> dict:
    """{kind, path, sha} of the notebook or script that records: `source` when given,
    else the notebook of this kernel (Jupyter, VS Code), else the script being run, else
    the code typed in this IPython session."""
    if source is not None:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise NotFoundError(f"exp.record: source {source} is not a file")
        return _file_source(path)
    shell = _ipython()
    if shell is not None:
        namespace = getattr(shell, "user_ns", {}) or {}
        for variable in ("__vsc_ipynb_file__", "__session__"):
            candidate = namespace.get(variable)
            if candidate and str(candidate).endswith(".ipynb") and Path(candidate).is_file():
                return _file_source(Path(candidate).resolve())
        cells = namespace.get("In") or []
        text = "\n".join(str(cell) for cell in cells)
        return {"kind": "ipython", "path": None,
                "sha": hashlib.sha256(text.encode()).hexdigest()[:16], "cells": len(cells)}
    main = getattr(sys.modules.get("__main__"), "__file__", None)
    if main and Path(main).is_file():
        return _file_source(Path(main).resolve())
    return {"kind": "unknown", "path": None, "sha": None}


def _file_source(path: Path) -> dict:
    data = path.read_bytes()
    kind = "notebook" if path.suffix == ".ipynb" else "script"
    if kind == "notebook":
        data = _notebook_code(data)              # outputs and counters change, not the code
    from ._provenance import project_root

    root = project_root(path.parent)
    try:
        shown = path.relative_to(root).as_posix()
    except ValueError:
        shown = str(path)
    return {"kind": kind, "path": shown, "sha": hashlib.sha256(data).hexdigest()[:16]}


def _notebook_code(data: bytes) -> bytes:
    try:
        notebook = json.loads(data)
        cells = [cell.get("source", "") for cell in notebook.get("cells", [])
                 if cell.get("cell_type") == "code"]
    except (ValueError, AttributeError):
        return data
    return "\n\n".join("".join(c) if isinstance(c, list) else str(c) for c in cells).encode()


# ── writing a finished experience ─────────────────────────────────────────────

def _fingerprint(*parts) -> str:
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _plain(value, where: str):
    try:
        return json.loads(json.dumps(value))
    except (TypeError, ValueError):
        raise UsageError(f"{where} must hold plain values (numbers, texts, lists, dicts)") \
            from None


def _folder(name: str) -> Path:
    from ._experience import _check_name, _is_ours, root

    folder = root() / _check_name(name)
    spec = folder / "experience.json"
    if spec.exists() and not _is_ours(spec):
        raise ExperienceError(f"{folder} holds an experience of another system; useml never "
                              f"overwrites it. exp.adopt({str(folder)!r}) reads it under "
                              f"another name.")
    return folder


def _write_spec(folder: Path, spec: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / ".experience.json.tmp"
    temporary.write_text(json.dumps(spec, indent=1, default=str))
    os.replace(temporary, folder / "experience.json")


def _write_done(step_dir: Path, fingerprint: str, output: dict, *, code: str | None,
                finished: float, seconds=None, extra: dict | None = None) -> None:
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "done.json").write_text(json.dumps(
        {"fingerprint": fingerprint, "seconds": seconds, "finished": finished,
         "output": output, "code": code, **(extra or {})}, indent=1))


def _finish(folder: Path, spec: dict, *, started: float, finished: float,
            host: str | None, origin: str) -> None:
    from ._runtime import DONE, write_state

    spec["fingerprint"] = _fingerprint([s["fingerprint"] for s in spec["steps"]])
    _write_spec(folder, spec)
    write_state(folder, status=DONE, started=started, finished=finished, host=host,
                name=spec["name"], step=None, step_progress=None, error=None,
                steps_done=[s["name"] for s in spec["steps"]], origin=origin)
    try:                                     # the daemon of this machine looks after it
        from ..daemon._registry import auto_add

        auto_add(folder)
        auto_add(Path.cwd())
    except Exception as error:                                  # noqa: BLE001
        log.debug("auto_add: %s", error)


def _log(folder: Path, line: str) -> None:
    with open(folder / "run.log", "a") as file:
        file.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} {line} ===\n")


# ── exp.record ────────────────────────────────────────────────────────────────

def _save_figure(value, step_dir: Path, name: str) -> str:
    if hasattr(value, "savefig"):
        from ._outputs import save_figure

        file = f"figure-{name}.png"
        save_figure(value, step_dir / file)
        return file
    path = Path(value).expanduser()
    if not path.is_file():
        raise UsageError(f"exp.record: figure {name!r} is neither a matplotlib figure nor a "
                         f"file ({value!r})")
    file = f"figure-{name}{path.suffix.lower()}"
    shutil.copy2(path, step_dir / file)
    numbers = path.with_suffix(".json")              # the numbers its report wrote beside it
    if numbers.is_file():
        shutil.copy2(numbers, step_dir / f"figure-{name}.table.json")
    return file


def record(name: str, *, results=None, factors: dict | None = None, figures: dict | None = None,
           step: str = "record", method: str | None = None, note: str = "",
           tags: dict | None = None, source=None):
    """Record a run made by hand (see the module): `results` (numbers, any JSON), the
    `factors` it was made with, `figures` ({name: matplotlib figure or image file}).
    Returns the Experience."""
    from ._experience import Experience
    from ._runtime import set_aside

    if not isinstance(step, str) or not step.replace("-", "").replace("_", "").replace(".", "").isalnum():
        raise UsageError(f"exp.record: step name {step!r}: letters, digits, _ . - only")
    folder = _folder(name)
    results = _plain(results, "exp.record results") if results is not None else {}
    factors = _plain(dict(factors or {}), "exp.record factors")
    tags = _plain(dict(tags or {}), "exp.record tags")
    origin = source_of(source)
    previous = Experience(folder, name).spec
    if previous is not None and previous.get("origin") != RECORDED:
        raise ExperienceError(f"{name!r} is a declared experience; record under another name")
    steps = [s for s in (previous or {}).get("steps", []) if s["name"] != step]
    step_dir = folder / "steps" / step
    if step_dir.is_dir():
        set_aside(step_dir)
    step_dir.mkdir(parents=True, exist_ok=True)
    output = results
    if figures:
        if not isinstance(figures, dict):
            raise UsageError("exp.record figures: a dict {name: figure or file}")
        drawn = {key: {"$figure": _save_figure(value, step_dir, str(key))}
                 for key, value in figures.items()}
        output = {**results, "figures": drawn} if isinstance(results, dict) else \
            {"value": results, "figures": drawn}
    (step_dir / "output.json").write_text(json.dumps(output, indent=1, ensure_ascii=False))
    now = time.time()
    fingerprint = _fingerprint(step, factors, origin.get("sha"), output)
    _write_done(step_dir, fingerprint, {"kind": "json"}, code=origin.get("sha"),
                finished=now, extra={"source": origin})
    steps.append({"name": step, "function": f"{__name__}:recorded", "args": [],
                  "kwargs": factors, "reads": [], "fingerprint": fingerprint,
                  "code": origin.get("sha"), "arg_names": [], "source": origin})
    from ._experience import FORMAT

    spec = {"format": FORMAT, "name": name, "note": note or (previous or {}).get("note", ""),
            "steps": steps, "method": method or (previous or {}).get("method"),
            "tags": tags or (previous or {}).get("tags") or {}, "origin": RECORDED,
            "source": origin, "declared": now}
    from ._provenance import record_code

    try:
        record_code(folder, spec)            # the commit and the diff, as for a launch
    except Exception as error:                                  # noqa: BLE001
        log.warning("exp.record %s: the git state was not recorded (%s)", name, error)
    _finish(folder, spec, started=(previous and Experience(folder, name).state.get("started")) or now,
            finished=now, host=platform.node(), origin=RECORDED)
    where = origin.get("path") or origin["kind"]
    _log(folder, f"recorded {step} from {where}")
    return Experience(folder, name)


# ── exp.adopt ─────────────────────────────────────────────────────────────────

def _legacy_folder(folder) -> Path:
    path = Path(folder).expanduser()
    if not path.is_absolute() and not path.exists():
        from ._experience import root

        path = root() / folder
    path = path.resolve()
    if not path.is_dir():
        raise NotFoundError(f"exp.adopt: no folder {folder}")
    return path


def _legacy_spec(folder: Path) -> dict:
    path = folder / "experience.json"
    if not path.is_file() or path.stat().st_size > MAX_LEGACY_SPEC:
        return {}
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        log.warning("exp.adopt: %s is not valid JSON; adopted without it", path)
        return {}
    return value if isinstance(value, dict) else {}


def _first(mapping: dict, *keys):
    for key in keys:
        node = mapping
        for part in key.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if node not in (None, ""):
            return node
    return None


def _date(value, fallback: float) -> float:
    if isinstance(value, (int, float)) and value > 0:
        return float(value / 1000 if value > 1e11 else value)
    if isinstance(value, str):
        from datetime import datetime

        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return fallback


def legacy_origin(folder: Path, spec: dict) -> dict:
    """{from, date, commit, name} of a former experience: what its experience.json says
    (created / started / date, commit / git.commit), else the folder's date."""
    try:
        stamp = max(p.stat().st_mtime for p in [folder, *folder.iterdir()])
    except (OSError, ValueError):
        stamp = time.time()
    date = _date(_first(spec, "finished", "ended", "created", "started", "date",
                        "timestamp", "time"), stamp)
    commit = _first(spec, "commit", "git_commit", "git.commit", "git.sha", "code.commit")
    return {"from": str(folder), "date": date,
            "commit": str(commit)[:40] if commit else None,
            "name": _first(spec, "name", "id") or folder.name}


def _results_of(folder: Path) -> dict:
    """{file stem: content} of the JSON files of `folder` (and one level down) whose name
    says they hold numbers."""
    out = {}
    for path in sorted([*folder.glob("*.json"), *folder.glob("*/*.json")]):
        stem = path.relative_to(folder).with_suffix("").as_posix()
        if path.name == "experience.json" or not any(w in stem.lower() for w in RESULT_WORDS):
            continue
        if path.stat().st_size > MAX_RESULT_FILE:
            continue
        try:
            out[stem.replace("/", ".")] = json.loads(path.read_text())
        except (OSError, ValueError):
            log.warning("exp.adopt: %s is not valid JSON; left out of the results", path)
    return out


def adopt(folder, *, name: str | None = None, outputs: dict | None = None,
          config: str | dict | None = None, loader: str | None = None, results=None,
          method: str | None = None, note: str = "", tags: dict | None = None):
    """Read a folder of another system as a useml experience (see the module). `outputs`:
    {step: file or folder inside it} (default {"output": "."}); `config`: the config
    whose model the weights go into (a name, or {step: name}); `loader`: a
    "module:function" called with the path (or {step: loader}); `results`: its numbers,
    else read from its JSON files. Returns the Experience."""
    from ._experience import FORMAT, Experience, root

    legacy = _legacy_folder(folder)
    spec_in = _legacy_spec(legacy)
    if spec_in.get("format") == FORMAT:
        raise ExperienceError(f"{legacy} is already a useml experience")
    if name is None:
        try:
            relative = legacy.relative_to(root().resolve()).as_posix()
        except ValueError:
            relative = legacy.name
        name = f"{LEGACY_PREFIX}/{relative}"
    target = _folder(name)
    if (target / "experience.json").exists():
        previous = Experience(target, name).spec or {}
        if previous.get("origin") not in (ADOPTED, IMPORTED):
            raise ExperienceError(f"{name!r} is already a useml experience; adopt under "
                                  f"another name")
    origin = legacy_origin(legacy, spec_in)
    outputs = dict(outputs or {"output": "."})
    steps = []
    now = time.time()
    for step, relative in outputs.items():
        path = (legacy / relative).resolve()
        if not path.exists():
            raise NotFoundError(f"exp.adopt: {relative} is not in {legacy}")
        meta = {"kind": "adopted", "path": str(path)}
        chosen_config = config.get(step) if isinstance(config, dict) else config
        chosen_loader = loader.get(step) if isinstance(loader, dict) else loader
        if chosen_config:
            meta["config"] = {"name": chosen_config}
        if chosen_loader:
            meta["loader"] = chosen_loader
        fingerprint = _fingerprint(step, meta, origin["date"])
        _write_done(target / "steps" / step, fingerprint, meta, code=None,
                    finished=origin["date"])
        steps.append({"name": step, "function": f"{__name__}:adopted", "args": [],
                      "kwargs": {k: v for k, v in (("path", str(relative)),
                                                   ("config", chosen_config)) if v},
                      "reads": [], "fingerprint": fingerprint, "code": None, "arg_names": []})
    numbers = _plain(results, "exp.adopt results") if results is not None else _results_of(legacy)
    if numbers and "results" in outputs:
        raise UsageError("exp.adopt: a step of `outputs` is named 'results', the name of "
                         "the numbers' step; rename it")
    if numbers:
        fingerprint = _fingerprint("results", numbers)
        step_dir = target / "steps" / "results"
        step_dir.mkdir(parents=True, exist_ok=True)
        (step_dir / "output.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False))
        _write_done(step_dir, fingerprint, {"kind": "json"}, code=None, finished=origin["date"])
        steps.append({"name": "results", "function": f"{__name__}:adopted", "args": [],
                      "kwargs": {}, "reads": [], "fingerprint": fingerprint, "code": None,
                      "arg_names": []})
    legacy_kept = spec_in if len(json.dumps(spec_in, default=str)) <= MAX_LEGACY_SPEC else {}
    spec = {"format": FORMAT, "name": name,
            "note": note or str(_first(spec_in, "note", "description") or "")[:400],
            "steps": steps, "method": method, "tags": _plain(dict(tags or {}), "tags"),
            "origin": ADOPTED, "imported": origin, "legacy": legacy_kept, "declared": now}
    _finish(target, spec, started=origin["date"], finished=origin["date"], host=None,
            origin=ADOPTED)
    _log(target, f"adopted {legacy}")
    return Experience(target, name)


def load_adopted(meta: dict, folder: Path | None = None):
    """The output an adopted step points to (see `_outputs.load`): an absolute path, or one
    relative to the step's folder (a bundle carries its copy there)."""
    path = Path(meta["path"])
    if not path.is_absolute() and folder is not None:
        path = Path(folder) / path
    if not path.exists():
        raise NotFoundError(f"the adopted output {path} is gone (moved or deleted); "
                            f"exp.adopt it again from where it is now")
    if meta.get("loader"):
        from ._refs import resolve_function

        return resolve_function(meta["loader"])(path)
    if meta.get("config"):
        return _into_config(meta["config"]["name"], path)
    return read_file(path)


def read_file(path: Path):
    """A file by its suffix: JSON, numpy, torch, safetensors, pickle, YAML; a folder or
    another file: its Path."""
    suffix = path.suffix.lower()
    if path.is_dir():
        return path
    if suffix == ".json":
        return json.loads(path.read_text())
    if suffix in (".yaml", ".yml"):
        import yaml

        return yaml.safe_load(path.read_text())
    if suffix in (".npy", ".npz"):
        import numpy as np

        value = np.load(path, allow_pickle=False)
        if suffix == ".npz":
            with value:
                return {key: value[key] for key in value.files}
        return value
    if suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    if suffix in WEIGHT_SUFFIXES:
        import torch

        return torch.load(path, map_location="cpu", weights_only=False)
    if suffix in (".pkl", ".pickle"):
        import pickle

        with open(path, "rb") as file:
            return pickle.load(file)
    return path


def _weights(value):
    """The state dict inside a checkpoint: itself, or under a usual key."""
    if isinstance(value, dict):
        for key in ("state_dict", "model_state_dict", "model", "weights", "net"):
            inner = value.get(key)
            if isinstance(inner, dict) and inner:
                return inner
    return value


def _into_config(name: str, path: Path):
    from .. import config as configs

    model = configs.load_raw(name).build()            # a fresh build, never the memo
    if path.is_dir():
        found = sorted(p for p in path.iterdir() if p.suffix.lower() in WEIGHT_SUFFIXES)
        if len(found) != 1:
            raise ExperienceError(f"{path}: {len(found)} weight files; adopt the one to load "
                                  f"(outputs={{'model': '<file>'}})")
        path = found[0]
    state = _weights(read_file(path))
    if hasattr(state, "state_dict"):
        state = state.state_dict()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        log.warning("%s into %s: %d missing and %d unexpected keys (first: %s)", path.name,
                    name, len(missing), len(unexpected), (list(missing) + list(unexpected))[:3])
    return model


# ── importing the former history ─────────────────────────────────────────────

def legacy_experiences(folder=None) -> list[Path]:
    """The folders of former experiences under `folder` (default: the experiences root):
    an `experience.json` without the useml format marker."""
    from ._experience import FORMAT, root

    base = Path(folder).expanduser().resolve() if folder else root().resolve()
    if not base.is_dir():
        return []
    found = []
    for spec in sorted(base.rglob("experience.json")):
        if "steps" in spec.relative_to(base).parts or \
                spec.parent.relative_to(base).parts[:1] == (LEGACY_PREFIX,):
            continue
        if _legacy_spec(spec.parent).get("format") != FORMAT:
            found.append(spec.parent)
    return found


def import_legacy(folder=None, *, prefix: str = LEGACY_PREFIX, again: bool = False,
                  dry_run: bool = False) -> list:
    """Adopt every former experience under `folder` (see `legacy_experiences`) as
    `<prefix>/<its path>`; those already adopted are skipped unless `again`. Returns the
    Experiences (with `dry_run`, the names they would get)."""
    from ._experience import root

    base = Path(folder).expanduser().resolve() if folder else root().resolve()
    out = []
    for legacy in legacy_experiences(base):
        name = f"{prefix}/{legacy.relative_to(base).as_posix()}"
        if not again and (root() / name / "experience.json").exists():
            continue
        if dry_run:
            out.append(name)
            continue
        try:
            out.append(adopt(legacy, name=name))
        except (ExperienceError, NotFoundError, UsageError) as error:
            log.warning("exp.import_legacy: %s left out: %s", legacy, error)
    return out


def _key_label(key) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, (list, tuple)):
        return "/".join(_key_label(k) for k in key)
    if isinstance(key, dict):
        return "/".join(f"{k}={_key_label(v)}" for k, v in sorted(key.items()))
    return str(key)


def import_store(space: str, *, name: str | None = None, store=None, method: str | None = None,
                 note: str = "") -> object:
    """The JSON cells of a store `space` as one imported run (`imported/<space>` by
    default): a `results` step {key: value}, dated by the newest cell."""
    from ._experience import FORMAT, Experience
    from .. import store as stores

    store = store or stores.open(strict=False)
    entries = [e for e in store.entries(space) if e["kind"] == "json"]
    if not entries:
        raise NotFoundError(f"exp.import_store: no JSON cell in the store space {space!r}")
    numbers, versions = {}, set()
    for entry in entries:
        key = json.loads(entry["key_json"])
        value = store.get(space, key)
        if value is not None:
            numbers[_key_label(key)] = value
        if entry.get("version"):
            versions.add(str(entry["version"]))
    name = name or f"imported/{space}"
    target = _folder(name)
    date = max(float(e.get("created") or 0) for e in entries) or time.time()
    origin = {"from": f"store:{space}", "date": date,
              "commit": next(iter(versions)) if len(versions) == 1 else None,
              "name": space, "cells": len(numbers)}
    step_dir = target / "steps" / "results"
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "output.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False,
                                                     default=str))
    fingerprint = _fingerprint("results", space, numbers)
    _write_done(step_dir, fingerprint, {"kind": "json"}, code=None, finished=date)
    spec = {"format": FORMAT, "name": name, "note": note,
            "steps": [{"name": "results", "function": f"{__name__}:adopted", "args": [],
                       "kwargs": {"space": space}, "reads": [], "fingerprint": fingerprint,
                       "code": None, "arg_names": []}],
            "method": method, "tags": {}, "origin": IMPORTED, "imported": origin,
            "declared": time.time()}
    _finish(target, spec, started=date, finished=date, host=None, origin=IMPORTED)
    _log(target, f"imported from the store space {space}")
    return Experience(target, name)
