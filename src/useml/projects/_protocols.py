"""Protocols, scores and cards: how a project evaluates and describes its data."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from ..errors import ProjectError

from ._common import CARD_FIELDS, CARD_USES
from ._declaration import _check_name, _require, declared, project_file


# ── protocols: one way to evaluate (or to process data), the same for every model ──

class Protocol:
    """A declared protocol, used as a step: `e.step(projects.protocol("standard"), model)`.

    Its function and fixed arguments come from `[project.protocols.<name>]`; arguments given
    at the call are added. One that changes a fixed argument is recorded (`changed`): the
    run no longer follows the protocol, and its scores are kept apart from the table."""

    def __init__(self, name: str, entry: dict) -> None:
        self.name = name
        self.kind = entry.get("kind", "evaluation")
        self.function = entry["function"]
        self.args = dict(entry.get("args") or {})
        self.metrics = list(entry.get("metrics") or [])
        self.benchmarks = list(entry.get("benchmarks") or [])

    @property
    def hash(self) -> str:
        text = json.dumps({"function": self.function, "args": self.args}, sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:8]

    def target(self):
        from ..exp._refs import resolve_function

        try:
            return resolve_function(self.function)
        except (ImportError, AttributeError) as error:
            raise ProjectError(f"protocol {self.name!r}: cannot import {self.function!r} ({error})") from None

    def __repr__(self) -> str:
        return f"Protocol({self.name!r}, {self.kind}, {self.function}, {self.args})"


def protocol(name: str, start=None) -> Protocol:
    """The protocol `name` of this repository's project, to use as a step."""
    project = declared(start)
    entry = (project or {}).get("protocols", {}).get(name)
    if entry is None:
        known = sorted((project or {}).get("protocols", {}))
        raise ProjectError(f"no protocol {name!r}; declared: {known or 'none'} "
                           f"(useml project protocol add {name} --function module:function)")
    if not entry.get("function"):
        raise ProjectError(f"protocol {name!r} has no function")
    return Protocol(name, entry)


def _literal(text: str):
    """`300` → 300, `["a", "b"]` → list, `true` → True; anything else stays text."""
    from .._settings import _toml_loads

    try:
        return _toml_loads(f"v = {text}")["v"]
    except Exception:                                        # noqa: BLE001
        return text


# ── scores: which result keys are benchmark scores, declared rather than guessed ──

SCORE_NAMES = ("benchmark", "task", "metric")      # placeholders with a fixed meaning
IGNORED = ("model", "_")                            # matched, not kept


def compile_score(pattern: str):
    """`"report.noise.{noise}.{benchmark}/{encoder}.{metric}"` (optionally followed by
    `" @ <pattern of the run's name>"`) → (key regex, run regex or None, its text).

    `{name}` matches one part (no `.` nor `/`); `{name...}` matches several; `*` matches one
    part and keeps nothing; `{name=value}` matches nothing and sets it (`{benchmark=overall}`
    for a score whose key names no benchmark). `{benchmark}` and `{metric}` must appear (in the key or the run's
    name); `{task}` is optional; any other `{name}` is a SETTING of the score
    (`noise=heavy`); `{_}` is matched and dropped; `{model}` names the model scored: each
    model becomes a row of its own (`by_model`), N models × M benchmarks in one step."""
    key_text, _, run_text = (part.strip() for part in pattern.partition(" @ "))

    fixed: dict = {}

    def regex(text: str):
        out, at, names = "", 0, []
        for match in re.finditer(r"\{(\w+)=([^}]*)\}|\{(\w+)(\.\.\.)?\}|\*", text):
            out += re.escape(text[at:match.start()])
            if match.group(1):
                fixed[match.group(1)] = match.group(2)
                names.append(match.group(1))
                at = match.end()
                continue
            if match.group(0) == "*":
                out += r"[^./]+"
            else:
                name = match.group(3)
                if name in names:
                    raise ProjectError(f"score pattern {pattern!r}: {{{name}}} twice")
                names.append(name)
                out += f"(?P<{name}>{'.+?' if match.group(4) else '[^./]+'})"
            at = match.end()
        return re.compile(out + re.escape(text[at:]) + "$"), names
    key_re, key_names = regex(key_text)
    run_re, run_names = regex(run_text) if run_text else (None, [])
    both = key_names + run_names
    for needed in ("benchmark", "metric"):
        if needed not in both:
            raise ProjectError(f"score pattern {pattern!r}: needs {{{needed}}}")
    if len(set(both)) < len(both):
        raise ProjectError(f"score pattern {pattern!r}: a name is in the key and in the run")
    return key_re, run_re, pattern, fixed


def score_id(fields: dict) -> tuple[str, str]:
    """(benchmark id, metric) of matched fields: `photos/detection [encoder=x, noise=heavy]`."""
    bench = fields["benchmark"] + (f"/{fields['task']}" if fields.get("task") else "")
    settings = {k: v for k, v in fields.items() if k not in SCORE_NAMES and k not in IGNORED}
    if settings:
        bench += " [" + ", ".join(f"{k}={v}" for k, v in sorted(settings.items())) + "]"
    return bench, fields["metric"]


def match_fields(compiled: list, key: str, experience: str) -> dict | None:
    """The fields (benchmark, metric, task, model, settings) of a result key by the first
    pattern it fits; None if none."""
    for key_re, run_re, _text, fixed in compiled:
        found = key_re.match(key)
        if not found:
            continue
        fields = {**fixed, **found.groupdict()}
        if run_re is not None:
            named = run_re.match(experience or "")
            if not named:
                continue
            fields.update(named.groupdict())
        return fields
    return None


def match_score(compiled: list, key: str, experience: str):
    """(benchmark id, metric) of a result key by the first pattern it fits; None if none."""
    fields = match_fields(compiled, key, experience)
    return score_id(fields) if fields else None


def by_model(runs: list, compiled: list, methods=()) -> list:
    """One step that scores N models: a score pattern with `{model}` makes each model a row.

    A run whose scores name models (`eval.{model}.{benchmark}.{metric}`) is followed by one
    row per model: `id` `<run id>~<model>`, `of` the run's id, `model` and `label` the model,
    `method` the model when it is a declared method (a baseline scored by the same step),
    else the run's; `results` only that model's scores. The run keeps its other results.
    Runs without such scores are returned as they are."""
    out = []
    for run in runs:
        groups: dict = {}
        for key, number in (run.get("results") or {}).items():
            if not isinstance(number, (int, float)) or isinstance(number, bool):
                continue
            fields = match_fields(compiled, key, run.get("experience", ""))
            if fields and fields.get("model"):
                groups.setdefault(fields["model"], {})[key] = number
        if not groups:
            out.append(run)
            continue
        taken = {key for found in groups.values() for key in found}
        out.append({**run, "results": {k: v for k, v in run["results"].items() if k not in taken},
                    "models": sorted(groups)})
        for model, found in sorted(groups.items()):
            out.append({**run, "id": f"{run.get('id', '')}~{model}", "of": run.get("id"),
                        "model": model, "label": model,
                        "method": model if model in methods else run.get("method"),
                        "tags": {**(run.get("tags") or {}), "label": model},
                        "results": found})
    return out


def set_scores(add=(), remove=(), start=None) -> Path:
    """`scores` of `[project]`: the patterns of the result keys that are benchmark scores."""
    from .._settings import edit_file

    for pattern in add:
        compile_score(pattern)                              # fails on a wrong pattern
    current = list(_require(start).get("scores", []))
    gone = set()
    for item in remove:
        if item.isdigit() and 1 <= int(item) <= len(current):
            gone.add(current[int(item) - 1])
        elif item in current:
            gone.add(item)
        else:
            raise ProjectError(f"no score pattern {item!r} (its number or its text)")
    updated = [p for p in current if p not in gone] + [p for p in add if p not in current]
    path, prefix = project_file(start)
    return edit_file(path, f"{prefix}project", "scores", updated or None, remove=not updated)


def set_card(name: str, fields: dict, start=None) -> Path:
    """Write `[project.cards."<name>"]`: the card of a dataset or of a benchmark (its name as
    the dashboard shows it). A field set to "" is removed."""
    from .._settings import edit_file

    if not name or len(name) > 200 or '"' in name or "\\" in name:
        raise ProjectError(f"card {name!r}: a dataset or benchmark name, without quotes")
    unknown = sorted(set(fields) - set(CARD_FIELDS))
    if unknown:
        raise ProjectError(f"unknown card field(s) {', '.join(unknown)}; fields: {', '.join(CARD_FIELDS)}")
    if fields.get("use") and fields["use"] not in CARD_USES:
        raise ProjectError(f"use: {', '.join(CARD_USES)}")
    _require(start)
    path, prefix = project_file(start)
    for key, value in fields.items():
        if value is not None:
            edit_file(path, f'{prefix}project.cards."{name}"', key, value or None, remove=value == "")
    return path


def remove_card(name: str, start=None) -> Path:
    from .._settings import remove_table

    path, prefix = project_file(start)
    if not remove_table(path, f'{prefix}project.cards."{name}"'):
        raise ProjectError(f"no card {name!r}")
    return path


def set_not_benchmarks(add=(), remove=(), start=None) -> Path:
    """`not_benchmarks`: globs of result keys that are not benchmarks (`train*`, `splits`)."""
    from .._settings import edit_file

    current = list((_require(start)).get("not_benchmarks", []))
    updated = [g for g in current if g not in set(remove)] + [g for g in add if g not in current]
    path, prefix = project_file(start)
    return edit_file(path, f"{prefix}project", "not_benchmarks", updated or None, remove=not updated)


def set_protocol(name: str, *, kind: str | None = None, function: str | None = None,
                 args: dict | None = None, metrics: list | None = None,
                 benchmarks: list | None = None, description: str | None = None,
                 create: bool = False, start=None) -> Path:
    """Write `[project.protocols.<name>]` (and its `.args`), keeping the rest of the file."""
    from .._settings import edit_file

    _check_name(name, "protocol")
    project = declared(start) or {"protocols": {}}
    exists = name in project.get("protocols", {})
    if create and exists:
        raise ProjectError(f"protocol {name!r} exists: useml project protocol set {name} …")
    if not create and not exists:
        raise ProjectError(f"no protocol {name!r}: useml project protocol add {name} --function …")
    if create and not function:
        raise ProjectError("a protocol needs its function: --function module:function")
    if kind is not None and kind not in ("evaluation", "processing"):
        raise ProjectError("kind: evaluation or processing")
    if function is not None and ":" not in function:
        raise ProjectError(f"function {function!r}: write it as module:function")
    path, prefix = project_file(start)
    table = f"{prefix}project.protocols.{name}"
    for key, value in (("kind", kind or ("evaluation" if create else None)), ("function", function),
                       ("description", description), ("metrics", metrics), ("benchmarks", benchmarks)):
        if value is not None:
            edit_file(path, table, key, value if value != [] else None, remove=value == [])
    for key, value in (args or {}).items():
        edit_file(path, f"{table}.args", key, value, remove=value is None)
    return path


def remove_protocol(name: str, start=None) -> Path:
    from .._settings import remove_table

    path, prefix = project_file(start)
    remove_table(path, f"{prefix}project.protocols.{name}.args")
    if not remove_table(path, f"{prefix}project.protocols.{name}"):
        raise ProjectError(f"no protocol {name!r}")
    return path
