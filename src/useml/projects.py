"""useml.projects — a project, its components, and a record of every run.

A PROJECT is declared once, in the repository, so it is the same on every computer that
clones it:

    # useml.toml (or [tool.useml.project] in pyproject.toml)
    [project]
    name = "robust-vision"
    description = "Image classifiers that survive corrupted inputs."
    focus = "wide"                         # the method being worked on now
    datasets = ["cifar10", "cifar10-c"]    # the datasets of the project (more are found in runs)

    [project.methods.baseline]
    description = "ResNet-50, standard training."
    status = "reference"                   # free text: idea, active, reference, dropped…

    [project.methods.wide]
    description = "Wider blocks, same budget."
    experiences = ["vision/wide*"]         # which experiences try it (globs)

An experience belongs to a method by `exp.experience(name, method="wide")`, else by the
`experiences` globs of a method, else to none ("unassigned").

A RUN is one execution of an experience with one declaration (its fingerprint). When it
ends, `record(experience)` describes it:

    factors   what varies from one run to another: the steps' plain arguments
              (`train.epochs: 10`), the config each step reads and its overrides
              (`train.model: resnet50`, `train.model.width: 2`), the datasets, the tags
    results   every number of the steps' JSON outputs (`evaluate.accuracy: 0.91`), and the
              last / best value of every curve (`train.loss.last`)
    version   a hash of the steps' code (two runs with the same version ran the same code;
              their differences are only their factors) and the git commit

A record never holds code: only names (`module:function`), numbers, configs (YAML), and
masked texts. `useml project show` / `useml project export` read them on this machine;
the monitor keeps them in a private dataset, for every machine (see `useml docs projects`).
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import re
import time
from pathlib import Path
from .errors import ProjectError  # noqa: F401 - raised here, defined there
from ._log import read_json

FORMAT = "useml-run/1"

#: The phases of a project, in order: (key, title, words of a step's name or function that
#: put it there). The word found first in the function's name decides (else in the step's
#: name); a project can override with `[project.phases]`.
PHASES = [
    ("datasets", "Datasets & benchmarks", r"download|fetch|ingest|dataset|load_data|scrape"),
    ("processing", "Data processing", r"prep|process|extract|tokeni[sz]|encod|embed|feature|clean|split|augment|index|cache|convert"),
    ("modeling", "Modeling", r"model|build|arch|network|net\b|init|construct|define"),
    ("training", "Training", r"train|fit|finetune|fine_tune|optimi[sz]|learn|pretrain"),
    ("evaluation", "Evaluation on benchmarks", r"eval|test|score|bench|report|metric|validat|predict|infer|leaderboard"),
    ("custom", "Custom evaluation", r"plot|visual|figure|viz|tsne|t_sne|umap|pca|analy|inspect|explain|attention|probe|cluster|embedding_map|qualitative"),
]
PHASE_KEYS = [key for key, _, _ in PHASES]
_CHECK_ORDER = ["custom", "evaluation", "training", "modeling", "processing", "datasets"]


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
        from .exp._refs import resolve_function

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
    from ._settings import _toml_loads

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
    (`noise=heavy`); `{model}` and `{_}` are matched and dropped."""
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


def match_score(compiled: list, key: str, experience: str):
    """(benchmark id, metric) of a result key by the first pattern it fits; None if none."""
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
        return score_id(fields)
    return None


def set_scores(add=(), remove=(), start=None) -> Path:
    """`scores` of `[project]`: the patterns of the result keys that are benchmark scores."""
    from ._settings import edit_file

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


# ── cards: what a dataset or a benchmark is, for whoever reads the dashboard ──

CARD_FIELDS = {            # field -> characters kept
    "title": 120,          # its full name: "CIFAR-10"
    "description": 1200,   # what it holds, where it comes from
    "use": 40,             # training, evaluation, both
    "kind": 40,            # image, text, audio, video, graph, molecule, protein, table, time-series, synthetic
    "size": 120,           # "118k train / 5k val images"
    "task": 400,           # a benchmark: what the model must do, how it is scored
    "metric": 80,          # a benchmark: its main metric
    "dataset": 120,        # a benchmark: the dataset it is measured on
    "example": 800,        # one record, written out: "photo of a kitchen → person, cup; person–holds–cup"
    "image": 400,          # the URL of an example image (public)
    "url": 400,            # its page
    "license": 80,
}
CARD_USES = ("training", "evaluation", "both")


def set_card(name: str, fields: dict, start=None) -> Path:
    """Write `[project.cards."<name>"]`: the card of a dataset or of a benchmark (its name as
    the dashboard shows it). A field set to "" is removed."""
    from ._settings import edit_file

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
    from ._settings import remove_table

    path, prefix = project_file(start)
    if not remove_table(path, f'{prefix}project.cards."{name}"'):
        raise ProjectError(f"no card {name!r}")
    return path


def set_not_benchmarks(add=(), remove=(), start=None) -> Path:
    """`not_benchmarks`: globs of result keys that are not benchmarks (`train*`, `splits`)."""
    from ._settings import edit_file

    current = list((_require(start)).get("not_benchmarks", []))
    updated = [g for g in current if g not in set(remove)] + [g for g in add if g not in current]
    path, prefix = project_file(start)
    return edit_file(path, f"{prefix}project", "not_benchmarks", updated or None, remove=not updated)


def set_protocol(name: str, *, kind: str | None = None, function: str | None = None,
                 args: dict | None = None, metrics: list | None = None,
                 benchmarks: list | None = None, description: str | None = None,
                 create: bool = False, start=None) -> Path:
    """Write `[project.protocols.<name>]` (and its `.args`), keeping the rest of the file."""
    from ._settings import edit_file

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
    from ._settings import remove_table

    path, prefix = project_file(start)
    remove_table(path, f"{prefix}project.protocols.{name}.args")
    if not remove_table(path, f"{prefix}project.protocols.{name}"):
        raise ProjectError(f"no protocol {name!r}")
    return path


DATA_OUTPUTS = {"npz", "numpy", "array", "arrays", "table", "parquet", "data", "dataset", "processed"}


def phase_of(step: str, function: str = "", project: dict | None = None,
             output: str | None = None, protocol: str | None = None) -> str:
    """The phase of a step: `[project.phases]` globs on its name or function first; else the
    words of its function name; else, when it outputs data (`npz`, tables…), processing —
    a step named `train` that writes arrays prepares a split, it does not train; else the
    words of its step name; "other" when nothing matches. A protocol's step is in its
    protocol's phase (evaluation or processing)."""
    if protocol in ("evaluation", "processing"):
        return protocol
    for key, globs in ((project or {}).get("phases") or {}).items():
        if any(fnmatch.fnmatch(step, g) or fnmatch.fnmatch(function or "", g) for g in globs):
            return key
    words = [(key, re.compile(pattern, re.I)) for key, _, pattern in PHASES]
    for index, text in enumerate(((function or "").split(":")[-1], step)):
        if index == 1 and (output or "").lower() in DATA_OUTPUTS:
            return "processing"
        # The word that comes first in the name decides: `train_with_metrics` is training,
        # `umap_embeddings` a custom evaluation; on the same spot, the most specific phase.
        found = [(match.start(), _CHECK_ORDER.index(key), key) for key, word in words
                 if (match := word.search(text or ""))]
        if found:
            return min(found)[2]
    return "other"
#: Not a choice but plumbing: where a thing is and how to check it (`…fingerprint`, `…_path`).
PLUMBING_KEY = re.compile(r"(fingerprint|checksum|digest|hash|_?path|_?dir|_?file|_?root|"
                          r"_?url|_?folder|cache)$", re.I)
PLUMBING_VALUE = re.compile(r"^(?:[/~]|<(?:project|useml|data|datasets|redacted)>|[0-9a-f]{12,}$|"
                            r"[a-z]+://)", re.I)
#: Names of quality measures, and of counts — to pick the result a project is ranked by.
MEASURE = re.compile(r"(acc|accuracy|f1|auc|auroc|map\b|mrr|hits|ndcg|bleu|rouge|meteor|"
                     r"score|r2|corr|pearson|spearman|precision|recall|iou|dice|loss|error|"
                     r"perplexity|ppl|wer|cer|fid|rmse|mae|mse|reward|win)", re.I)
COUNT = re.compile(r"(^|[._/])(n|num|count|size|total|len|samples?|items?|rows?|version|"
                   r"seed|id|epoch|epochs|step|steps|index|year)([._]|$)|(^|[._/])n_\w+$|"
                   r"_version$|_count$", re.I)
MAX_CURVE_POINTS = 120
MAX_FACTOR_TEXT = 120
MAX_REPORT_BYTES = 64 * 1024 * 1024     # a report is read whole up to this size
#: Curves whose direction is known: lower is better / higher is better. Any other name
#: gets no "best" (a decreasing `assign` may be a loss, or not).
HIGHER_IS_BETTER = re.compile(r"(acc|accuracy|f1|auc|auroc|map\b|mrr|hits|ndcg|bleu|rouge|"
                              r"meteor|score|r2|corr|pearson|spearman|precision|recall|iou|"
                              r"dice|reward|win)", re.I)
LOWER_IS_BETTER = re.compile(r"(loss|error|err\b|perplexity|ppl|mse|mae|rmse|wer|cer|fid|"
                             r"time|seconds|latency|memory|regret|distance)", re.I)


# ── the declaration ───────────────────────────────────────────────────────────

def declared(start=None) -> dict | None:
    """The `[project]` of the nearest useml settings above `start`, normalised; None when
    there is none."""
    from ._project import section

    folder, table = section("project", start)
    if folder is None or not table:
        return None
    name = str(table.get("name") or folder.name)
    methods = {}
    for method, entry in (table.get("methods") or {}).items():
        entry = entry or {}
        methods[str(method)] = {"description": str(entry.get("description", "")),
                                "status": str(entry.get("status", "")),
                                "experiences": [str(g) for g in entry.get("experiences", [])],
                                "result": str(entry["result"]) if entry.get("result") else None}
    phases = {str(k): [str(g) for g in (v if isinstance(v, list) else [v])]
              for k, v in (table.get("phases") or {}).items() if str(k) in PHASE_KEYS}
    protocols = {}
    for key, entry in (table.get("protocols") or {}).items():
        entry = entry or {}
        protocols[str(key)] = {
            "kind": str(entry.get("kind", "evaluation")), "function": str(entry.get("function", "")),
            "args": dict(entry.get("args") or {}), "description": str(entry.get("description", "")),
            "metrics": [str(m) for m in entry.get("metrics", [])],
            "benchmarks": [str(b) for b in entry.get("benchmarks", [])]}
    cards = {}
    for key, entry in (table.get("cards") or {}).items():
        if isinstance(entry, dict):
            cards[str(key)] = {field: str(entry[field])[:limit] for field, limit in CARD_FIELDS.items()
                               if entry.get(field) not in (None, "")}
    return {"name": name, "description": str(table.get("description", "")),
            "focus": str(table["focus"]) if table.get("focus") else None, "phases": phases,
            "protocols": protocols, "cards": cards,
            "scores": [str(x) for x in table.get("scores", []) if isinstance(x, str)],
            "not_benchmarks": [str(g) for g in table.get("not_benchmarks", [])],
            "datasets": [str(d) for d in table.get("datasets", [])],
            "methods": methods, "folder": str(folder)}


def method_of(name: str, spec: dict, project: dict | None) -> str | None:
    """The method an experience tries: declared in the experience, else matched by a
    method's globs, else None."""
    if spec.get("method"):
        return str(spec["method"])
    for method, entry in ((project or {}).get("methods") or {}).items():
        if any(fnmatch.fnmatch(name, glob) for glob in entry.get("experiences", [])):
            return method
    return None


# ── what varies, what came out ────────────────────────────────────────────────

def _scalar(value) -> bool:
    return value is None or isinstance(value, (bool, int, float)) or \
        (isinstance(value, str) and len(value) <= MAX_FACTOR_TEXT)


def _flatten(prefix: str, value, out: dict) -> None:
    """Plain values of `value` under dotted keys; references to other steps, paths and
    outputs are not factors (they are the plumbing, not a choice)."""
    if isinstance(value, dict):
        if len(value) == 1:
            (kind, body), = value.items()
            if kind == "$config":
                out[prefix] = body.get("name")
                for key, item in sorted((body.get("overrides") or {}).items()):
                    _flatten(f"{prefix}.{key}", item, out)
                return
            if kind == "$dataset":
                split = body.get("split")
                out[prefix] = body.get("name", "") + (f"[{split}]" if split else "")
                return
            if kind == "$data":
                out[prefix] = body.get("name")
                return
            if kind in ("$step", "$output", "$path", "$experience"):
                return
        for key, item in sorted(value.items()):
            _flatten(f"{prefix}.{key}", item, out)
        return
    if isinstance(value, list):
        if all(_scalar(item) for item in value) and len(json.dumps(value)) <= MAX_FACTOR_TEXT:
            out[prefix] = json.dumps(value)
        else:
            for index, item in enumerate(value):
                _flatten(f"{prefix}[{index}]", item, out)
        return
    if _scalar(value):
        out[prefix] = value


def is_plumbing(key: str, value) -> bool:
    """A path, a fingerprint or a hash: where things are, not a choice of the run."""
    leaf = key.rsplit(".", 1)[-1]
    return bool(PLUMBING_KEY.search(leaf)) or \
        (isinstance(value, str) and bool(PLUMBING_VALUE.match(value)))


def main_result(keys) -> str | None:
    """The result to rank runs by, from every run's result keys (repeated per run) — when
    the method declares none (`result = …`): never a count or a label (`n_test`,
    `runner_version`); a quality measure (accuracy, f1, loss…) first; then the one most runs
    have; then a curve's best value rather than its last."""
    keys = list(keys)
    if not keys:
        return None
    def leaf(key):
        base = key[:-5] if key.endswith((".last", ".best")) else key
        return base.rsplit(".", 1)[-1]
    # Never a count or a label when anything else exists; then only keys most runs have
    # (at least a quarter as many as the most frequent one).
    pool = [k for k in keys if not COUNT.search(leaf(k))] or keys
    most = max(pool.count(k) for k in set(pool))
    common = [k for k in pool if pool.count(k) * 4 >= most]

    def rank(key):
        base = key[:-5] if key.endswith((".last", ".best")) else key
        leaf = base.rsplit(".", 1)[-1]
        return (bool(COUNT.search(leaf)), not MEASURE.search(leaf), -keys.count(key),
                key.endswith(".last"), key)
    return min(set(common), key=rank)


def factors(spec: dict) -> dict:
    """{dotted key: plain value}: every choice the declaration makes (paths, fingerprints
    and hashes are left out: they say where things are, not what was chosen)."""
    out: dict = {}
    for step in spec.get("steps", []):
        names = step.get("arg_names") or []
        for index, value in enumerate(step.get("args") or []):
            label = names[index] if index < len(names) else f"arg{index}"
            _flatten(f"{step['name']}.{label}", value, out)
        for key, value in (step.get("kwargs") or {}).items():
            _flatten(f"{step['name']}.{key}", value, out)
    for key, value in (spec.get("tags") or {}).items():
        _flatten(f"tag.{key}", value, out)
    return {key: value for key, value in out.items() if not is_plumbing(key, value)}


#: The numbers kept per run, all steps together. A report of 150 benchmarks × 10 metrics
#: is 1 500; beyond MAX_RESULTS the others are counted (`results_dropped`), not kept.
MAX_RESULTS = 5000


def _numbers(prefix: str, value, out: dict, depth: int = 0, dropped: list | None = None) -> None:
    if depth > 6:
        return
    if isinstance(value, bool) or (isinstance(value, (int, float)) and math.isfinite(value)):
        if len(out) < MAX_RESULTS:
            out[prefix] = float(value) if isinstance(value, bool) else value
        elif dropped is not None:
            dropped[0] += 1
    elif isinstance(value, dict):
        for key, item in value.items():
            _numbers(f"{prefix}.{key}", item, out, depth + 1, dropped)
    elif isinstance(value, list) and len(value) <= 20:
        for index, item in enumerate(value):
            _numbers(f"{prefix}[{index}]", item, out, depth + 1, dropped)


def numbers_of(value, prefix: str = "") -> dict:
    """{dotted key: number} of a JSON value: what a report says, without its long lists."""
    out: dict = {}
    _numbers(prefix, value, out)
    return {key.lstrip("."): number for key, number in out.items()}


def results(experience, dropped: list | None = None) -> dict:
    """{dotted key: number}: the numbers of the steps' JSON outputs (a report of any size
    up to MAX_REPORT_BYTES; lists longer than 20 are left out; at most MAX_RESULTS, the
    others counted in `dropped[0]`)."""
    out: dict = {}
    for step in experience.steps():
        path = experience.path(step["name"]) / "output.json"
        if not step["done"] or not path.exists() or path.stat().st_size > MAX_REPORT_BYTES:
            continue
        try:
            _numbers(step["name"], json.loads(path.read_text()), out, 0, dropped)
        except ValueError:
            continue
    return out


def curves(experience) -> tuple[dict, dict]:
    """({step: points (at most MAX_CURVE_POINTS)}, {"<step>.<name>.last|best": number})."""
    from .monitor._snapshot import _metrics

    drawn, summary = {}, {}
    for step in experience.steps():
        points = _metrics(experience.path(step["name"]))
        if not points:
            continue
        if len(points) > MAX_CURVE_POINTS:
            stride = len(points) / MAX_CURVE_POINTS
            points = [points[int(i * stride)] for i in range(MAX_CURVE_POINTS)] + [points[-1]]
        drawn[step["name"]] = points
        names = {key for point in points for key in point if key != "step"}
        for name in sorted(names):
            values = [p[name] for p in points if isinstance(p.get(name), (int, float))]
            if not values:
                continue
            summary[f"{step['name']}.{name}.last"] = values[-1]
            if LOWER_IS_BETTER.search(name):
                summary[f"{step['name']}.{name}.best"] = min(values)
            elif HIGHER_IS_BETTER.search(name):
                summary[f"{step['name']}.{name}.best"] = max(values)
    return drawn, summary


def _code_version(spec: dict) -> str:
    codes = "|".join(f"{s['function']}={s.get('code', '')}" for s in spec.get("steps", []))
    return hashlib.sha256(codes.encode()).hexdigest()[:8]


def _git(experience) -> dict | None:
    folders = sorted((experience.folder / "code").glob("*/code.json"))
    if not folders:
        return None
    info = read_json(folders[-1], {}, meaning="the run's git state is not shown")
    git = info.get("git") if isinstance(info, dict) else None
    if not git:
        return None
    return {"commit": str(git.get("commit", ""))[:10], "dirty": bool(git.get("dirty"))}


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
    from .exp._architecture import read

    return read(experience.path(step["name"]))


def _blocks(experience, step: dict) -> dict | None:
    """The declared blocks of this step and their flow, without their code (see
    exp._blocks): {"blocks": {name: {class, code, settings, calls, inside}}, "flow": [...]}."""
    from .exp._blocks import read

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
    from .monitor._snapshot import _data

    out = {}
    for step in spec.get("steps", []):
        out[step["name"]] = {"reads": list(step.get("reads") or []),
                             "inputs": _data({"steps": [step]})}
    return out


# ── a run's record ────────────────────────────────────────────────────────────

ENDED = ("done", "failed", "died", "stopped")


def run_id(project: str, experience) -> str:
    spec = experience.spec or {}
    state = experience.state
    try:
        ended = int((experience.folder / "state.json").stat().st_mtime)
    except OSError:
        ended = 0
    key = f"{project}|{experience.name}|{spec.get('fingerprint')}|{state.get('status')}|{ended}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def record(experience, project: dict | None = None, *, machine: str | None = None) -> dict:
    """Everything worth keeping about one run of `experience` (see the module)."""
    from . import __version__

    project = project if project is not None else declared(experience.folder)
    spec = experience.spec or {}
    state = experience.state
    steps = experience.steps()
    drawn, summary = curves(experience)
    try:
        ended = (experience.folder / "state.json").stat().st_mtime
    except OSError:
        ended = None
    started = state.get("started")
    error = None
    if state.get("status") in ("failed", "died", "stopped"):
        error = {"meaning": (state.get("exit") or {}).get("meaning"),
                 "message": "\n".join(str(state.get("error") or "").splitlines()[-12:])}
    from .monitor._snapshot import _configs, _data

    code = {step["name"]: step.get("code") for step in spec.get("steps", [])}
    wiring = step_wiring(spec)
    protocols_used = {step["name"]: step["protocol"] for step in spec.get("steps", []) if step.get("protocol")}
    name = (project or {}).get("name")
    kept_steps = [{"name": s["name"], **({"blocks": found} if (found := _blocks(experience, s)) else {})}
                  for s in steps]
    dropped = [0]                                   # numbers beyond MAX_RESULTS
    return {
        "format": FORMAT, "id": run_id(name or "", experience), "project": name,
        "method": method_of(experience.name, spec, project), "experience": experience.name,
        "note": spec.get("note", ""), "tags": spec.get("tags") or {},
        "run": spec.get("fingerprint"), "version": _code_version(spec), "git": _git(experience),
        "status": state.get("status", "new"), "started": started, "ended": ended,
        "seconds": (ended - started) if ended and started else None,
        "machine": machine, "useml": __version__, "recorded": time.time(),
        "steps": [{"name": s["name"], "function": s["function"], "done": s["done"],
                   "seconds": s["seconds"], "code": code.get(s["name"]),
                   "reads": wiring.get(s["name"], {}).get("reads", []),
                   "inputs": wiring.get(s["name"], {}).get("inputs", []),
                   "output": s.get("output"),
                   **({"protocol": proto} if (proto := protocols_used.get(s["name"])) else {}),
                   "phase": phase_of(s["name"], s["function"], project, s.get("output"),
                                     (protocols_used.get(s["name"]) or {}).get("kind")),
                   **({"architecture": arch} if (arch := _architecture(experience, s)) else {}),
                   **({"blocks": found} if (found := _blocks(experience, s)) else {})}
                  for s in steps],
        "declaration": declaration_code(spec, experience.name,
                                        method_of(experience.name, spec, project)),
        "factors": {**block_factors(kept_steps), **factors(spec)}, "results": {**results(experience, dropped), **summary},
        **({"results_dropped": dropped[0]} if dropped[0] else {}),
        "curves": drawn, "configs": _configs(spec), "datasets": _data(spec), "error": error,
    }


def runs(start=None, *, ended_only: bool = True) -> list[dict]:
    """Records of this project's experiences on this machine, newest first."""
    from . import exp

    project = declared(start)
    if project is None:
        return []
    out = []
    for experience in exp.ls():
        if ended_only and experience.status not in ENDED:
            continue
        out.append(record(experience, project))
    return sorted(out, key=lambda r: r.get("ended") or 0, reverse=True)


# ── changing the declaration without opening the file ────────────────────────

NAME = re.compile(r"[A-Za-z0-9_-]+")


def project_file(start=None) -> tuple[Path, str]:
    """(the file that holds [project], the prefix of its tables): `useml.toml` → "",
    `pyproject.toml` with [tool.useml] → "tool.useml.". Without either: a new useml.toml at
    the root of the git repository (or the current folder)."""
    import subprocess

    from ._project import settings

    folder, _ = settings(start)
    if folder is not None:
        own = folder / "useml.toml"
        return (own, "") if own.is_file() else (folder / "pyproject.toml", "tool.useml.")
    here = Path(start or Path.cwd()).resolve()
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=here,
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        top = ""
    return (Path(top) if top else here) / "useml.toml", ""


def _check_name(name: str, what: str) -> str:
    if not NAME.fullmatch(name or ""):
        raise ProjectError(f"{what} {name!r}: letters, digits, - and _ only")
    return name


def _require(start=None) -> dict:
    project = declared(start)
    if project is None:
        raise ProjectError("no [project] here: `useml project init` proposes one from what "
                           "exists")
    return project


def set_field(field: str, value, start=None) -> Path:
    """`name`, `description` or `focus` of the project (None removes it)."""
    from ._settings import edit_file

    if field not in ("name", "description", "focus"):
        raise ProjectError(f"unknown field {field!r}")
    path, prefix = project_file(start)
    if field == "focus" and value is not None:
        project = _require(start)
        if value not in project["methods"]:
            raise ProjectError(f"no method {value!r}; known: {sorted(project['methods'])}. "
                               f"Add it first: useml project method add {value}")
    return edit_file(path, f"{prefix}project", field, value, remove=value is None)


def add_method(name: str, *, description: str = "", status: str = "",
               experiences: list | None = None, result: str | None = None,
               start=None) -> Path:
    from ._settings import edit_file

    _check_name(name, "method")
    path, prefix = project_file(start)
    project = declared(start)
    if project and name in project["methods"]:
        raise ProjectError(f"method {name!r} exists: useml project method set {name} …")
    table = f"{prefix}project.methods.{name}"
    edit_file(path, table, "description", description)
    if status:
        edit_file(path, table, "status", status)
    if experiences:
        edit_file(path, table, "experiences", list(experiences))
    if result:
        edit_file(path, table, "result", result)
    return path


def set_method(name: str, *, description: str | None = None, status: str | None = None,
               experiences: list | None = None, result: str | None = None,
               start=None) -> Path:
    """Change what is given; an empty status or list removes the key."""
    from ._settings import edit_file

    project = _require(start)
    if name not in project["methods"]:
        raise ProjectError(f"no method {name!r}: useml project method add {name}")
    path, prefix = project_file(start)
    table = f"{prefix}project.methods.{name}"
    if description is not None:
        edit_file(path, table, "description", description)
    if status is not None:
        edit_file(path, table, "status", status or None, remove=not status)
    if experiences is not None:
        edit_file(path, table, "experiences", list(experiences) or None, remove=not experiences)
    if result is not None:
        edit_file(path, table, "result", result or None, remove=not result)
    return path


def remove_method(name: str, start=None) -> Path:
    """Remove the method's table (its runs stay; they become unassigned). Clears the focus
    if it pointed at it."""
    from ._settings import remove_table

    project = _require(start)
    path, prefix = project_file(start)
    if not remove_table(path, f"{prefix}project.methods.{name}"):
        raise ProjectError(f"no table [{prefix}project.methods.{name}] in {path.name}")
    if project.get("focus") == name:
        set_field("focus", None, start)
    return path


def set_phase(phase: str, globs: list, start=None) -> Path:
    """`[project.phases] <phase> = [globs]`: steps (by name or `module:function`) put in a
    phase, whatever their names say. An empty list removes the line."""
    from ._settings import edit_file

    if phase not in PHASE_KEYS:
        raise ProjectError(f"unknown phase {phase!r}; phases: {', '.join(PHASE_KEYS)}")
    path, prefix = project_file(start)
    return edit_file(path, f"{prefix}project.phases", phase, list(globs) or None, remove=not globs)


def set_datasets(add=(), remove=(), start=None) -> Path:
    from ._settings import edit_file

    project = declared(start) or {"datasets": []}
    current = list(project["datasets"])
    updated = [d for d in current if d not in set(remove)]
    for name in add:
        if name not in updated:
            updated.append(_check_name(name, "dataset"))
    path, prefix = project_file(start)
    return edit_file(path, f"{prefix}project", "datasets", updated or None, remove=not updated)


# ── proposing a declaration from what exists ─────────────────────────────────

def propose(start=None) -> dict:
    """What `useml project init` would add, read from the experiences that exist: a method
    per first part of their names (`wide/w4` → method `wide`, matched by `wide/*`), or the
    method they declare; the datasets they read; the focus = the method of the experience
    changed last. Nothing already declared is changed: only what is missing is added."""
    from . import exp
    from .monitor._snapshot import _data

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
    from ._settings import format_value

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


# ── export ────────────────────────────────────────────────────────────────────

def summary(project: dict, records: list[dict]) -> dict:
    """The project as data: its declaration, its datasets and methods with what was run."""
    datasets: dict = {name: {"declared": True, "runs": 0, "methods": set()}
                      for name in project.get("datasets", [])}
    methods: dict = {name: {**entry, "runs": 0, "versions": set(), "last": None}
                     for name, entry in project.get("methods", {}).items()}
    for entry in records:
        method = entry.get("method") or "(unassigned)"
        slot = methods.setdefault(method, {"description": "", "status": "", "experiences": [],
                                           "runs": 0, "versions": set(), "last": None})
        slot["runs"] += 1
        slot["versions"].add(entry.get("version"))
        slot["last"] = max(slot["last"] or 0, entry.get("ended") or 0) or None
        for dataset in entry.get("datasets", []):
            base = dataset.split("[")[0]
            info = datasets.setdefault(base, {"declared": False, "runs": 0, "methods": set()})
            info["runs"] += 1
            info["methods"].add(method)
    for info in datasets.values():
        info["methods"] = sorted(info["methods"])
    for slot in methods.values():
        slot["versions"] = len(slot["versions"] - {None})
    return {"name": project["name"], "description": project.get("description", ""),
            "focus": project.get("focus"), "datasets": datasets, "methods": methods,
            "runs": len(records)}


def to_markdown(project: dict, records: list[dict]) -> str:
    """A readable export: datasets, methods (the focus first), and every run's factors that
    vary and results."""
    data = summary(project, records)
    lines = [f"# {data['name']}", ""]
    if data["description"]:
        lines += [data["description"], ""]
    if data["focus"]:
        lines += [f"Working on: **{data['focus']}**", ""]
    lines += ["## Datasets", ""]
    for name, info in sorted(data["datasets"].items()):
        used = f"{info['runs']} runs ({', '.join(info['methods'])})" if info["runs"] else "no run yet"
        lines.append(f"- {name}: {used}")
    lines += ["", "## Methods", ""]
    order = sorted(data["methods"], key=lambda m: (m != data["focus"], m))
    for name in order:
        info = data["methods"][name]
        status = f" ({info['status']})" if info.get("status") else ""
        lines.append(f"- **{name}**{status}: {info.get('description') or ''} — "
                     f"{info['runs']} runs, {info['versions']} code versions")
    if records:
        keys = sorted({k for r in records for k in r.get("factors", {})})
        varying = [k for k in keys if len({json.dumps(r["factors"].get(k)) for r in records}) > 1]
        metrics = sorted({k for r in records for k in r.get("results", {})})[:8]
        lines += ["", "## Runs", "",
                  "| method | experience | status | " + " | ".join(varying + metrics) + " |",
                  "|" + "---|" * (3 + len(varying) + len(metrics))]
        for r in records:
            cells = [r.get("method") or "", r["experience"], r["status"]]
            cells += [str(r["factors"].get(k, "")) for k in varying]
            cells += [f"{r['results'][k]:.4g}" if k in r.get("results", {}) else ""
                      for k in metrics]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


__all__ = ["Protocol", "protocol", "set_protocol", "remove_protocol", "PHASES", "PHASE_KEYS", "phase_of", "set_phase", "is_plumbing", "main_result", "project_file", "set_field", "add_method", "set_method", "remove_method",
           "set_datasets", "propose", "proposal_text", "init", "ProjectError",
           "declared", "method_of", "factors", "results", "curves", "record", "runs",
           "run_id", "summary", "to_markdown", "ENDED", "LOWER_IS_BETTER"]
