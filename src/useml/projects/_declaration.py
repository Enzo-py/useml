"""The [project] declaration: reading it, the phase and method of a step."""
from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from ..errors import ProjectError

from ._common import CARD_FIELDS, PHASES, PHASE_KEYS, _CHECK_ORDER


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
    from .._project import section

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
NAME = re.compile(r"[A-Za-z0-9_-]+")
def project_file(start=None) -> tuple[Path, str]:
    """(the file that holds [project], the prefix of its tables): `useml.toml` → "",
    `pyproject.toml` with [tool.useml] → "tool.useml.". Without either: a new useml.toml at
    the root of the git repository (or the current folder)."""
    import subprocess

    from .._project import section, settings

    folder, _ = section("project", start)      # the project's own file, even from a
    if folder is None:                          # sub-folder that sets only [exp]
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
