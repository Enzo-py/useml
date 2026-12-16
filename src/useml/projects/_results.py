"""What varies and what came out of a run: factors, numbers, curves."""
from __future__ import annotations

import hashlib
import json
import math
from .._log import read_json

from ._declaration import COUNT, HIGHER_IS_BETTER, LOWER_IS_BETTER, MAX_CURVE_POINTS, MAX_FACTOR_TEXT, MAX_REPORT_BYTES, MEASURE, PLUMBING_KEY, PLUMBING_VALUE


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
    for step in experience.steps():           # the numbers of tables drawn as images
        if not step["done"]:
            continue
        for table in sorted(experience.path(step["name"]).glob("*.table.json")):
            if table.stat().st_size > MAX_REPORT_BYTES:
                continue
            try:
                _numbers(f"{step['name']}.{table.name[:-len('.table.json')]}",
                         json.loads(table.read_text()), out, 0, dropped)
            except ValueError:
                continue
    return out


def curves(experience) -> tuple[dict, dict]:
    """({step: points (at most MAX_CURVE_POINTS)}, {"<step>.<name>.last|best": number})."""
    from ..monitor._snapshot import _metrics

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
