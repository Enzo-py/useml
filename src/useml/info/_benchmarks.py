"""Scores, benchmarks, dataset cards, leaderboards."""
from __future__ import annotations

import fnmatch
import re
from ..errors import InfoError

from ._format import lower_is_better, num
from ._overview import _distinct


GENERIC = {"metrics", "metric", "results", "result", "scores", "score", "eval", "evaluation",
           "test", "val", "valid", "report", "summary", "final", "output", "outputs"}


def bench_of(run: dict, key: str) -> tuple[str, str] | None:
    """(benchmark, metric) of a result key — the same rule as the dashboard: the metric is the
    last part; the benchmark is the middle (`report.<benchmark>.<metric>`), or, when the
    middle says nothing (`report.metrics.f1`), the run's name without its method and its
    last part (the model). Training curves and counts are not benchmark scores."""
    from ..projects import COUNT

    if key.endswith((".last", ".best")):
        return None
    parts = key.split(".")
    if len(parts) < 2 or COUNT.search(parts[-1]):
        return None
    middle = [p for p in parts[1:-1] if p.lower() not in GENERIC]
    if middle:
        return ".".join(middle), parts[-1]
    method = run.get("method") or ""
    short = run["experience"][len(method) + 1:] if run["experience"].startswith(f"{method}/") else run["experience"]
    names = short.split("/")
    return ("/".join(names[:-1]) if len(names) > 1 else parts[0]), parts[-1]


def with_scores(page: dict | None) -> dict | None:
    """When the project declares its `scores` patterns, each run gets its scores read by them
    (`_scores`), the past runs too; otherwise scores are guessed (`bench_of`)."""
    if not page or not (page.get("project") or {}).get("scores"):
        return page
    from ..projects import ProjectError, compile_score, match_score

    compiled = []
    for pattern in page["project"]["scores"]:
        try:
            compiled.append(compile_score(pattern))
        except ProjectError:
            continue
    from ..projects import by_model

    page["runs"] = by_model(page.get("runs") or [], compiled, page["project"].get("methods") or {})
    for run in page["runs"]:
        found, keys = {}, {}
        for key, number in (run.get("results") or {}).items():
            if isinstance(number, (int, float)) and not isinstance(number, bool):
                where = match_score(compiled, key, run.get("experience", ""))
                if where:
                    found[where] = number
                    keys[key] = where
        run["_scores"], run["_score_keys"] = found, keys
    return page


def score_check(src, name: str, patterns: list | None = None) -> str:
    """What the project's `scores` patterns (or `patterns`) make of its runs: for each
    pattern, the keys it takes and the benchmarks they give; then the numeric keys no
    pattern takes, by shape (the parts that vary replaced by *), the most frequent first."""
    from collections import Counter

    from ..projects import ProjectError, compile_score, match_score

    page = src.project(name)
    if page is None:
        raise InfoError(f"no project {name!r}")
    patterns = list(patterns if patterns is not None else page["project"].get("scores") or [])
    if not patterns:
        return (f"PROJECT {name}: no score pattern; benchmarks are guessed. Declare them:\n"
                f"  useml project scores add \"<step>.{{benchmark}}/{{task}}.{{metric}}\"")
    compiled, lines = [], [f"SCORES of {name} — {len(patterns)} patterns, the first that fits wins"]
    for pattern in patterns:
        try:
            compiled.append(compile_score(pattern))
        except ProjectError as error:
            lines.append(f"  ! {error}")
    taken = Counter()
    benches: dict = {}
    left = Counter()
    example: dict = {}
    for run in page["runs"]:
        for key, number in (run.get("results") or {}).items():
            if not isinstance(number, (int, float)) or isinstance(number, bool):
                continue
            hit = None
            for index, one in enumerate(compiled):
                hit = match_score([one], key, run.get("experience", ""))
                if hit:
                    taken[index] += 1
                    benches.setdefault(index, Counter())[split_bench(hit[0])[0]] += 1
                    break
            if hit is None:
                parts = key.split(".")
                shape = ".".join(parts[:2]) + (".…" if len(parts) > 2 else "")   # by their first two parts
                left[shape] += 1
                example.setdefault(shape, key)
    for index, (_k, _r, text, _f) in enumerate(compiled):
        found = benches.get(index, Counter())
        lines.append(f"  {index + 1}. {text}\n     {taken[index]} values · "
                     + (", ".join(f"{b} ({n})" for b, n in found.most_common(8)) or "takes nothing")
                     + (f" +{len(found) - 8}" if len(found) > 8 else ""))
    total = sum(left.values())
    lines.append(f"NOT SCORES ({total} values, by their first parts; add a pattern for any that is one):")
    for shape, count in left.most_common(15):
        lines.append(f"  {count:>5} × {shape}" + (f"   e.g. {example[shape]}" if example[shape] != shape else ""))
    if len(left) > 15:
        lines.append(f"  … {len(left) - 15} more shapes")
    return "\n".join(lines)


def scores(run: dict) -> dict:
    """{(benchmark, metric): value} of a run."""
    if "_scores" in run:
        return run["_scores"]
    out = {}
    for key, number in (run.get("results") or {}).items():
        where = bench_of(run, key) if isinstance(number, (int, float)) else None
        if where:
            out[where] = number
    return out


def split_bench(bench: str) -> tuple[str, str | None]:
    """(benchmark, task) — the same rule as the dashboard: "photos/detection" → ("photos",
    "detection"); "news.search" → ("news", "search"); "cifar" → ("cifar", None); with
    settings, "photos [encoder=x]" → ("photos", "[encoder=x]")."""
    if " [" in bench and bench.endswith("]"):
        name, _, settings = bench.partition(" [")
        head, task = split_bench(name)
        return head, f"{task} [{settings}" if task else f"[{settings}"
    for mark in ("/", "."):
        if bench.find(mark) > 0:
            head, _, task = bench.partition(mark)
            return head, task
    return bench, None


def not_benchmark(bench: str, project: dict) -> bool:
    """A result key the project says is not a benchmark (`not_benchmarks` globs)."""
    return any(fnmatch.fnmatch(bench, glob) for glob in project.get("not_benchmarks") or [])


def card_of(project: dict, name: str) -> dict:
    """The card of a dataset or a benchmark; a benchmark without a card of its own, or
    without `dataset`, borrows the dataset its name starts with (`photos/detection` →
    `photos`)."""
    cards = project.get("cards") or {}
    card = dict(cards.get(name) or {})
    if "dataset" not in card:
        head = re.split(r"[/.]", name)[0]
        if head != name and head in cards:
            card["dataset"] = head
    return card


def card_lines(card: dict, indent: str = "  ") -> list[str]:
    """A card as a few lines: what it is, its use and kind, what the model must do, an example."""
    lines = []
    tags = " · ".join(card[k] for k in ("kind", "use", "size", "license") if card.get(k))
    head = card.get("title") or ""
    if head or tags:
        lines.append(f"{indent}{head}{' [' + tags + ']' if tags else ''}")
    for key, label in (("description", ""), ("task", "task: "), ("example", "e.g. "), ("url", "")):
        if card.get(key):
            lines.append(f"{indent}{label}{card[key]}")
    if card.get("fields"):
        lines.append(f"{indent}fields: " + "; ".join(f"{k} = {v}" for k, v in card["fields"].items())[:400])
    if card.get("examples"):
        lines.append(f"{indent}{len(card['examples'])} real records on the dashboard (from its driver)")
    return lines


def datasets(src, name: str) -> str:
    """The project's datasets with their cards: what each holds, its use, an example."""
    page = src.project(name)
    if page is None:
        raise InfoError(f"no project {name!r}")
    project = page["project"]
    cards = project.get("cards") or {}
    names = list(dict.fromkeys([*(project.get("datasets") or []),
                                *(n for n, c in cards.items() if not (c.get("task") or c.get("metric") or c.get("dataset")))]))
    if not names:
        return f"PROJECT {name}: no dataset declared (useml project dataset add <name>)"
    lines = [f"DATASETS of {name} ({len(names)})"]
    for dataset in names:
        card = cards.get(dataset) or {}
        lines.append(f"  {dataset}" + ("" if card else "  (no card: useml project card "
                                                   f"{dataset} --description … --example …)"))
        lines += card_lines(card, "    ")
    return "\n".join(lines)


def benchmarks(src, name: str) -> str:
    """The project's benchmarks: models, metrics, the best model on the main metric."""
    page = src.project(name)
    if page is None:
        raise InfoError(f"no project {name!r}")
    project = page["project"]
    runs = _distinct([r for r in page["runs"]])
    table: dict = {}
    hidden: set = set()
    for run in runs:
        for (bench, metric), value_ in scores(run).items():
            if not_benchmark(bench, project):
                hidden.add(bench)
                continue
            entry = table.setdefault(bench, {"metrics": {}, "models": set(), "methods": set()})
            entry["metrics"][metric] = entry["metrics"].get(metric, 0) + 1
            entry["models"].add(run["experience"])
            entry["methods"].add(run.get("method") or "(unassigned)")
    if not table:
        return f"PROJECT {name}: no benchmark score kept yet"
    groups: dict = {}
    for bench in table:
        groups.setdefault(split_bench(bench)[0], []).append(bench)
    lines = [f"BENCHMARKS of {name} ({len(groups)} benchmarks, {len(table)} tasks; "
             f"benchmark › task · models · best on its main metric)"]
    for head in sorted(groups, key=lambda h: (-len({m for b in groups[h] for m in table[b]["models"]}), h)):
        tasks = sorted(groups[head], key=lambda b: (-len(table[b]["models"]), b))
        head_card = card_of(project, head)
        if len(tasks) > 1 or split_bench(tasks[0])[1]:
            models = {m for b in tasks for m in table[b]["models"]}
            lines.append(f"  {head} · {len(tasks)} task{'s' if len(tasks) > 1 else ''} · {len(models)} models"
                         + (f" — {(head_card.get('task') or head_card.get('description'))[:120]}"
                            if head_card.get("task") or head_card.get("description") else ""))
        for bench in tasks:
            entry = table[bench]
            card = card_of(project, bench)
            metric = card["metric"] if card.get("metric") in entry["metrics"] else _bench_main(entry["metrics"])
            top = _leaderboard(runs, bench, metric)[:1]
            label = f"    › {split_bench(bench)[1]}" if (len(tasks) > 1 or split_bench(bench)[1]) else f"  {bench}"
            lines.append(f"{label} · {len(entry['models'])} models · {','.join(sorted(entry['methods']))}"
                         + (f" · best {metric}={num(scores(top[0])[(bench, metric)])} ({_model(top[0], bench)})" if top else "")
                         + (f" — {card['task'][:120]}" if card.get("task") else ""))
    if hidden:
        lines.append(f"  not benchmarks (not_benchmarks): {', '.join(sorted(hidden)[:8])}{' …' if len(hidden) > 8 else ''}")
    lines.append(f"MORE: useml info bench {name} <benchmark or benchmark/task> · useml info project {name} --datasets")
    return "\n".join(lines)


def _bench_main(metrics: dict) -> str:
    from ..projects import MEASURE

    return sorted(metrics, key=lambda m: (not MEASURE.search(m), -metrics[m], m.lower()))[0]


def _model(run: dict, bench: str) -> str:
    method = run.get("method") or ""
    name = run["experience"][len(method) + 1:] if run["experience"].startswith(f"{method}/") else run["experience"]
    return name[len(bench) + 1:] if name.startswith(f"{bench}/") else name


def _leaderboard(runs: list[dict], bench: str, metric: str) -> list[dict]:
    """One run per model (experience): its best on (bench, metric), best first."""
    lower = lower_is_better(metric)
    best: dict = {}
    for run in runs:
        v = scores(run).get((bench, metric))
        if not isinstance(v, (int, float)):
            continue
        kept = best.get(run["experience"])
        if kept is None or (v < scores(kept)[(bench, metric)] if lower else v > scores(kept)[(bench, metric)]):
            best[run["experience"]] = run
    return sorted(best.values(), key=lambda r: scores(r)[(bench, metric)], reverse=not lower)


def bench(src, name: str, benchmark: str, *, metrics: int = 6) -> str:
    """A benchmark's sheet: one row per model at its best run, its metrics, by method."""
    page = src.project(name)
    if page is None:
        raise InfoError(f"no project {name!r}")
    runs = _distinct(page["runs"])
    counts: dict = {}
    for run in runs:
        for (b, metric) in scores(run):
            if b == benchmark:
                counts[metric] = counts.get(metric, 0) + 1
    if not counts:
        known = sorted({b for run in runs for (b, _) in scores(run)})
        tasks = [b for b in known if split_bench(b)[0] == benchmark and b != benchmark]
        if tasks:
            return _bench_tasks(page, runs, benchmark, tasks)
        raise InfoError(f"no benchmark {benchmark!r} in {name}; e.g. {known[:6]}")
    from ..projects import MEASURE

    shown = sorted(counts, key=lambda m: (not MEASURE.search(m), -counts[m], m.lower()))[:metrics]
    declared_metric = card_of(page["project"], benchmark).get("metric")
    if declared_metric in counts:
        shown = [declared_metric] + [m for m in shown if m != declared_metric][:metrics - 1]
    main = shown[0]
    models = _leaderboard(runs, benchmark, main)
    best = {m: sorted({scores(r)[(benchmark, m)] for r in models if (benchmark, m) in scores(r)},
                      reverse=not lower_is_better(m))[:2] for m in shown}
    lines = [f"BENCHMARK {benchmark} · project {name} · {len(models)} models at their best run on {main} "
             f"({'lower' if lower_is_better(main) else 'higher'} is better) · *best · _second"]
    card = card_of(page["project"], benchmark)
    lines += card_lines({k: v for k, v in card.items() if k != "dataset"})
    if card.get("dataset"):
        lines.append(f"  on the dataset {card['dataset']}:")
        lines += card_lines((page["project"].get("cards") or {}).get(card["dataset"]) or {}, "    ")
    lines.append("  model | method | " + " | ".join(shown) + " | version")
    for run in models:
        values = scores(run)
        cells = []
        for m in shown:
            v = values.get((benchmark, m))
            mark = "" if v is None else "*" if v == best[m][0] else "_" if len(best[m]) > 1 and v == best[m][1] else ""
            cells.append("-" if v is None else f"{mark}{num(v)}")
        lines.append(f"  {_model(run, benchmark)}{' ×' + str(run['times']) if run.get('times', 1) > 1 else ''} | "
                     f"{run.get('method') or '-'} | " + " | ".join(cells) + f" | v{run.get('version')}")
    if len(counts) > metrics:
        lines.append(f"  ({len(counts) - metrics} more metrics; --metrics {len(counts)})")
    return "\n".join(lines)


def _bench_tasks(page: dict, runs: list, benchmark: str, tasks: list) -> str:
    """A benchmark with several tasks: its card, its tasks, one row per model with its best
    run on each task (the task's main metric)."""
    from ..projects import MEASURE

    project = page["project"]
    columns = []
    for bench in tasks:
        counts: dict = {}
        for run in runs:
            for (b, metric) in scores(run):
                if b == bench:
                    counts[metric] = counts.get(metric, 0) + 1
        declared = card_of(project, bench).get("metric")
        metric = declared if declared in counts else sorted(counts, key=lambda m: (not MEASURE.search(m), -counts[m], m.lower()))[0]
        columns.append((bench, metric))
    rows: dict = {}
    for bench, metric in columns:
        for run in _leaderboard(runs, bench, metric):
            rows.setdefault(_model(run, benchmark), {})[bench] = scores(run)[(bench, metric)]
    best = {b: sorted({r[b] for r in rows.values() if b in r}, reverse=not lower_is_better(m))[:2] for b, m in columns}
    lines = [f"BENCHMARK {benchmark} · project {page['project']['name']} · {len(tasks)} tasks · "
             f"{len(rows)} models at their best run on each task · *best · _second"]
    lines += card_lines({k: v for k, v in card_of(project, benchmark).items() if k != "dataset"})
    for bench, metric in columns:
        card = (project.get("cards") or {}).get(bench) or {}
        lines.append(f"  › {split_bench(bench)[1]} ({metric}{' ↓' if lower_is_better(metric) else ''})"
                     + (f" — {card['task'][:160]}" if card.get("task") else ""))
    lines.append("  model | " + " | ".join(split_bench(b)[1] for b, _ in columns))
    order = sorted(rows, key=lambda m: (-len(rows[m]), m))
    for model in order:
        cells = []
        for bench, _ in columns:
            v = rows[model].get(bench)
            mark = "" if v is None else "*" if v == best[bench][0] else "_" if len(best[bench]) > 1 and v == best[bench][1] else ""
            cells.append("-" if v is None else f"{mark}{num(v)}")
        lines.append(f"  {model} | " + " | ".join(cells))
    first = tasks[0] if re.fullmatch(r"[\w./@-]+", tasks[0]) else f"'{tasks[0]}'"
    lines.append(f"MORE: useml info bench {page['project']['name']} {first} (one task, all its metrics)")
    return "\n".join(lines)
