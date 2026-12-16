"""One project: its schema, protocols, pipeline and the page that sums it up."""
from __future__ import annotations

import fnmatch
import json
import time
from ..errors import InfoError

from ._benchmarks import bench_of, scores
from ._blocks import _params, architecture, flow
from ._format import ago, lower_is_better, num, value
from ._overview import _association, _best, _distinct, _factors, _main_result, _results, _runs_of, evolution


def schema(runs: list[dict], method: str, main: str | None) -> list[str]:
    """The method as data → steps (their components, as a tree) → benchmarks, with the
    values of its best run; `*name=value [tried]` for components that vary."""
    kept = [r for r in runs if r.get("steps")]
    if not kept:
        return []
    kept.sort(key=lambda r: r.get("ended") or 0, reverse=True)
    order: list = []
    for run in kept:
        for step in run["steps"]:
            if step["name"] not in order:
                order.append(step["name"])
    scored = [r for r in kept if main and isinstance((r.get("results") or {}).get(main), (int, float))]
    # The best among runs that have settings for these steps (not a reference run without them).
    count = {id(r): sum(1 for k in _factors(r) if k.split(".")[0] in order) for r in kept}
    complete = [r for r in kept if count[id(r)] > 0]
    pool = [r for r in scored if r in complete] or scored
    best = (min if main and lower_is_better(main) else max)(pool, key=lambda r: r["results"][main]) if pool else (complete or kept)[0]
    steps = {s["name"]: s for s in best["steps"]}
    reads_known = any("reads" in s for r in kept for s in r["steps"])
    short = best["experience"][len(method) + 1:] if best["experience"].startswith(f"{method}/") else best["experience"]
    lines = [f"SCHEMA (values of {'the best run ' if scored else 'the latest run '}{short}; *varies across runs [values tried]):"]
    data = sorted({d for r in kept for s in r["steps"] for d in s.get("inputs") or []})
    if data:
        lines.append(f"  data: {', '.join(data)}")
    for index, name in enumerate(order):
        step = steps.get(name) or next(s for r in kept for s in r["steps"] if s["name"] == name)
        reads = step.get("reads") if reads_known else ([order[index - 1]] if index else [])
        codes = {s.get("code") for r in kept for s in r["steps"] if s["name"] == name and s.get("code")}
        lines.append(f"  {name} ({step['function']})" + (f" ← {', '.join(reads)}" if reads else "")
                     + (f" · {len(codes)} code versions" if len(codes) > 1 else ""))
        having = [r for r in kept if any(k.startswith(f"{name}.") for k in _factors(r))]
        keys = sorted({k for r in having for k in _factors(r) if k.startswith(f"{name}.")})
        groups: dict = {}
        for key in keys:
            tried = {json.dumps(r["factors"].get(key)) for r in having if r["factors"].get(key) is not None}
            text = f"{key[len(name) + 1:]}={value(_factors(best).get(key, '-'))}"
            if len(tried) > 1:
                text = "*" + text + " [" + ", ".join(value(json.loads(t)) for t in sorted(tried)) + "]"
            head = key[len(name) + 1:].split(".")[0]
            groups.setdefault(head, []).append(text)
        for head, items in groups.items():
            varying = [t for t in items if t.startswith("*")]
            if len(items) > 6 and not varying:
                lines.append(f"    {head}: {len(items)} settings, none varies")
            else:
                shown = varying + [t for t in items if not t.startswith("*")][:6 - len(varying)]
                lines.append(f"    {' · '.join(shown)}" + (f" +{len(items) - len(shown)}" if len(items) > len(shown) else ""))
        lines += flow(kept, name, best, main)
        lines += architecture(kept, name, best)
    benches = {b for (b, _) in scores(best)}
    if benches:
        lines.append(f"  → {len(benches)} benchmarks measured (useml info project <p> --benchmarks)")
    return lines


def protocol_table(src, name: str, protocol_name: str, *, limit: int = 30) -> str:
    """A protocol's table: every model at its best run, evaluated the same way; the runs that
    changed it (or ran another definition or code) listed apart."""
    page = src.project(name)
    if page is None:
        raise InfoError(f"no project {name!r}")
    declared = (page["project"].get("protocols") or {}).get(protocol_name)
    known = sorted(page["project"].get("protocols") or {})
    if declared is None:
        raise InfoError(f"no protocol {protocol_name!r} in {name}; declared: {known or 'none'}")
    used = [(run, step) for run in sorted(page["runs"], key=lambda r: r.get("ended") or 0, reverse=True)
            for step in run.get("steps") or [] if (step.get("protocol") or {}).get("name") == protocol_name]
    head = (f"PROTOCOL {protocol_name} [{declared['kind']}] {declared['function']}("
            + ", ".join(f"{k}={json.dumps(v)}" for k, v in (declared.get("args") or {}).items()) + ")"
            + (f" — {declared['description']}" if declared.get("description") else ""))
    if not used:
        return head + "\n  no run used it yet: e.step(projects.protocol(\"" + protocol_name + "\"), model)"
    reference = next(((r, s) for r, s in used if not s["protocol"].get("changed")), used[0])

    def reason(step):
        if step["protocol"].get("changed"):
            return "changed " + ", ".join(step["protocol"]["changed"])
        if step["protocol"].get("hash") != reference[1]["protocol"].get("hash"):
            return "another definition of the protocol"
        if step.get("code") and reference[1].get("code") and step["code"] != reference[1]["code"]:
            return "another version of its code"
        return None
    comparable = [(r, s) for r, s in used if not reason(s)]
    apart = [(r, s) for r, s in used if reason(s)]
    if declared["kind"] != "evaluation":
        lines = [head, f"  {len({r['experience'] for r, _ in used})} runs used it · "
                       f"{len({s.get('code') for _, s in used if s.get('code')}) or 1} code versions"]
        lines += [f"  apart: {r['experience']} — {reason(s)}" for r, s in apart[:10]]
        return "\n".join(lines)
    metrics_wanted = declared.get("metrics") or []
    benches_wanted = declared.get("benchmarks") or []

    def table_scores(run, step):
        out = {}
        for key, number in (run.get("results") or {}).items():
            if not key.startswith(f"{step['name']}.") or not isinstance(number, (int, float)):
                continue
            where = run["_score_keys"].get(key) if "_score_keys" in run else bench_of(run, key)
            if where and (not benches_wanted or any(fnmatch.fnmatch(where[0], g) for g in benches_wanted)) \
                    and (not metrics_wanted or where[1] in metrics_wanted):
                out[where] = number
        return out
    count: dict = {}
    for run, step in comparable:
        for key in table_scores(run, step):
            count[key] = count.get(key, 0) + 1
    from ..projects import MEASURE

    metrics = [m for m in metrics_wanted if any(k[1] == m for k in count)] or \
        sorted({k[1] for k in count}, key=lambda m: (not MEASURE.search(m), m.lower()))[:2]
    main = metrics[0] if metrics else None
    benches = sorted({k[0] for k in count}, key=lambda b: (-sum(n for k, n in count.items() if k[0] == b), b))
    lower = lower_is_better(main) if main else False

    def average(values):
        xs = [values[(b, main)] for b in benches if (b, main) in values]
        return sum(xs) / len(xs) if xs else None
    best: dict = {}
    for run, step in comparable:
        values = table_scores(run, step)
        avg = average(values)
        kept = best.get(run["experience"])
        if kept is None or (avg is not None and (kept[2] is None or (avg < kept[2] if lower else avg > kept[2]))):
            best[run["experience"]] = (run, values, avg)
    rows = sorted(best.values(), key=lambda x: (x[2] is None, (x[2] if lower else -x[2]) if x[2] is not None else 0))
    columns = [(b, m) for b in benches for m in metrics if (b, m) in count]
    tops = {c: sorted({v[c] for _, v, _ in rows if c in v}, reverse=not lower_is_better(c[1]))[:2] for c in columns}
    avgs = sorted({a for _, _, a in rows if a is not None}, reverse=not lower)[:2]

    def mark(value, top):
        return "-" if value is None else ("*" if top and value == top[0] else "_" if len(top) > 1 and value == top[1] else "") + num(value)
    lines = [head, f"  {len(rows)} models at their best run · {len(benches)} benchmarks · average of {main} "
                   f"({'lower' if lower else 'higher'} is better) · *best · _second"]
    lines.append("  model | method | avg | covers | " + " | ".join(f"{b}.{m}" for b, m in columns[:12])
                 + (f" | +{len(columns) - 12} columns" if len(columns) > 12 else ""))
    for run, values, avg in rows[:limit]:
        covered = sum(1 for b in benches if (b, main) in values)
        lines.append(f"  {run['experience']} | {run.get('method') or '-'} | {mark(avg, avgs)} | {covered}/{len(benches)} | "
                     + " | ".join(mark(values.get(c), tops[c]) for c in columns[:12]))
    if len(rows) > limit:
        lines.append(f"  +{len(rows) - limit} more models")
    if apart:
        lines.append(f"APART (not comparable, {len(apart)}): " + "; ".join(f"{r['experience']} — {reason(s)}" for r, s in apart[:8]))
    return "\n".join(lines)


def family(experience: str, method: str) -> str:
    """The first part of a name under its method: `wide/v2/w8` → `v2`; a name alone → `·`."""
    short = experience[len(method) + 1:] if experience.startswith(f"{method}/") else experience
    parts = short.split("/")
    return parts[0] if len(parts) > 1 else "·"


def pipeline(runs: list[dict], declared: dict, live: list | None = None) -> list[str]:
    """The project by phase: what each one holds (steps, runs, models, scores, figures)."""
    from ..projects import PHASES, phase_of

    kept = [r for r in runs if not r.get("live")]
    by_phase: dict = {key: {"steps": set(), "runs": set(), "seconds": 0.0, "functions": set()} for key, _, _ in PHASES}
    by_phase["other"] = {"steps": set(), "runs": set(), "seconds": 0.0, "functions": set()}
    models: dict = {}
    for run in kept:
        for step in run.get("steps") or []:
            phase = phase_of(step["name"], step.get("function", ""), declared, step.get("output"),
                             (step.get("protocol") or {}).get("kind"))
            entry = by_phase.setdefault(phase, {"steps": set(), "runs": set(), "seconds": 0.0, "functions": set()})
            entry["steps"].add(step["name"]); entry["runs"].add(run["experience"])
            entry["functions"].add(step.get("function", "").split(":")[-1])
            entry["seconds"] += step.get("seconds") or 0
            for tree in (step.get("architecture") or {}).values():
                models[tree.get("class", "").split(".")[-1]] = max(models.get(tree.get("class", "").split(".")[-1], 0), tree.get("params", 0))
    datasets = sorted(set(declared.get("datasets") or []) | {d.split("[")[0] for r in kept for s in r.get("steps") or [] for d in s.get("inputs") or []})
    benches = {b for r in kept for (b, _) in scores(r)}
    running = [e for e in (live or []) if e.get("status") == "running"]
    lines = ["PIPELINE (phase: what it holds; `useml project phase <phase> <glob>` moves steps)"]
    for key, title, _ in PHASES:
        entry = by_phase[key]
        detail = []
        if key == "datasets":
            detail.append(f"{len(datasets)} datasets" + (f" ({', '.join(datasets[:6])}{'…' if len(datasets) > 6 else ''})" if datasets else ""))
            detail.append(f"{len(benches)} benchmarks")
        if key == "modeling" and models:
            detail.append("models: " + ", ".join(f"{c} {_params(n)}" for c, n in sorted(models.items(), key=lambda m: -m[1])[:4]))
        if key == "training" and running:
            detail.append(f"{len(running)} running")
        if entry["runs"]:
            detail.append(f"{len(entry['runs'])} runs · steps {', '.join(sorted(entry['steps'])[:5])}"
                          + (f" · {entry['seconds'] / 3600:.1f} h of compute" if entry["seconds"] >= 360 else ""))
        lines.append(f"  {title}: " + (" · ".join(detail) if detail else "nothing yet"))
    if by_phase["other"]["runs"]:
        lines.append(f"  (unclassified steps: {', '.join(sorted(by_phase['other']['steps'])[:6])} — useml project phase <phase> <step>)")
    return lines


def project(src, name: str, *, method: str | None = None, result: str | None = None,
            limit: int = 25, max_factors: int = 10, family_name: str | None = None) -> str:
    """Without `method`: the summary (methods, running, latest runs). With it: the method's
    runs table (its own factors), links between factors and results, versions."""
    page = src.project(name)
    if page is None:
        names = [p["name"] for p in (src.projects().get("projects") or [])]
        raise InfoError(f"no project {name!r}; known: {names or 'none'}")
    now = time.time()
    declared = page["project"]
    runs = _runs_of(page, now)
    for run_ in runs:
        run_["factors"] = _factors(run_)
    of = lambda r: r.get("method") or "(unassigned)"                       # noqa: E731
    lines = [f"PROJECT {declared['name']}" + (f" — {declared['description']}" if declared.get("description") else "")]
    if declared.get("focus"):
        lines.append(f"focus: {declared['focus']}")
    used: dict = {}
    for run in runs:
        for dataset in run.get("datasets") or []:
            used[dataset.split("[")[0]] = used.get(dataset.split("[")[0], 0) + 1
    names = list(dict.fromkeys(list(declared.get("datasets") or []) + list(used)))
    if names and not method:
        shown = names[:12]
        lines.append("datasets: " + ", ".join(f"{d} ({used.get(d, 0)})" for d in shown)
                     + (f" +{len(names) - 12}" if len(names) > 12 else ""))
    methods = list(dict.fromkeys(list((declared.get("methods") or {})) + [of(r) for r in runs]))
    if not method:
        lines.append("METHODS (each ranked by its own main result)")
        for m in methods:
            info = (declared.get("methods") or {}).get(m, {})
            mine = [r for r in runs if of(r) == m and not r.get("live")]
            live = [r for r in runs if of(r) == m and r.get("live")]
            distinct = _distinct(mine)
            main = _main_result(mine, info.get("result"))
            best = _best(distinct, main)
            lines.append(f"  {'▶ ' if m == declared.get('focus') else ''}{m}"
                         + (f" [{info['status']}]" if info.get("status") else "")
                         + f" · {len(distinct)} runs" + (f" ({len(mine)} with repeats)" if len(mine) != len(distinct) else "")
                         + f" · {len({r.get('version') for r in mine})} versions"
                         + (f" · {len(live)} running" if live else "")
                         + (f" · best {main}={num(best['results'][main])} ({best['experience']})" if best else "")
                         + ("" if info.get("result") or not main else " [guessed; set: useml project method set "
                            f"{m} --result <key>]")
                         + (f" — {info['description']}" if info.get("description") else ""))
    else:
        if method not in methods:
            raise InfoError(f"no method {method!r} in {name}; known: {methods}")
        runs = [r for r in runs if of(r) == method]
        info = (declared.get("methods") or {}).get(method, {})
        lines.append(f"METHOD {method}" + (f" [{info['status']}]" if info.get("status") else "")
                     + (f" — {info['description']}" if info.get("description") else ""))
    live = [r for r in runs if r.get("live")]
    if live:
        lines.append(f"RUNNING ({len(live)})")
        for run in live[:limit]:
            results = " ".join(f"{k.rsplit('.', 2)[-2]} {num(v)}" for k, v in list(run["results"].items())[:3])
            lines.append(f"  {run['machine']}:{run['experience']} · {run['progress']}" + (f" · {results}" if results else ""))
    kept = [r for r in runs if not r.get("live")]
    if not kept:
        lines.append("RUNS KEPT: none yet")
        return "\n".join(lines)
    distinct = _distinct(kept)
    if method:
        # Families: runs of one method that share nothing are compared within their family.
        families: dict = {}
        for run in distinct:
            families.setdefault(family(run["experience"], method), []).append(run)
        if len(families) > 1:
            order = sorted(families, key=lambda f: -max(r.get("ended") or 0 for r in families[f]))
            chosen = family_name if family_name in families else next(
                (f for f in order if any(r.get("results") for r in families[f])), order[0])
            lines.append("FAMILIES: " + " · ".join(f"{f} ({len(families[f])})" for f in order)
                         + f" — showing {chosen}; --family <name> for another")
            distinct = families[chosen]
            kept = [r for r in kept if family(r["experience"], method) == chosen]
    if not method:
        lines += pipeline(distinct, declared, page.get("live"))
        recent = sorted(distinct, key=lambda r: r.get("ended") or 0, reverse=True)[:8]
        lines.append(f"LATEST RUNS ({len(distinct)} distinct)")
        for run in recent:
            main = _main_result([r for r in kept if of(r) == of(run)],
                                ((declared.get("methods") or {}).get(of(run)) or {}).get("result"))
            score = f" · {main}={num(run['results'][main])}" if main and isinstance((run.get("results") or {}).get(main), (int, float)) else ""
            lines.append(f"  {run['id'][:8]} {run['experience']} · {of(run)} · {run['status']}{score}"
                         + (f" · ×{run['times']}" if run["times"] > 1 else "")
                         + f" · {ago(now - run['ended']) if run.get('ended') else '?'}")
        lines.append(f"MORE: useml info project {name} -m <method> (its runs table) · useml info run <id>")
        return "\n".join(lines)
    main = _main_result(kept, result or ((declared.get("methods") or {}).get(method) or {}).get("result"))
    keys = sorted({k for r in distinct for k in r["factors"]})
    def differs(key):
        # Among the runs that have this factor's step (a run without the step is another
        # kind of experience); a run with the step but not the factor used its default.
        step = key.split(".")[0] + "."
        having = [r for r in distinct if any(k.startswith(step) for k in r["factors"])]
        return len({json.dumps(r["factors"].get(key)) for r in having}) > 1
    varying = [k for k in keys if differs(k)]
    fixed = [k for k in keys if k not in varying]
    hidden = 0
    if len(varying) > max_factors:
        # Keep the factors with the fewest distinct values first: choices, not identifiers.
        def real(k):    # two runs set different values (not only one leaving it out)
            return len({json.dumps(r["factors"][k]) for r in distinct if r["factors"].get(k) is not None}) > 1
        varying.sort(key=lambda k: (not real(k), -sum(1 for r in distinct if r["factors"].get(k) is not None),
                                    len({json.dumps(r["factors"].get(k)) for r in distinct}), k))
        real_ones = [k for k in varying if real(k)] or varying
        hidden, varying = len(varying) - min(max_factors, len(real_ones)), sorted(real_ones[:max_factors])
    results = [main] if main else []
    from ..projects import main_result
    others = [k for k in sorted({k for r in distinct for k in _results(r)} - set(results),
                                key=lambda k: (main_result([k]) != k, k.endswith(".last"), k))]
    results += others[:3]
    if main:
        lower = lower_is_better(main)
        distinct.sort(key=lambda r: (not isinstance((r.get("results") or {}).get(main), (int, float)),
                                     (r["results"][main] if lower else -r["results"][main])
                                     if isinstance((r.get("results") or {}).get(main), (int, float)) else 0))
    lines.append(f"RUNS ({len(distinct)} distinct" + (f", {len(kept)} with repeats" if len(kept) != len(distinct) else "")
                 + (f"; best {main} first, {'lower' if lower_is_better(main) else 'higher'} is better)" if main else ")"))
    if fixed:
        sample = distinct[0]
        lines.append("  same in all: " + " · ".join(f"{k}={value(sample['factors'].get(k))}" for k in fixed[:12])
                     + (f" +{len(fixed) - 12}" if len(fixed) > 12 else ""))
    if hidden:
        lines.append(f"  ({hidden} more factors differ; --factors {len(varying) + hidden} shows them)")
    lines.append("  id | run | status | " + " | ".join(results + varying) + " | version | ended")
    for run in distinct[:limit]:
        short = run["experience"][len(method) + 1:] if run["experience"].startswith(f"{method}/") else run["experience"]
        cells = [run["id"][:8], short + (f" ×{run['times']}" if run["times"] > 1 else ""), run["status"]]
        cells += [num(run["results"][k]) if isinstance((run.get("results") or {}).get(k), (int, float)) else "-" for k in results]
        cells += [value(run["factors"].get(k, "-")) for k in varying]
        cells += [f"v{run.get('version')}", ago(now - run["ended"]) if run.get("ended") else "?"]
        lines.append("  " + " | ".join(cells))
    if len(distinct) > limit:
        lines.append(f"  +{len(distinct) - limit} more runs (--limit {len(distinct)})")
    links = []
    for factor in varying:
        for res in results[:2]:
            found = _association(distinct, factor, res)
            if found and found[1] ** 2 >= 0.25:
                kind, strength, n = found
                links.append((abs(strength), f"{factor} ~ {res}: {kind}={'+' if kind == 'r' and strength > 0 else ''}{strength:.2f} (n={n})"))
    if links:
        links.sort(reverse=True)
        lines.append("STRONGEST LINKS (r: −1..+1 for numbers, η: 0..1 for choices; a hint, not a proof): "
                     + "; ".join(text for _, text in links[:6]))
    lines += schema(distinct, method, main)
    if main:
        lines += evolution(distinct, main, prefix=f"{method}/")
    versions: dict = {}
    for run in sorted(kept, key=lambda r: r.get("ended") or 0):
        versions.setdefault(run.get("version"), []).append(run)
    if len(versions) > 1:
        chain, previous = [], None
        for version, group in versions.items():
            changed = ""
            if previous is not None:
                before = {s["name"]: s.get("code") for s in previous[0].get("steps") or []}
                names_changed = [s["name"] for s in group[0].get("steps") or [] if before.get(s["name"]) != s.get("code")]
                changed = f", changed: {','.join(names_changed)}" if names_changed else ""
            chain.append(f"v{version} ({len(group)} runs{changed})")
            previous = group
        shown = chain if len(chain) <= 8 else chain[:2] + [f"… {len(chain) - 4} more …"] + chain[-2:]
        lines.append("VERSIONS (code of the steps, oldest first): " + " → ".join(shown))
    lines.append("MORE: useml info run <id> [--code] [--configs]")
    return "\n".join(lines)
