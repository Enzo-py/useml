"""The overview, and how runs compare: best, association, diff, evolution."""
from __future__ import annotations

import json
import math
import time

from ._format import ENDED, LOWER_IS_BETTER, SILENT_AFTER, _error_line, _last_values, _name, _older, _progress, _status, ago, lower_is_better, num, size, value


# ── the views ────────────────────────────────────────────────────────────────

def overview(src, *, limit: int = 12) -> str:
    state = src.state()
    listing = src.projects()
    now = state.get("now") or time.time()
    history = listing.get("history") or {}
    lines = [f"useml · {src.where} · {len(state['machines'])} machine(s)"
             + (f" · history kept: {history.get('runs', 0)} runs" if history.get("kept") else
                " · history not kept" if history else "")]
    lines.append("MACHINES")
    running, attention = [], []
    for machine in state["machines"]:
        snap = machine["snapshot"]
        info = snap.get("machine") or {}
        parts = [_name(machine), "online" if machine.get("polled_age", 0) <= SILENT_AFTER
                 else f"silent {ago(machine.get('polled_age'))}", f"useml {info.get('useml', '?')}"]
        for gpu in info.get("gpus") or []:
            parts.append(f"GPU{gpu.get('index')} {gpu.get('util')}% {size(gpu.get('mem_used'))}/{size(gpu.get('mem_total'))}")
        for disk in (info.get("disks") or [])[:1]:
            parts.append(f"disk {size(disk.get('free'))} free")
        health = snap.get("health") or {}
        if health.get("fail") or health.get("warn"):
            parts.append(f"setup: {health.get('fail', 0)} to fix, {health.get('warn', 0)} to look at")
        if _older(info.get("useml"), "1.4.0"):
            parts.append("⚠ old useml: no projects, no automatic curves")
        lines.append("  " + " · ".join(parts))
        for experience in snap.get("experiences", []):
            status = _status(experience, machine)
            ref = f"{machine['alias']}:{experience['name']}"
            updated = (now - experience["updated"]) if experience.get("updated") else None
            where = f"{experience['project']}/{experience.get('method') or '-'}" if experience.get("project") else ""
            if status in ("running", "silent"):
                running.append((updated or 0, f"  {ref} · {status} · {_progress(experience)}"
                                + (f" · {_last_values(experience)}" if _last_values(experience) else "")
                                + (f" · {where}" if where else "") + f" · {ago(updated)}"))
            elif status in ("failed", "died") and (updated is None or updated < 86400):
                attention.append((updated or 0, f"  {ref} · {status} {ago(updated)} · {_error_line(experience)}"))
    for title, items in (("RUNNING", running), ("FAILED IN THE LAST 24H", attention)):
        if items:
            items.sort(key=lambda item: item[0])
            lines.append(f"{title} ({len(items)})")
            lines += [text for _, text in items[:limit]]
            if len(items) > limit:
                lines.append(f"  +{len(items) - limit} more")
    if not running:
        lines.append("RUNNING: nothing")
    projects = listing.get("projects") or []
    lines.append("PROJECTS" if projects else "PROJECTS: none declared (useml project init)")
    for entry in projects:
        lines.append(f"  {entry['name']}" + (f" · focus {entry['focus']}" if entry.get("focus") else "")
                     + f" · {entry.get('methods', 0)} methods · {entry.get('runs', 0)} runs kept"
                     + (f" · {entry['running']} running" if entry.get("running") else "")
                     + (f" · last {ago(time.time() - entry['last'])}" if entry.get("last") else "")
                     + (f" — {entry['description']}" if entry.get("description") else ""))
    lines.append("MORE: useml info project <name> [-m method] · useml info run <name|id> · "
                 "useml info exp <machine>:<name> · useml info machine <machine>")
    return "\n".join(lines)


def _runs_of(page: dict, now: float) -> list[dict]:
    runs = [dict(r) for r in page.get("runs", [])]
    for experience in page.get("live", []):
        if experience.get("status") in ENDED:
            continue
        results = {}
        for step, points in (experience.get("metrics") or {}).items():
            for name in {k for p in points for k in p if k not in ("step", "time")}:
                series = [p[name] for p in points if isinstance(p.get(name), (int, float))]
                if series:
                    results[f"{step}.{name}.last"] = series[-1]
        runs.insert(0, {"id": "live", "live": True, "experience": experience["name"],
                        "method": experience.get("method"), "status": experience.get("status"),
                        "factors": experience.get("factors") or {}, "results": results,
                        "version": experience.get("version"),
                        "machine": experience.get("machine_label") or experience.get("machine"),
                        "ended": experience.get("updated"), "progress": _progress(experience)})
    return runs


def _main_result(runs: list[dict], wanted: str | None = None) -> str | None:
    from ..projects import main_result

    keys = [k for r in runs for k in (r.get("results") or {}) if trusted(k)]
    if wanted and wanted in keys:
        return wanted
    return main_result(keys)


def trusted(key: str) -> bool:
    """False for a curve's "best" whose direction is unknown (records before 1.6 picked the
    maximum of any curve)."""
    if not key.endswith(".best"):
        return True
    from ..projects import HIGHER_IS_BETTER

    leaf = key[:-5].rsplit(".", 1)[-1]
    return bool(LOWER_IS_BETTER.search(leaf) or HIGHER_IS_BETTER.search(leaf))


def _results(run: dict) -> dict:
    return {k: v for k, v in (run.get("results") or {}).items() if trusted(k)}


def _factors(run: dict) -> dict:
    """The run's factors without plumbing (also for runs kept before 1.4.2)."""
    from ..projects import is_plumbing

    return {k: v for k, v in (run.get("factors") or {}).items() if not is_plumbing(k, v)}


def _association(runs, factor, result):
    pairs = [(r["factors"][factor], r["results"][result]) for r in runs
             if factor in (r.get("factors") or {}) and isinstance((r.get("results") or {}).get(result), (int, float))
             and r["factors"][factor] is not None]
    if len(pairs) < 3:
        return None
    ys = [p[1] for p in pairs]
    if all(isinstance(p[0], (int, float)) for p in pairs):
        xs = [float(p[0]) for p in pairs]
        if len(set(xs)) < 2:
            return None
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        sxx = sum((x - mx) ** 2 for x in xs)
        syy = sum((y - my) ** 2 for y in ys)
        return ("r", sxy / math.sqrt(sxx * syy), len(pairs)) if sxx and syy else None
    groups: dict = {}
    for x, y in pairs:
        groups.setdefault(json.dumps(x), []).append(y)
    if len(groups) < 2:
        return None
    mean = sum(ys) / len(ys)
    total = sum((y - mean) ** 2 for y in ys)
    if not total:
        return None
    between = sum(len(g) * (sum(g) / len(g) - mean) ** 2 for g in groups.values())
    return ("η", math.sqrt(between / total), len(pairs))


def _distinct(kept: list[dict]) -> list[dict]:
    """One row per (experience, declaration): a run repeated identically is counted, the
    newest is shown."""
    groups: dict = {}
    for run in sorted(kept, key=lambda r: r.get("ended") or 0):
        key = (run["experience"], run.get("run") or run["id"])
        if key in groups:
            groups[key] = {**run, "times": groups[key]["times"] + 1}
        else:
            groups[key] = {**run, "times": 1}
    return list(groups.values())


def _best(runs: list[dict], key: str | None):
    scored = [r for r in runs if key and isinstance((r.get("results") or {}).get(key), (int, float))]
    if not scored:
        return None
    return (min if lower_is_better(key) else max)(scored, key=lambda r: r["results"][key])


def diff(before: dict, after: dict, *, limit: int = 5) -> list[str]:
    """What changed from one run to another: factors (old→new) and the steps whose code
    changed."""
    a, b = _factors(before), _factors(after)
    changes = [f"{k} {value(a.get(k, '-'))}→{value(b.get(k, '-'))}"
               for k in sorted(set(a) | set(b)) if json.dumps(a.get(k)) != json.dumps(b.get(k))]
    code_a = {s["name"]: s.get("code") for s in before.get("steps") or []}
    code = [s["name"] for s in after.get("steps") or [] if s.get("code") and code_a.get(s["name"]) not in (None, s.get("code"))]
    out = changes[:limit] + ([f"+{len(changes) - limit} more"] if len(changes) > limit else [])
    if code:
        out.append("code of " + ",".join(code))
    block_codes = lambda run: {name: blk.get("code") for s in run.get("steps") or []
                               for name, blk in ((s.get("blocks") or {}).get("blocks") or {}).items()}
    old, new = block_codes(before), block_codes(after)
    moved = [name for name, h in new.items() if h and old.get(name) not in (None, h)]
    if moved:
        out.append("code of block " + ", ".join(moved))
    return out


def evolution(runs: list[dict], main: str, *, prefix: str = "") -> list[str]:
    """The method's record over time: each run that beat the best so far, by how much, and
    what it changed from the previous best."""
    lower = lower_is_better(main)
    timeline = sorted((r for r in runs if isinstance((r.get("results") or {}).get(main), (int, float))),
                      key=lambda r: r.get("ended") or 0)
    if len(timeline) < 2:
        return []
    best, records, tried = None, [], 0
    for run in timeline:
        score = run["results"][main]
        if best is None or (score < best["results"][main] if lower else score > best["results"][main]):
            gain = "" if best is None else f" ({'+' if score - best['results'][main] > 0 else ''}{num(score - best['results'][main])} after {tried} other run{'s' if tried != 1 else ''})"
            changed = diff(best, run) if best is not None else []
            short = run["experience"][len(prefix):] if run["experience"].startswith(prefix) else run["experience"]
            date = time.strftime("%m-%d", time.localtime(run["ended"])) if run.get("ended") else "?"
            records.append(f"  {date} {short} {main}={num(score)}{gain}" + (f" · changed: {'; '.join(changed)}" if changed else "")
                           + (f" · note: {run['note'][:90]}" if run.get("note") else ""))
            best, tried = run, 0
        else:
            tried += 1
    lines = [f"EVOLUTION of {main} (each new best, what it changed from the previous one):"] + records[-8:]
    if tried:
        lines.append(f"  since the last best: {tried} run{'s' if tried != 1 else ''}, none better")
    return lines
