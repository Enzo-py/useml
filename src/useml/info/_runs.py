"""One run, one experience, one machine."""
from __future__ import annotations

import json
import time
from ..errors import InfoError

from ._format import SILENT_AFTER, _name, _older, _progress, _status, ago, curve_summary, num, size, value
from ._overview import _factors, _results


def _find_run(src, ref: str, project_name: str | None):
    listing = src.projects().get("projects") or []
    names = [project_name] if project_name else [p["name"] for p in listing]
    matches = []
    for name in names:
        page = src.project(name)
        for record in (page or {}).get("runs", []):
            if record["id"].startswith(ref) or record["experience"] == ref:
                matches.append(record)
    if not matches:
        raise InfoError(f"no kept run {ref!r} (an id prefix or an experience name)"
                        + ("; a running experience: useml info exp <machine>:<name>" if ":" not in ref else ""))
    return sorted(matches, key=lambda r: r.get("ended") or 0)[-1]


def run(src, ref: str, *, project_name: str | None = None, code: bool = False,
        configs: bool = False) -> str:
    record = _find_run(src, ref, project_name)
    ended = record.get("ended")
    git = record.get("git") or {}
    lines = [f"RUN {record['experience']} (id {record['id']}) · project {record.get('project')} · "
             f"method {record.get('method') or '-'} · {record['status']}"
             + (f" · ended {time.strftime('%Y-%m-%d %H:%M', time.localtime(ended))} ({ago(time.time() - ended)})" if ended else "")
             + (f" · took {num(record['seconds'])}s" if record.get("seconds") else "")
             + f" · v{record.get('version')}"
             + (f" · commit {git.get('commit', '')[:8]}{'*' if git.get('dirty') else ''}" if git else "")
             + (f" · on {record['machine']}" if record.get("machine") else "")]
    if record.get("note"):
        lines.append(f"note: {record['note']}")
    if record.get("tags"):
        lines.append("tags: " + " · ".join(f"{k}={value(v)}" for k, v in record["tags"].items()))
    if record.get("error") and (record["error"].get("meaning") or record["error"].get("message")):
        lines.append("ERROR: " + (record["error"].get("meaning") or ""))
        message = (record["error"].get("message") or "").strip().splitlines()[-6:]
        lines += [f"  {line}" for line in message]
    if _factors(record):
        lines.append("FACTORS: " + " · ".join(f"{k}={value(v)}" for k, v in _factors(record).items()))
    if _results(record):
        shown = {k: v for k, v in _results(record).items() if not k.endswith(".last") or k[:-5] + ".best" not in record["results"]}
        lines.append("RESULTS: " + " · ".join(f"{k}={num(v)}" for k, v in shown.items()))
    if record.get("results_dropped"):
        lines.append(f"({record['results_dropped']} more numbers in its reports were not kept: "
                     "at most 5000 per run)")
    curves = curve_summary(record.get("curves") or {})
    if curves:
        lines.append("CURVES (first → last):")
        lines += [f"  {line}" for line in curves]
    steps = record.get("steps") or []
    if steps:
        lines.append("STEPS: " + " · ".join(f"{s['name']} {('✓ ' + num(s['seconds']) + 's') if s.get('done') else '✗'} ({s['function']})" for s in steps))
    cached = [(s["name"], c) for s in steps for c in s.get("cached") or []]
    if cached:
        lines.append(f"READ FROM THE STORE ({len(cached)} values computed elsewhere):")
        for step, entry in cached[:12]:
            by = entry.get("by") or {}
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(entry["created"])) if entry.get("created") else "?"
            lines.append(f"  {step}: {entry.get('space')} computed {when}"
                         + (f" by {by.get('experience')}/{by.get('step')}" if by else " outside a step")
                         + (f" · commit {by['commit']}" if by.get("commit") else
                            f" · version {entry['version']}" if entry.get("version") else ""))
        if len(cached) > 12:
            lines.append(f"  … {len(cached) - 12} more")
    if record.get("datasets"):
        lines.append("DATA: " + ", ".join(record["datasets"]))
    for config in record.get("configs") or []:
        head = f"CONFIG {config['name']} cfg:{config.get('hash')}" + (
            f" overrides {json.dumps(config.get('overrides'))}" if config.get("overrides") else "")
        lines.append(head)
        if configs and config.get("yaml"):
            lines += [f"  {line}" for line in config["yaml"].splitlines()]
    if code and record.get("declaration"):
        lines.append("DECLARATION (python, to start an alternative):")
        lines += [f"  {line}" for line in record["declaration"].splitlines()]
    hints = [h for h, on in (("--code", not code), ("--configs", not configs and record.get("configs"))) if on]
    if hints:
        lines.append("MORE: " + " ".join(hints))
    return "\n".join(lines)


def _split_ref(ref: str) -> tuple[str | None, str]:
    if ":" in ref:
        machine, name = ref.split(":", 1)
        return machine, name
    return None, ref


def experience(src, ref: str, *, log: int = 15) -> str:
    state = src.state()
    machine_name, name = _split_ref(ref)
    found = [(m, e) for m in state["machines"] for e in m["snapshot"].get("experiences", [])
             if e["name"] == name and (machine_name is None or machine_name in
                                        (m["alias"], (m["snapshot"].get("machine") or {}).get("label")))]
    if not found:
        raise InfoError(f"no experience {ref!r} reported now (<machine>:<name>; see useml info)")
    if len(found) > 1:
        raise InfoError(f"{name!r} is on several machines: " + ", ".join(f"{m['alias']}:{name}" for m, _ in found))
    machine, light = found[0]
    heavy = src.experience(machine["alias"], name) or {}
    data = {**heavy, **light}
    status = _status(data, machine)
    lines = [f"EXPERIENCE {machine['alias']}:{name} · {status} · {_progress(data)}"
             + (f" · updated {ago(state['now'] - data['updated'])}" if data.get("updated") else "")
             + (f" · project {data['project']}/{data.get('method') or '-'}" if data.get("project") else "")]
    if data.get("error") and (data["error"].get("meaning") or data["error"].get("message")):
        lines.append("ERROR: " + (data["error"].get("meaning") or ""))
        lines += [f"  {line}" for line in (data["error"].get("message") or "").strip().splitlines()[-8:]]
    if data.get("steps"):
        lines.append("STEPS: " + " · ".join(
            f"{s['name']} " + ("✓ " + num(s['seconds'] or 0) + "s" if s.get("done") else
                               "▶" if s["name"] == data.get("current_step") else "·")
            + f" ({s['function']})" for s in data["steps"]))
    if _factors(data):
        lines.append("FACTORS: " + " · ".join(f"{k}={value(v)}" for k, v in _factors(data).items()))
    curves = curve_summary(data.get("metrics") or {})
    if curves:
        lines.append("CURVES (first → last):")
        lines += [f"  {line}" for line in curves]
    if data.get("results"):
        for step, result in data["results"].items():
            text = json.dumps(result)
            lines.append(f"RESULT {step}: " + (text if len(text) <= 300 else text[:297] + "…"))
    if data.get("datasets"):
        lines.append("DATA: " + ", ".join(data["datasets"]))
    log_lines = [line for line in (data.get("log") or []) if line.strip()][-log:] if log else []
    if log_lines:
        lines.append(f"LOG (last {len(log_lines)} lines):")
        lines += [f"  {line[:200]}" for line in log_lines]
    elif log:
        lines.append("LOG: empty (a run in a notebook before useml 1.4 wrote none)")
    return "\n".join(lines)


def machine(src, ref: str) -> str:
    state = src.state()
    found = [m for m in state["machines"] if ref in (m["alias"], (m["snapshot"].get("machine") or {}).get("label"))]
    if not found:
        raise InfoError(f"no machine {ref!r}; known: " + ", ".join(m["alias"] for m in state["machines"]))
    entry = found[0]
    info = entry["snapshot"].get("machine") or {}
    lines = [f"MACHINE {_name(entry)} · useml {info.get('useml', '?')} · "
             + ("online" if entry.get("polled_age", 0) <= SILENT_AFTER else f"silent {ago(entry.get('polled_age'))}")]
    for gpu in info.get("gpus") or []:
        lines.append(f"  GPU{gpu.get('index')} {gpu.get('name')} · {gpu.get('util')}% · {size(gpu.get('mem_used'))}/{size(gpu.get('mem_total'))}")
    if info.get("ram"):
        lines.append(f"  RAM {size(info['ram']['total'] - info['ram']['available'])}/{size(info['ram']['total'])}")
    for disk in info.get("disks") or []:
        lines.append(f"  disk {disk.get('label')}: {size(disk.get('free'))} free of {size(disk.get('total'))}")
    counts: dict = {}
    for experience in entry["snapshot"].get("experiences", []):
        counts[experience.get("status")] = counts.get(experience.get("status"), 0) + 1
    lines.append("  experiences: " + (", ".join(f"{n} {s}" for s, n in sorted(counts.items())) or "none"))
    setup = src.setup(entry["alias"]) or {}
    checks = [c for c in setup.get("checks") or [] if c.get("level") != "ok"]
    if setup.get("checks"):
        lines.append(f"HEALTH ({len(checks)} to look at)" if checks else "HEALTH: everything in place")
        for check in checks:
            lines.append(f"  {'✗' if check['level'] == 'fail' else '⚠'} {check['message']}"
                         + (f" → {check['fix']}" if check.get("fix") else ""))
    elif _older(info.get("useml"), "1.3.0"):
        lines.append("HEALTH: unknown (useml older than 1.3)")
    return "\n".join(lines)
