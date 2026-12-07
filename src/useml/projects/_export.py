"""Export: a project's summary as data or Markdown."""
from __future__ import annotations

import json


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
