"""Paper tables: the runs behind a table of the paper, and the table written back.

Tag the runs of a table with its name, when they are declared or recorded:

    exp.experience("eval/vit", tags={"paper": "tab1", "label": "ViT-L",
                                        "cite": "dosovitskiy2021image"})
    exp.record("survey/resnet", results={...}, tags={"paper": ["tab1", "fig2"], "label": "ResNet"})

Then every number of the table can be traced to its run, and the table exported:

    useml project paper                      # the tables and their runs
    useml project paper tab1                 # one row per run, the results as columns
    useml project paper tab1 --latex         # booktabs, best in bold, second underlined
    useml project paper tab1 --latex --anonymous     # for a double-blind submission

`label` is the row's name in the paper (else the experience's name); `cite` adds
`\\cite{…}` after it. ANONYMOUS: no `\\cite`, and the rows of the project's own methods
(the focus, or a method whose status says ours / active / idea) are called "Ours" (and
"Ours (2)"…, or their `anonymous_label` tag) — internal experience and method names never
appear. The dashboard's project page shows the same tables, with the same exports.
"""
from __future__ import annotations

import hashlib
import re

from ._declaration import COUNT, LOWER_IS_BETTER
from ._results import is_plumbing

MAX_COLUMNS = 12
OURS_STATUS = re.compile(r"ours|active|idea|proposed|main", re.I)


def tags_of(record: dict) -> list[str]:
    """The paper tables a run belongs to: `tags.paper`, a name, a list, or "a, b"."""
    value = (record.get("tags") or {}).get("paper")
    if value is None:
        return []
    items = value if isinstance(value, list) else str(value).split(",")
    return [str(item).strip() for item in items if str(item).strip()]


def tables(records: list[dict]) -> dict:
    """{table: [records]} of every tagged run, newest record of each experience only."""
    out: dict = {}
    for record in sorted(records, key=lambda r: r.get("ended") or 0, reverse=True):
        for tag in tags_of(record):
            rows = out.setdefault(tag, [])
            if all(r["experience"] != record["experience"] for r in rows):
                rows.append(record)
    return out


def _leaf(key: str) -> str:
    base = key[:-5] if key.endswith((".last", ".best")) else key
    return base.rsplit(".", 1)[-1]


def columns(rows: list[dict], wanted=None) -> list[str]:
    """The results shown: `wanted`, else those at least half the rows have (no counts, a
    curve's best rather than its last), in the order they first appear."""
    if wanted:
        return list(wanted)
    seen: list = []
    for row in rows:
        for key in row.get("results") or {}:
            if key not in seen:
                seen.append(key)
    keep = []
    for key in seen:
        have = sum(key in (r.get("results") or {}) for r in rows)
        if have * 2 < len(rows) or COUNT.search(_leaf(key)):
            continue
        if key.endswith(".last") and key[:-5] + ".best" in seen:
            continue
        keep.append(key)
    return keep[:MAX_COLUMNS]


def varying(rows: list[dict]) -> list[str]:
    import json

    keys = sorted({k for r in rows for k in (r.get("factors") or {}) if not k.startswith("tag.")})
    return [k for k in keys
            if not is_plumbing(k, None)
            and len({json.dumps((r.get("factors") or {}).get(k)) for r in rows}) > 1]


def _ours(record: dict, project: dict | None) -> bool:
    method = record.get("method")
    if not method or not project:
        return False
    if method == project.get("focus"):
        return True
    status = ((project.get("methods") or {}).get(method) or {}).get("status") or ""
    return bool(OURS_STATUS.search(status))


def labels(rows: list[dict], project: dict | None, *, anonymous: bool) -> list[str]:
    out, ours, baselines = [], 0, 0
    for row in rows:
        tags = row.get("tags") or {}
        if anonymous and _ours(row, project):
            ours += 1
            out.append(str(tags.get("anonymous_label") or ("Ours" if ours == 1 else f"Ours ({ours})")))
        elif anonymous:
            if not (tags.get("anonymous_label") or tags.get("label")):
                baselines += 1
            out.append(str(tags.get("anonymous_label") or tags.get("label")
                           or f"Baseline {chr(ord('A') + baselines - 1)}"))
        else:
            out.append(str(tags.get("label") or row["experience"]))
    return out


def table(records: list[dict], name: str, *, project: dict | None = None, results=None,
          anonymous: bool = False) -> dict:
    """{name, columns, factors, rows: [{label, cite, run, experience, method, values,
    factors, best}]} for the paper table `name`."""
    rows = tables(records).get(name, [])
    shown = columns(rows, results)
    factor_keys = [] if anonymous else varying(rows)
    names = labels(rows, project, anonymous=anonymous)
    out_rows = []
    for row, label in zip(rows, names):
        cite = (row.get("tags") or {}).get("cite")
        out_rows.append({
            "label": label, "cite": None if anonymous else cite,
            "run": row.get("id"), "experience": None if anonymous else row["experience"],
            "method": None if anonymous else row.get("method"),
            "values": {k: (row.get("results") or {}).get(k) for k in shown},
            "factors": {k: (row.get("factors") or {}).get(k) for k in factor_keys}})
    ranks = {}
    for key in shown:
        values = sorted({r["values"][key] for r in out_rows if isinstance(r["values"][key], (int, float))},
                        reverse=not LOWER_IS_BETTER.search(_leaf(key)))
        ranks[key] = values[:2]
    for row in out_rows:
        row["best"] = {k: (ranks[k].index(v) if v in ranks[k] else None)
                       for k, v in row["values"].items()}
    return {"name": name, "columns": shown, "factors": factor_keys, "rows": out_rows,
            "anonymous": anonymous}


def _number(value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}" if abs(value) >= 1e-3 or value == 0 else f"{value:.2e}"
    return str(value)


def _tex(text) -> str:
    return re.sub(r"([_%&#$])", r"\\\1", str(text))


def to_latex(data: dict) -> str:
    """The table as LaTeX (booktabs): best of each column in bold, second underlined."""
    cols, factors = data["columns"], data["factors"]
    lines = [f"% useml paper table {data['name']}" + (" (anonymous)" if data["anonymous"] else ""),
             "\\begin{tabular}{l" + "c" * (len(factors) + len(cols)) + "}", "\\toprule",
             " & ".join(["Method", *(_tex(k) for k in factors), *(_tex(_short(k)) for k in cols)])
             + " \\\\", "\\midrule"]
    for row in data["rows"]:
        name = _tex(row["label"]) + (f"~\\cite{{{row['cite']}}}" if row.get("cite") else "")
        cells = [name, *(_tex(_number(row["factors"].get(k))) if row["factors"].get(k) is not None
                         else "--" for k in factors)]
        for key in cols:
            value = row["values"].get(key)
            if not isinstance(value, (int, float)):
                cells.append("--")
                continue
            text = _number(value)
            rank = row["best"].get(key)
            cells.append(f"\\textbf{{{text}}}" if rank == 0 else
                         f"\\underline{{{text}}}" if rank == 1 else text)
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def to_markdown(data: dict) -> str:
    cols, factors = data["columns"], data["factors"]
    header = ["Method", *factors, *(_short(k) for k in cols)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in data["rows"]:
        cells = [row["label"] + (f" [{row['cite']}]" if row.get("cite") else ""),
                 *(_number(row["factors"].get(k)) if row["factors"].get(k) is not None else "–"
                   for k in factors)]
        for key in cols:
            value = row["values"].get(key)
            text = _number(value) if isinstance(value, (int, float)) else "–"
            rank = row["best"].get(key)
            cells.append(f"**{text}**" if rank == 0 else f"_{text}_" if rank == 1 else text)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _short(key: str) -> str:
    parts = key.split(".")
    return ".".join(parts[-2:]) if len(parts) > 2 else key


def anonymize_records(records: list[dict], project: dict | None) -> list[dict]:
    """Records for an anonymous export: the project's own methods renamed "ours", others
    "baseline-a"…; no experience names, notes, declarations, code, machines, cites, and
    only the factors that are numbers."""
    aliases: dict = {}
    others = 0
    out = []
    for record in records:
        method = record.get("method")
        if method not in aliases:
            if _ours(record, project):
                aliases[method] = "ours" if "ours" not in aliases.values() else \
                    f"ours-{sum(v.startswith('ours') for v in aliases.values()) + 1}"
            else:
                aliases[method] = f"baseline-{chr(ord('a') + others)}"
                others += 1
        # Numbers only: a factor that is a text may name a config, a path, an internal model.
        factors = {k: v for k, v in (record.get("factors") or {}).items()
                   if not k.startswith("tag.") and isinstance(v, (int, float, bool))}
        dropped = ("declaration", "steps", "configs", "git", "machine", "source", "imported",
                   "error", "note", "tags", "curves", "code", "run", "version")
        out.append({**{k: v for k, v in record.items() if k not in dropped},
                    "id": hashlib.sha256(str(record.get("id")).encode()).hexdigest()[:16],
                    "method": aliases[method],
                    "experience": f"{aliases[method]}/run-{len(out) + 1}",
                    "factors": factors, "tags": {}})
    return out


def anonymous_project(project: dict, records: list[dict]) -> dict:
    """The declaration as an anonymous export shows it: no name, description or method
    names (the aliases of `anonymize_records`)."""
    methods = {r["method"]: {"description": "", "status": ""} for r in records}
    return {"name": "Anonymous project", "description": "", "focus": None,
            "datasets": list(project.get("datasets") or []), "methods": methods}
