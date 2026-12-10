"""A model's architecture, the flow of its blocks, and their code."""
from __future__ import annotations

import json
import re
from ..errors import InfoError

from ._format import lower_is_better, num
from ._overview import _best


def _params(n: int) -> str:
    return f"{n / 1e9:.1f}B" if n >= 1e9 else f"{n / 1e6:.1f}M" if n >= 1e6 else \
        f"{n / 1e3:.1f}K" if n >= 1e3 else str(n)


def _arch_index(node: dict, path: str = "", out: dict | None = None) -> dict:
    out = {} if out is None else out
    out[path] = node
    for child in node.get("children") or []:
        name = re.sub(r"^\d+–\d+$", "*", child["name"])
        _arch_index(child, f"{path}/{re.sub(r'….*$', '…', name)}", out)
    return out


def architecture(kept: list[dict], step: str, best: dict, *, depth: int = 3) -> list[str]:
    """The model(s) a step returned, as an indented tree of blocks: `name Class ×n (params)
    extra`; `*` marks a block that differs across runs (class, size, repeats, presence)."""
    mine = next((s.get("architecture") for s in best.get("steps") or [] if s["name"] == step), None)
    if not mine:
        return []
    others = [s.get("architecture") for r in kept for s in r.get("steps") or []
              if s["name"] == step and s.get("architecture")]
    lines = []
    for name, tree in mine.items():
        indexes = [_arch_index(o.get(name) or {"children": []}) for o in others]

        def text(node):
            return f"{node.get('class', '').split('.')[-1]}×{node.get('repeat', 1)} {node.get('extra', '')} {node.get('params')}"

        def walk(node, path, level, label):
            seen = {text(i[path]) if path in i else "absent" for i in indexes}
            star = "*" if len(seen) > 1 else ""
            extra = f" ({node['extra'][:60]})" if node.get("extra") else ""
            lines.append(f"    {'  ' * level}{star}{label} {node.get('class', '').split('.')[-1]}"
                         + (f" ×{node['repeat']}" if node.get("repeat") else "")
                         + f" {_params(node.get('params', 0))}{extra}")
            if level < depth:
                for child in node.get("children") or []:
                    key = re.sub(r"^\d+–\d+$", "*", child["name"])
                    walk(child, f"{path}/{re.sub(r'….*$', '…', key)}", level + 1, child["name"])
            elif node.get("children"):
                lines.append(f"    {'  ' * (level + 1)}… {len(node['children'])} blocks below")
        lines.append(f"    model returned: {name}" + (f" (in {len(others)} runs)" if len(others) > 1 else ""))
        walk(tree, "", 0, name)
    return lines


def _shown_type(edge: dict) -> str | None:
    """The type hint written in the code, or what was seen when it says more (`list[int]×3`)."""
    hint, seen = edge.get("hint"), edge.get("type")
    if not hint or (seen and seen.startswith(hint)):
        return seen
    return f"{hint} · {seen}" if seen and "[" in seen and any(c.isdigit() for c in seen) else hint


def op_text(block: dict) -> str:
    """An operation between blocks (useml.figure), in words: "split 64|64 on dim -1"."""
    kind, p = block.get("op", ""), block.get("params") or {}
    if kind == "split":
        return f"split {'|'.join(str(s) for s in p.get('sizes') or [])} on dim {p.get('dim')}"
    if kind == "pool":
        return f"{p.get('how', 'mean')} over dim {p.get('dim')}"
    if kind in ("concat", "stack"):
        return f"{kind} on dim {p.get('dim')}"
    if kind == "slice":
        return f"slice {p.get('index', '')}"
    if kind == "regions":
        return "regions " + ", ".join(f"{k} {tuple(v)}" for k, v in (p.get("boxes") or {}).items())
    if kind == "tensor":
        return "tensor " + "×".join(str(d) for d in p.get("shape") or [])
    return kind


def flow(kept: list[dict], step: str, best: dict, main: str | None = None) -> list[str]:
    """The blocks declared with `useml.block` that ran in this step, in the order values
    flow: `inputs → block [Class vN] → outputs`, its settings in the best run, `*` for what
    varies across runs; a block called inside another is indented under it."""
    mine = next((s.get("blocks") for s in best.get("steps") or [] if s["name"] == step), None)
    if not mine or not mine.get("blocks"):
        return []
    found = _blocks_in(kept)
    blocks, edges = mine["blocks"], mine.get("flow") or []
    lines = ["    blocks (declared in the code; settings of this run, *varies [tried]):"]

    def order(inside):
        names = [n for n, b in blocks.items() if b.get("inside") == inside]
        level = {n: 0 for n in names}
        for _ in range(len(names)):                         # longest path from the inputs
            for e in edges:
                if e.get("inside") == inside and e["from"] in level and e["to"] in level:
                    level[e["to"]] = max(level[e["to"]], level[e["from"]] + 1)
        return sorted(names, key=lambda n: (level[n], names.index(n)))

    def walk(inside, indent):
        for name in order(inside):
            block = blocks[name]
            into = [e for e in edges if e["to"] == name and e.get("inside") == inside]
            out = [e for e in edges if e["from"] == name and e.get("inside") == inside]
            def typed(e, text):
                kind = _shown_type(e)
                return f"{text}: {kind}" if kind else text
            sources = ", ".join(dict.fromkeys(typed(e, e["label"] if e["from"].startswith("input:") else f"{e['from']}.{e['label']}") for e in into))
            targets = ", ".join(dict.fromkeys(typed(e, e["label"]) for e in out))
            entry = found.get(name) or {"versions": {}}
            version = ""
            if block.get("code"):
                ordered = list(entry["versions"])
                version = f" v{ordered.index(block['code']) + 1}" if block["code"] in ordered else ""
                if len(ordered) > 1:
                    version = f" *{version.strip()} of {len(ordered)}"
            settings = []
            for key, value in (block.get("settings") or {}).items():
                if isinstance(value, dict) and set(value) == {"$block"}:
                    continue
                tried = entry.get("settings", {}).get(key, set())
                star = "*" if len(tried) > 1 else ""
                settings.append(f"{star}{key}={_short(value)}" + (f" [{', '.join(sorted(tried))[:60]}]" if star else ""))
            figure = [block["role"]] if block.get("role") else []
            if block.get("repeat"):
                figure.append(f"×{block['repeat']}" + (" shared" if block.get("shared") else ""))
            if block.get("tools"):
                figure.append("tools: " + ", ".join(list(block["tools"])[:8]))
            kind = op_text(block) if block.get("op") else f"{block.get('class', '').split('.')[-1]}{version}"
            lines.append(f"    {'  ' * indent}{sources or '·'} → {name} [{kind}]"
                         + (f" → {targets}" if targets else "") + (f" ({block['calls']} calls)" if block.get("calls") else "")
                         + (f" · {' · '.join(figure)}" if figure else ""))
            if block.get("doc"):
                lines.append(f"    {'  ' * indent}    “{block['doc'][:200]}”")
            if settings:
                lines.append(f"    {'  ' * indent}    " + " ".join(settings)[:300])
            walk(name, indent + 1)
    walk(None, 1)
    lines += _mixes(kept, [n for n in blocks if len(found.get(n, {}).get("versions", {})) > 1], found, main)
    if any(b.get("code") for b in blocks.values()):
        lines.append("    source of a block: useml info code <project> <block>")
    return lines


def _mixes(kept: list[dict], names: list[str], found: dict, main: str | None) -> list[str]:
    """For the blocks whose code changed across runs: each mix of their versions that ran,
    with its best main result — an ablation over versions."""
    if not names or not main:
        return []
    label = {n: {h: f"v{i + 1}" for i, h in enumerate(found[n]["versions"])} for n in names}
    groups: dict = {}
    for run in kept:
        codes = {n: b.get("code") for s in run.get("steps") or []
                 for n, b in ((s.get("blocks") or {}).get("blocks") or {}).items()}
        if not all(codes.get(n) for n in names):
            continue
        groups.setdefault(tuple(label[n].get(codes[n], "?") for n in names), []).append(run)
    rows = []
    for mix, runs in groups.items():
        top = _best(runs, main)
        rows.append((top["results"][main] if top else None, mix, len(runs)))
    rows.sort(key=lambda row: (row[0] is None, -(row[0] or 0) if not lower_is_better(main) else (row[0] or 0)))
    lines = [f"    versions of the blocks ({', '.join(names)}): best {main} per mix"]
    for value, mix, count in rows[:12]:
        lines.append(f"      {' · '.join(f'{n} {v}' for n, v in zip(names, mix))}: "
                     f"{num(value) if value is not None else '—'} ({count} run{'s' if count > 1 else ''})")
    return lines


def _short(value) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return text if len(text) <= 40 else text[:39] + "…"


def _blocks_in(runs: list[dict]) -> dict:
    """{block name: {"class", "versions": {hash: [run…]} (oldest first), "settings": {key:
    {values}}}} for the declared blocks of these runs."""
    found: dict = {}
    for run in sorted(runs, key=lambda r: r.get("ended") or 0):
        for step in run.get("steps") or []:
            for name, block in ((step.get("blocks") or {}).get("blocks") or {}).items():
                if block.get("op"):
                    continue                    # an operation between blocks: drawn, not versioned
                entry = found.setdefault(name, {"class": block.get("class", ""), "versions": {}, "settings": {}})
                if block.get("code"):
                    users = entry["versions"].setdefault(block["code"], [])
                    if run not in users:
                        users.append(run)
                for key, value in (block.get("settings") or {}).items():
                    entry["settings"].setdefault(key, set()).add(_short(value))
    return found


def code(src, name: str, ref: str, *, against: str | None = None) -> str:
    """The source of one declared block (`useml.block`): `ref` is its name, its class or a
    hash (a prefix); every version of that block across runs, the source of the chosen one (the best
    run's by default), and with `against`, what changed from that other version."""
    import difflib

    page = src.project(name)
    if page is None:
        raise InfoError(f"no project {name!r}")
    runs = page["runs"]
    named = {n: b for n, b in _blocks_in(runs).items() if b["versions"]}
    if not named:
        return (f"no block with code in {name}: declare the parts of the method with "
                f"@useml.block (useml ≥ 2.0), then run")
    by_hash = {h: n for n, b in named.items() for h in b["versions"]}
    block_name = ref if ref in named else next(
        (n for n, b in named.items() if b["class"] == ref or b["class"].split(".")[-1] == ref), None) \
        or next((by_hash[h] for h in by_hash if h.startswith(ref)), None)
    if block_name is None:
        raise InfoError(f"no block {ref!r} in {name}; declared blocks: {', '.join(sorted(named))}")
    cls = named[block_name]["class"]
    blocks = {h: {"class": cls, "runs": users} for h, users in named[block_name]["versions"].items()}
    chosen = [h for h in blocks if h.startswith(ref)]
    versions = list(blocks)
    label = {h: f"v{i + 1}" for i, h in enumerate(versions)}
    from collections import Counter

    from ..projects import main_result

    used = [r for h in versions for r in blocks[h]["runs"]]
    method = Counter(r.get("method") for r in used).most_common(1)[0][0]
    declared = ((page["project"].get("methods") or {}).get(method) or {}).get("result")
    main = declared or main_result(k for r in used for k in (r.get("results") or {}))

    def best(of):
        scored = [r for r in of if main and isinstance((r.get("results") or {}).get(main), (int, float))]
        if not scored:
            return None
        return (min if lower_is_better(main) else max)(scored, key=lambda r: r["results"][main])
    tops = {h: best(blocks[h]["runs"]) for h in versions}
    overall = best([r for h in versions for r in blocks[h]["runs"]])
    pick = chosen[0] if chosen else \
        next((h for h in versions if overall and overall in blocks[h]["runs"]), versions[-1])
    docs = {blk.get("code"): blk.get("doc") for r in runs for st in r.get("steps") or []
            for n, blk in ((st.get("blocks") or {}).get("blocks") or {}).items() if n == block_name and blk.get("doc")}
    lines = [f"BLOCK {block_name} ({cls}) — {len(versions)} version{'s' if len(versions) > 1 else ''} across "
             f"{len({id(r) for h in versions for r in blocks[h]['runs']})} runs"
             + (f" · ranked by {main}" if main else "")]
    for h in versions:
        top = tops[h]
        lines.append(f"  {label[h]} {h}: {len(blocks[h]['runs'])} runs"
                     + (f" · best {num(top['results'][main])} ({top['experience']})" if top else "")
                     + (" ★ best run" if overall and overall in blocks[h]["runs"] else "")
                     + (" ← shown" if h == pick else ""))
    if docs.get(pick):
        lines.append(f"  {label[pick]}: “{docs[pick]}”")
    block = src.code(pick) if hasattr(src, "code") else None
    if block is None:
        lines.append(f"source of {label[pick]} not shared: on the machine that ran it, "
                     f"useml monitor code on, then useml monitor resend")
        return "\n".join(lines)
    other_hash = next((h for h in by_hash if h.startswith(against)), None) if against else None
    if against and other_hash is None:
        raise InfoError(f"no version {against!r} of {cls}: {', '.join(versions)}")
    other = src.code(other_hash) if other_hash else None
    if other_hash and other is None:
        lines.append(f"source of {label.get(other_hash, other_hash)} not shared: no diff")
    if other is not None:
        lines.append(f"DIFF {label.get(other_hash, other_hash)} → {label[pick]} ({block['module']}:{block['line']}):")
        lines += [line.rstrip("\n") for line in difflib.unified_diff(
            other["source"].splitlines(), block["source"].splitlines(), lineterm="", n=2)][2:]
    else:
        lines.append(f"SOURCE {label[pick]} ({block['module']}:{block['line']}, {block['lines']} lines):")
        lines += block["source"].rstrip("\n").splitlines()
        if len(versions) > 1:
            lines.append(f"what changed from another version: useml info code {name} {pick} --against <hash>")
    return "\n".join(lines)
