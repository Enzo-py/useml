"""`useml paths | hub | store | data`: the caches of this machine."""
from __future__ import annotations

import datetime
import json
import sys


def human(size) -> str:
    if size is None:
        return "?"
    size = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _date(timestamp) -> str:
    return datetime.datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M")


def _ls(args) -> int:
    from .. import hub

    entries = hub.ls(refresh_sizes=args.refresh)
    if args.json:
        print(json.dumps(entries, indent=1))
        return 0
    if not entries:
        print("nothing downloaded through useml yet")
        return 0
    for entry in entries:
        flag = "  MISSING" if entry["missing"] else ""
        print(f"{human(entry['size']):>10}  {_date(entry['last_used'])}  {entry['uses']:>4}× "
              f" {entry['uri']}{flag}\n{'':>12}{entry['path']}")
    print(f"\n{human(sum(entry['size'] for entry in entries))} in {len(entries)} downloads")
    return 0


def _scan(args) -> int:
    from .. import hub, paths

    found = hub.scan()
    if not found:
        print("no cache left in the home")
        return 0
    for entry in found:
        target = entry["target"] or "—"
        use = "  (in use)" if entry["in_use"] else ""
        note = f"  [{entry['note']}]" if entry["note"] else ""
        print(f"{human(entry['bytes']):>10}  {entry['path']}{use}{note}\n{'':>12}→ {target}")
    print(f"\n{human(sum(entry['bytes'] or 0 for entry in found))} in the home")
    if not args.move:
        return 0
    if paths.root() is None:
        print("no root configured: nothing to move to", file=sys.stderr)
        return 1
    for entry in found:
        if entry["target"] is None:
            continue
        report = hub.move(entry["path"], apply=args.apply)
        verb = "moved" if args.apply else "would move"
        print(f"{entry['path']}: {verb} {len(report['moved'])} entries to {report['target']}"
              + (f", {len(report['conflicts'])} conflicts left in place"
                 if report["conflicts"] else ""))
        for conflict in report["conflicts"][:10]:
            print(f"    conflict: {conflict}")
    if not args.apply:
        print("\ndry run: add --apply to move")
    return 0


def _store(args) -> int:
    from .. import store as stores

    store = stores.open(args.root) if args.root else stores.open()
    command = args.store_command
    if command == "info":
        total, limit = store.total_bytes(), stores.budget()
        print(f"store:   {store.root}")
        print(f"size:    {human(total)}"
              + (f" of {human(limit)} budget ({100 * total / limit:.0f} %)" if limit else
                 "   (no budget: [store] max_size in the config)"))
        print(f"free:    {human(stores.free_disk_bytes(store.root))} on its disk")
        print(f"spaces:  {len(store.declared())} declared")
        return 0
    if command == "spaces":
        rows = store.spaces()
        if not rows:
            print("empty store, no space declared")
        for row in rows:
            last = _date(row["last_access"]) if row["last_access"] else "—"
            managed = f"  (+managed {human(row['managed_bytes'])})" \
                if row["managed_bytes"] else ""
            print(f"{human(row['bytes']):>10}  {row['cost'] or '?':<9} {row['entries']:>8} "
                  f"entries  {row['pinned']:>5} pinned  {last}  {row['space']}{managed}")
        return 0
    if command == "usage":
        for row in store.usage(args.days):
            print(f"{row['day']}  {row['space']:<36} hits {row['hits']:>8}  "
                  f"misses {row['misses']:>8}  writes {row['writes']:>8}")
        return 0
    if command == "check":
        report = stores.check(store, deep=args.deep)
        for name, items in report.items():
            print(f"  {name:<12} {len(items)}")
        if args.repair:
            print(stores.repair(store, report))
        return 0
    if command == "gc":
        limit = stores.parse_size(args.max_size) if args.max_size else (
            stores.budget() if args.older_than is None else None)
        if limit is None and args.older_than is None:
            print("nothing to do: give --max-size or --older-than, or set [store] max_size",
                  file=sys.stderr)
            return 1
        plan = stores.garbage_plan(store, spaces=args.space or None,
                                   older_than_days=args.older_than, max_bytes=limit,
                                   include_pinned=args.include_pinned,
                                   include_precious=args.include_precious)
        size = sum(entry["size"] for entry in plan)
        by_space: dict = {}
        for entry in plan:
            by_space[entry["space"]] = by_space.get(entry["space"], 0) + entry["size"]
        for space, freed in sorted(by_space.items(), key=lambda item: -item[1]):
            print(f"{human(freed):>10}  {space}")
        if limit is not None and store.total_bytes() - size > limit:
            print(f"⚠ still over budget after this plan: pinned, precious or managed data "
                  f"holds {human(store.total_bytes() - size)}")
        if not args.apply:
            print(f"dry run: {len(plan)} entries, {human(size)}; add --apply to delete")
            return 0
        print(f"freed {human(stores.collect_garbage(store, plan))}")
        return 0
    if command == "move":
        print(stores.move(store, args.destination, delete_source=args.delete_source))
        print(f"set it for the next runs: export {stores.ROOT_VARIABLE}="
              f"{args.destination}  (or [store] root in the config)")
        return 0
    if command == "unpin":
        print(f"{store.unpin_owner(args.owner)} pins removed")
        return 0
    return 1


def _data(args) -> int:
    from .. import data

    command = args.data_command
    if command == "ls":
        entries = data.ls()
        if not entries:
            print(f"no processed dataset yet (root: {data.data_root()})")
        for entry in entries:
            print(f"{human(entry['table_bytes']):>10}  {entry['rows']:>10} rows  "
                  f"{_date(entry['last_used'])}  {entry['name']:<24} {entry['table']}")
        return 0
    if command == "tables":
        for table in data.tables():
            names = ", ".join(table["names"]) or "(unused)"
            outputs = ", ".join(f"{name} {tuple(spec['shape'])} {spec['stored']}"
                                for name, spec in table["outputs"].items())
            print(f"{human(table['bytes']):>10}  {table['table']:<40} {outputs}  ← {names}")
        return 0
    if command == "info":
        entry = data.record(args.name)
        view = data.load(args.name)
        print(json.dumps(entry, indent=1, default=str))
        print(view)
        print(f"missing rows: {view.missing}   in memory: {human(view.nbytes())}")
        return 0
    if command == "jobs":
        for job in data.jobs():
            state = job.state
            progress = f"{state.get('done', 0)}/{state['total']}" if state.get("total") else ""
            print(f"{state['status']:<8} {progress:>16}  {job.id}  {state.get('phase', '')}")
        return 0
    if command == "follow":
        status = data.job(args.job).follow()
        return 0 if status in ("done", "running") else 1
    if command == "rm":
        freed = data.rm(args.name, table=args.table)
        print(f"removed {args.name}" + (f", freed {human(freed)}" if freed else ""))
        return 0
    return 1
