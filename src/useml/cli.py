"""The `useml` command.

    useml init [--root DIR] [--yes]   set up this machine and this project (adds, never overwrites)
    useml check [--measure]           check that everything is in place
    useml docs [topic] [--path]       read the documentation (installed with useml)
    useml settings show | get <key> | set <key> <value> | unset <key>   the machine config
    useml paths                       where every cache goes (and where weights already are)
    useml hub ls                      what has been downloaded, how big, last used
    useml hub get <uri> [--extract]   download, print the local path
    useml hub status                  which layers of the network policy hold
    useml hub scan [--move [--apply]] caches left in the home; move them under the root
    useml hub watch [--pid N | -- <command>]   the external network monitor

    useml store info                  root, total size, budget, free disk
    useml store spaces                per space: entries, size, cost, last access
    useml store usage [--days N]      hits / misses / writes per day
    useml store check [--deep] [--repair]
    useml store gc [--max-size 450GB] [--older-than DAYS] [--space S] [--apply]
    useml store move <destination> [--delete-source]
    useml store unpin <owner>

    useml data ls                     named processed datasets, rows, table size
    useml data tables                 every table, its size, the names using it
    useml data info <name>            one processed dataset in detail
    useml data jobs                   detached jobs and their progress
    useml data follow <job>           a bar fed by a running job
    useml data rm <name> [--table]    forget a name (and delete its table if unused)

    useml datasets ls                 registered datasets: prepared, records, size
    useml datasets info <name> [--split S]   card, splits, fields (a summary)
    useml datasets prepare <name> [--force]  download what is missing, build the index, check
    useml datasets check <name>       run the driver's check

    useml monitor snapshot [--light]  exactly what the agent would send, with your settings
    useml monitor serve [--port N]    the dashboard on this machine only (127.0.0.1)
    useml monitor deploy [--space ID] create the private Hugging Face Space
    useml monitor start | stop | status   the agent of this machine

    useml config ls                   every config, by kind
    useml config show <name> [key=value ...]   the resolved YAML and its hash
    useml config describe <name>      what the file says, without building
    useml config find <hash>          the git versions that produce this hash

    useml exp ls                      every experience, its status, steps done
    useml exp show <name>             its steps: done, duration, output kind
    useml exp follow <name>           a bar over the steps, the log as it comes
    useml exp log <name> [-n 80]      the end of its log
    useml exp run <name>              run the steps not done yet (detached)
    useml exp stop <name> [--now]     stop after the current step (or kill now)
    useml exp why <name>              where it is; if it crashed, why (signal, OOM, trace)
    useml exp attach <name>           its tmux terminal
    useml exp stack <name>            the Python stack of a running run (is it stuck?)
    useml exp bundle <name> [-o DIR] [--data auto|rows|none] [--archive] [--checkpoints]
    useml exp verify <bundle>         check a bundle's files against its manifest
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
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
    from . import hub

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
    from . import hub, paths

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
    from . import store as stores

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
    from . import data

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


def docs_folder():
    from pathlib import Path

    return Path(__file__).resolve().parent / "docs"


def _docs(args) -> int:
    folder = docs_folder()
    guides = sorted(path.stem for path in folder.glob("*.md"))
    if args.path:
        print(folder)
        return 0
    if not args.topic:
        print(f"useml documentation ({folder}):")
        for name in guides:
            first = next((line.lstrip("# ").strip() for line in
                          (folder / f"{name}.md").read_text().splitlines()
                          if line.startswith("# ")), "")
            print(f"  {name:<16} {first}")
        print("\nuseml docs <topic> prints one; start with index or quickstart.")
        return 0
    wanted = args.topic.lower().removesuffix(".md")
    matches = [name for name in guides if name.lower() == wanted] or \
        [name for name in guides if name.lower().startswith(wanted) or wanted in name.lower()]
    if not matches:
        print(f"no guide {args.topic!r}; guides: {', '.join(guides)}", file=sys.stderr)
        return 1
    print((folder / f"{matches[0]}.md").read_text(), end="")
    return 0


def _skill(args) -> int:
    from . import _skill as skill

    if args.skill_command == "install":
        path, done = skill.install(user=args.user)
        print(f"{done}: {path}")
        if done != "unchanged":
            print("AI assistants that read .claude/skills (Claude Code…) now load it; "
                  "after `pip install -U useml`, run this again (useml check reminds you).")
            if not args.user:
                print("Commit it to share it with the project; or install it for you only "
                      "with --user.")
        return 0
    found = skill.copies()
    if not found:
        print("not installed: useml skill install (this project) or useml skill install --user")
        return 0
    for copy in found:
        fix = "" if copy["state"] == "current" else \
            f"  → useml skill install{' --user' if copy['scope'] == 'user' else ''}"
        print(f"{copy['scope']:<8} {copy['state']:<9} {copy['path']}{fix}")
    return 0


def _datasets(args) -> int:
    from . import datasets

    command = args.datasets_command
    if command == "ls":
        entries = datasets.ls()
        if not entries:
            print("no dataset driver registered (declare packages in [tool.useml.datasets])")
        for entry in entries:
            state = ("ready" if entry["current"] else "outdated") if entry["prepared"] else "—"
            records = f"{entry['records']} records" if entry["records"] is not None else ""
            splits = ", ".join(f"{k} {v}" for k, v in entry["splits"].items())
            print(f"{state:<9} {human(entry['bytes']):>10}  {entry['name']:<20} {records:<16} {splits}")
        return 0
    if command == "info":
        print(datasets.load(args.name, args.split).summary())
        return 0
    if command == "prepare":
        meta = datasets.prepare(args.name, force=args.force)
        print(f"{args.name}: {meta['count']} records, splits {meta['splits']}")
        return 0
    if command == "check":
        loaded = datasets.load(args.name, prepare_first=False)
        problems = loaded.driver.check(loaded)
        print("\n".join(problems) if problems else f"{args.name}: fine")
        return 1 if problems else 0
    return 1


def _settings(args) -> int:
    from . import _settings as settings
    from . import paths

    command = args.settings_command
    try:
        if command == "show":
            print(f"# {paths.config_path()}")
            for entry in settings.listing():
                value = "—" if entry["value"] is None else settings.format_value(entry["value"])
                print(f"{entry['key']:<22} {value:<34} {entry['meaning']}")
            return 0
        if command == "get":
            value = settings.get(args.key)
            print("" if value is None else settings.format_value(value))
            return 0 if value is not None else 1
        if command == "set":
            value = settings.parse_value(args.key, args.value)
            path = settings.edit(args.key, value)
            print(f"{args.key} = {settings.format_value(value)}   ({path}; previous: {path.name}.bak)")
            return 0
        if command == "unset":
            path = settings.edit(args.key, remove=True)
            print(f"{args.key} removed ({path})")
            return 0
        if command == "edit":
            if not sys.stdin.isatty():
                print("useml settings edit asks questions: run it in a terminal "
                      "(or use `useml settings set`)", file=sys.stderr)
                return 2
            changed = settings.guided(args.section)
            if changed:
                from ._setup import LEVELS, checks

                print("\nChecking the machine…")
                for entry in checks():
                    if entry["level"] != "ok":
                        print(f"  {LEVELS[entry['level']]} {entry['message']}")
                        if entry["fix"]:
                            print(f"      → {entry['fix']}")
                print("  done: `useml check` shows everything")
            return 0
    except settings.SettingsError as error:
        print(f"useml settings: {error}", file=sys.stderr)
        return 2
    return 1


def _edit_project(args) -> int:
    from . import projects

    command = args.project_command
    if command == "init":
        plan = projects.propose()
        if args.name and not plan["exists"]:
            plan["name"] = args.name
        text = projects.proposal_text(plan)
        where = plan["file"]
        if not text:
            print(f"nothing to add: {where} already declares every method and dataset found")
            return 0
        print(f"{'adds to' if plan['exists'] else 'creates'} [project] in {where}:\n")
        print(text)
        if plan["unassigned"]:
            print(f"experiences without a method ({len(plan['unassigned'])}): "
                  + ", ".join(plan["unassigned"][:8])
                  + "\n  → name them <method>/<name>, or `useml project method add <m> -e <glob>`\n")
        if not args.yes:
            print("nothing written: `useml project init --yes` writes it (nothing existing "
                  "is changed; the previous file is kept as .bak)")
            return 0
        projects.init(name=args.name)
        print(f"written: {where}. Describe it: useml project describe \"…\"")
        return 0
    if command == "protocol":
        if args.protocol_command == "show":
            declared = projects.declared() or {}
            protocols = declared.get("protocols") or {}
            if not protocols:
                print("no protocol declared: useml project protocol add <name> --function module:function")
            for name, entry in protocols.items():
                print(f"{name} [{entry['kind']}] {entry['function']}"
                      + (f" — {entry['description']}" if entry["description"] else ""))
                if entry["args"]:
                    print("  fixed: " + ", ".join(f"{k}={json.dumps(v)}" for k, v in entry["args"].items()))
                if entry["metrics"] or entry["benchmarks"]:
                    print(f"  metrics: {', '.join(entry['metrics']) or 'all'} · benchmarks: "
                          f"{', '.join(entry['benchmarks']) or 'all'}")
            return 0
        if args.protocol_command == "rm":
            path = projects.remove_protocol(args.name)
        else:
            fixed = {}
            for item in args.arg:
                key, _, text = item.partition("=")
                fixed[key.strip()] = projects._literal(text.strip()) if text.strip() else None
            path = projects.set_protocol(args.name, kind=args.kind, function=args.function, args=fixed,
                                         metrics=args.metric, benchmarks=args.benchmark,
                                         description=args.description,
                                         create=args.protocol_command == "add")
    elif command == "phase":
        path = projects.set_phase(args.phase, args.globs)
    elif command == "describe":
        path = projects.set_field("description", args.text)
    elif command == "focus":
        path = projects.set_field("focus", args.method)
    elif command == "method":
        if args.method_command == "rm":
            path = projects.remove_method(args.name)
        elif args.method_command == "add":
            path = projects.add_method(args.name, description=args.description or "",
                                       status=args.status or "", experiences=args.experiences,
                                       result=args.result)
        else:
            path = projects.set_method(args.name, description=args.description,
                                       status=args.status, experiences=args.experiences,
                                       result=args.result)
    elif command == "card":
        if args.rm:
            path = projects.remove_card(args.name)
        else:
            fields = {k: getattr(args, k) for k in projects.CARD_FIELDS if getattr(args, k) is not None}
            if not fields:
                card = (projects.declared() or {}).get("cards", {}).get(args.name)
                print("\n".join(f"{k}: {v}" for k, v in (card or {}).items()) or
                      f"no card {args.name!r}: useml project card {args.name} --description … --example …")
                return 0
            path = projects.set_card(args.name, fields)
    elif command == "not-bench":
        path = projects.set_not_benchmarks(add=args.globs if args.action == "add" else (),
                                           remove=args.globs if args.action == "rm" else ())
    else:
        if args.dataset_command == "add":
            path = projects.set_datasets(add=args.names)
        else:
            path = projects.set_datasets(remove=args.names)
    print(f"{path} updated (previous: {path.name}.bak)")
    return 0


def _info(args) -> int:
    from . import info

    try:
        src = info.source(local=getattr(args, "local", False))
        command = args.info_command
        if getattr(args, "json", False):
            if command == "project":
                data = src.project(args.name)
            elif command == "run":
                data = info._find_run(src, args.ref, args.project)
            elif command == "exp":
                machine, name = info._split_ref(args.ref)
                data = {"state": src.state(), "detail": src.experience(machine, name) if machine else None}
            elif command == "machine":
                data = {"state": src.state(), "setup": src.setup(args.ref)}
            else:
                data = {"state": src.state(), "projects": src.projects()}
            print(json.dumps(data, indent=1, default=str))
            return 0
        if command == "project" and args.benchmarks:
            text = info.benchmarks(src, args.name)
        elif command == "project" and args.datasets:
            text = info.datasets(src, args.name)
        elif command == "bench":
            text = info.bench(src, args.name, args.benchmark, metrics=args.metrics)
        elif command == "protocol":
            text = info.protocol_table(src, args.name, args.protocol)
        elif command == "code":
            text = info.code(src, args.name, args.block, against=args.against)
        elif command == "project":
            text = info.project(src, args.name, method=args.method, result=args.result,
                                limit=args.limit, max_factors=args.factors,
                                family_name=args.family)
        elif command == "run":
            text = info.run(src, args.ref, project_name=args.project, code=args.code,
                            configs=args.configs)
        elif command == "exp":
            text = info.experience(src, args.ref, log=args.log)
        elif command == "machine":
            text = info.machine(src, args.ref)
        else:
            text = info.overview(src)
    except info.InfoError as error:
        print(f"useml info: {error}", file=sys.stderr)
        return 2
    print(text)
    return 0


def _project(args) -> int:
    from . import projects
    from ._settings import SettingsError

    if args.project_command == "cards":
        from .datasets._cards import write

        path = write()
        if path is None:
            print("no [project] here", file=sys.stderr)
            return 2
        import json as _json

        found = _json.loads(path.read_text())["cards"]
        if not found:
            print("no dataset driver found for this project: declare drivers with @datasets.register "
                  "and list their packages in [tool.useml.datasets] packages (useml docs datasets)")
        for name, entry in found.items():
            if "error" in entry:
                print(f"  {name}: {entry['error']}")
                continue
            card = entry["card"]
            print(f"  {name}: {card.get('title', name)} · {len(entry.get('examples') or [])} examples"
                  + ("" if card.get("description") else " · no description (Card(summary=…))"))
        print(f"written: {path} (the agent sends the cards, and their examples unless "
              f"`useml monitor examples off`)")
        return 0
    if args.project_command == "scores":
        from . import info as _info

        project = projects.declared()
        if project is None:
            print("no [project] here", file=sys.stderr)
            return 2
        try:
            if args.action == "add":
                path = projects.set_scores(add=args.patterns)
                print(f"{path} updated (previous: {path.name}.bak); see what they take: useml project scores check")
                return 0
            if args.action == "rm":
                path = projects.set_scores(remove=args.patterns)
                print(f"{path} updated (previous: {path.name}.bak)")
                return 0
            if args.action == "check" or args.patterns:
                print(_info.score_check(_info.source(local=args.local), project["name"],
                                        patterns=(project.get("scores") or []) + list(args.patterns)
                                        if args.patterns else None))
                return 0
        except (projects.ProjectError, _info.InfoError) as error:
            print(f"useml project: {error}", file=sys.stderr)
            return 2
        listed = project.get("scores") or []
        print("\n".join(f"  {i + 1}. {p}" for i, p in enumerate(listed)) or
              "no score pattern: benchmarks are guessed from the result keys "
              "(useml project scores add \"<step>.{benchmark}/{task}.{metric}\")")
        return 0
    if args.project_command in ("init", "describe", "focus", "method", "dataset", "phase", "protocol",
                                "card", "not-bench"):
        try:
            return _edit_project(args)
        except (projects.ProjectError, SettingsError) as error:
            print(f"useml project: {error}", file=sys.stderr)
            return 2
    project = projects.declared()
    if project is None:
        print("no [project] here: add one to useml.toml (`useml docs projects`)", file=sys.stderr)
        return 2
    records = projects.runs()
    if args.project_command == "export":
        if args.format == "json":
            print(json.dumps({"project": projects.summary(project, records), "runs": records},
                             indent=1, default=lambda v: sorted(v) if isinstance(v, set) else str(v)))
        else:
            print(projects.to_markdown(project, records), end="")
        return 0
    if args.project_command == "runs":
        for entry in records:
            numbers = ", ".join(f"{k}={v:.4g}" for k, v in list(entry["results"].items())[:4])
            print(f"{entry['method'] or '(unassigned)':<16} {entry['experience']:<28} "
                  f"{entry['status']:<8} v{entry['version']}  {numbers}")
        return 0
    data = projects.summary(project, records)
    print(f"{data['name']} — {data['description']}" if data["description"] else data["name"])
    if data["focus"]:
        print(f"working on: {data['focus']}")
    print("\nmethods")
    for name, info in data["methods"].items():
        mark = "▶" if name == data["focus"] else " "
        print(f" {mark} {name:<18} {info['runs']:>3} runs  {info['versions']} versions  "
              f"{info.get('status') or ''}  {info.get('description') or ''}")
    print("\ndatasets")
    for name, info in sorted(data["datasets"].items()):
        print(f"   {name:<20} {info['runs']:>3} runs  {', '.join(info['methods'])}")
    return 0


def _monitor(args) -> int:
    from . import monitor

    command = args.monitor_command
    if command == "snapshot":
        print(json.dumps(monitor.snapshot(full=not args.light), indent=1, default=str))
        return 0
    if command == "serve":
        monitor.serve(port=args.port)
        return 0
    if command == "view":
        from .monitor._view import view

        view(port=args.port, html=args.html)
        return 0
    if command == "deploy":
        result = monitor.deploy(args.space, history=not args.no_history)
        print(f"private Space ready: {result['page']}")
        print(f"dashboard: {result['url']}  (it builds for a minute or two the first time)")
        if result["recorded"]:
            print("recorded in the machine config: [monitor] space")
        if result.get("history"):
            print(f"private dataset for the history of projects: {result['history']}")
            print("to keep it, once (useml never handles this token):")
            for number, line in enumerate(result["history_steps"], 1):
                print(f"  {number}. {line}")
        print("next: useml monitor start   (on each machine that should report)")
        return 0
    if command in ("code", "examples"):
        from . import _settings
        from .monitor._share import DEFAULT_SHARE, settings as share_settings

        group = command
        share = share_settings()["share"]
        if args.state == "status":
            if group == "code":
                print("on: the source of the declared blocks (@useml.block) is sent, once per version"
                      if "code" in share else "off: only the hash of each block's source is sent "
                      "(useml monitor code on)")
            else:
                print("on: a few real records of each dataset (thumbnails, short texts) are sent, once each "
                      "(useml monitor examples off)" if "examples" in share else
                      "off: the cards of the datasets are sent, not their records (useml monitor examples on)")
            return 0
        if group == "examples":                   # its own switch: on unless turned off
            path = _settings.edit("monitor.examples", args.state == "on")
            explicit = _settings.get("monitor.share")
            if explicit is not None and "examples" in explicit:
                _settings.edit("monitor.share", [g for g in explicit if g != "examples"])
            print(f"examples {args.state} in {path} ([monitor] examples = {str(args.state == 'on').lower()}); "
                  f"the agent applies it at its next push, no restart needed")
            return 0
        explicit = _settings.get("monitor.share")
        current = list(explicit) if explicit is not None else list(DEFAULT_SHARE)
        if args.state == "on":
            if group not in current:
                current.append(group)
        else:
            current = [g for g in current if g != group]
        path = _settings.edit("monitor.share", current)
        print(f"{group} {args.state} in {path} ([monitor] share)")
        if args.state == "on" and group == "code":
            print("the sources of your declared blocks go to your private dataset on Hugging "
                  "Face, once per version, with the next finished runs")
            print("for runs already sent: useml monitor resend")
        if args.state == "on":
            print("the agent applies it at its next push, no restart needed")
        return 0
    if command == "resend":
        count = monitor.resend()
        print(f"{count} run records will be sent again by the agent (about 10 per push); "
              f"the dashboard keeps the newer ones")
        return 0
    if command == "start":
        result = monitor.start()
        if result.get("already"):
            print(f"agent already running (pid {result['pid']})")
        else:
            where = f"tmux session {result['session']}" if result.get("backend") == "tmux" \
                else f"detached, pid {result['pid']}"
            print(f"agent started: {where}; log: useml paths → <home>/logs/monitor.log")
        return 0
    if command == "stop":
        print("agent stopped" if monitor.stop() else "no agent running")
        return 0
    if command == "status":
        for key, value in monitor.status().items():
            print(f"  {key:<12} {value}")
        return 0
    return 1


def _config(args) -> int:
    from . import config

    if args.config_command == "ls":
        library = config.library()
        print(f"library: {library.root}")
        for kind, names in library.ls().items():
            print(f"  {kind} ({len(names)}): {', '.join(names)}")
        return 0
    if args.config_command == "show":
        overrides = dict(config.parse_override(text) for text in args.overrides)
        loaded = config.load_raw(args.name, args.kind, overrides=overrides)
        print(f"# {loaded.cited_name}  cfg:{loaded.hash}  ({loaded.kind})")
        print(loaded.to_yaml(), end="")
        return 0
    if args.config_command == "describe":
        print(config.describe(args.name, args.kind))
        return 0
    if args.config_command == "find":
        found = config.find(args.hash)
        if not found:
            print("no committed version produces this hash")
        for entry in found:
            print(f"{entry['commit']}  {entry['date']}  {entry['path']}")
        return 0
    return 1


def _exp(args) -> int:
    from . import exp

    command = args.exp_command
    if command == "ls":
        experiences = exp.ls()
        if not experiences:
            print(f"no experience under {exp.root()}")
        for entry in experiences:
            steps = entry.steps()
            done = sum(step["done"] for step in steps)
            print(f"{entry.status:<8} {done:>3}/{len(steps):<3} {entry.name}")
        return 0
    if command == "verify":
        problems = exp.verify(args.name)
        print("\n".join(problems) if problems else "intact: every file matches the manifest")
        return 1 if problems else 0
    if command == "bundle":
        exp.bundle(args.name, args.output, data=args.data, archive=args.archive,
                   checkpoints=args.checkpoints, partial=args.partial)
        return 0
    entry = exp.open(args.name)
    if command == "why":
        print(entry.why())
        return 0
    if command == "attach":
        entry.attach()
        return 0
    if command == "stack":
        print(entry.stack())
        return 0
    if command == "show":
        print(entry)
        for step in entry.steps():
            seconds = f"{step['seconds']:.0f}s" if step["seconds"] else ""
            mark = "✓" if step["done"] else "·"
            print(f"  {mark} {step['name']:<24} {seconds:>8}  {step['output'] or '':<14} "
                  f"{step['function']}")
        error = entry.state.get("error")
        if error and entry.status != "done":
            print(f"\n{error}")
        return 0
    if command == "follow":
        entry.follow()
        return 0
    if command == "log":
        print(entry.log(args.n))
        return 0
    if command == "run":
        entry.run(follow=not args.no_follow)
        return 0
    if command == "rerun":
        entry.rerun(args.step, follow=not args.no_follow)
        return 0
    if command == "stop":
        entry.stop(now=args.now)
        return 0
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="useml", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("paths", help="where every cache goes")
    init_parser = commands.add_parser("init", help="set up this machine and this project")
    init_parser.add_argument("project", nargs="?", default=None)
    init_parser.add_argument("--root", help="the cache root of this machine (a big disk)")
    init_parser.add_argument("--store", help="an existing cache store to use in place")
    init_parser.add_argument("--yes", action="store_true", help="write without asking")
    init_parser.add_argument("--no-machine", action="store_true")
    init_parser.add_argument("--no-project", action="store_true")
    docs_parser = commands.add_parser("docs", help="read the documentation")
    docs_parser.add_argument("topic", nargs="?")
    docs_parser.add_argument("--path", action="store_true", help="print the docs folder")
    skill_parser = commands.add_parser("skill", help="the useml skill for AI coding assistants")
    skill_commands = skill_parser.add_subparsers(dest="skill_command", required=True)
    skill_install = skill_commands.add_parser(
        "install", help="write .claude/skills/useml/SKILL.md in this project (or --user)")
    skill_install.add_argument("--user", action="store_true",
                               help="in ~/.claude/skills: for every project of this user")
    skill_commands.add_parser("status", help="where the skill is installed, and if it is current")
    check_parser = commands.add_parser("check", help="check that everything is in place")
    check_parser.add_argument("--measure", action="store_true",
                               help="also measure the caches left in the home (slow)")
    check_parser.add_argument("--json", action="store_true", help="the checks as JSON")

    hub_parser = commands.add_parser("hub", help="downloads")
    hub_commands = hub_parser.add_subparsers(dest="hub_command", required=True)
    ls_parser = hub_commands.add_parser("ls", help="recorded downloads")
    ls_parser.add_argument("--refresh", action="store_true", help="measure sizes again")
    ls_parser.add_argument("--json", action="store_true")
    get_parser = hub_commands.add_parser("get", help="download and print the path")
    get_parser.add_argument("uri")
    get_parser.add_argument("--dest")
    get_parser.add_argument("--extract", action="store_true")
    get_parser.add_argument("--refresh", action="store_true")
    hub_commands.add_parser("status", help="which layers of the network policy hold")
    scan_parser = hub_commands.add_parser("scan", help="caches left in the home")
    scan_parser.add_argument("--move", action="store_true", help="plan the move")
    scan_parser.add_argument("--apply", action="store_true", help="really move")
    watch_parser = hub_commands.add_parser("watch", help="external network monitor")
    watch_parser.add_argument("--pid", type=int)
    watch_parser.add_argument("--max-connections", type=int, default=3)
    watch_parser.add_argument("--interval", type=float, default=1.0)
    watch_parser.add_argument("--sustained", type=int, default=3)
    watch_parser.add_argument("--no-kill", action="store_true")
    watch_parser.add_argument("--log")
    watch_parser.add_argument("cmd", nargs=argparse.REMAINDER)

    store_parser = commands.add_parser("store", help="the key → value cache")
    store_parser.add_argument("--root", help="another store than the default one")
    store_commands = store_parser.add_subparsers(dest="store_command", required=True)
    store_commands.add_parser("info")
    store_commands.add_parser("spaces")
    usage_parser = store_commands.add_parser("usage")
    usage_parser.add_argument("--days", type=int, default=30)
    check_parser = store_commands.add_parser("check")
    check_parser.add_argument("--deep", action="store_true")
    check_parser.add_argument("--repair", action="store_true")
    gc_parser = store_commands.add_parser("gc")
    gc_parser.add_argument("--max-size")
    gc_parser.add_argument("--older-than", type=float, metavar="DAYS")
    gc_parser.add_argument("--space", action="append")
    gc_parser.add_argument("--include-pinned", action="store_true")
    gc_parser.add_argument("--include-precious", action="store_true")
    gc_parser.add_argument("--apply", action="store_true")
    move_parser = store_commands.add_parser("move")
    move_parser.add_argument("destination")
    move_parser.add_argument("--delete-source", action="store_true")
    unpin_parser = store_commands.add_parser("unpin")
    unpin_parser.add_argument("owner")

    data_parser = commands.add_parser("data", help="processed datasets")
    data_commands = data_parser.add_subparsers(dest="data_command", required=True)
    data_commands.add_parser("ls")
    data_commands.add_parser("tables")
    info_parser = data_commands.add_parser("info")
    info_parser.add_argument("name")
    data_commands.add_parser("jobs")
    follow_parser = data_commands.add_parser("follow")
    follow_parser.add_argument("job")
    rm_parser = data_commands.add_parser("rm")
    rm_parser.add_argument("name")
    rm_parser.add_argument("--table", action="store_true")

    datasets_parser = commands.add_parser("datasets", help="datasets and their drivers")
    datasets_commands = datasets_parser.add_subparsers(dest="datasets_command", required=True)
    datasets_commands.add_parser("ls")
    info_dataset = datasets_commands.add_parser("info")
    info_dataset.add_argument("name")
    info_dataset.add_argument("--split")
    prepare_dataset = datasets_commands.add_parser("prepare")
    prepare_dataset.add_argument("name")
    prepare_dataset.add_argument("--force", action="store_true")
    check_dataset = datasets_commands.add_parser("check")
    check_dataset.add_argument("name")

    settings_parser = commands.add_parser("settings", help="read and edit the machine config")
    settings_commands = settings_parser.add_subparsers(dest="settings_command", required=True)
    settings_commands.add_parser("show")
    get_setting = settings_commands.add_parser("get")
    get_setting.add_argument("key")
    set_setting = settings_commands.add_parser("set")
    set_setting.add_argument("key")
    set_setting.add_argument("value")
    unset_setting = settings_commands.add_parser("unset")
    unset_setting.add_argument("key")
    edit_settings = settings_commands.add_parser("edit", help="walk the settings, then check")
    edit_settings.add_argument("section", nargs="?",
                               help="root, store, data, datasets, exp, hub, env or monitor")

    project_parser = commands.add_parser("project", help="this project: methods, datasets, runs")
    project_commands = project_parser.add_subparsers(dest="project_command", required=True)
    project_commands.add_parser("show", help="the declaration and what was run here")
    project_commands.add_parser("runs", help="every ended run: method, factors, results")
    export_parser = project_commands.add_parser("export", help="datasets, methods, runs")
    export_parser.add_argument("--format", choices=["md", "json"], default="md")
    init_project = project_commands.add_parser(
        "init", help="propose a [project] from the experiences that exist; --yes writes it")
    init_project.add_argument("--yes", action="store_true")
    init_project.add_argument("--name")
    describe_project = project_commands.add_parser("describe", help="set the description")
    describe_project.add_argument("text")
    focus_project = project_commands.add_parser("focus", help="the method you work on now")
    focus_project.add_argument("method")
    method_parser = project_commands.add_parser("method", help="add, change or remove a method")
    method_commands = method_parser.add_subparsers(dest="method_command", required=True)
    for verb in ("add", "set"):
        verb_parser = method_commands.add_parser(verb)
        verb_parser.add_argument("name")
        verb_parser.add_argument("--description", "-d")
        verb_parser.add_argument("--status", "-s", help="free text: idea, active, reference…")
        verb_parser.add_argument("--experiences", "-e", nargs="*", metavar="GLOB",
                                 help="names of its experiences (globs)")
        verb_parser.add_argument("--result", "-r", metavar="KEY",
                                 help="the result its runs are ranked by (e.g. evaluate.f1)")
    method_commands.add_parser("rm").add_argument("name")
    phase_parser = project_commands.add_parser(
        "phase", help="put steps in a phase: datasets, processing, modeling, training, evaluation, custom")
    phase_parser.add_argument("phase")
    phase_parser.add_argument("globs", nargs="*", metavar="GLOB",
                              help="step names or module:function (none: back to the default)")
    protocol_parser = project_commands.add_parser(
        "protocol", help="evaluation or processing protocols: the same for every model")
    protocol_commands = protocol_parser.add_subparsers(dest="protocol_command", required=True)
    protocol_commands.add_parser("show", help="the declared protocols")
    for verb in ("add", "set"):
        verb_parser = protocol_commands.add_parser(verb)
        verb_parser.add_argument("name")
        verb_parser.add_argument("--function", "-f", help="module:function that runs it")
        verb_parser.add_argument("--kind", "-k", choices=["evaluation", "processing"])
        verb_parser.add_argument("--arg", "-a", action="append", default=[], metavar="KEY=VALUE",
                                 help="a fixed argument (TOML value: 300, \"test\", [1, 2]); KEY= removes it")
        verb_parser.add_argument("--metric", "-m", action="append", metavar="NAME",
                                 help="a metric of its table, the main one first")
        verb_parser.add_argument("--benchmark", "-b", action="append", metavar="GLOB",
                                 help="the benchmarks it covers")
        verb_parser.add_argument("--description", "-d")
    protocol_commands.add_parser("rm").add_argument("name")
    dataset_parser = project_commands.add_parser("dataset", help="add or remove datasets")
    dataset_commands = dataset_parser.add_subparsers(dest="dataset_command", required=True)
    dataset_commands.add_parser("add").add_argument("names", nargs="+")
    dataset_commands.add_parser("rm").add_argument("names", nargs="+")
    card_parser = project_commands.add_parser(
        "card", help="describe a dataset or a benchmark for the dashboard: what it is, an example")
    card_parser.add_argument("name", help="the dataset or benchmark, as the dashboard names it")
    from .projects import CARD_FIELDS, CARD_USES
    card_help = {"use": f"one of {', '.join(CARD_USES)}", "kind": "image, text, audio, video, graph, "
                 "molecule, protein, table, time-series, synthetic…", "example": "one record, written out",
                 "image": "the URL of an example image (public)", "task": "a benchmark: what the model must do",
                 "dataset": "a benchmark: the dataset it is measured on"}
    for field_name in CARD_FIELDS:
        card_parser.add_argument(f"--{field_name}", help=card_help.get(field_name, "\"\" removes it"))
    card_parser.add_argument("--rm", action="store_true", help="remove the card")
    project_commands.add_parser(
        "cards", help="read the cards of the datasets from their drivers (with a few real "
                      "records), for the dashboard: run it in the project's environment")
    scores_parser = project_commands.add_parser(
        "scores", help="which result keys are benchmark scores: patterns, declared rather than guessed")
    scores_parser.add_argument("action", nargs="?", choices=["list", "add", "rm", "check"], default="list")
    scores_parser.add_argument("patterns", nargs="*",
                               help='add: "report.{benchmark}/{task}.{metric}" (other {names} are settings; '
                                    '" @ <run name pattern>" to read parts of the run\'s name); rm: its number')
    scores_parser.add_argument("--local", action="store_true", help="check: this machine's runs only")
    hidden_parser = project_commands.add_parser(
        "not-bench", help="result keys that are not benchmarks (globs: train*, splits)")
    hidden_parser.add_argument("action", choices=["add", "rm"])
    hidden_parser.add_argument("globs", nargs="+")

    info_common = argparse.ArgumentParser(add_help=False)
    info_common.add_argument("--local", action="store_true", default=argparse.SUPPRESS,
                             help="this machine only")
    info_common.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                             help="the data, unformatted")
    info_parser = commands.add_parser(
        "info", parents=[info_common],
        help="runs, projects, machines in few words (for you or an AI); read only")
    info_commands = info_parser.add_subparsers(dest="info_command")
    info_project = info_commands.add_parser("project", parents=[info_common],
                                            help="methods, running runs, runs, links")
    info_project.add_argument("--factors", type=int, default=10, help="factor columns shown")
    info_project.add_argument("-f", "--family", help="with -m: the family of runs (first part of their names)")
    info_project.add_argument("name")
    info_project.add_argument("-m", "--method")
    info_project.add_argument("-r", "--result", help="the result runs are ranked by")
    info_project.add_argument("--limit", type=int, default=25)
    info_project.add_argument("--benchmarks", action="store_true", help="the project's benchmarks")
    info_project.add_argument("--datasets", action="store_true", help="the project's datasets and their cards")
    info_bench = info_commands.add_parser("bench", parents=[info_common],
                                          help="a benchmark: one row per model at its best run")
    info_bench.add_argument("name", help="the project")
    info_bench.add_argument("benchmark")
    info_bench.add_argument("--metrics", type=int, default=6)
    info_code = info_commands.add_parser("code", parents=[info_common],
                                         help="a block declared with @useml.block: its versions, its source")
    info_code.add_argument("name", help="the project")
    info_code.add_argument("block", help="its name (ranker), its class or its hash")
    info_code.add_argument("--against", help="another version's hash: show what changed")
    info_protocol = info_commands.add_parser("protocol", parents=[info_common],
                                             help="a protocol's table: every model evaluated alike")
    info_protocol.add_argument("name", help="the project")
    info_protocol.add_argument("protocol")
    info_run = info_commands.add_parser("run", parents=[info_common],
                                        help="one kept run (id prefix or experience name)")
    info_run.add_argument("ref")
    info_run.add_argument("-p", "--project")
    info_run.add_argument("--code", action="store_true", help="its declaration as Python")
    info_run.add_argument("--configs", action="store_true", help="the YAML of its configs")
    info_exp = info_commands.add_parser("exp", parents=[info_common],
                                        help="an experience now: <machine>:<name>")
    info_exp.add_argument("ref")
    info_exp.add_argument("--log", type=int, default=15, help="log lines (0: none)")
    info_machine = info_commands.add_parser("machine", parents=[info_common],
                                            help="resources and useml health")
    info_machine.add_argument("ref")
    commands.add_parser("mcp", help="an MCP server (stdio) giving AI assistants the info views")

    monitor_parser = commands.add_parser("monitor", help="the private dashboard and its agent")
    monitor_commands = monitor_parser.add_subparsers(dest="monitor_command", required=True)
    snapshot_parser = monitor_commands.add_parser("snapshot")
    snapshot_parser.add_argument("--light", action="store_true")
    serve_parser = monitor_commands.add_parser("serve")
    serve_parser.add_argument("--port", type=int, default=8765)
    view_parser = monitor_commands.add_parser(
        "view", help="the private Space's dashboard on 127.0.0.1, without signing in (read only)")
    view_parser.add_argument("--port", type=int, default=8790)
    view_parser.add_argument("--html", help="serve this page instead (a page being written)")
    deploy_parser = monitor_commands.add_parser("deploy")
    deploy_parser.add_argument("--space", help="owner/name (default: <you>/useml-monitor)")
    deploy_parser.add_argument("--no-history", action="store_true",
                               help="no private dataset for the records of finished runs")
    for name in ("start", "stop", "status"):
        monitor_commands.add_parser(name)
    monitor_commands.add_parser("resend", help="send every run record again (fills old ones)")
    code_parser = monitor_commands.add_parser(
        "code", help="send the source of the blocks declared with @useml.block (off by default)")
    code_parser.add_argument("state", choices=["on", "off", "status"])
    examples_parser = monitor_commands.add_parser(
        "examples", help="send a few real records of each dataset, for its card (on by default)")
    examples_parser.add_argument("state", choices=["on", "off", "status"])

    config_parser = commands.add_parser("config", help="YAML configs")
    config_commands = config_parser.add_subparsers(dest="config_command", required=True)
    config_commands.add_parser("ls")
    show_parser = config_commands.add_parser("show")
    show_parser.add_argument("name")
    show_parser.add_argument("overrides", nargs="*", help="key.sub=value")
    show_parser.add_argument("--kind")
    describe_parser = config_commands.add_parser("describe")
    describe_parser.add_argument("name")
    describe_parser.add_argument("--kind")
    find_parser = config_commands.add_parser("find")
    find_parser.add_argument("hash")

    exp_parser = commands.add_parser("exp", help="experiences")
    exp_commands = exp_parser.add_subparsers(dest="exp_command", required=True)
    exp_commands.add_parser("ls")
    for command in ("show", "follow", "log", "run", "rerun", "stop", "why", "attach", "stack",
                    "bundle", "verify"):
        sub = exp_commands.add_parser(command)
        sub.add_argument("name")
        if command == "bundle":
            sub.add_argument("-o", "--output")
            sub.add_argument("--data", default="auto", choices=("auto", "rows", "none"))
            sub.add_argument("--archive", action="store_true")
            sub.add_argument("--checkpoints", action="store_true")
            sub.add_argument("--partial", action="store_true")
        if command == "log":
            sub.add_argument("-n", type=int, default=40)
        if command in ("run", "rerun"):
            sub.add_argument("--no-follow", action="store_true")
        if command == "rerun":
            sub.add_argument("step", nargs="?", default=None,
                             help="this step and the ones that read it (default: all)")
        if command == "stop":
            sub.add_argument("--now", action="store_true")

    return parser


def main(argv=None) -> int:
    """The `useml` command. An error useml raises on purpose (`UsemlError`) is printed as
    one line, exit code 2; `USEML_DEBUG=1` shows its traceback."""
    from .errors import UsemlError

    try:
        return _main(argv)
    except UsemlError as error:
        if os.environ.get("USEML_DEBUG", "").strip() in ("1", "true", "yes"):
            raise
        print(f"useml: {error}", file=sys.stderr)
        return 2


def _main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from . import hub, paths

    if args.command == "init":
        from ._setup import init

        init(args.project, root=args.root, store=args.store, yes=args.yes, machine=not args.no_machine,
             project_setup=not args.no_project)
        return 0
    if args.command == "docs":
        return _docs(args)
    if args.command == "skill":
        return _skill(args)
    if args.command == "check":
        from ._setup import LEVELS, checks

        found = checks(measure=args.measure)
        if args.json:
            print(json.dumps(found, indent=1))
        else:
            area = None
            for entry in found:
                if entry["area"] != area:
                    area = entry["area"]
                    print(f"\n{area}")
                print(f"  {LEVELS[entry['level']]} {entry['message']}")
                if entry["fix"] and entry["level"] != "ok":
                    print(f"      → {entry['fix']}")
            warn = sum(e["level"] == "warn" for e in found)
            fail = sum(e["level"] == "fail" for e in found)
            print(f"\n{fail} to fix, {warn} to look at" if fail or warn else "\neverything is in place")
        return 1 if any(entry["level"] == "fail" for entry in found) else 0
    if args.command == "exp":
        return _exp(args)
    if args.command == "datasets":
        return _datasets(args)
    if args.command == "monitor":
        return _monitor(args)
    if args.command == "project":
        return _project(args)
    if args.command == "info":
        return _info(args)
    if args.command == "mcp":
        from .mcp import serve

        return serve()
    if args.command == "settings":
        return _settings(args)
    if args.command == "config":
        return _config(args)
    if args.command == "data":
        return _data(args)
    if args.command == "store":
        return _store(args)
    if args.command == "paths":
        print(paths.diagnose())
        return 0
    if args.hub_command == "ls":
        return _ls(args)
    if args.hub_command == "get":
        print(hub.get(args.uri, dest=args.dest, extract_archive=args.extract,
                      refresh=args.refresh))
        return 0
    if args.hub_command == "status":
        for name, value in hub.status().items():
            print(f"  {name:<24} {value}")
        return 0
    if args.hub_command == "scan":
        return _scan(args)
    if args.hub_command == "watch":
        command = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
        return hub.watch(command or None, pid=args.pid, max_connections=args.max_connections,
                         interval=args.interval, sustained=args.sustained,
                         kill=not args.no_kill, log_path=args.log)
    return 1


if __name__ == "__main__":
    sys.exit(main())
