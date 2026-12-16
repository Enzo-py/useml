"""`useml datasets | settings | info | project`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ._caches import human


def _datasets(args) -> int:
    from .. import datasets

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
    from .. import _settings as settings
    from .. import paths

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
                from .._setup import LEVELS, checks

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
    from .. import projects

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
    from .. import info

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
    from .. import projects
    from .._settings import SettingsError

    if args.project_command == "cards":
        from ..datasets._cards import write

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
        from .. import info as _info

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
    if args.project_command == "ls":
        from .._project import projects_under
        from ..projects._declaration import declared as declared_at

        import subprocess

        from .._project import outermost

        top = outermost() or Path.cwd()
        try:
            found = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=top,
                                   capture_output=True, text=True, timeout=10).stdout.strip()
            top = Path(found) if found else top
        except (OSError, subprocess.SubprocessError):
            pass
        here = projects.declared()
        for folder in projects_under(top):
            entry = declared_at(folder)
            if entry is None or Path(entry["folder"]) != folder:
                continue
            mark = "▶" if here and here["name"] == entry["name"] else " "
            print(f"{mark} {entry['name']:<24} {folder}")
        return 0
    project = projects.declared()
    if project is None:
        print("no [project] here: add one to useml.toml (`useml docs projects`)", file=sys.stderr)
        return 2
    records = projects.runs()
    if args.project_command == "paper":
        from ..projects import _paper

        if not args.table:
            found = _paper.tables(records)
            if not found:
                print('no run tagged for a paper table: tags={"paper": "tab3"} on an '
                      'experience or exp.record')
            for name, rows in sorted(found.items()):
                print(f"{name:<12} {len(rows)} runs: {', '.join(r['experience'] for r in rows)}")
            return 0
        wanted = [k.strip() for k in args.results.split(",")] if args.results else None
        data = _paper.table(records, args.table, project=project, results=wanted,
                            anonymous=args.anonymous)
        if not data["rows"]:
            print(f"no run tagged paper={args.table!r}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(data, indent=1))
        elif args.latex:
            print(_paper.to_latex(data), end="")
        elif args.markdown:
            print(_paper.to_markdown(data), end="")
        else:
            for row in data["rows"]:
                where = "" if args.anonymous else f"  ← {row['experience']} (run {row['run']})"
                values = ", ".join(f"{k}={_paper._number(v)}" for k, v in row["values"].items()
                                   if v is not None)
                print(f"{row['label']:<24} {values}{where}")
        return 0
    if args.project_command == "export":
        if args.anonymous:
            from ..projects import _paper

            records = _paper.anonymize_records(records, project)
            project = _paper.anonymous_project(project, records)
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
