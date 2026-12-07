"""`useml config | exp ...`: configs and experiences."""
from __future__ import annotations


def _config(args) -> int:
    from .. import config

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
    if args.config_command == "catalogue":
        import json

        from ..config._catalogue import format_table

        entries = config.catalogue(kinds=args.kind, resolve=args.resolve)
        print(json.dumps(entries, indent=1) if args.json else format_table(entries))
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
    from .. import exp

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
    if command == "import":
        found = exp.import_legacy(args.folder, prefix=args.prefix, again=args.again,
                                  dry_run=args.dry_run)
        for entry in found:
            print(f"{'would adopt' if args.dry_run else 'adopted'} {getattr(entry, 'name', entry)}")
        if not found:
            print("no former experience to adopt" + ("" if args.again else
                                                     " (already adopted ones: --again)"))
        for space in args.store or []:
            if args.dry_run:
                print(f"would import the store space {space}")
                continue
            print(f"imported {exp.import_store(space).name}")
        return 0
    if command == "adopt":
        outputs = None
        if args.output:
            outputs = {}
            for text in args.output:
                step, sep, path = text.partition("=")
                if not sep:
                    from ..errors import UsageError

                    raise UsageError(f"--output {text!r}: expected STEP=PATH")
                outputs[step] = path
        entry = exp.adopt(args.folder, name=args.name, outputs=outputs, config=args.config,
                          method=args.method)
        print(f"adopted as {entry.name}: exp.get('{entry.name}/<step>'), steps "
              f"{[s['name'] for s in entry.steps()]}")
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
