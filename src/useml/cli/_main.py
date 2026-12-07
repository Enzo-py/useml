"""`useml`: parse, dispatch, and print a UsemlError as one line."""
from __future__ import annotations

import json
import os
import sys

from ._caches import _data, _ls, _scan, _store
from ._experiences import _config, _exp
from ._guides import _docs, _skill
from ._monitoring import _monitor
from ._parser import build_parser
from ._projects import _datasets, _info, _project, _settings


def main(argv=None) -> int:
    """The `useml` command. An error useml raises on purpose (`UsemlError`) is printed as
    one line, exit code 2; `USEML_DEBUG=1` shows its traceback."""
    from ..errors import UsemlError

    try:
        return _main(argv)
    except UsemlError as error:
        if os.environ.get("USEML_DEBUG", "").strip() in ("1", "true", "yes"):
            raise
        print(f"useml: {error}", file=sys.stderr)
        return 2


def _main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from .. import hub, paths

    if args.command == "init":
        from .._setup import init

        init(args.project, root=args.root, store=args.store, yes=args.yes, machine=not args.no_machine,
             project_setup=not args.no_project)
        return 0
    if args.command == "docs":
        return _docs(args)
    if args.command == "skill":
        return _skill(args)
    if args.command == "check":
        from .._setup import LEVELS, checks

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
    if args.command == "daemon":
        from ._daemon import _daemon

        return _daemon(args)
    if args.command == "monitor":
        return _monitor(args)
    if args.command == "project":
        return _project(args)
    if args.command == "info":
        return _info(args)
    if args.command == "mcp":
        from ..mcp import serve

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
