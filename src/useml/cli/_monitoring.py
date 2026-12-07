"""`useml monitor ...`: the dashboard and this machine's agent."""
from __future__ import annotations

import json


def _monitor(args) -> int:
    from .. import monitor

    command = args.monitor_command
    if command == "snapshot":
        print(json.dumps(monitor.snapshot(full=not args.light), indent=1, default=str))
        return 0
    if command == "serve":
        monitor.serve(port=args.port)
        return 0
    if command == "view":
        from ..monitor._view import view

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
        from .. import _settings
        from ..monitor._share import DEFAULT_SHARE, settings as share_settings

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
