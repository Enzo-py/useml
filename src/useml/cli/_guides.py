"""`useml docs | skill`: the guides shipped with useml."""
from __future__ import annotations

import sys


def docs_folder():
    from pathlib import Path

    return Path(__file__).resolve().parent.parent / "docs"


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
    from .. import _skill as skill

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
