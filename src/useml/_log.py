"""What useml says, and how it reads back its own files.

Every message goes through the `useml` logger (`logging.getLogger("useml")` and its
children: `useml.exp`, `useml.monitor`…), never through `print`, except the CLI's own
output. Warnings show on stderr even without logging configured (Python's last-resort
handler); `USEML_DEBUG=1` also shows the debug lines, which say why an optional step
(a hint, a preview, a guess) was left out.

`read_json` is how useml reads the JSON files it wrote (state.json, done.json,
index.json…): a missing file is normal and gives the default silently; a file that
exists but cannot be read gives the default AND a warning naming the file, once per
version of the file (the monitor reads them every second).
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger("useml")

_warned: set = set()


def logger(name: str) -> logging.Logger:
    return logging.getLogger(f"useml.{name}")


def warn_once(key, message: str, *args, logger_: logging.Logger = log) -> None:
    """A warning said once per `key` in this process."""
    if key in _warned:
        return
    _warned.add(key)
    logger_.warning(message, *args)


def read_json(path, default=None, *, meaning: str = "", logger_: logging.Logger = log):
    """The JSON content of `path`; `default` when it is missing (silently) or unreadable
    (with a warning that names the file and what useml does instead: `meaning`)."""
    path = Path(path)
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default
    except (OSError, ValueError) as error:
        try:
            version = path.stat().st_mtime_ns
        except OSError:
            version = None
        warn_once((str(path), version), "%s is unreadable (%s)%s", path,
                  f"{type(error).__name__}: {error}"[:200], f": {meaning}" if meaning else "",
                  logger_=logger_)
        return default


def debug_from_environment() -> None:
    """`USEML_DEBUG=1`: the debug lines of useml on stderr."""
    if os.environ.get("USEML_DEBUG", "").strip() not in ("1", "true", "yes"):
        return
    if not any(getattr(h, "_useml_debug", False) for h in log.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("useml %(levelname)s %(name)s: %(message)s"))
        handler._useml_debug = True
        log.addHandler(handler)
    log.setLevel(logging.DEBUG)
