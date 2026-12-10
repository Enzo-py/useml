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
    useml daemon add | ls | start | stop | status | install   one useml per machine, in the background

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

from ._caches import (  # noqa: F401 - the package's names, as before the split
    human, _date, _ls, _scan, _store, _data)
from ._guides import (  # noqa: F401 - the package's names, as before the split
    docs_folder, _docs, _skill)
from ._projects import (  # noqa: F401 - the package's names, as before the split
    _datasets, _settings, _edit_project, _info, _project)
from ._monitoring import (  # noqa: F401 - the package's names, as before the split
    _monitor)
from ._experiences import (  # noqa: F401 - the package's names, as before the split
    _config, _exp)
from ._parser import (  # noqa: F401 - the package's names, as before the split
    build_parser)
from ._main import (  # noqa: F401 - the package's names, as before the split
    main, _main)
