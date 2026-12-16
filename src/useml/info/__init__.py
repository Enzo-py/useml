"""useml.info — runs, projects and machines, in few words: for you, and for an AI assistant.

    useml info                          the overview: machines, what runs, what failed, projects
    useml info project robust-vision    methods, running runs, the runs table, correlations
    useml info project robust-vision -m wide
    useml info run wide/w4-mix          one run: factors, results, curves, error (an id works)
    useml info exp gpu-a:wide/w4-mix    an experience as its machine reports it now, + its log
    useml info machine gpu-a            resources and the health checks of useml there
    useml mcp                           the same, as tools of an MCP server (AI assistants)

WHERE FROM: the private dashboard (`[monitor] space` or `url`, read with this machine's
Hugging Face token, as the agent does), so every machine and the kept history are seen
from anywhere. Without a dashboard, or with `--local`: this machine only.

READ ONLY. Nothing here starts, stops or changes anything.

WRITTEN TO BE SHORT: numbers to 4 digits, relative times, only the factors that differ
between runs (the others once), curves as first → last (best @x), long lists cut with
"+N more" and the command that shows the rest. `--json` gives the data unformatted.
"""
from __future__ import annotations

from ..errors import InfoError  # noqa: F401 - raised here, defined there
from ._sources import (  # noqa: F401 - the package's names, as before the split
    Remote, Local, source)
from ._format import (  # noqa: F401 - the package's names, as before the split
    log, LOWER_IS_BETTER, ENDED, SILENT_AFTER, num, ago, size, lower_is_better, value, curve_summary, _name, _status, _progress, _ends, _last_values, _error_line, _older)
from ._overview import (  # noqa: F401 - the package's names, as before the split
    overview, _runs_of, _main_result, trusted, _results, _factors, _association, _distinct, _best, diff, evolution)
from ._benchmarks import (  # noqa: F401 - the package's names, as before the split
    GENERIC, bench_of, with_scores, score_check, scores, split_bench, not_benchmark, card_of, card_lines, datasets, benchmarks, _bench_main, _model, _leaderboard, bench, _bench_tasks)
from ._blocks import (  # noqa: F401 - the package's names, as before the split
    _params, _arch_index, architecture, _shown_type, op_text, flow, _mixes, _short, _blocks_in, code)
from ._project import (  # noqa: F401 - the package's names, as before the split
    schema, protocol_table, family, pipeline, project)
from ._runs import (  # noqa: F401 - the package's names, as before the split
    _find_run, run, _split_ref, experience, machine)

__all__ = ["source", "Remote", "Local", "overview", "project", "run", "experience", "machine",
           "curve_summary", "InfoError"]
