"""useml.projects — a project, its components, and a record of every run.

A PROJECT is declared once, in the repository, so it is the same on every computer that
clones it:

    # useml.toml (or [tool.useml.project] in pyproject.toml)
    [project]
    name = "robust-vision"
    description = "Image classifiers that survive corrupted inputs."
    focus = "wide"                         # the method being worked on now
    datasets = ["cifar10", "cifar10-c"]    # the datasets of the project (more are found in runs)

    [project.methods.baseline]
    description = "ResNet-50, standard training."
    status = "reference"                   # free text: idea, active, reference, dropped…

    [project.methods.wide]
    description = "Wider blocks, same budget."
    experiences = ["vision/wide*"]         # which experiences try it (globs)

An experience belongs to a method by `exp.experience(name, method="wide")`, else by the
`experiences` globs of a method, else to none ("unassigned").

A RUN is one execution of an experience with one declaration (its fingerprint). When it
ends, `record(experience)` describes it:

    factors   what varies from one run to another: the steps' plain arguments
              (`train.epochs: 10`), the config each step reads and its overrides
              (`train.model: resnet50`, `train.model.width: 2`), the datasets, the tags
    results   every number of the steps' JSON outputs (`evaluate.accuracy: 0.91`), and the
              last / best value of every curve (`train.loss.last`)
    version   a hash of the steps' code (two runs with the same version ran the same code;
              their differences are only their factors) and the git commit

A record never holds code: only names (`module:function`), numbers, configs (YAML), and
masked texts. `useml project show` / `useml project export` read them on this machine;
the monitor keeps them in a private dataset, for every machine (see `useml docs projects`).
"""
from __future__ import annotations

from ..errors import ProjectError  # noqa: F401 - raised here, defined there
from ._common import (  # noqa: F401 - the package's names, as before the split
    FORMAT, PHASES, PHASE_KEYS, _CHECK_ORDER, CARD_FIELDS, CARD_USES)
from ._protocols import (  # noqa: F401 - the package's names, as before the split
    Protocol, protocol, _literal, SCORE_NAMES, IGNORED, compile_score, score_id, match_score, match_fields, by_model, set_scores, set_card, remove_card, set_not_benchmarks, set_protocol, remove_protocol)
from ._declaration import (  # noqa: F401 - the package's names, as before the split
    DATA_OUTPUTS, phase_of, PLUMBING_KEY, PLUMBING_VALUE, MEASURE, COUNT, MAX_CURVE_POINTS, MAX_FACTOR_TEXT, MAX_REPORT_BYTES, HIGHER_IS_BETTER, LOWER_IS_BETTER, declared, method_of, NAME, project_file, _check_name, _require)
from ._results import (  # noqa: F401 - the package's names, as before the split
    _scalar, _flatten, is_plumbing, main_result, factors, MAX_RESULTS, _numbers, numbers_of, results, curves, _code_version, _git)
from ._code import (  # noqa: F401 - the package's names, as before the split
    _python, declaration_code, _architecture, _blocks, block_factors, step_wiring)
from ._record import (  # noqa: F401 - the package's names, as before the split
    ENDED, run_id, record, runs)
from ._edit import (  # noqa: F401 - the package's names, as before the split
    set_field, add_method, set_method, remove_method, set_phase, set_datasets)
from ._propose import (  # noqa: F401 - the package's names, as before the split
    propose, proposal_text, init)
from ._export import (  # noqa: F401 - the package's names, as before the split
    summary, to_markdown)
from . import _paper as paper  # noqa: F401 - paper tables: projects.paper.table(...)

__all__ = ["Protocol", "protocol", "set_protocol", "remove_protocol", "PHASES", "PHASE_KEYS", "phase_of", "set_phase", "is_plumbing", "main_result", "project_file", "set_field", "add_method", "set_method", "remove_method",
           "set_datasets", "propose", "proposal_text", "init", "ProjectError",
           "declared", "method_of", "factors", "results", "curves", "record", "runs",
           "run_id", "summary", "to_markdown", "ENDED", "LOWER_IS_BETTER", "paper"]
