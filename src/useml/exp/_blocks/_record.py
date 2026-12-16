"""Recording a step: examples, the recording context, outputs."""
from __future__ import annotations

from pathlib import Path

from ._common import _example_hash, _is_graph, _local, _state, log
from ._declare import _info_of
from ._files import write
from ._recording import _Recording


def example(input=None, output=None, truth=None) -> None:
    """Show this input and output at the ends of the step's figure, instead of the ones the
    blocks kept: what the blocks' arguments do not hold, like the truth next to the
    prediction.

        useml.example(input={"picture": picture},
                      output={"predicted": predicted_graph},
                      truth={"true graph": true_graph})

    `truth` is what the task asks for (the ground truth): drawn under the outputs, outside
    the model, so that the figure says what the model must give.

    Each side is a dict of fields, shown as previews (see `block`). Only the first call of a
    step counts; outside a step of an experience, nothing is kept. The previews leave the
    machine only with the share group "examples"."""
    state = _state()
    if state is None or state.step_example is not None:
        return
    from ...datasets._preview import preview

    found = {}
    try:
        for side, record in (("input", input), ("output", output), ("truth", truth)):
            if record is None:
                continue
            record = record if isinstance(record, dict) and not _is_graph(record) else {side: record}
            seen = preview(record)
            if seen["fields"]:
                digest = _example_hash(seen)
                state.examples[digest] = seen
                found[side] = digest
    except Exception as error:                                              # noqa: BLE001 - never fail a step
        log.debug("example: %s: %s", type(error).__name__, error)
        return
    state.step_example = found


class recording:
    """`with recording(step_dir):` — record the blocks of one step, write `blocks.json`."""

    def __init__(self, folder: Path | None):
        self.folder = folder
        self.state: _Recording | None = None

    def __enter__(self):
        self.state = _Recording()
        _local.recording = self.state
        try:
            from .._figure import watch

            watch(self.state)                 # the PyTorch operations between blocks
        except Exception as error:                                          # noqa: BLE001
            log.debug("__enter__: %s: %s", type(error).__name__, error)
        return self.state

    def __exit__(self, *exc):
        if self.state is not None:
            from .._figure import unwatch

            unwatch(self.state)
        _local.recording = None
        if self.folder is not None and self.state is not None:
            try:
                write(self.state.result(), Path(self.folder))
            except Exception as error:                                      # noqa: BLE001 - never fail a step
                log.warning("the blocks of this step could not be written (blocks.json): %s: %s",
                            type(error).__name__, error)
        return False


def note_output(value) -> None:
    """The blocks a step returns (built there, maybe never called) are blocks of the step."""
    state = _state()
    if state is None:
        return
    seen = 0
    stack = [value]
    while stack and seen < 200:
        item = stack.pop()
        seen += 1
        if _info_of(item) is not None:
            state.node(item)
            item_vars = getattr(item, "__dict__", {})
            stack.extend(v for k, v in list(item_vars.items())[:40] if not k.startswith("_"))
        elif isinstance(item, dict):
            stack.extend(list(item.values())[:40])
        elif isinstance(item, (list, tuple)):
            stack.extend(list(item)[:40])
        elif hasattr(item, "__dict__") and not isinstance(item, type) and seen < 20:
            stack.extend(v for k, v in list(vars(item).items())[:40] if not k.startswith("_"))
