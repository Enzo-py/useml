"""useml.figure: the operations between blocks, written in the code or seen in PyTorch."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))

import figure_steps as steps  # noqa: E402
from test_projects import project  # noqa: E402,F401
from useml import exp  # noqa: E402
from useml.exp._blocks import read  # noqa: E402


def flow_of(name):
    found = read(exp.open(name).path("go"))
    return found, {(f["from"], f["to"], f["label"]) for f in found["flow"]}


def test_written_operations_are_drawn_between_the_blocks(project):  # noqa: F811
    with exp.experience("ops/written", detach=False) as e:
        e.step(steps.written, name="go")
    found, arrows = flow_of("ops/written")
    ops = {n: b for n, b in found["blocks"].items() if b.get("op")}
    assert {b["op"] for b in ops.values()} == {"regions", "concat", "split", "pool"}
    regions = next(b for b in ops.values() if b["op"] == "regions")
    assert regions["params"]["boxes"] == {"left": [0, 0, 3, 4], "right": [3, 0, 6, 4]}
    assert regions["params"]["size"] == [6, 4]
    assert regions.get("example", {}).get("input") in found.get("examples", {})
    split = next(n for n, b in ops.items() if b["op"] == "split")
    assert ops[split]["params"]["sizes"] == [8, 8]
    assert (split, "pose head", "pose") in arrows and (split, "shape head", "shape") in arrows
    assert any(a[0] == "regions" and a[1] == "encoder" and a[2] == "left" for a in arrows)
    assert ("encoder", "concat", "out") in arrows or any(a[0] == "encoder" and a[1] == "concat" for a in arrows)
    # drawn, never versioned: no code, no settings
    assert all(b["code"] is None and not b["settings"] for b in ops.values())


def test_pytorch_operations_between_blocks_are_seen(project):  # noqa: F811
    pytest.importorskip("torch")
    with exp.experience("ops/seen", detach=False) as e:
        e.step(steps.seen, name="go")
    found, arrows = flow_of("ops/seen")
    ops = {n: b for n, b in found["blocks"].items() if b.get("op")}
    kinds = sorted(b["op"] for b in ops.values())
    assert kinds == ["add", "slice", "slice"], kinds        # not the mean inside the encoder, not the loss
    slices = {b["params"]["index"]: n for n, b in ops.items() if b["op"] == "slice"}
    assert set(slices) == {"[:, :4]", "[:, 4:]"}
    assert all(ops[n]["inside"] == "model" for n in ops)
    assert ("encoder", slices["[:, :4]"]) in {(a, b) for a, b, _ in arrows}
    assert (slices["[:, :4]"], "head A") in {(a, b) for a, b, _ in arrows}   # through .float(): see-through
    assert (slices["[:, 4:]"], "head B") in {(a, b) for a, b, _ in arrows}
    add = next(n for n, b in ops.items() if b["op"] == "add")
    assert {("head A", add), ("head B", add)} <= {(a, b) for a, b, _ in arrows}
    assert any(a == add and b.startswith("output:") for a, b, _ in arrows)


def test_the_watch_stops_with_the_tracing(project, monkeypatch):  # noqa: F811
    torch = pytest.importorskip("torch")
    import useml.exp._blocks as blocks

    monkeypatch.setattr(blocks, "TRACED_CALLS", 2)
    with exp.experience("ops/stops", detach=False) as e:
        e.step(steps.seen, name="go")
    assert torch.overrides._get_current_function_mode() is None


def test_the_watch_can_be_turned_off(project, monkeypatch):  # noqa: F811
    pytest.importorskip("torch")
    monkeypatch.setenv("USEML_FIGURE_WATCH", "0")
    with exp.experience("ops/off", detach=False) as e:
        e.step(steps.seen, name="go")
    found, _ = flow_of("ops/off")
    assert not any(b.get("op") for b in found["blocks"].values())


def test_operations_are_named_and_counted_among_the_kept_ones(project):  # noqa: F811
    """A pool inside a leaf block is dropped; the one kept is "mean pool", not "mean pool
    #2"; the arrow out of it says "pooled"; the text views say what it does."""
    pytest.importorskip("torch")
    from useml.info import op_text

    with exp.experience("ops/named", detach=False) as e:
        e.step(steps.pooled, name="go")
    found, arrows = flow_of("ops/named")
    ops = {n: b for n, b in found["blocks"].items() if b.get("op")}
    assert sorted(ops) == ["mean pool", "slice"], list(ops)
    assert ("mean pool", "slice", "pooled") in arrows and ("slice", "head A", "a") in arrows
    assert op_text(ops["mean pool"]) == "mean over dim 1"


def test_regions_in_fractions_and_values_unchanged():
    """Outside a step: the functions only compute, and return what the plain code returns."""
    import numpy as np

    import useml

    image = np.zeros((40, 100, 3), dtype=np.uint8)
    a, b = useml.figure.regions(image, A=(0.25, 0, 0.75, 0.4), B=(0, 0.6, 1, 1))
    assert a.shape == (16, 50, 3) and b.shape == (16, 100, 3)
    z = np.arange(12.0).reshape(2, 6)
    left, right = useml.figure.split(z, [2, 4])
    assert left.shape == (2, 2) and right.shape == (2, 4)
    assert (useml.figure.pool(z, "max", dim=1) == z.max(1)).all()
    assert useml.figure.concat([left, right]).tolist() == z.tolist()
    assert useml.figure.op("double", z, z * 2).tolist() == (z * 2).tolist()


def test_a_stage_returning_a_tuple_links_each_output_to_its_maker(project):  # noqa: F811
    pytest.importorskip("torch")
    with exp.experience("ops/stages", detach=False) as e:
        e.step(steps.stages, name="go")
    found, arrows = flow_of("ops/stages")
    inside = {(a, b, label) for a, b, label in arrows if b.startswith("output:")}
    slice_ = next(n for n, b in found["blocks"].items() if b.get("op") == "slice")
    # every output of the stage is drawn, from what made it inside
    assert ("scorer", "output:scores", "scores") in inside
    assert (slice_, "output:kept", "kept") in inside
    assert {("projector", "output:embedding", "embedding"), ("projector", "output:size", "size")} <= inside
    assert not any(a == "projector" and b == "output:out" for a, b, _ in arrows)
    assert found["blocks"][slice_]["params"] == {"index": "[…, :-1]", "shape": [3, 5]}


def test_a_tensor_named_and_the_truth_of_the_step(project):  # noqa: F811
    pytest.importorskip("torch")
    with exp.experience("ops/tensor", detach=False) as e:
        e.step(steps.stages, name="go")
    found, arrows = flow_of("ops/tensor")
    z = found["blocks"]["Z"]
    assert z["op"] == "tensor" and z["params"] == {"shape": [3, 4]} and z["code"] is None
    assert ("reader", "Z", "Z") in arrows and ("Z", "stage", "Z") in arrows
    assert set(found["example"]) == {"input", "output", "truth"}
    assert found["example"]["truth"] in found["examples"]


def test_tensor_returns_the_value_itself():
    torch = pytest.importorskip("torch")
    import useml

    x = torch.randn(2, 3)
    assert useml.figure.tensor(x, "Z") is x            # outside a step: nothing kept, x itself
