"""useml 3 projects and runs: N models scored by one step ({model}), where a value read
from the store comes from, and tables drawn as images that keep their numbers."""
from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

import pytest

TESTS = Path(__file__).parent
sys.path.insert(0, str(TESTS))

import exp_steps as steps  # noqa: E402
from useml import config, exp, projects  # noqa: E402
from useml.store import _provenance  # noqa: E402


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "pyproject.toml").write_text(textwrap.dedent("""
        [tool.useml.exp]
        root = "experiences"
    """))
    monkeypatch.chdir(folder)
    monkeypatch.setenv("PYTHONPATH", str(TESTS) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("USEML_NO_AUTO", "1")
    monkeypatch.setenv("USEML_NO_TMUX", "1")
    monkeypatch.setenv("USEML_STORE_ROOT", str(tmp_path / "store"))
    monkeypatch.delenv("USEML_EXP_ROOT", raising=False)
    monkeypatch.setattr(config, "_DEFAULT", None)
    return folder


# ── 5. one step, N models × M benchmarks ─────────────────────────────────────

def test_a_model_in_the_key_makes_a_row_per_model():
    compiled = [projects.compile_score("eval.{model}.{benchmark}.{metric}")]
    run = {"id": "abc", "experience": "edges/eval-all", "method": "vit-map", "tags": {"paper": "tab1"},
           "results": {"eval.vit.coco.auc": 0.91, "eval.resnet.coco.auc": 0.85,
                       "eval.resnet.vg.auc": 0.80, "train.loss.last": 0.2}}
    rows = projects.by_model([run, {"id": "x", "experience": "e", "results": {"a.b": 1}}],
                             compiled, {"resnet": {}, "vit-map": {}})
    assert [r["id"] for r in rows] == ["abc", "abc~resnet", "abc~vit", "x"]
    assert rows[0]["results"] == {"train.loss.last": 0.2} and rows[0]["models"] == ["resnet", "vit"]
    resnet = rows[1]
    assert resnet["method"] == "resnet" and resnet["of"] == "abc" and resnet["label"] == "resnet"
    assert resnet["results"] == {"eval.resnet.coco.auc": 0.85, "eval.resnet.vg.auc": 0.80}
    assert resnet["tags"] == {"paper": "tab1", "label": "resnet"}
    assert rows[2]["method"] == "vit-map"          # not a declared method: the run's
    assert projects.match_score(compiled, "eval.resnet.vg.auc", "") == ("vg", "auc")


def test_info_reads_each_model_as_a_row():
    from useml.info._benchmarks import scores, with_scores

    page = {"project": {"name": "p", "scores": ["eval.{model}.{benchmark}.{metric}"],
                        "methods": {"resnet": {}}},
            "runs": [{"id": "r1", "experience": "e", "method": "ours",
                      "results": {"eval.ours.coco.auc": 0.9, "eval.resnet.coco.auc": 0.8}}]}
    page = with_scores(page)
    by_id = {r["id"]: r for r in page["runs"]}
    assert scores(by_id["r1~resnet"]) == {("coco", "auc"): 0.8}
    assert scores(by_id["r1~ours"]) == {("coco", "auc"): 0.9}
    assert scores(by_id["r1"]) == {}


# ── 6. where a value read from the store comes from ──────────────────────────

def test_a_value_read_from_the_store_says_where_it_comes_from():
    with exp.experience("compute", detach=False) as e:
        e.step(steps.store_write, "k", 0.91, name="score")
    written = __import__("useml").store.open().space("demo/scores").meta("k")
    assert written["_by"]["experience"] == "compute" and written["_by"]["step"] == "score"
    with exp.experience("reuse", detach=False) as e:
        e.step(steps.store_read, "k", name="table")
    assert e.status == "done"
    done = json.loads((e.folder / "steps" / "table" / "done.json").read_text())
    [entry] = done["cached"]
    assert entry["space"] == "demo/scores" and entry["by"]["experience"] == "compute"
    assert entry["by"]["step"] == "score" and entry["created"] > 0
    step = next(s for s in e.steps() if s["name"] == "table")
    assert step["cached"] == done["cached"]
    record = projects.record(e, {"name": "p"})
    assert next(s for s in record["steps"] if s["name"] == "table")["cached"] == done["cached"]
    assert not _provenance.active()                 # nothing noted outside a step


def test_a_step_reading_its_own_writes_notes_nothing():
    _provenance.begin("x", "s")
    store = __import__("useml").store.open()
    space = store.declare("demo/own", cost="cheap")
    space.put("k", 1)
    assert space.get("k") == 1
    assert _provenance.end() == []
    space.get("k")                                   # outside a step: not noted, no error
    assert _provenance.end() == []


# ── 12. tables drawn as images keep their numbers ────────────────────────────

def test_a_figure_with_a_table_keeps_its_numbers():
    pytest.importorskip("matplotlib")
    with exp.experience("figs", detach=False) as e:
        e.step(steps.table_figure, name="table1")
    folder = e.folder / "steps" / "table1"
    assert (folder / "output.png").exists()
    kept = json.loads((folder / "output.table.json").read_text())
    assert kept == {"table-0": {"ours": {"mAP": 0.712, "F1": 0.684}, "resnet": {"mAP": 0.641, "F1": 0.622}}}
    results = projects.record(e, {"name": "p"})["results"]
    assert results["table1.output.table-0.ours.mAP"] == 0.712


def test_a_dataframe_output_is_json_and_comes_back():
    pd = pytest.importorskip("pandas")
    with exp.experience("frames", detach=False) as e:
        e.step(steps.frame, name="table")
    back = exp.get("frames", "table")
    assert isinstance(back, pd.DataFrame) and back.loc["ours", "mAP"] == 0.71
    assert projects.record(e, {"name": "p"})["results"]["table.resnet.F1"] == 0.62


def test_record_keeps_the_numbers_written_beside_an_image(tmp_path):
    image = tmp_path / "tab1.svg"
    image.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")
    (tmp_path / "tab1.json").write_text(json.dumps({"ours": {"auc": 0.91}}))
    e = exp.record("survey/tab1", figures={"tab1": image}, results={"n": 3})
    assert (e.folder / "steps" / "record" / "figure-tab1.table.json").exists()
    assert projects.record(e, {"name": "p"})["results"]["record.figure-tab1.ours.auc"] == 0.91
