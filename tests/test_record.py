"""Runs that did not come from a declared experience (exp.record, exp.adopt, import), the
config catalogue, and configs that read an experience's output (`exp:`, `calls:`)."""
from __future__ import annotations

import json
import textwrap

import pytest

from useml import config, exp, projects
from useml.config import ConfigError, Library
from useml.errors import ExperienceError, NotFoundError, UsageError


@pytest.fixture
def exps(tmp_path, monkeypatch):
    folder = tmp_path / "exps"
    monkeypatch.setenv("USEML_EXP_ROOT", str(folder))
    monkeypatch.chdir(tmp_path)
    return folder


def legacy(exps, name="reb-edges-v7", **spec):
    folder = exps / name
    folder.mkdir(parents=True)
    (folder / "experience.json").write_text(json.dumps(
        {"name": name, "created": "2026-03-02T10:00:00", "git": {"commit": "abc123def4567"},
         "note": "edges v7", **spec}))
    (folder / "eval_results.json").write_text(json.dumps({"auc": 0.87, "split": {"val": 0.85}}))
    (folder / "weights.json").write_text(json.dumps({"scale": 3.0}))
    return folder


# ── exp.record ───────────────────────────────────────────────────────────────

def test_record_writes_a_finished_run(exps):
    e = exp.record("survey/table1", step="vit", factors={"res": 384},
                   results={"auc": 0.83}, note="table 1")
    assert e.status == "done" and e.results() == {"vit": {"auc": 0.83}}
    exp.record("survey/table1", step="resnet", factors={"res": 256}, results={"auc": 0.79})
    e = exp.open("survey/table1")
    assert [s["name"] for s in e.steps()] == ["vit", "resnet"]
    assert exp.get("survey/table1/resnet") == {"auc": 0.79}
    record = projects.record(e, {"name": "survey"})
    assert record["origin"] == "recorded" and record["status"] == "done"
    assert record["factors"] == {"vit.res": 384, "resnet.res": 256}
    assert record["results"] == {"vit.auc": 0.83, "resnet.auc": 0.79}
    assert record["note"] == "table 1"


def test_record_again_replaces_the_step_and_keeps_the_former(exps):
    exp.record("nb/a", results={"x": 1})
    exp.record("nb/a", results={"x": 2})
    assert exp.get("nb/a/record") == {"x": 2}
    assert any(p.name.startswith("record.stale-") for p in (exps / "nb/a/steps").iterdir())


def test_record_fingerprints_its_source(exps, tmp_path):
    notebook = tmp_path / "analysis.ipynb"
    notebook.write_text(json.dumps({"cells": [
        {"cell_type": "code", "source": ["x = 1\n"], "outputs": [], "execution_count": 3},
        {"cell_type": "markdown", "source": "notes"}]}))
    e = exp.record("nb/b", results={"x": 1}, source=notebook)
    first = e.spec["source"]
    assert first["kind"] == "notebook" and first["path"].endswith("analysis.ipynb")
    # outputs and counters do not change the fingerprint; the code does
    data = json.loads(notebook.read_text())
    data["cells"][0]["execution_count"] = 9
    notebook.write_text(json.dumps(data))
    assert exp.record("nb/b", results={"x": 1}, source=notebook).spec["source"]["sha"] == first["sha"]
    data["cells"][0]["source"] = ["x = 2\n"]
    notebook.write_text(json.dumps(data))
    assert exp.record("nb/b", results={"x": 1}, source=notebook).spec["source"]["sha"] != first["sha"]


def test_record_saves_figures(exps, tmp_path):
    image = tmp_path / "roc.svg"
    image.write_text("<svg/>")
    e = exp.record("nb/c", results={"auc": 0.5}, figures={"roc": image})
    value = exp.get("nb/c/record")
    assert value["auc"] == 0.5 and value["figures"]["roc"].read_text() == "<svg/>"
    assert e.path("record").joinpath("figure-roc.svg").exists()


def test_record_refuses_what_it_cannot_keep(exps):
    with pytest.raises(UsageError):
        exp.record("nb/d", results={"model": object()})
    with pytest.raises(UsageError):
        exp.record("nb/d", results={}, step="bad name")


def test_record_never_touches_a_declared_experience(exps):
    folder = exps / "declared"
    folder.mkdir(parents=True)
    (folder / "experience.json").write_text(json.dumps(
        {"format": "useml-exp/1", "name": "declared", "steps": []}))
    with pytest.raises(ExperienceError):
        exp.record("declared", results={"x": 1})


# ── exp.adopt ────────────────────────────────────────────────────────────────

def test_adopt_reads_a_former_folder_without_changing_it(exps):
    folder = legacy(exps)
    before = sorted((p.name, p.stat().st_mtime) for p in folder.iterdir())
    e = exp.adopt("reb-edges-v7", outputs={"weights": "weights.json", "folder": "."})
    assert e.name == "legacy/reb-edges-v7" and e.status == "done"
    assert exp.get("legacy/reb-edges-v7/weights") == {"scale": 3.0}
    assert exp.get("legacy/reb-edges-v7/folder") == folder.resolve()
    assert exp.get("legacy/reb-edges-v7/results") == {"eval_results": {"auc": 0.87, "split": {"val": 0.85}}}
    assert sorted((p.name, p.stat().st_mtime) for p in folder.iterdir()) == before
    record = projects.record(e, {"name": "survey"})
    assert record["origin"] == "adopted" and record["git"]["commit"] == "abc123def4"
    assert record["imported"]["name"] == "reb-edges-v7"
    assert record["results"]["results.eval_results.auc"] == 0.87
    assert record["ended"] == record["imported"]["date"]          # its own date, not today


def test_adopt_with_a_loader(exps):
    legacy(exps)
    exp.adopt("reb-edges-v7", outputs={"w": "weights.json"}, loader="json:loads", name="x/y")
    with pytest.raises(TypeError):         # json.loads receives the Path: the loader is called
        exp.get("x/y/w")


def test_adopted_output_that_moved_says_so(exps):
    folder = legacy(exps)
    exp.adopt(folder, outputs={"weights": "weights.json"})
    (folder / "weights.json").unlink()
    with pytest.raises(NotFoundError, match="gone"):
        exp.get("legacy/reb-edges-v7/weights")


def test_adopt_refuses_a_missing_output(exps):
    legacy(exps)
    with pytest.raises(NotFoundError):
        exp.adopt("reb-edges-v7", outputs={"model": "best.pt"})


def test_import_legacy_adopts_each_former_experience_once(exps):
    legacy(exps, "a")
    legacy(exps, "group/b")
    exp.record("mine", results={"x": 1})                     # a useml run: not former
    assert exp.import_legacy(dry_run=True) == ["legacy/a", "legacy/group/b"]
    assert [e.name for e in exp.import_legacy()] == ["legacy/a", "legacy/group/b"]
    assert exp.import_legacy() == []                         # already adopted
    assert len(exp.import_legacy(again=True)) == 2
    names = {e.name for e in exp.ls()}
    assert {"legacy/a", "legacy/group/b", "mine"} <= names


def test_import_store_space(exps, tmp_path):
    from useml import store as stores

    store = stores.open(tmp_path / "store")
    store.declare("results/scores", cost="cheap")
    store.put("results/scores", ["vit", "coco"], {"auc": 0.9}, version="v1")
    store.put("results/scores", ["resnet", "coco"], {"auc": 0.8}, version="v1")
    e = exp.import_store("results/scores", store=store)
    assert e.name == "imported/results/scores"
    assert exp.get(f"{e.name}/results") == {"vit/coco": {"auc": 0.9}, "resnet/coco": {"auc": 0.8}}
    record = projects.record(e, {"name": "survey"})
    assert record["origin"] == "imported" and record["imported"]["commit"] == "v1"


# ── configs: exp:, calls:, the catalogue ────────────────────────────────────

class Edge:
    def __init__(self, scale: float = 1.0):
        self.scale = scale


class Pipeline:
    def __init__(self, width: int = 4, encoder=None):
        self.width, self.encoder, self.edge = width, encoder, None
        self.calls = []

    def use_edge_model(self, edge):
        self.edge = edge
        self.calls.append("edge")

    def freeze(self, *, layers: int = 0):
        self.calls.append(f"freeze{layers}")


def library(tmp_path, files: dict) -> Library:
    for path, text in files.items():
        target = tmp_path / "configs" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(textwrap.dedent(text))
    lib = Library(tmp_path / "configs", default_kind="models")
    for cls in (Edge, Pipeline):
        lib.register(cls)
    return lib


def test_a_config_reads_an_experience_output_and_calls_methods(exps, tmp_path):
    legacy(exps)
    exp.adopt("reb-edges-v7", outputs={"weights": "weights.json"})
    lib = library(tmp_path, {"models/full.yaml": """
        meta: {display_name: Full, role: ours, paper: "https://arxiv.org/abs/1"}
        type: Pipeline
        width: 8
        encoder: {exp: "legacy/reb-edges-v7/weights"}
        calls:
          use_edge_model: {type: Edge, scale: 2.0}
          freeze: {layers: 3}
        """})
    built = lib.load("full")
    assert built.encoder == {"scale": 3.0} and built.edge.scale == 2.0
    assert built.calls == ["edge", "freeze3"] and built.width == 8
    assert lib.load_raw("full").meta["role"] == "ours"


def test_calls_name_a_missing_method(tmp_path):
    lib = library(tmp_path, {"models/bad.yaml": """
        type: Pipeline
        calls: {use_edge_modle: null}
        """})
    with pytest.raises(ConfigError, match="use_edge_model"):
        lib.load("bad")


def test_exp_reference_that_does_not_exist(exps, tmp_path):
    lib = library(tmp_path, {"models/m.yaml": """
        type: Pipeline
        encoder: {exp: "nowhere/step"}
        """})
    with pytest.raises(ConfigError, match="nowhere"):
        lib.load("m")


def test_catalogue_lists_every_config_without_building(tmp_path):
    from useml.config._catalogue import catalogue, format_table

    lib = library(tmp_path, {
        "models/base.yaml": "type: Edge\nscale: 2.0\n",
        "models/full.yaml": """
            meta: {display_name: Full, role: ours}
            type: Pipeline
            encoder: {ref: base}
            calls: {use_edge_model: {exp: "legacy/x/model"}}
            """,
        "models/broken.yaml": "scale: 1\n",
        "scorers/acc.yaml": "type: Unknown\nmodel: {ref: full}\n"})
    entries = {e["name"]: e for e in catalogue(lib)}
    assert set(entries) == {"base", "full", "broken", "acc"}
    full = entries["full"]
    assert full["refs"] == ["base"] and full["experiences"] == ["legacy/x/model"]
    assert full["calls"] == ["use_edge_model"] and full["meta"]["role"] == "ours"
    assert full["tree"]["args"]["encoder"] == {"ref": "base"}
    assert entries["base"]["used_by"] == ["full"] and entries["full"]["used_by"] == ["acc"]
    assert entries["base"]["tree"]["settings"] == {"scale": 2.0}
    assert "type" in entries["broken"]["error"]
    assert entries["acc"]["type"] == "Unknown"            # never resolved: nothing imported
    table = format_table(list(entries.values()))
    assert "models (3)" in table and "reads ref:base" in table


def test_catalogue_of_the_project_reaches_the_dashboard(tmp_path):
    from useml.monitor._snapshot import _public

    (tmp_path / "configs" / "models").mkdir(parents=True)
    (tmp_path / "configs" / "models" / "m.yaml").write_text("type: Edge\n")
    out = _public({"name": "p", "folder": str(tmp_path)})
    assert [m["name"] for m in out["models"]] == ["m"] and "file" not in out["models"][0]


def test_cli_catalogue_and_import(exps, tmp_path, monkeypatch, capsys):
    from useml.cli import main

    legacy(exps, "old")
    (tmp_path / "configs" / "models").mkdir(parents=True)
    (tmp_path / "configs" / "models" / "m.yaml").write_text("type: Edge\n")
    monkeypatch.setattr(config, "_DEFAULT", None)
    assert main(["config", "catalogue"]) == 0
    assert "m" in capsys.readouterr().out
    assert main(["exp", "import", "--dry-run"]) == 0
    assert "would adopt legacy/old" in capsys.readouterr().out
    assert main(["exp", "adopt", str(exps / "old"), "--name", "kept/old",
                 "--output", "w=weights.json"]) == 0
    assert "adopted as kept/old" in capsys.readouterr().out
    assert exp.get("kept/old/w") == {"scale": 3.0}


def test_bundle_carries_an_adopted_output(exps, tmp_path):
    folder = legacy(exps)
    exp.adopt(folder, outputs={"weights": "weights.json"})
    out = exp.bundle("legacy/reb-edges-v7", tmp_path / "bundle")
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["code"] is None and any("adopted" in w for w in manifest["warnings"])
    copy = out / "experiences/legacy/reb-edges-v7/steps/weights/adopted/weights.json"
    assert json.loads(copy.read_text()) == {"scale": 3.0}
    (folder / "weights.json").unlink()                 # the bundle no longer needs it
    from useml.exp._experience import Experience

    bundled = Experience(out / "experiences/legacy/reb-edges-v7", "legacy/reb-edges-v7")
    assert bundled.get("weights") == {"scale": 3.0}
    assert exp.verify(out) == []


def test_bundle_of_a_recorded_run(exps, tmp_path):
    exp.record("nb/e", results={"auc": 0.5})
    out = exp.bundle("nb/e", tmp_path / "b2")
    assert (out / "experiences/nb/e/steps/record/output.json").exists()
