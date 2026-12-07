"""Projects: declared in the repository, runs recorded with their factors and results."""
from __future__ import annotations

import json
import time
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))

import exp_steps as steps  # noqa: E402
from useml import config, exp, projects  # noqa: E402

PROJECT = textwrap.dedent("""
    [tool.useml.exp]
    root = "experiences"

    [tool.useml.project]
    name = "robust-vision"
    description = "Classifiers that survive corrupted inputs."
    focus = "wide"
    datasets = ["cifar10"]

    [tool.useml.project.methods.baseline]
    description = "Standard training."
    status = "reference"
    experiences = ["vision/base*"]

    [tool.useml.project.methods.wide]
    description = "Wider blocks."
""")


@pytest.fixture
def project(tmp_path, monkeypatch):
    folder = tmp_path / "repo"
    folder.mkdir()
    (folder / "pyproject.toml").write_text(PROJECT)
    monkeypatch.chdir(folder)
    monkeypatch.setenv("USEML_NO_AUTO", "1")
    monkeypatch.setenv("USEML_NO_TMUX", "1")
    monkeypatch.setenv("USEML_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("USEML_CONFIG", str(tmp_path / "machine.toml"))
    monkeypatch.setenv("PYTHONPATH", str(TESTS) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setattr(config, "_DEFAULT", None)
    return folder


def run(name, n, **options):
    with exp.experience(name, detach=False, **options) as e:
        trained = e.step(steps.train_with_metrics, n, name="train")
        e.step(steps.summary, [1.0, float(n)], label="final", name="evaluate")
    return trained


def test_declaration(project):
    declared = projects.declared()
    assert declared["name"] == "robust-vision" and declared["focus"] == "wide"
    assert declared["methods"]["baseline"]["experiences"] == ["vision/base*"]
    assert declared["datasets"] == ["cifar10"]


def test_records_hold_factors_results_and_versions(project):
    run("vision/base-a", 4)
    run("vision/base-b", 8)
    run("vision/wide-1", 8, method="wide", tags={"variant": "x2"})
    records = {r["experience"]: r for r in projects.runs()}
    a, b, wide = records["vision/base-a"], records["vision/base-b"], records["vision/wide-1"]
    assert a["method"] == "baseline" and wide["method"] == "wide"           # glob / explicit
    assert a["factors"]["train.steps"] == 4 and b["factors"]["train.steps"] == 8   # named
    assert wide["factors"]["tag.variant"] == "x2"
    assert a["results"]["train.final_loss"] == 0.25
    assert a["results"]["train.loss.best"] == 0.25 and a["results"]["train.accuracy.best"] == 1.0
    assert a["version"] == b["version"]                    # same code, other factors
    assert a["id"] != b["id"] and a["status"] == "done"
    assert a["curves"]["train"][0]["step"] == 1
    assert "def " not in json.dumps(a)                     # never code
    assert "with exp.experience('vision/base-a', method='baseline') as e:" in a["declaration"]
    assert "train = e.step(train_with_metrics, steps=4, name='train')" in a["declaration"]
    assert "from exp_steps import summary, train_with_metrics" in a["declaration"]


def test_factors_of_configs_datasets_and_references():
    spec = {"steps": [
        {"name": "train", "args": [{"$dataset": {"name": "cifar10", "split": "train"}}],
         "kwargs": {"model": {"$config": {"name": "resnet", "kind": "models",
                                          "overrides": {"width": 2, "head.dropout": 0.1}}},
                    "epochs": 10, "milestones": [3, 6], "log": {"$path": "/x"}}},
        {"name": "evaluate", "args": [{"$step": "train"}], "kwargs": {}}]}
    assert projects.factors(spec) == {
        "train.arg0": "cifar10[train]", "train.model": "resnet", "train.model.width": 2,
        "train.model.head.dropout": 0.1, "train.epochs": 10, "train.milestones": "[3, 6]"}
    code = projects.declaration_code(spec | {"steps": [
        {**spec["steps"][0], "function": "pkg.train:fit"},
        {**spec["steps"][1], "function": "pkg.eval:score"}]}, "vision/b", "wide")
    assert "datasets.load('cifar10', split='train')" in code
    assert "config.load('resnet', 'models', overrides={'width': 2, 'head.dropout': 0.1})" in code
    assert "e.step(score, train, name='evaluate')" in code
    shadowed = projects.declaration_code({"steps": [
        {"name": "fit", "function": "pkg:fit", "args": [], "kwargs": {}},
        {"name": "score", "function": "pkg:score", "args": [{"$step": "fit"}], "kwargs": {}}]}, "x")
    assert "fit_out = e.step(fit, name='fit')" in shadowed            # never hides `fit`
    assert "e.step(score, fit_out, name='score')" in shadowed


def test_export_and_cli(project, capsys):
    from useml.cli import main

    run("vision/base-a", 4)
    run("vision/wide-1", 8, method="wide")
    assert main(["project", "show"]) == 0
    out = capsys.readouterr().out
    assert "working on: wide" in out and "baseline" in out
    assert main(["project", "export"]) == 0
    markdown = capsys.readouterr().out
    assert markdown.startswith("# robust-vision") and "Working on: **wide**" in markdown
    assert "train.steps" in markdown
    assert main(["project", "export", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["project"]["methods"]["wide"]["runs"] == 1 and len(data["runs"]) == 2


def test_agent_records_reach_the_history_once(project, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from useml import monitor
    from useml.monitor import _snapshot

    run("vision/base-a", 4)
    history = tmp_path / "history"
    monkeypatch.setenv("USEML_HISTORY_DIR", str(history))
    monkeypatch.setenv("USEML_MONITOR_TOKEN", "local-secret")
    monkeypatch.delenv("SPACE_ID", raising=False)
    import importlib.util
    spec = importlib.util.spec_from_file_location("history_app", monitor.space_folder() / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client = TestClient(module.app)
    agent = monitor.Agent(url="http://testserver", token="local-secret")
    sent = []

    def request(method, path, body=None, timeout=0):
        response = client.request(method, path, content=body,
                                  headers={"X-Useml-Token": "local-secret",
                                           "Content-Type": "application/json"})
        sent.append(json.loads(body) if body else None)
        return response.json()
    monkeypatch.setattr(agent, "_request", request)
    agent.push(full=True)
    assert len(sent[0]["records"]) == 1 and sent[0]["snapshot"]["projects"][0]["focus"] == "wide"
    assert sent[0]["snapshot"]["experiences"][0]["method"] == "baseline"
    kept = list(history.glob("projects/robust-vision/runs/*.json"))
    assert len(kept) == 1 and (history / "projects/robust-vision/project.json").exists()
    agent.push(full=False)
    assert "records" not in sent[1]                        # kept: never sent again
    assert len(_snapshot.pending_records(agent.config, agent.sent)) == 0
    client.get("/?token=local-secret")
    page = client.get("/api/project", params={"name": "robust-vision"}).json()
    assert page["runs"][0]["experience"] == "vision/base-a" and page["history"]["kept"]
    listing = client.get("/api/projects").json()["projects"][0]
    assert listing["runs"] == 1 and listing["methods"] == 2
    # a restarted dashboard reads them back
    module._records.clear(); module._projects.clear(); module._history["loaded"] = False
    assert client.get("/api/projects").json()["projects"][0]["runs"] == 1


def test_records_are_masked_and_need_the_group(project, tmp_path):
    from useml.monitor import _share, _snapshot

    run("vision/base-a", 4)
    config_ = _share.settings()
    records = _snapshot.pending_records(config_, set())
    assert records and str(project) not in json.dumps(records)
    assert _snapshot.pending_records({**config_, "share": ["status"]}, set()) == []


def test_proposed_alternative_runs_as_is(project):
    run("vision/base-a", 4)
    code = projects.record(exp.open("vision/base-a"))["declaration"]
    code = code.replace("'vision/base-a'", "'vision/base-c'").replace("steps=4", "steps=6")
    code = code.replace("method='baseline')", "method='baseline', detach=False)")
    exec(compile(code, "<alternative>", "exec"), {})
    record = projects.record(exp.open("vision/base-c"))
    assert record["status"] == "done" and record["factors"]["train.steps"] == 6


# ── managing the declaration from what exists ─────────────────────────────────

@pytest.fixture
def bare(tmp_path, monkeypatch):
    """A repository with experiences but no [project] yet (settings in pyproject.toml)."""
    folder = tmp_path / "repo"
    folder.mkdir()
    (folder / "pyproject.toml").write_text(
        '# keep me\n[project]\nname = "pkg"\n\n[tool.useml.exp]\nroot = "experiences"  # mine\n')
    monkeypatch.chdir(folder)
    monkeypatch.setenv("USEML_NO_AUTO", "1")
    monkeypatch.setenv("USEML_NO_TMUX", "1")
    monkeypatch.setenv("USEML_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("USEML_CONFIG", str(tmp_path / "machine.toml"))
    monkeypatch.setenv("PYTHONPATH", str(TESTS) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setattr(config, "_DEFAULT", None)
    return folder


def test_init_proposes_from_what_exists_then_writes_only_additions(bare):
    run("vision/a", 4)
    run("vision/b", 8)
    run("ideas/x", 2, method="probe")
    run("loose", 2)
    plan = projects.propose()
    assert plan["file"].endswith("pyproject.toml") and plan["prefix"] == "tool.useml."
    assert plan["name"] == "repo" and plan["focus"] == "probe"               # changed last
    assert plan["methods"]["vision"] == {"experiences": ["vision/*"], "count": 2}
    assert plan["methods"]["probe"] == {"experiences": [], "count": 1}       # declared in code
    assert plan["unassigned"] == ["loose"]
    assert "[tool.useml.project.methods.vision]" in projects.proposal_text(plan)
    projects.init()
    text = (bare / "pyproject.toml").read_text()
    assert text.startswith('# keep me\n[project]\nname = "pkg"') and 'root = "experiences"  # mine' in text
    declared = projects.declared()
    assert declared["name"] == "repo" and set(declared["methods"]) == {"vision", "probe"}
    assert projects.proposal_text(projects.propose()) == ""                   # nothing left


def test_editing_commands_keep_the_file(bare, capsys):
    from useml.cli import main

    run("vision/a", 4)
    assert main(["project", "init", "--yes"]) == 0
    assert main(["project", "describe", "Robust classifiers"]) == 0
    assert main(["project", "method", "add", "wide", "-d", "Wider", "-s", "idea", "-e", "wide/*"]) == 0
    assert main(["project", "method", "add", "wide"]) == 2                    # exists
    assert main(["project", "method", "set", "wide", "-s", "active"]) == 0
    assert main(["project", "focus", "wide"]) == 0
    assert main(["project", "focus", "nope"]) == 2
    assert main(["project", "dataset", "add", "cifar10", "svhn"]) == 0
    assert main(["project", "dataset", "rm", "svhn"]) == 0
    declared = projects.declared()
    assert declared["description"] == "Robust classifiers" and declared["focus"] == "wide"
    assert declared["methods"]["wide"] == {"description": "Wider", "status": "active",
                                           "experiences": ["wide/*"], "result": None}
    assert declared["datasets"] == ["cifar10"]
    assert main(["project", "method", "rm", "wide"]) == 0
    declared = projects.declared()
    assert "wide" not in declared["methods"] and declared["focus"] is None   # focus cleared
    assert "vision" in declared["methods"]
    text = (bare / "pyproject.toml").read_text()
    assert text.startswith("# keep me") and (bare / "pyproject.toml.bak").exists()
    assert "useml project: no method 'nope'" in capsys.readouterr().err


def test_a_new_useml_toml_when_nothing_declares_useml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path, prefix = projects.project_file()
    assert path == tmp_path.resolve() / "useml.toml" and prefix == ""
    projects.add_method("first", description="a start")
    assert projects.declared()["methods"]["first"]["description"] == "a start"


def test_remove_table_keeps_its_neighbours(tmp_path):
    from useml import _settings

    path = tmp_path / "x.toml"
    path.write_text('[a]\nk = 1\n\n# about b\n[b]\nk = 2\n\n# about c\n[c]\nk = 3\n')
    assert _settings.remove_table(path, "b") is True
    assert path.read_text() == '[a]\nk = 1\n\n# about c\n[c]\nk = 3\n'
    assert _settings.remove_table(path, "nope") is False


def test_a_restarted_dashboard_counts_its_history_at_once(project, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from useml import monitor

    history = tmp_path / "kept"
    (history / "projects" / "p" / "runs").mkdir(parents=True)
    for index in range(3):
        record = {"format": "useml-run/1", "id": f"{index:016x}", "project": "p"}
        (history / "projects" / "p" / "runs" / f"{index:016x}.json").write_text(json.dumps(record))
    monkeypatch.setenv("USEML_HISTORY_DIR", str(history))
    monkeypatch.setenv("USEML_MONITOR_TOKEN", "local-secret")
    monkeypatch.delenv("SPACE_ID", raising=False)
    import importlib.util
    spec = importlib.util.spec_from_file_location("restart_app", monitor.space_folder() / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client = TestClient(module.app)
    client.get("/?token=local-secret")
    assert client.get("/api/state").json()["history"]["runs"] == 3     # the first answer
    calls = []
    module._history.update(loaded=False, retry_at=time.time() + 60)
    monkeypatch.setattr(module, "_load_history", lambda: calls.append(1))
    client.get("/api/state")
    assert calls == []                                    # a failed read is not retried at once


# ── phases ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("step,function,output,phase", [
    ("model", "pkg.model:train_joint", "torch", "training"),            # the function decides
    ("train", "x:train_with_metrics", None, "training"),              # first word wins
    ("report", "x:evaluate_joint", "json", "evaluation"),
    ("model", "x:build", "torch", "modeling"),
    ("plot", "x:umap_embeddings", None, "custom"),
    ("embed", "x:embed_images", "npz", "processing"),
    ("train", "x:split_step", "npz", "processing"),                    # a split, not training
    ("train", "x:run_step", "npz", "processing"),                      # data out: processing
    ("train", "x:run_step", "torch", "training"),
    ("download", "x:get", None, "datasets"),
    ("summary", "x:summary", None, "other"),
])
def test_phase_of(step, function, output, phase):
    assert projects.phase_of(step, function, None, output) == phase


def test_project_phases_override_and_records(project, capsys):
    from useml.cli import main

    run("vision/base-a", 4)
    record = projects.record(exp.open("vision/base-a"))
    assert {s["name"]: s["phase"] for s in record["steps"]} == {"train": "training", "evaluate": "evaluation"}
    assert record["steps"][0]["output"] == "json"
    assert main(["project", "phase", "custom", "evaluate"]) == 0
    assert projects.declared()["phases"] == {"custom": ["evaluate"]}
    record = projects.record(exp.open("vision/base-a"))
    assert {s["name"]: s["phase"] for s in record["steps"]}["evaluate"] == "custom"
    assert main(["project", "phase", "nope", "x"]) == 2
    assert main(["project", "phase", "custom"]) == 0                   # no glob: back to default
    assert "phases" not in projects.declared() or not projects.declared()["phases"]


def test_info_shows_the_pipeline(project):
    from useml import info

    run("vision/base-a", 4)
    text = info.project(info.Local(), "robust-vision")
    block = text.split("PIPELINE")[1].split("LATEST RUNS")[0]
    assert "Training: 1 runs · steps train" in block
    assert "Evaluation on benchmarks:" in block and "Custom evaluation: nothing yet" in block


# ── protocols ────────────────────────────────────────────────────────────────

def _evaluate(name, width, **changes):
    with exp.experience(name, detach=False) as e:
        model = e.step(steps.width_model, width, name="model")
        e.step(projects.protocol("standard"), model, **changes)


def test_protocols_declared_run_and_compared(project, capsys):
    from useml import info
    from useml.cli import main

    assert main(["project", "protocol", "add", "standard", "-f", "exp_steps:score_on",
                 "-a", "split=test", "-a", "limit=3", "-m", "accuracy", "-b", "cifar*",
                 "-b", "svhn", "-d", "Test splits"]) == 0
    assert main(["project", "protocol", "add", "standard", "-f", "exp_steps:score_on"]) == 2
    assert main(["project", "protocol", "add", "bad", "-f", "no_colon"]) == 2
    declared = projects.declared()["protocols"]["standard"]
    assert declared["kind"] == "evaluation" and declared["args"] == {"split": "test", "limit": 3}
    assert declared["metrics"] == ["accuracy"] and declared["benchmarks"] == ["cifar*", "svhn"]

    standard = projects.protocol("standard")
    with pytest.raises(projects.ProjectError):
        projects.protocol("nope")

    _evaluate("vision/base-a", 2)
    _evaluate("wide/w16", 16)
    _evaluate("wide/w8", 8, limit=99)                          # changes the protocol
    record = projects.record(exp.open("vision/base-a"))
    step = next(s for s in record["steps"] if s["name"] == "standard")   # named after it
    assert step["protocol"] == {"name": "standard", "kind": "evaluation",
                                "hash": standard.hash, "changed": []}
    assert step["phase"] == "evaluation"
    assert record["results"]["standard.cifar.accuracy"] == pytest.approx(0.52)
    changed = projects.record(exp.open("wide/w8"))
    assert next(s for s in changed["steps"] if s["name"] == "standard")["protocol"]["changed"] == ["limit"]

    text = info.protocol_table(info.Local(), "robust-vision", "standard")
    lines = text.splitlines()
    assert lines[0].startswith('PROTOCOL standard [evaluation] exp_steps:score_on(split="test", limit=3)')
    rows = [line for line in lines if line.startswith("  wide/") or line.startswith("  vision/")]
    assert rows[0].startswith("  wide/w16") and rows[1].startswith("  vision/base-a")
    assert "*0.66" in rows[0] and "2/2" in rows[0]
    assert "wide/w8 — changed limit" in text and "wide/w8 |" not in text
    with pytest.raises(info.InfoError):
        info.protocol_table(info.Local(), "robust-vision", "nope")

    # a processing protocol: its steps are data processing
    assert main(["project", "protocol", "add", "prep", "-k", "processing",
                 "-f", "exp_steps:width_model", "-a", "width=4"]) == 0
    with exp.experience("vision/prep", detach=False) as e:
        e.step(projects.protocol("prep"))
    prep = projects.record(exp.open("vision/prep"))
    assert prep["steps"][0]["phase"] == "processing" and prep["steps"][0]["protocol"]["name"] == "prep"
    assert "1 runs used it" in info.protocol_table(info.Local(), "robust-vision", "prep")

    # edit, show, remove
    assert main(["project", "protocol", "set", "standard", "-a", "limit=5"]) == 0
    assert projects.protocol("standard").hash != standard.hash
    _evaluate("wide/w32", 32)                                  # the newest run sets the reference
    assert "vision/base-a — another definition of the protocol" in \
        info.protocol_table(info.Local(), "robust-vision", "standard")
    capsys.readouterr()
    assert main(["project", "protocol", "show"]) == 0
    shown = capsys.readouterr().out
    assert "standard" in shown and "prep" in shown
    assert main(["project", "protocol", "rm", "prep"]) == 0
    assert "prep" not in projects.declared()["protocols"]
    assert main(["project", "protocol", "rm", "prep"]) == 2
    assert "[tool.useml.project.protocols.standard.args]" in (project / "pyproject.toml").read_text()


def test_protocol_tool_of_the_mcp(project):
    from useml import mcp
    from useml.cli import main

    assert main(["project", "protocol", "add", "standard", "-f", "exp_steps:score_on", "-a", "split=test"]) == 0
    _evaluate("wide/w4", 4)
    listing = mcp.call("useml_protocol", {"project": "robust-vision", "local": True})
    assert "standard [evaluation] exp_steps:score_on" in listing
    table = mcp.call("useml_protocol", {"project": "robust-vision", "protocol": "standard", "local": True})
    assert "wide/w4" in table and "1 models at their best run" in table
    assert any(tool["name"] == "useml_protocol" for tool in mcp.TOOLS)


# ── the code of a model's blocks ─────────────────────────────────────────────

def _history_app(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from useml import monitor

    monkeypatch.setenv("USEML_HISTORY_DIR", str(tmp_path / "history"))
    monkeypatch.setenv("USEML_MONITOR_TOKEN", "local-secret")
    monkeypatch.delenv("SPACE_ID", raising=False)
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"code_app_{time.time_ns()}", monitor.space_folder() / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client = TestClient(module.app)
    agent = monitor.Agent(url="http://testserver", token="local-secret")
    sent = []

    def request(method, path, body=None, timeout=0):
        sent.append(json.loads(body) if body else None)
        return client.request(method, path, content=body, headers={
            "X-Useml-Token": "local-secret", "Content-Type": "application/json"}).json()
    monkeypatch.setattr(agent, "_request", request)
    return module, client, agent, sent


def test_declared_blocks_their_flow_settings_and_versions(project, tmp_path, monkeypatch, capsys):
    pytest.importorskip("fastapi")
    from useml.cli import main
    from useml.exp import _blocks

    for label, temperature, sharp in (("t1", 1.0, False), ("t2", 2.0, False), ("sharp", 1.0, True)):
        with exp.experience(f"wide/rank/{label}", method="wide", detach=False) as e:
            e.step(steps.retrieve, temperature, sharp, name="evaluate")
    found = _blocks.read(exp.open("wide/rank/t1").path("evaluate"))
    blocks = found["blocks"]
    assert set(blocks) == {"retriever", "query encoder", "document encoder", "ranker"}
    assert blocks["ranker"]["settings"] == {"temperature": 1.0} and blocks["ranker"]["calls"] == 6
    assert blocks["query encoder"]["settings"] == {"dim": 4, "lowercase": True}
    assert blocks["ranker"]["inside"] == "retriever" and blocks["retriever"]["inside"] is None
    assert blocks["query encoder"]["doc"] == "Turns a query into a vector: the length of each word."
    assert blocks["ranker"]["doc"] == "Counts the equal entries, over a temperature."
    assert blocks["document encoder"]["doc"] == ""
    assert blocks["query encoder"]["inputs"] == {"query": {"type": "str", "hint": "str"}}
    assert blocks["query encoder"]["outputs"] == {"encode": {"type": "list[int]×3", "hint": "list[int]"}}
    assert blocks["ranker"]["outputs"] == {"score": {"type": "float"}}
    typed = {(f["from"], f["to"]): f.get("type") for f in found["flow"]}
    assert typed[("query encoder", "ranker")] == "list[int]×3" and typed[("input:query", "retriever")] == "str"
    arrows = {(f["from"], f["label"], f["to"], f["inside"]) for f in found["flow"]}
    assert arrows == {
        ("input:query", "query", "retriever", None), ("input:document", "document", "retriever", None),
        ("retriever", "out", "output:out", None),
        ("input:query", "query", "query encoder", "retriever"),
        ("input:document", "document", "document encoder", "retriever"),
        ("query encoder", "query_vector", "ranker", "retriever"),     # a list: followed too
        ("document encoder", "document_vector", "ranker", "retriever"),
        ("ranker", "score", "output:score", "retriever")}
    assert "def score" in found["code"][blocks["ranker"]["code"]]["source"]
    record = projects.record(exp.open("wide/rank/t2"))
    step = record["steps"][0]
    assert "code" not in step["blocks"] and step["blocks"]["blocks"]["ranker"]["settings"]["temperature"] == 2.0
    assert record["factors"]["evaluate.ranker.temperature"] == 2.0          # a factor like the others
    assert record["factors"]["evaluate.query encoder.dim"] == 4

    from useml import info, mcp

    text = info.project(info.Local(), "robust-vision", method="wide", family_name="rank")
    assert "query: str, document: str → retriever [Retriever v1] → out: float (6 calls)" in text
    assert "query encoder.query_vector: list[int]×3, document encoder.document_vector: list[int]×3 → ranker [" in text
    assert "“Turns a query into a vector: the length of each word.”" in text
    assert "versions of the blocks (ranker): best evaluate.accuracy per mix\n      ranker v2: 0.5 (1 run)\n      ranker v1: 0.2 (2 runs)" in text
    assert "*temperature=1.0 [1.0, 2.0]" in text
    assert "changed: evaluate.sharp false→true; code of block ranker" in text
    code = info.code(info.Local(), "robust-vision", "ranker")
    assert code.startswith("BLOCK ranker (exp_steps.") and "2 versions across 3 runs" in code
    sharp = _blocks.read(exp.open("wide/rank/sharp").path("evaluate"))["blocks"]["ranker"]["code"]
    plain = blocks["ranker"]["code"]
    diff = info.code(info.Local(), "robust-vision", sharp, against=plain)
    assert "+        return (same / self.temperature) ** 2       # sharper" in diff
    with pytest.raises(info.InfoError, match="declared blocks: document encoder, query encoder, ranker, retriever"):
        info.code(info.Local(), "robust-vision", "Nope")
    assert "def score" in mcp.call("useml_code", {"project": "robust-vision", "block": "ranker", "local": True})

    # off by default: hashes travel with the records, the sources do not
    module, client, agent, sent = _history_app(tmp_path, monkeypatch)
    agent.push(full=True)
    assert len(sent[0]["records"]) == 3 and "code" not in sent[0]
    assert not (tmp_path / "history" / "code").exists()
    client.get("/?token=local-secret")
    page = client.get("/api/project", params={"name": "robust-vision"}).json()
    assert page["code"] == []
    missing = client.get("/api/code", params={"hash": plain})
    assert missing.status_code == 404 and "useml monitor code on" in missing.json()["detail"]
    assert client.get("/api/code", params={"hash": "../../etc"}).status_code == 400

    # on: once per version, read back only when asked
    assert main(["monitor", "code", "status"]) == 0 and "off" in capsys.readouterr().out
    assert main(["monitor", "code", "on"]) == 0
    from useml.monitor._share import DEFAULT_SHARE, settings
    assert sorted(settings()["share"]) == sorted([*DEFAULT_SHARE, "code"])
    assert main(["monitor", "resend"]) == 0
    agent.config = settings()
    agent.push(full=True)
    hashes = {b["code"] for r in ("t1", "sharp") for b in _blocks.read(exp.open(f"wide/rank/{r}").path("evaluate"))["blocks"].values()}
    assert len(hashes) == 5 and set(sent[-1]["code"]) == hashes          # 3 runs, 5 sources, once each
    kept = sorted(p.stem for p in (tmp_path / "history" / "code").glob("*.json"))
    assert kept == sorted(hashes)
    page = client.get("/api/project", params={"name": "robust-vision"}).json()
    assert sorted(page["code"]) == kept
    module._code_cache.clear()                                       # read from the history
    source = client.get("/api/code", params={"hash": sharp}).json()
    assert source["class"].endswith("SharperRanker") and "# sharper" in source["source"]
    assert main(["monitor", "code", "off"]) == 0
    assert "code" not in settings()["share"]


def test_undeclared_classes_have_no_code(project):
    pytest.importorskip("torch")
    with exp.experience("wide/net/d2", method="wide", detach=False) as e:
        e.step(steps.tiny_net, 2, True, name="model")
    folder = exp.open("wide/net/d2").path("model")
    tree = json.loads((folder / "architecture.json").read_text())["model"]
    assert "code" not in tree and not (folder / "blocks.json").exists()   # the tree, not every LayerNorm's code


def test_library_classes_have_no_source():
    import collections

    from useml.exp._architecture import own_source

    assert own_source(collections.OrderedDict) is None              # the standard library
    assert own_source(pytest.fixture.__class__) is None
    pytest.importorskip("torch")
    assert own_source(steps.TinyNet)[0].startswith("class TinyNet")


def test_cards_describe_datasets_and_benchmarks(project, capsys):
    from useml import info, mcp
    from useml.cli import main

    assert main(["project", "card", "cifar10", "--title", "CIFAR-10", "--kind", "image", "--use", "both",
                 "--description", "Small photos in 10 classes.", "--example", "a 32×32 photo → `cat`"]) == 0
    assert main(["project", "card", "cifar", "--task", "Name the class of each photo.",
                 "--metric", "accuracy", "--dataset", "cifar10"]) == 0
    assert main(["project", "card", "cifar10", "--use", "sometimes"]) == 2         # training, evaluation, both
    assert main(["project", "card", "cifar10", "--size", "60k photos"]) == 0
    assert main(["project", "card", "cifar10", "--size", ""]) == 0                 # "" removes a field
    assert main(["project", "not-bench", "add", "svh*"]) == 0
    capsys.readouterr()
    declared = projects.declared()
    assert declared["cards"]["cifar10"] == {"title": "CIFAR-10", "description": "Small photos in 10 classes.",
                                          "use": "both", "kind": "image", "example": "a 32×32 photo → `cat`"}
    assert declared["cards"]["cifar"] == {"task": "Name the class of each photo.", "metric": "accuracy",
                                       "dataset": "cifar10"}
    assert declared["not_benchmarks"] == ["svh*"]
    assert main(["project", "card", "cifar10"]) == 0 and "kind: image" in capsys.readouterr().out

    assert main(["project", "protocol", "add", "standard", "-f", "exp_steps:score_on"]) == 0
    _evaluate("wide/w16", 16)
    text = info.benchmarks(info.Local(), "robust-vision")
    assert "  cifar · 1 models · (unassigned) · best accuracy=0.66 (wide/w16) — Name the class of each photo." in text
    assert "svhn ·" not in text and "not benchmarks (not_benchmarks): svhn" in text
    sheet = info.bench(info.Local(), "robust-vision", "cifar")
    assert "task: Name the class of each photo." in sheet
    assert "  on the dataset cifar10:\n    CIFAR-10 [image · both]\n    Small photos in 10 classes.\n    e.g. a 32×32 photo → `cat`" in sheet
    assert main(["project", "dataset", "add", "cifar10-c"]) == 0
    listed = info.datasets(info.Local(), "robust-vision")
    assert "  cifar10-c  (no card: useml project card cifar10-c --description … --example …)" in listed
    assert "  cifar10\n    CIFAR-10 [image · both]" in listed
    assert "CIFAR-10" in mcp.call("useml_benchmarks", {"project": "robust-vision", "datasets": True, "local": True})
    assert main(["project", "card", "cifar10", "--rm"]) == 0 and "cifar10" not in projects.declared()["cards"]
    assert main(["project", "card", "cifar10", "--rm"]) == 2


def test_dataset_cards_come_from_drivers_with_real_examples(project, tmp_path, monkeypatch, capsys):
    """The card is the driver's (dataset.card in code); the dashboard gets its text, and
    its real records only with `useml monitor examples on`."""
    pytest.importorskip("fastapi")
    Image = pytest.importorskip("PIL.Image")
    import dataset_drivers as drivers
    from useml import datasets as ds, info
    from useml.cli import main
    from useml.datasets._cards import read

    with open(project / "pyproject.toml", "a") as handle:
        handle.write('\n[tool.useml.datasets]\npackages = ["dataset_drivers"]\n')
    (project / "pyproject.toml").write_text((project / "pyproject.toml").read_text()
                                            .replace('datasets = ["cifar10"]', 'datasets = ["cifar10", "shapes"]'))
    monkeypatch.setenv("USEML_DATASETS_ROOT", str(tmp_path / "datasets"))
    drivers.make_shapes(tmp_path / "datasets" / "shapes", 10)
    Image.new("RGB", (64, 48), "red").save(tmp_path / "datasets" / "shapes" / "images" / "0.png")

    card = ds.load("shapes").card                                    # in code
    assert card.title == "Shapes" and card.summary == "small synthetic images with a caption"
    assert card.size == "10 records (train 9, test 1)"
    assert len(card.examples) == 3 and card.examples[0]["text"].startswith("shape number")

    assert main(["project", "cards"]) == 0
    assert "shapes: Shapes · 3 examples" in capsys.readouterr().out
    found = read(project)["shapes"]
    assert found["card"]["fields"] == {"text": "the caption", "label": "class 0-2"}
    first = next(e["preview"] for e in found["examples"]
                 if any(f.get("file") == "0.png" for f in e["preview"]["fields"]))
    image = first["fields"][0]
    assert image["kind"] == "image" and image["size"] == [64, 48] and image["data"].startswith("data:image/jpeg;base64,")
    assert {"name": "text", "kind": "text", "text": "shape number 0", "meaning": "the caption"} in first["fields"]

    text = info.datasets(info.Local(), "robust-vision")
    assert "  shapes\n    Shapes [10 records (train 9, test 1)]\n    small synthetic images with a caption" in text
    assert "3 real records on the dashboard (from its driver)" in text

    with exp.experience("wide/w1", detach=False) as e:          # a run, so the agent reports the project
        e.step(steps.width_model, 1, name="model")
    from useml.monitor._share import settings

    assert main(["monitor", "examples", "off"]) == 0                 # on by default; off first
    assert "examples" not in settings()["share"]
    module, client, agent, sent = _history_app(tmp_path, monkeypatch)
    agent.push(full=True)                                           # off: the card, not the records
    declaration = sent[-1]["snapshot"]["projects"][0]
    hashes = declaration["cards"]["shapes"]["examples"]
    assert len(hashes) == 3 and declaration["cards"]["shapes"]["title"] == "Shapes"
    assert "examples" not in sent[-1] and not (tmp_path / "history" / "examples").exists()
    client.get("/?token=local-secret")
    assert client.get("/api/project", params={"name": "robust-vision"}).json()["examples"] == []
    missing = client.get("/api/example", params={"hash": hashes[0]})
    assert missing.status_code == 404 and "useml monitor examples on" in missing.json()["detail"]

    assert main(["monitor", "examples", "on"]) == 0                  # the running agent sees it
    agent.push(full=True)
    assert sorted(sent[-1]["examples"]) == sorted(hashes)          # each once
    agent.push(full=True)
    assert "examples" not in sent[-1]
    assert sorted(p.stem for p in (tmp_path / "history" / "examples").glob("*.json")) == sorted(hashes)
    assert sorted(client.get("/api/project", params={"name": "robust-vision"}).json()["examples"]) == sorted(hashes)
    module._example_cache.clear()
    shown = client.get("/api/example", params={"hash": hashes[0]}).json()
    assert shown["fields"] and client.get("/api/example", params={"hash": "../x"}).status_code == 400


def test_examples_are_on_by_default_and_the_agent_refreshes_cards(project, tmp_path, monkeypatch, capsys):
    import os
    import sys
    from useml.cli import main
    from useml.datasets import _cards
    from useml.monitor import Agent
    from useml.monitor._share import settings
    from useml.monitor._snapshot import project_pythons

    assert "examples" in settings()["share"]
    assert main(["monitor", "examples", "status"]) == 0 and capsys.readouterr().out.startswith("on:")
    assert main(["monitor", "examples", "off"]) == 0 and "examples" not in settings()["share"]
    assert main(["monitor", "examples", "on"]) == 0 and "examples" in settings()["share"]

    with exp.experience("wide/w2", detach=False) as e:              # records the Python it ran with
        e.step(steps.width_model, 2, name="model")
    assert exp.open("wide/w2").state["python"] == sys.executable
    config = settings()
    assert project_pythons(config) == {str(project): sys.executable}
    cards = project / ".useml" / "cards.json"
    old = time.time() - 2 * _cards.MAX_AGE
    if cards.exists():
        os.utime(cards, (old, old))
    agent = Agent(url="http://testserver", token="t", config=config)
    agent._refresh_cards()                                          # in the project's Python, in the background
    job, folder, _ = agent._cards_job
    assert folder == str(project) and job.wait(timeout=120) == 0
    assert _cards.age(project) < 60 and _cards.python_of(project) == sys.executable
    agent._refresh_cards()                                          # fresh: nothing started again
    assert agent._cards_job is None


def test_a_benchmark_holds_its_tasks(project):
    from useml import info

    for width in (4, 8):
        with exp.experience(f"wide/t{width}", detach=False) as e:
            e.step(steps.two_tasks, width, name="evaluate")
    text = info.benchmarks(info.Local(), "robust-vision")
    assert "  news · 2 tasks · 2 models\n    › search · 2 models · (unassigned) · best mrr=0.08 (wide/t8)\n" \
           "    › topic · 2 models · (unassigned) · best accuracy=0.54 (wide/t8)" in text
    sheet = info.bench(info.Local(), "robust-vision", "news")              # the benchmark: its tasks side by side
    assert "BENCHMARK news · project robust-vision · 2 tasks · 2 models" in sheet
    assert "  model | search | topic\n  wide/t4 | _0.04 | _0.52\n  wide/t8 | *0.08 | *0.54" in sheet
    assert info.bench(info.Local(), "robust-vision", "news.search").startswith("BENCHMARK news.search")   # one task
    assert info.split_bench("photos/detection") == ("photos", "detection") and info.split_bench("cifar") == ("cifar", None)


def test_declared_score_patterns_read_benchmarks_and_settings(project, capsys):
    from useml import info
    from useml.cli import main

    for width in (4, 8):
        with exp.experience(f"wide/s{width}", detach=False) as e:
            e.step(steps.sectioned_report, width, name="report")
    guessed = info.benchmarks(info.Local(), "robust-vision")
    assert "  by_split" in guessed                                 # without patterns: a mess

    assert main(["project", "scores", "add", "report.by_split.{benchmark}/{encoder}.{metric}",
                 "report.noise.{noise}.{benchmark}/{encoder}.{metric}"]) == 0
    assert main(["project", "scores", "add", "report.{metric}"]) == 2           # needs {benchmark}
    assert main(["project", "scores", "add", "report.{x}.{x}.{benchmark}.{metric}"]) == 2
    capsys.readouterr()
    assert projects.declared()["scores"] == ["report.by_split.{benchmark}/{encoder}.{metric}",
                                             "report.noise.{noise}.{benchmark}/{encoder}.{metric}"]
    text = info.benchmarks(info.Local(), "robust-vision")
    assert "BENCHMARKS of robust-vision (1 benchmarks, 3 tasks;" in text
    assert "  photos · 3 tasks · 2 models\n    › [encoder=large] ·" in text
    assert "    › [encoder=small, noise=heavy] · 2 models · (unassigned) · best acc=0.48 (wide/s8)" in text
    assert "train" not in text and "seed" not in text and "by_split" not in text
    sheet = info.bench(info.Local(), "robust-vision", "photos")
    header = next(line for line in sheet.splitlines() if line.startswith("  model | "))
    assert sorted(header[len("  model | "):].split(" | ")) == ["[encoder=large]", "[encoder=small, noise=heavy]", "[encoder=small]"]
    assert "MORE: useml info bench robust-vision 'photos [encoder=" in sheet

    assert main(["project", "scores", "check", "--local"]) == 0
    out = capsys.readouterr().out
    assert "  1. report.by_split.{benchmark}/{encoder}.{metric}\n     4 values · photos (4)" in out
    assert "NOT SCORES (6 values" in out and "report.train.…   e.g. report.train.steps" in out

    from useml.projects import compile_score, match_score
    fixed = [compile_score("report.{metric}{benchmark=overall}"),
             compile_score("report.metrics.{metric} @ base/{benchmark}/{task}/{model}")]
    assert match_score(fixed, "report.seed", "x") == ("overall", "seed")
    assert match_score(fixed[1:], "report.metrics.mae", "base/qm/props/morgan") == ("qm/props", "mae")
    assert match_score(fixed[1:], "report.metrics.mae", "other/run") is None
    assert main(["project", "scores", "rm", "2"]) == 0
    assert projects.declared()["scores"] == ["report.by_split.{benchmark}/{encoder}.{metric}"]


def test_blocks_carry_what_the_figure_needs(project):
    """role, tools, repeat (read from a setting), figure=False, and a real example: kept
    in blocks.json by hash, sent with the group "examples" only."""
    from useml.exp._blocks import examples, read
    from useml.monitor._share import settings
    from useml.monitor._snapshot import pending_examples

    with exp.experience("wide/f4", detach=False) as e:
        e.step(steps.answer, 4, name="evaluate")
    folder = exp.open("wide/f4").path("evaluate")
    found = read(folder)
    blocks = found["blocks"]
    assert blocks["picture encoder"]["role"] == "encoder"
    assert blocks["picture encoder"]["repeat"] == 4 and blocks["picture encoder"]["repeat_from"] == "layers"
    assert blocks["planner"]["tools"] == {"calculator": "does arithmetic"}
    assert blocks["lookup"]["role"] == "tool" and blocks["lookup"]["inside"] == "planner"
    assert blocks["helper"]["figure"] is False and "figure" not in blocks["reader"]
    kept = examples(folder)
    shown = {side: kept[digest] for side, digest in blocks["reader"]["example"].items()}
    picture = next(f for f in shown["input"]["fields"] if f["name"] == "picture")
    assert picture["kind"] == "image" and picture["data"].startswith("data:image/jpeg;base64,")
    assert {"name": "question", "kind": "text", "text": "how many red squares"} in shown["input"]["fields"]
    assert shown["output"]["fields"][0]["kind"] == "graph"
    graph = kept[blocks["helper"]["example"]["output"]]["fields"][0]
    assert graph == {"name": "graph", "kind": "graph", "nodes": ["Alice", "Bob"], "edges": [[0, 1, "follows"]], "count": [2, 1]}
    assert "example" not in blocks["planner"]                       # only where asked

    record = projects.record(exp.open("wide/f4"))                    # the record: hashes, not data
    step = next(s for s in record["steps"] if s["name"] == "evaluate")
    assert step["blocks"]["blocks"]["reader"]["example"] == blocks["reader"]["example"]
    assert "examples" not in step["blocks"] and "data:image" not in json.dumps(record)

    config = settings()
    sent = pending_examples(config, set())
    assert set(blocks["reader"]["example"].values()) <= set(sent)
    assert pending_examples(config, set(sent)) == {}                 # each once
    config["share"] = [g for g in config["share"] if g != "examples"]
    assert pending_examples(config, set()) == {}                     # kept on the machine


def test_previews_of_tensors_and_graphs():
    from useml.datasets._preview import field_preview

    batch = np.random.rand(2, 3, 40, 30).astype("float32")           # a batch of pictures: the first
    shown = field_preview(batch)
    assert shown["kind"] == "image" and shown["size"] == [30, 40] and shown["of"] == "float32 2×3×40×30"
    assert field_preview(np.random.rand(8, 512))["text"] == "ndarray float64 8×512"   # numbers, not a picture
    assert field_preview(np.random.rand(3, 8, 512))["kind"] == "value"                # too long to be one
    many = field_preview({"nodes": list(range(30)), "edges": [(0, 1), (1, 99), ("x", 2)]})
    assert len(many["nodes"]) == 24 and many["edges"] == [[0, 1, ""]] and many["count"] == [30, 3]


def test_values_followed_through_lists_and_dicts(project):
    """A list of values made by a block goes into another block: an arrow. A block that
    returns a dict of what its inner blocks made: arrows to its output, not outputs of their
    own. Settings of inner blocks count where their parent was built. useml.example from the
    step shows at the ends, with marks."""
    from useml.exp._blocks import examples, read

    with exp.experience("wide/n4", detach=False) as e:
        network = e.step(steps.build_network, 4, name="build")
        e.step(steps.use_network, network, name="train")
    folder = exp.open("wide/n4").path("train")
    found = read(folder)
    arrows = {(f["from"], f["to"], f["label"], f["inside"]) for f in found["flow"]}
    assert ("prepare", "stack", "items", None) in arrows                     # through the list
    assert ("stack", "network", "batch", None) in arrows
    assert ("trunk", "output:prediction", "hidden", "network") in arrows    # gathered in the dict
    assert ("scorer", "output:prediction", "score", "network") in arrows
    assert not any(to in ("output:out", "output:run") for _, to, _, _ in arrows)
    assert found["blocks"]["trunk"]["repeat"] == 3 and found["blocks"]["trunk"]["shared"] is True
    step_example = found["example"]
    shown = examples(folder)[step_example["output"]]["fields"]
    predicted = next(f for f in shown if f["name"] == "predicted")
    assert predicted["marks"] == [True, False] and predicted["edges"] == [[0, 1, "next", False]]
    assert "marks" not in next(f for f in shown if f["name"] == "truth")
    record = projects.record(exp.open("wide/n4"))
    assert next(s for s in record["steps"] if s["name"] == "train")["blocks"]["example"] == step_example

    # the inner blocks count with their parent, even when the build step did not record them
    steps_ = [{"name": "build", "blocks": {"blocks": {"net": {"built": True, "settings": {"width": 4}}}}},
              {"name": "train", "blocks": {"blocks": {"net": {"settings": {"width": 4}},
                                                     "trunk": {"inside": "net", "settings": {"layers": 3}}}}}]
    assert projects.block_factors(steps_) == {"build.net.width": 4, "build.trunk.layers": 3}


def test_block_options_are_part_of_its_version():
    from useml.exp._blocks import _class_info, _options_text

    assert _options_text({"name": "x"}) == ""                       # a name only: the source alone
    text = _options_text({"role": "encoder", "example": steps._shown})
    assert "encoder" in text and "def _shown" in text               # a function: its source
    assert _class_info(steps.Trunk)["code"] != _class_info(steps.Scorer)["code"]


def test_a_list_of_dicts_is_followed(project):
    """Records (dicts) made by a block, given as a list to another block: an arrow."""
    from useml.exp._blocks import read

    with exp.experience("wide/d3", detach=False) as e:
        e.step(steps.use_records, 3, name="data")
    arrows = {(f["from"], f["to"]) for f in read(exp.open("wide/d3").path("data"))["flow"]}
    assert ("prepare record", "batch") in arrows
    assert ("prepare record", "output:prepare record") not in arrows


def test_revision_and_rerun_run_steps_again(project, tmp_path, monkeypatch):
    counter = tmp_path / "count.txt"
    monkeypatch.setenv("USEML_TEST_COUNTER", str(counter))
    runs = lambda: counter.read_text().split() if counter.exists() else []   # noqa: E731

    def declare(revision=None, step_revision=None):
        with exp.experience("wide/rev", detach=False, revision=revision) as e:
            first = e.step(steps.counted, 1, name="first", revision=step_revision)
            e.step(steps.after, first, name="second")

    declare()
    assert runs() == ["1", "after"]
    declare()                                                   # same declaration: skipped
    assert runs() == ["1", "after"]
    declare(step_revision=2)                                    # the step and what reads it
    assert runs() == ["1", "after", "1", "after"]
    declare(revision="b", step_revision=2)                      # the whole experience
    assert len(runs()) == 6
    exp.open("wide/rev").rerun("second", detach=False)         # once, by hand
    assert runs()[-1] == "after" and len(runs()) == 7
    from useml.cli import build_parser
    parsed = build_parser().parse_args(["exp", "rerun", "wide/rev", "second"])
    assert parsed.exp_command == "rerun" and parsed.step == "second"
    folder = exp.open("wide/rev").folder / "steps"
    assert any(p.name.startswith("second.stale-") for p in folder.iterdir())   # set aside, kept
    with pytest.raises(ValueError, match="no step"):
        exp.open("wide/rev").rerun("missing")


def test_results_keep_up_to_max_and_count_the_rest(tmp_path):
    """A report of more than MAX_RESULTS numbers keeps the first MAX_RESULTS (all steps
    together) and counts the others instead of dropping them silently."""
    import json as _json

    from useml import projects

    class Fake:
        def steps(self):
            return [{"name": "a", "done": True}, {"name": "b", "done": True}]

        def path(self, name):
            return tmp_path / name

    for name, count in (("a", 3000), ("b", 3000)):
        (tmp_path / name).mkdir()
        report = {f"bench{i // 10}": {f"m{i % 10}": i * 0.5} for i in range(0, count, 10)}
        report = {b: {f"m{j}": j + 0.5 for j in range(10)} for b in report}
        (tmp_path / name / "output.json").write_text(_json.dumps(report))
    dropped = [0]
    found = projects.results(Fake(), dropped)
    assert len(found) == projects.MAX_RESULTS == 5000
    assert dropped[0] == 1000
    assert "b.bench199.m9" in found and "b.bench200.m0" not in found


def test_a_dict_known_by_its_items_keeps_the_output_name(project):
    """The dict a block returned, recognised by its items once it is no longer held, is the
    block's output (`prediction`), not the key of its first item (`hidden`)."""
    from useml.exp._blocks import read

    with exp.experience("wide/late", detach=False) as e:
        network = e.step(steps.build_network, 4, name="build")
        e.step(steps.use_network_late, network, name="train")
    arrows = {(f["from"], f["to"], f["label"]) for f in read(exp.open("wide/late").path("train"))["flow"]}
    assert ("network", "judge", "prediction") in arrows
    assert not any(a[1] == "judge" and a[2] in ("hidden", "score") for a in arrows)


def test_hidden_arguments_are_kept_with_the_block(project):
    """`@block(hidden=("mask",))`: the block says which arguments the figure leaves out; the
    arrow itself is still recorded (the figure decides, the record stays true)."""
    from useml.exp._blocks import read

    with exp.experience("wide/masked", detach=False) as e:
        e.step(steps.use_masked_sum, name="train")
    found = read(exp.open("wide/masked").path("train"))
    assert found["blocks"]["masked sum"]["hidden"] == ["mask"]
    assert any(f["to"] == "masked sum" and f["label"] == "mask" for f in found["flow"])
