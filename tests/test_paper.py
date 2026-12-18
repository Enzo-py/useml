"""Paper tables (runs tagged paper=…), the anonymous export, and several projects in one
repository."""
from __future__ import annotations

import json
import textwrap

import pytest

from useml import exp, projects
from useml.projects import _paper

PROJECT = {"name": "survey", "focus": "edges", "datasets": ["coco"],
           "methods": {"edges": {"status": "active"}, "resnet": {"status": "reference"}}}


def run(experience, method, results, tags=None, ended=1.0, factors=None):
    return {"id": experience.replace("/", "-"), "experience": experience, "method": method,
            "status": "done",
            "results": results, "tags": tags or {}, "ended": ended, "factors": factors or {},
            "note": "secret note", "declaration": "with exp.experience('internal/x')",
            "machine": "gpu-7", "git": {"commit": "abc"}}


RECORDS = [
    run("internal/edges-v7", "edges", {"eval.auc": 0.91, "eval.n_test": 500.0, "train.loss.best": 0.2,
                                        "train.loss.last": 0.25},
        {"paper": "tab1"}, factors={"train.lr": 0.001, "train.model": "edges_internal_v7"}),
    run("internal/edges-v6", "edges", {"eval.auc": 0.89, "eval.n_test": 500.0},
        {"paper": "tab1, fig2"}, factors={"train.lr": 0.01, "train.model": "edges_internal_v6"}),
    run("base/resnet", "resnet", {"eval.auc": 0.85, "eval.n_test": 500.0},
        {"paper": ["tab1"], "label": "ResNet", "cite": "he2016"}),
    run("base/resnet-old", "resnet", {"eval.auc": 0.1}, {"paper": "tab1"}, ended=0.5),
    run("other", "resnet", {"eval.auc": 0.99}),
]


def test_tables_group_tagged_runs_newest_first():
    found = _paper.tables(RECORDS)
    assert set(found) == {"tab1", "fig2"}
    assert [r["experience"] for r in found["tab1"]] == [
        "internal/edges-v7", "internal/edges-v6", "base/resnet", "base/resnet-old"]


def test_table_columns_ranks_and_labels():
    data = _paper.table(RECORDS, "tab1", project=PROJECT)
    assert data["columns"] == ["eval.auc"]            # no count; the curve only half the rows have
    assert data["factors"] == ["train.lr", "train.model"]
    rows = {r["label"]: r for r in data["rows"]}
    assert rows["internal/edges-v7"]["best"] == {"eval.auc": 0}
    assert rows["internal/edges-v6"]["best"] == {"eval.auc": 1}
    assert rows["ResNet"]["cite"] == "he2016" and rows["ResNet"]["experience"] == "base/resnet"
    latex = _paper.to_latex(data)
    assert "\\textbf{0.91}" in latex and "\\underline{0.89}" in latex
    assert "ResNet~\\cite{he2016}" in latex and "internal/edges-v7" in latex
    assert "**0.91**" in _paper.to_markdown(data)


def test_anonymous_table_hides_internal_names_and_cites():
    data = _paper.table(RECORDS, "tab1", project=PROJECT, anonymous=True)
    labels = [r["label"] for r in data["rows"]]
    assert labels == ["Ours", "Ours (2)", "ResNet", "Baseline A"]
    latex = _paper.to_latex(data)
    for secret in ("internal", "edges", "cite", "radford"):
        assert secret not in latex
    assert data["factors"] == []                       # factor values can name internal models


def test_anonymous_export_of_the_project():
    records = _paper.anonymize_records(RECORDS, PROJECT)
    project = _paper.anonymous_project(PROJECT, records)
    text = json.dumps({"p": project, "r": records}) + projects.to_markdown(project, records)
    for secret in ("internal", "edges", "secret note", "gpu-7", "radford", "survey"):
        assert secret not in text
    assert {r["method"] for r in records} == {"ours", "baseline-a"}
    assert records[0]["factors"] == {"train.lr": 0.001}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.delenv("USEML_EXP_ROOT", raising=False)
    root = tmp_path / "repo"
    (root / "generation").mkdir(parents=True)
    (root / "useml.toml").write_text(textwrap.dedent("""
        [project]
        name = "metric"
        [config]
        root = "configs"
        [exp]
        root = "experiences"
        """))
    (root / "generation" / "useml.toml").write_text(textwrap.dedent("""
        [project]
        name = "generation"
        [exp]
        root = "runs"
        """))
    return root


def test_several_projects_in_one_repository(repo, monkeypatch):
    from useml._project import projects_under, section

    assert projects.declared(repo)["name"] == "metric"
    assert projects.declared(repo / "generation")["name"] == "generation"
    # the sub-project takes the tables it does not declare from the folder above
    assert section("config", repo / "generation") == (repo, {"root": "configs"})
    assert section("exp", repo / "generation") == (repo / "generation", {"root": "runs"})
    monkeypatch.chdir(repo / "generation")
    assert exp.root() == repo / "generation" / "runs"
    assert projects_under(repo) == [repo, repo / "generation"]


def test_cli_project_ls_and_paper(repo, monkeypatch, capsys):
    from useml.cli import main

    monkeypatch.chdir(repo / "generation")
    assert main(["project", "ls"]) == 0
    out = capsys.readouterr().out
    assert "▶ generation" in out and "metric" in out
    exp.record("gen/fid", results={"fid": 12.0}, tags={"paper": "tab1", "label": "Ours-G"})
    exp.record("gen/base", results={"fid": 20.0}, tags={"paper": "tab1", "label": "SD"})
    assert main(["project", "paper"]) == 0
    assert "tab1" in capsys.readouterr().out
    assert main(["project", "paper", "tab1", "--latex"]) == 0
    latex = capsys.readouterr().out
    assert "\\textbf{12}" in latex and "\\underline{20}" in latex     # lower FID is better
    assert main(["project", "export", "--anonymous"]) == 0
    assert "gen/fid" not in capsys.readouterr().out
