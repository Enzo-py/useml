"""useml 3: every refusal is a UsemlError, and no failure is silent."""
from __future__ import annotations

import logging

import pytest

import useml
from useml import errors
from useml._log import read_json


def test_every_error_is_a_useml_error_and_keeps_its_builtin_type():
    assert issubclass(errors.UsageError, ValueError) and issubclass(errors.UsageError, useml.UsemlError)
    assert issubclass(errors.NotFoundError, KeyError)
    assert issubclass(errors.ExperienceError, RuntimeError)
    assert str(errors.NotFoundError("no experience 'x'")) == "no experience 'x'"   # no quotes
    for name in errors.__all__:
        assert issubclass(getattr(errors, name), errors.UsemlError)


def test_a_file_useml_wrote_that_cannot_be_read_is_named(tmp_path, caplog):
    assert read_json(tmp_path / "missing.json", {"x": 1}) == {"x": 1}
    assert caplog.text == ""                                        # missing: normal, silent
    broken = tmp_path / "state.json"
    broken.write_text('{"status": "runn')                           # cut by a crash
    with caplog.at_level(logging.WARNING, logger="useml"):
        assert read_json(broken, {}, meaning="shown as new") == {}
        assert read_json(broken, {}, meaning="shown as new") == {}
    assert caplog.text.count(str(broken)) == 1 and "shown as new" in caplog.text   # once


def test_a_broken_state_is_reported_not_hidden(tmp_path, caplog):
    from useml.exp._runtime import read_state

    (tmp_path / "state.json").write_text("{")
    with caplog.at_level(logging.WARNING, logger="useml"):
        assert read_state(tmp_path) == {}
    assert "state.json is unreadable" in caplog.text


def test_the_cli_prints_a_refusal_in_one_line(capsys, monkeypatch):
    from useml.cli import main

    monkeypatch.delenv("USEML_DEBUG", raising=False)
    assert main(["exp", "show", "no/such-experience"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("useml: ") and "Traceback" not in err
    monkeypatch.setenv("USEML_DEBUG", "1")
    with pytest.raises(errors.NotFoundError):
        main(["exp", "show", "no/such-experience"])
