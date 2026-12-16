"""useml 3 monitor: differential pushes, one held request, live pace while a page watches."""
from __future__ import annotations

import json
import random
import threading
import time
import urllib.request

import pytest

from useml import monitor
from useml.monitor import _delta

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from test_monitor import experiences, load_app, project, served  # noqa: E402,F401

AGENT = {"X-Useml-Token": "local-secret"}


# ── the patches ───────────────────────────────────────────────────────────────

def _random_value(rng, depth=0):
    kind = rng.randrange(6 if depth < 3 else 4)
    if kind == 0:
        return rng.randrange(5)
    if kind == 1:
        return rng.choice(["a", "b", None, True, 1.5])
    if kind == 2:
        return [rng.randrange(3) for _ in range(rng.randrange(4))]
    if kind == 3:
        return None
    return {rng.choice("abcde"): _random_value(rng, depth + 1) for _ in range(rng.randrange(4))}


def test_a_patch_turns_old_into_new_on_both_sides(monkeypatch):
    app = load_app(monkeypatch)
    rng = random.Random(3)
    for _ in range(500):
        old, new = _random_value(rng), _random_value(rng)
        if rng.random() < 0.3 and isinstance(old, dict):
            new = json.loads(json.dumps(old))
            new[rng.choice("abcdef")] = _random_value(rng)
        patch = _delta.diff(old, new)
        assert _delta.apply(old, patch) == new
        assert app._apply(old, json.loads(json.dumps(patch))) == new   # the same rules over the wire


def test_a_growing_list_travels_as_its_new_items():
    old = {"metrics": {"train": [{"step": 1}, {"step": 2}]}, "log": ["a", "b"]}
    new = {"metrics": {"train": [{"step": 1}, {"step": 2}, {"step": 3}]}, "log": ["b", "c"]}
    assert _delta.diff(old, new) == [["add", ["metrics", "train"], [{"step": 3}]],
                                     ["set", ["log"], ["b", "c"]]]
    assert _delta.diff(old, old) == []
    with pytest.raises(_delta.PatchError):
        _delta.apply(old, [["add", ["log", "x"], [1]]])


def test_keyed_form_keeps_the_order_of_experiences(monkeypatch):
    app = load_app(monkeypatch)
    snapshot = {"machine": {"alias": "m"}, "experiences": [{"name": "b"}, {"name": "a"}]}
    state = _delta.keyed(snapshot)
    assert list(state["experiences"]) == ["b", "a"] and state["experience_order"] == ["b", "a"]
    assert _delta.unkeyed(state) == snapshot == app._unkeyed(app._keyed(snapshot))


# ── the dashboard's side of /agent/sync ───────────────────────────────────────

def _sync(client, **body):
    return client.post("/agent/sync", headers=AGENT, json={"machine": "m", **body}).json()


def test_sync_applies_patches_and_asks_for_the_whole_when_lost(monkeypatch):
    app = load_app(monkeypatch)
    client = TestClient(app.app)
    whole = _delta.keyed({"experiences": [{"name": "e", "status": "running", "results": {"x": 1}}]})
    first = _sync(client, whole=whole, full=True)
    assert first["rev"] == 1 and first["resync"] is False and first["command"] == "none"
    patch = [["set", ["experiences", "e", "status"], "done"]]
    second = _sync(client, patch=patch, base=1)
    assert second["rev"] == 2
    shown = client.get("/api/state?token=local-secret").json()["machines"][0]["snapshot"]
    assert shown["experiences"] == [{"name": "e", "status": "done", "results": {"x": 1}}]
    assert _sync(client, patch=patch, base=1)["resync"] is True         # made from an old copy
    assert _sync(client, patch=[["add", ["nothing"], [1]]], base=2)["resync"] is True
    app._machines.clear()                                               # a restarted dashboard
    assert _sync(client, patch=patch, base=2)["resync"] is True


def test_a_page_gets_only_the_machines_that_changed(monkeypatch):
    app = load_app(monkeypatch)
    client = TestClient(app.app)
    client.get("/?token=local-secret")
    for alias in ("a", "b"):
        client.post("/agent/sync", headers=AGENT,
                    json={"machine": alias, "whole": _delta.keyed({"experiences": []})})
    everything = client.get("/api/watch").json()
    assert everything["rev"] == 2 and all("snapshot" in m for m in everything["machines"])
    assert everything["watched"] is True
    client.post("/agent/sync", headers=AGENT,
                json={"machine": "b", "patch": [["set", ["load"], 1]], "base": 2})
    changed = client.get("/api/watch?since=2").json()
    assert changed["rev"] == 3
    assert {m["alias"]: "snapshot" in m for m in changed["machines"]} == {"a": False, "b": True}
    app.WATCH_HOLD = 0.2
    started = time.time()
    unchanged = client.get("/api/watch?since=3").json()                # nothing new: held, then none
    assert time.time() - started >= 0.2 and not any("snapshot" in m for m in unchanged["machines"])
    assert client.get("/api/watch?since=99").json()["since"] == 0      # a restarted dashboard: all


def test_a_page_opening_releases_an_agent_waiting_the_long_way(monkeypatch):
    app = load_app(monkeypatch)
    with TestClient(app.app) as client:                 # one event loop for both requests
        _released(app, client)


def _released(app, client):
    client.get("/?token=local-secret")
    _sync(client, whole=_delta.keyed({"experiences": []}))
    answers = []
    thread = threading.Thread(target=lambda: answers.append(_sync(client, hold=30)))
    started = time.time()
    thread.start()
    while "m" not in app._holding and time.time() - started < 5:
        time.sleep(0.01)
    assert client.get("/api/state").json()["machines"][0]["polled_age"] == 0.0   # connected
    client.get("/api/watch")                                            # a page opens
    thread.join(5)
    assert answers and answers[0]["watched"] is True and time.time() - started < 5


# ── end to end: a real agent, a real dashboard ───────────────────────────────

def test_a_change_reaches_the_page_within_seconds_over_one_connection(experiences, served):  # noqa: F811
    def get(path):
        request = urllib.request.Request(f"{served}{path}",
                                         headers={"Cookie": "useml_monitor=local-secret"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())

    agent = monitor.Agent(url=served, token="local-secret")
    agent.config["live_interval"] = 0.5
    thread = threading.Thread(target=agent.run, daemon=True)
    thread.start()
    try:
        page = get("/api/watch?light=1")
        deadline = time.time() + 15
        while not page["machines"] and time.time() < deadline:
            page = get(f"/api/watch?light=1&since={page['rev']}")
        deadline = time.time() + 10
        while not agent.watched and time.time() < deadline:            # live pace
            page = get(f"/api/watch?light=1&since={page['rev']}")
        assert agent.watched
        log = experiences / "experiences" / "vision" / "run" / "run.log"
        with open(log, "a") as file:
            file.write("a new line the page must show\n")
        started = time.time()
        seen = False
        while not seen and time.time() - started < 10:
            page = get(f"/api/watch?light=1&since={page['rev']}")
            for machine in page["machines"]:
                for experience in (machine.get("snapshot") or {}).get("experiences", []):
                    seen |= "a new line the page must show" in (experience.get("log") or [])
        assert seen and time.time() - started < 4, time.time() - started
        assert agent.link.opened == 1                                   # one connection, kept
        deadline = time.time() + 5                  # the agent reads the answer after the page
        while not agent.pushes["patch"] and time.time() < deadline:
            time.sleep(0.05)
        assert agent.pushes["patch"] >= 1 and agent.pushes["whole"] == 1, agent.pushes
    finally:
        agent.running = False
        thread.join(10)


def test_the_page_is_one_document_with_its_static_files_inlined(monkeypatch):
    app = load_app(monkeypatch)
    html = TestClient(app.app).get("/?token=local-secret").text
    assert 'src="static/' not in html and 'href="static/' not in html   # the signed frame
    assert "function follow()" in html and ".drawer-body" in html
    from useml.monitor._view import assemble

    assert assemble(monitor.space_folder() / "index.html") == html
    names = {op.path_in_repo for op in monitor.space_operations()} if _has_hub() else set()
    assert not names or "static/01-core.js" in names


def _has_hub() -> bool:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        return False
    return True
