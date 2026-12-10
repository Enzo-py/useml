"""Where the summaries read from: the dashboard (Remote) or this machine (Local)."""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from ..errors import InfoError

from ._benchmarks import with_scores
from ._format import log


# ── where the data comes from ─────────────────────────────────────────────────

class Remote:
    """The private dashboard, read like the browser does (with the Hugging Face token)."""

    def __init__(self, url: str | None = None, token: str | None = None) -> None:
        from ..monitor._agent import dashboard_url, hub_token
        from ..monitor._share import settings

        try:
            self.url = (url or dashboard_url(settings())).rstrip("/")
        except RuntimeError as error:
            raise InfoError(f"{error} — or read this machine only: --local") from None
        self.token = token or hub_token()
        self.where = self.url.split("//")[-1]

    def get(self, path: str, **params):
        query = ("?" + urllib.parse.urlencode(params)) if params else ""
        request = urllib.request.Request(f"{self.url}{path}{query}",
                                         headers={"Authorization": f"Bearer {self.token}",
                                                  "X-Useml-Token": self.token})
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise InfoError(f"the dashboard answered {error.code} for {path}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise InfoError(f"cannot reach the dashboard ({error}); --local reads this "
                            f"machine only") from None

    def state(self) -> dict:
        return self.get("/api/state", light=1)

    def projects(self) -> dict:
        return self.get("/api/projects") or {"projects": [], "history": None}

    def project(self, name: str) -> dict | None:
        return with_scores(self.get("/api/project", name=name))

    def experience(self, machine: str, name: str) -> dict | None:
        return self.get("/api/experience", machine=machine, name=name)

    def setup(self, machine: str) -> dict | None:
        return self.get("/api/setup", machine=machine)

    def code(self, digest: str) -> dict | None:
        return self.get("/api/code", hash=digest)


class Local:
    """This machine only: its experiences, its projects' ended runs."""

    where = "this machine"

    def __init__(self) -> None:
        from ..monitor import snapshot

        self._full = snapshot(full=True)
        self.alias = self._full["machine"]["alias"]

    def _light(self) -> dict:
        snap = dict(self._full)
        snap["experiences"] = [{k: v for k, v in e.items() if k not in ("results", "figures", "configs")}
                               for e in snap["experiences"]]
        snap.pop("setup", None)
        snap["has_setup"] = "setup" in self._full
        return snap

    def state(self) -> dict:
        now = time.time()
        return {"now": now, "space": False, "history": None,
                "machines": [{"alias": self.alias, "age": 0, "polled_age": 0, "received": now,
                              "snapshot": self._light()}]}

    def _records(self) -> list:
        from .. import projects

        try:
            return projects.runs()
        except Exception as error:                                    # noqa: BLE001 - no project here
            log.debug("_records: %s: %s", type(error).__name__, error)
            return []

    def projects(self) -> dict:
        from .. import projects

        declared = projects.declared()
        if declared is None:
            return {"projects": [], "history": None}
        records = self._records()
        return {"projects": [{"name": declared["name"], "description": declared["description"],
                              "focus": declared["focus"], "methods": len(declared["methods"]),
                              "runs": len(records), "running": 0,
                              "last": max((r.get("ended") or 0 for r in records), default=None)}],
                "history": None}

    def project(self, name: str) -> dict | None:
        from .. import projects

        declared = projects.declared()
        if declared is None or declared["name"] != name:
            return None
        live = [{**e, "machine": self.alias, "machine_label": None, "polled_age": 0}
                for e in self._light()["experiences"] if e.get("project") == name]
        from ..monitor._snapshot import _public

        public = _public(declared)                       # with the cards of its drivers
        return with_scores({"project": public, "runs": self._records(), "live": live, "history": None})

    def experience(self, machine: str, name: str) -> dict | None:
        return next((e for e in self._full["experiences"] if e["name"] == name), None)

    def setup(self, machine: str) -> dict | None:
        return self._full.get("setup")

    def code(self, digest: str) -> dict | None:
        from .. import exp
        from ..exp._blocks import sources

        for experience in exp.ls():
            for step in experience.steps():
                block = sources(experience.path(step["name"])).get(digest)
                if block:
                    return block
        return None


def source(*, local: bool = False):
    """The dashboard when one is configured (and not `local`), else this machine."""
    if local:
        return Local()
    from ..monitor._share import settings

    config = settings()
    if config.get("space") or config.get("url"):
        return Remote()
    return Local()
