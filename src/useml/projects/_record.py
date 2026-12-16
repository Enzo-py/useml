"""A run's record: what the dashboard keeps when a run ends."""
from __future__ import annotations

import hashlib
import time

from ._code import _architecture, _blocks, block_factors, declaration_code, step_wiring
from ._common import FORMAT
from ._declaration import declared, method_of, phase_of
from ._results import _code_version, _git, curves, factors, results


# ── a run's record ────────────────────────────────────────────────────────────

ENDED = ("done", "failed", "died", "stopped")


def run_id(project: str, experience) -> str:
    spec = experience.spec or {}
    state = experience.state
    try:
        ended = int((experience.folder / "state.json").stat().st_mtime)
    except OSError:
        ended = 0
    key = f"{project}|{experience.name}|{spec.get('fingerprint')}|{state.get('status')}|{ended}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def record(experience, project: dict | None = None, *, machine: str | None = None) -> dict:
    """Everything worth keeping about one run of `experience` (see the module)."""
    from .. import __version__

    project = project if project is not None else declared(experience.folder)
    spec = experience.spec or {}
    state = experience.state
    steps = experience.steps()
    drawn, summary = curves(experience)
    imported = spec.get("imported") or None        # adopted from another system, or a store
    try:
        ended = (experience.folder / "state.json").stat().st_mtime
    except OSError:
        ended = None
    if imported or spec.get("origin"):
        ended = state.get("finished") or ended  # its own date, not the day it was imported
    started = state.get("started")
    error = None
    if state.get("status") in ("failed", "died", "stopped"):
        error = {"meaning": (state.get("exit") or {}).get("meaning"),
                 "message": "\n".join(str(state.get("error") or "").splitlines()[-12:])}
    from ..monitor._snapshot import _configs, _data

    code = {step["name"]: step.get("code") for step in spec.get("steps", [])}
    wiring = step_wiring(spec)
    protocols_used = {step["name"]: step["protocol"] for step in spec.get("steps", []) if step.get("protocol")}
    name = (project or {}).get("name")
    kept_steps = [{"name": s["name"], **({"blocks": found} if (found := _blocks(experience, s)) else {})}
                  for s in steps]
    dropped = [0]                                   # numbers beyond MAX_RESULTS
    return {
        "format": FORMAT, "id": run_id(name or "", experience), "project": name,
        "method": method_of(experience.name, spec, project), "experience": experience.name,
        "note": spec.get("note", ""), "tags": spec.get("tags") or {},
        "run": spec.get("fingerprint"), "version": _code_version(spec),
        "git": _git(experience) or _imported_git(imported),
        **({"origin": spec["origin"]} if spec.get("origin") else {}),
        **({"imported": {k: imported.get(k) for k in ("date", "commit", "name")}}
           if imported else {}),
        **({"source": {k: spec["source"].get(k) for k in ("kind", "path", "sha")}}
           if isinstance(spec.get("source"), dict) else {}),
        "status": state.get("status", "new"), "started": started, "ended": ended,
        "seconds": (ended - started) if ended and started else None,
        "machine": machine, "useml": __version__, "recorded": time.time(),
        "steps": [{"name": s["name"], "function": s["function"], "done": s["done"],
                   "seconds": s["seconds"], "code": code.get(s["name"]),
                   "reads": wiring.get(s["name"], {}).get("reads", []),
                   "inputs": wiring.get(s["name"], {}).get("inputs", []),
                   "output": s.get("output"),
                   **({"cached": s["cached"]} if s.get("cached") else {}),
                   **({"protocol": proto} if (proto := protocols_used.get(s["name"])) else {}),
                   "phase": phase_of(s["name"], s["function"], project, s.get("output"),
                                     (protocols_used.get(s["name"]) or {}).get("kind")),
                   **({"architecture": arch} if (arch := _architecture(experience, s)) else {}),
                   **({"blocks": found} if (found := _blocks(experience, s)) else {})}
                  for s in steps],
        "declaration": declaration_code(spec, experience.name,
                                        method_of(experience.name, spec, project)),
        "factors": {**block_factors(kept_steps), **factors(spec)}, "results": {**results(experience, dropped), **summary},
        **({"results_dropped": dropped[0]} if dropped[0] else {}),
        "curves": drawn, "configs": _configs(spec), "datasets": _data(spec), "error": error,
    }


def _imported_git(imported: dict | None) -> dict | None:
    if not imported or not imported.get("commit"):
        return None
    return {"commit": str(imported["commit"])[:10], "dirty": None}


def runs(start=None, *, ended_only: bool = True) -> list[dict]:
    """Records of this project's experiences on this machine, newest first."""
    from .. import exp

    project = declared(start)
    if project is None:
        return []
    out = []
    for experience in exp.ls():
        if ended_only and experience.status not in ENDED:
            continue
        out.append(record(experience, project))
    return sorted(out, key=lambda r: r.get("ended") or 0, reverse=True)
