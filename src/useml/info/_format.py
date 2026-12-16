"""Constants and small formatting helpers shared by the views."""
from __future__ import annotations

import json
import math
import re
import time
from .._log import logger


log = logger("info")
LOWER_IS_BETTER = re.compile(r"(loss|error|err\b|perplexity|ppl|mse|mae|rmse|wer|cer|fid|"
                             r"time|seconds|latency|memory|regret|distance)", re.I)
ENDED = ("done", "failed", "died", "stopped")
SILENT_AFTER = 180


# ── small formatting helpers ──────────────────────────────────────────────────

def num(value) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if not math.isfinite(value):
        return str(value)
    if value == int(value) and abs(value) < 1e6:
        return str(int(value))
    size = abs(value)
    if size < 1e-3 or size >= 1e6:
        return f"{value:.3g}"
    return f"{value:.4g}"


def ago(seconds) -> str:
    if seconds is None:
        return "?"
    seconds = max(0.0, float(seconds))
    if seconds < 90:
        return f"{seconds:.0f}s ago"
    if seconds < 5400:
        return f"{seconds / 60:.0f}min ago"
    if seconds < 172800:
        return f"{seconds / 3600:.1f}h ago"
    return f"{seconds / 86400:.0f}d ago"


def size(value) -> str:
    if value is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f}{unit}" if unit in ("B", "KB") else f"{value:.1f}{unit}"
        value /= 1024


def lower_is_better(key: str) -> bool:
    return bool(LOWER_IS_BETTER.search(key.split(".")[-2] if key.endswith((".last", ".best"))
                                       else key.split(".")[-1]))


def value(v) -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return num(v)
    text = v if isinstance(v, str) else json.dumps(v)
    return text if len(text) <= 40 else text[:37] + "…"


def curve_summary(curves: dict, limit: int = 8) -> list[str]:
    """`step.name: first → last (best b @x, n pts)` per curve."""
    out = []
    for step, points in (curves or {}).items():
        names = sorted({k for p in points for k in p if k not in ("step", "time")})
        for name in names:
            series = [(p.get("step"), p[name]) for p in points if isinstance(p.get(name), (int, float))]
            if not series:
                continue
            from ..projects import HIGHER_IS_BETTER

            lower, higher = bool(LOWER_IS_BETTER.search(name)), bool(HIGHER_IS_BETTER.search(name))
            if lower or higher:
                best = (min if lower else max)(series, key=lambda s: s[1])
                tail = f"best {num(best[1])} @{num(best[0])}"
            else:                                   # direction unknown: no "best"
                low, high = min(series, key=lambda s: s[1]), max(series, key=lambda s: s[1])
                tail = f"min {num(low[1])} @{num(low[0])}, max {num(high[1])} @{num(high[0])}"
            arrow = "↓" if lower else "↑" if higher else ""
            out.append(f"{step}.{name}{arrow}: {num(series[0][1])} → {num(series[-1][1])} "
                       f"({tail}, {len(series)} pts)")
    return out[:limit] + ([f"+{len(out) - limit} more curves"] if len(out) > limit else [])


def _name(machine: dict) -> str:
    info = machine["snapshot"].get("machine") or {}
    label = info.get("label")
    return f"{label} ({machine['alias']})" if label else machine["alias"]


def _status(experience: dict, machine: dict) -> str:
    if experience.get("status") == "running" and machine.get("polled_age", 0) > SILENT_AFTER:
        return "silent"
    return experience.get("status") or "new"


def _progress(experience: dict) -> str:
    progress = experience.get("progress")
    step = experience.get("current_step") or ""
    if isinstance(progress, list) and len(progress) >= 2 and progress[1]:
        label = f" {progress[2]}" if len(progress) > 2 and progress[2] else ""
        text = f"{step} {num(progress[0])}/{num(progress[1])} ({100 * progress[0] / progress[1]:.0f}%){label}".strip()
    else:
        text = f"{experience.get('done', 0)}/{experience.get('total', 0)} steps" + (f", at {step}" if step else "")
    return text + _ends(experience)


def _ends(experience: dict) -> str:
    """", ~25 min left" (">= 25 min" when a step to come never ran): the agent's estimate."""
    ends = experience.get("ends")
    if experience.get("status") != "running" or not isinstance(ends, dict) or not isinstance(ends.get("at"), (int, float)):
        return ""
    left = ends["at"] - time.time()
    if left < 60:
        return ", ending"
    span = f"{left / 60:.0f} min" if left < 5400 else f"{left / 3600:.1f} h" if left < 172800 else f"{left / 86400:.1f} d"
    return f", {'>=' if ends.get('sure') is False else '~'}{span} left"


def _last_values(experience: dict, limit: int = 3) -> str:
    metrics = experience.get("metrics") or {}
    if not metrics:
        return ""
    step = experience.get("current_step") if experience.get("current_step") in metrics else list(metrics)[-1]
    points = metrics[step]
    names = [k for k in dict.fromkeys(k for p in points for k in p) if k not in ("step", "time")][:limit]
    parts = []
    for name in names:
        series = [p[name] for p in points if isinstance(p.get(name), (int, float))]
        if series:
            trend = "" if len(series) < 2 else ("↓" if series[-1] < series[0] else "↑")
            parts.append(f"{name} {num(series[-1])}{trend}")
    return " ".join(parts)


def _error_line(experience: dict) -> str:
    error = experience.get("error") or {}
    last = (error.get("message") or "").strip().splitlines()
    text = error.get("meaning") or (last[-1] if last else "")
    return text if len(text) <= 120 else text[:117] + "…"


def _older(version, than: str) -> bool:
    a = [int(x) for x in re.findall(r"\d+", str(version or "0"))[:3]] + [0, 0, 0]
    b = [int(x) for x in than.split(".")]
    return a[:3] < b
