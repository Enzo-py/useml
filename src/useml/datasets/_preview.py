"""A record made small enough to show on the dashboard: a PREVIEW.

    preview({"image": Path("…/0001.jpg"), "captions": ["a dog on a beach", …], "label": 3},
            meanings={"captions": "5 sentences written by people"})
    → {"fields": [{"name": "image", "kind": "image", "data": "data:image/jpeg;base64,…",
                   "size": [640, 480]},
                  {"name": "captions", "kind": "list", "items": ["a dog on a beach", …], "count": 5,
                   "meaning": "5 sentences written by people"},
                  {"name": "label", "kind": "value", "text": "3"}]}

- an image (a file path, a PIL image, an array H×W or H×W×3 of bytes) → a JPEG thumbnail,
  THUMBNAIL pixels at most on its long side (needs Pillow; without it, its name and size);
- a text → cut at MAX_TEXT characters; a short list → its first MAX_ITEMS items and its count;
- an array or a tensor that is a picture (H×W, H×W×3, 3×H×W, or a batch of them: the first
  one) → a thumbnail, its values scaled to 0–255; any other array → its type and shape
  (`float32 8×512`), never its values;
- a GRAPH, {"nodes": ["Alice", "Bob"], "edges": [(0, 1, "follows")]} → its nodes and edges
  (MAX_NODES, MAX_EDGES at most), drawn by the dashboard; a node {"label": "Bob", "ok":
  False} or an edge (0, 1, "follows", True) is marked wrong (red) or right (green);
- a dict → short JSON; anything else → its short text.

A preview holds data of the dataset: it leaves the machine with the share group
"examples" (on by default; `useml monitor examples off` keeps it here).
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from .._log import logger

log = logger("datasets.preview")

THUMBNAIL = 320
MAX_TEXT = 600
MAX_ITEMS = 8
MAX_FIELDS = 12
MAX_IMAGE_BYTES = 60_000
MAX_NODES = 24
MAX_EDGES = 48
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
TEXT_SUFFIXES = {".txt", ".md", ".csv", ".tsv", ".json", ".jsonl", ".xml", ".smi", ".fasta"}


def _thumbnail(image) -> dict | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        if not isinstance(image, Image.Image):
            image = Image.open(image) if isinstance(image, (str, Path)) else Image.fromarray(image)
        size = list(image.size)
        image = image.convert("RGB")
        image.thumbnail((THUMBNAIL, THUMBNAIL))
        for quality in (80, 65, 50):
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=quality, optimize=True)
            if buffer.tell() <= MAX_IMAGE_BYTES:
                break
        else:
            return None
        return {"kind": "image", "size": size,
                "data": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()}
    except Exception as error:                                          # noqa: BLE001 - any odd file
        log.debug("_thumbnail: %s: %s", type(error).__name__, error)
        return None


def _cut(text: str, limit: int = MAX_TEXT) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _array_like(value) -> bool:
    return hasattr(value, "shape") and hasattr(value, "dtype")


def _picture(value):
    """A numpy array of bytes H×W or H×W×3 if `value` (an array or a tensor, maybe a batch)
    looks like a picture; else None."""
    try:
        if hasattr(value, "detach"):
            value = value.detach().cpu().float().numpy()
        import numpy as np

        array = np.asarray(value)
        if array.ndim == 4 and array.shape[0] >= 1:          # a batch: its first picture
            array = array[0]
        if array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[2] not in (1, 3):
            array = np.transpose(array, (1, 2, 0))           # 3×H×W → H×W×3
        if array.ndim == 3 and array.shape[2] == 1:
            array = array[:, :, 0]
        if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[2] != 3) or min(array.shape[:2]) < 8:
            return None
        if array.ndim == 2 and array.dtype != np.uint8:
            return None                                      # a table of numbers, not a grey picture
        if max(array.shape[:2]) > 4 * min(array.shape[:2]):
            return None                                      # too long to be a picture
        if array.dtype != np.uint8:
            array = array.astype("float32")
            low, high = float(np.nanmin(array)), float(np.nanmax(array))
            array = ((array - low) / (high - low or 1.0) * 255).clip(0, 255).astype("uint8")
        return array
    except Exception as error:                                          # noqa: BLE001 - not a picture
        log.debug("_picture: %s: %s", type(error).__name__, error)
        return None


def _mark(value):
    return value if isinstance(value, bool) else None


def graph_preview(value: dict) -> dict:
    """{"kind": "graph", "nodes": [labels], "edges": [[i, j, label]], "count": [n, m]}.

    A node may be {"label": "Bob", "ok": False}, an edge (0, 1, "follows", True): `ok` marks
    it right (True) or wrong (False), drawn green or red; then "marks": [ok of each node]
    and the edge keeps its fourth item."""
    raw = list(value.get("nodes") or [])[:MAX_NODES]
    nodes = [_cut(str(n.get("label", "") if isinstance(n, dict) else n), 40) for n in raw]
    marks = [_mark(n.get("ok")) if isinstance(n, dict) else None for n in raw]
    edges = []
    for edge in list(value.get("edges") or []):
        try:
            a, b = int(edge[0]), int(edge[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if a < len(nodes) and b < len(nodes):
            label = _cut(str(edge[2]), 30) if len(edge) > 2 and edge[2] is not None else ""
            mark = _mark(edge[3]) if len(edge) > 3 else None
            edges.append([a, b, label] + ([mark] if mark is not None else []))
        if len(edges) >= MAX_EDGES:
            break
    out = {"kind": "graph", "nodes": nodes, "edges": edges,
           "count": [len(value.get("nodes") or []), len(value.get("edges") or [])]}
    if any(m is not None for m in marks):
        out["marks"] = marks
    return out


def field_preview(value) -> dict:
    """One field's value, shown small."""
    if isinstance(value, dict) and "nodes" in value and "edges" in value:
        return graph_preview(value)
    if isinstance(value, Path) or (isinstance(value, str) and Path(value).suffix.lower() in IMAGE_SUFFIXES
                                   and len(value) < 500):
        path = Path(value)
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
            shown = _thumbnail(path)
            if shown:
                return {**shown, "file": path.name}
        if path.suffix.lower() in TEXT_SUFFIXES and path.is_file() and path.stat().st_size < 5_000_000:
            with path.open(errors="replace") as handle:
                return {"kind": "text", "text": _cut(handle.read(MAX_TEXT + 1)), "file": path.name}
        return {"kind": "value", "text": path.name}
    if type(value).__module__.startswith("PIL"):
        shown = _thumbnail(value)
        if shown:
            return shown
    if _array_like(value):
        shape = tuple(int(d) for d in value.shape)
        dtype = str(value.dtype).replace("torch.", "")
        picture = _picture(value) if len(shape) in (2, 3, 4) else None
        if picture is not None:
            shown = _thumbnail(picture)
            if shown:
                return {**shown, "of": f"{dtype} {'×'.join(map(str, shape))}"}
        return {"kind": "value", "text": f"{type(value).__name__} {dtype} {'×'.join(map(str, shape)) or 'scalar'}"}
    if isinstance(value, str):
        return {"kind": "text", "text": _cut(value)}
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, (str, int, float, bool)) for v in value[:MAX_ITEMS]):
        return {"kind": "list", "items": [_cut(str(v), 200) for v in value[:MAX_ITEMS]], "count": len(value)}
    if isinstance(value, (dict, list, tuple)):
        try:
            text = json.dumps(value, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(value)
        return {"kind": "text", "text": _cut(text), "json": True}
    return {"kind": "value", "text": _cut(str(value), 200)}


def preview(record, meanings: dict | None = None) -> dict:
    """{"fields": [{"name", "kind", …}]} of one record (a dict, or a single value)."""
    meanings = meanings or {}
    items = record.items() if isinstance(record, dict) else [("value", record)]
    fields = []
    for name, value in list(items)[:MAX_FIELDS]:
        if value is None or (isinstance(value, str) and not value):
            continue
        try:
            shown = field_preview(value)
        except Exception:                                      # noqa: BLE001 - never fail a card
            shown = {"kind": "value", "text": type(value).__name__}
        shown = {"name": str(name), **shown}
        if meanings.get(name):
            shown["meaning"] = str(meanings[name])[:200]
        fields.append(shown)
    order = {"image": 0, "graph": 1, "text": 1, "list": 1, "value": 2}       # what shows the record first
    fields.sort(key=lambda f: order.get(f["kind"], 2))
    return {"fields": fields}
