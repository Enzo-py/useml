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
- an array or a tensor → its type and shape (`float32 3×224×224`), never its values;
- a dict → short JSON; anything else → its short text.

A preview holds data of the dataset: it leaves the machine with the share group
"examples" (on by default; `useml monitor examples off` keeps it here).
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

THUMBNAIL = 320
MAX_TEXT = 600
MAX_ITEMS = 8
MAX_FIELDS = 12
MAX_IMAGE_BYTES = 60_000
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
    except Exception:                                          # noqa: BLE001 - any odd file
        return None


def _cut(text: str, limit: int = MAX_TEXT) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _array_like(value) -> bool:
    return hasattr(value, "shape") and hasattr(value, "dtype")


def field_preview(value) -> dict:
    """One field's value, shown small."""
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
        if dtype == "uint8" and len(shape) in (2, 3) and (len(shape) == 2 or shape[2] in (1, 3, 4)) \
                and min(shape[:2]) >= 8 and type(value).__module__.startswith("numpy"):
            shown = _thumbnail(value if len(shape) == 2 or shape[2] != 1 else value[:, :, 0])
            if shown:
                return shown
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
    order = {"image": 0, "text": 1, "list": 1, "value": 2}       # what shows the record first
    fields.sort(key=lambda f: order.get(f["kind"], 2))
    return {"fields": fields}
