"""Optional local embeddings that re-rank quotation candidates. Off by default.

Turned on only when EMBEDDINGS=local is set and sentence-transformers is
installed. The model runs on this machine; comment text is never sent to an
outside host. Embeddings only reorder the BM25 candidates from retrieve.py.
They never touch counts. If anything is off, missing, or fails, the
candidates come back unchanged and the app uses the step 4a order.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from pathlib import Path

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP = 20  # How many BM25 candidates are re-ranked.

_lock = threading.Lock()
_state: dict = {"mode": "off", "model": DEFAULT_MODEL, "cache_dir": None}
_encoder = None
_failed = False
_cache: dict[str, list[float]] | None = None


def _factory(name: str):
    from sentence_transformers import SentenceTransformer  # optional extra

    return SentenceTransformer(name)


# Tests swap this for a stub.
encoder_factory = _factory


def configure(mode: str | None, cache_dir: Path | str | None = None, model: str | None = None) -> None:
    """Set the mode (off or local). Any other value is off."""
    global _encoder, _failed, _cache
    mode = (mode or "off").strip().lower()
    mode = mode if mode == "local" else "off"
    model = (model or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    cache_dir = Path(cache_dir) if cache_dir else _state["cache_dir"]
    with _lock:
        if model != _state["model"] or cache_dir != _state["cache_dir"]:
            _encoder, _failed, _cache = None, False, None
        if mode == "off":
            _failed = False
        _state.update(mode=mode, model=model, cache_dir=cache_dir)


def mode() -> str:
    return _state["mode"]


def status() -> str:
    """off, local, or unavailable (turned on but not installed or not working)."""
    if _state["mode"] != "local":
        return "off"
    return "unavailable" if _failed else "local"


def rerank(question: str, candidates: list) -> list:
    """The top BM25 candidates reordered by similarity to the question; the rest keep their order."""
    if _state["mode"] != "local" or len(candidates) < 2 or not (question or "").strip():
        return candidates
    try:
        encoder = _load()
        if encoder is None:
            return candidates
        head, tail = candidates[:TOP], candidates[TOP:]
        query = _encode(encoder, [question])[0]
        vectors = _vectors(encoder, head)
        scores = [_cosine(query, vector) for vector in vectors]
        order = sorted(range(len(head)), key=lambda index: (-round(scores[index], 6), index))
        return [head[index] for index in order] + tail
    except Exception:  # noqa: BLE001 — any failure falls back to the BM25 order
        _mark_failed()
        return candidates


def _load():
    global _encoder
    if _failed:
        return None
    if _encoder is not None:
        return _encoder
    with _lock:
        if _encoder is None and not _failed:
            try:
                _encoder = encoder_factory(_state["model"])
            except Exception:  # noqa: BLE001 — not installed, no model, or no memory
                _mark_failed(locked=True)
    return _encoder


def _mark_failed(locked: bool = False) -> None:
    global _failed
    if locked:
        _failed = True
        return
    with _lock:
        _failed = True


def _encode(encoder, texts: list[str]) -> list[list[float]]:
    vectors = encoder.encode(texts, normalize_embeddings=True)
    return [[float(value) for value in vector] for vector in vectors]


def _key(record) -> str:
    digest = hashlib.sha1(record.text.encode("utf-8")).hexdigest()[:12]
    return f"{record.id}:{digest}"


def _cache_path() -> Path | None:
    folder = _state["cache_dir"]
    if not folder:
        return None
    slug = "".join(ch if ch.isalnum() else "-" for ch in _state["model"]).strip("-")
    return Path(folder) / f"{slug}.json"


def _vectors(encoder, records: list) -> list[list[float]]:
    global _cache
    path = _cache_path()
    with _lock:
        if _cache is None:
            _cache = {}
            if path and path.exists():
                try:
                    _cache = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    _cache = {}
        missing = [record for record in records if _key(record) not in _cache]
    if missing:
        fresh = _encode(encoder, [record.text for record in missing])
        with _lock:
            for record, vector in zip(missing, fresh):
                _cache[_key(record)] = [round(value, 5) for value in vector]
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(_cache), encoding="utf-8")
                os.replace(temp, path)
    with _lock:
        return [_cache[_key(record)] for record in records]


def _cosine(left: list[float], right: list[float]) -> float:
    top = sum(a * b for a, b in zip(left, right))
    size = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return top / size if size else 0.0
