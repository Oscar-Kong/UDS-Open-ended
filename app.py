"""Chat frontend for the UDS advantage-question comments.

Run from the repo root:

    python3 app.py

Then open http://127.0.0.1:8787
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import threading
import urllib.error
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from pipeline import embeddings, mapping, profiles, themes, uploads
from pipeline.chat import _ask, chat_title, failure_reason, reply
from pipeline.corpus import DATA_PATH, load, load_reader, load_rows, survey_question
from pipeline.datasets import UPLOAD_ID, Datasets
from pipeline.datasets import public as public_dataset
from pipeline.evaluate import FILTERED, REFERENCE, EvalStore, run_sample, scenario_by_id, scenarios
from pipeline.hard_filter import BUCKET_LABELS
from pipeline.history import ChatLog

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DATA = ROOT / "data"
SETTINGS_PATH = DATA / "model.json"
HOST = "127.0.0.1"
PORT = 8787

DEFAULT_SETTINGS = {
    "api_key": "",
    "base_url": "https://api.openai.com/v1",
    "model": "gpt-4o-mini",
    "planner": "off",
}


LIBRARY_PATH = DATA / "library.csv"
LIBRARY_META = DATA / "library.json"
MODEL_CACHE = DATA / "models.json"
DASH_MODELS = ("gemma4:31b", "nemotron3:33b", "qwen3.8:27b")


DATASET_CHOICE = DATA / "dataset.json"
DATASET_DIRS = [ROOT, ROOT / "datasets"]
DEFAULT_DATASET = DATA_PATH.name


def _upload_name() -> str:
    try:
        meta = json.loads(LIBRARY_META.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "upload.csv"
    return meta.get("name") or "upload.csv"


DATASETS = Datasets(DATASET_DIRS, LIBRARY_PATH, _upload_name)


SURVEY_PREFIX = "survey:"


def survey_records(profile: dict):
    """Records for an uploaded survey: only its mapped columns, read through its own profile."""
    _, columns, rows = uploads.open_upload(str(profile.get("upload") or ""))
    kept = mapping.loaded_rows(profile, rows)
    wanted = {names[0] for names in profile["columns"].values() if names}
    return load_rows([column for column in columns if column.lower().strip() in wanted], kept, profile)


def saved_surveys() -> list[dict]:
    """Uploaded surveys that have a saved profile, as dataset entries."""
    found = []
    for item in profiles.available():
        if item["built_in"]:
            continue
        try:
            profile = profiles.load(item["id"])
        except profiles.ProfileError:
            continue
        if not profile.get("upload"):
            continue
        try:
            meta = json.loads((uploads.UPLOADS_DIR / profile["upload"] / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        found.append({"id": SURVEY_PREFIX + profile["id"], "name": profile["name"], "comments": meta.get("rows", 0), "survey": True})
    return found


def survey_uploads() -> set[str]:
    """Upload ids that a saved survey profile still uses."""
    used = set()
    for item in profiles.available():
        if item["built_in"]:
            continue
        try:
            upload_id = profiles.load(item["id"]).get("upload")
        except profiles.ProfileError:
            continue
        if upload_id:
            used.add(str(upload_id))
    return used


def cancel_upload(upload_id: str) -> dict:
    """The mapping screen was cancelled: drop that upload unless a saved survey uses it."""
    if upload_id in survey_uploads():
        return {"deleted": False}
    return {"deleted": uploads.delete(upload_id)}


def _default_profile() -> None:
    if profiles.active()["id"] != profiles.DEFAULT_ID:
        profiles.activate(profiles.load(profiles.DEFAULT_ID))


class Library:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._switch = threading.Lock()
        chosen = ""
        if DATASET_CHOICE.is_file():
            try:
                chosen = str(json.loads(DATASET_CHOICE.read_text(encoding="utf-8")).get("id") or "")
            except (OSError, json.JSONDecodeError, AttributeError):
                chosen = ""
        elif LIBRARY_PATH.is_file() and LIBRARY_META.is_file():
            chosen = UPLOAD_ID
        if chosen.startswith(SURVEY_PREFIX):
            try:
                profile = profiles.load(chosen[len(SURVEY_PREFIX):])
                records = survey_records(profile)
                profiles.activate(profile)
                self.id, self.name, self.records = chosen, profile["name"], records
                return
            except (OSError, ValueError):
                chosen = ""
        item = DATASETS.find(chosen) if chosen else None
        try:
            records = load(item["path"]) if item else None
        except (OSError, ValueError):
            records = None
        if records is None:
            item = {"id": DEFAULT_DATASET, "name": DEFAULT_DATASET}
            records = load()
        self.id = item["id"]
        self.name = item["name"]
        self.records = records

    def snapshot(self):
        with self._lock:
            return self.name, self.records

    def current(self) -> str:
        with self._lock:
            return self.id

    def switch(self, dataset_id: str) -> dict:
        if dataset_id.startswith(SURVEY_PREFIX):
            return self.use_survey(profiles.load(dataset_id[len(SURVEY_PREFIX):]))
        with self._switch:
            item = DATASETS.find(dataset_id)
            _default_profile()
            if item is None:
                raise ValueError("That dataset is not in the project folder.")
            records = load(item["path"])
            self._remember(item["id"])
            with self._lock:
                self.id = item["id"]
                self.name = item["name"]
                self.records = records
        return status(item["name"], records)

    def replace(self, name: str, text: str) -> dict:
        _default_profile()
        reader = csv.DictReader(io.StringIO(text))
        records = load_reader(reader)
        with self._switch:
            DATA.mkdir(exist_ok=True)
            LIBRARY_PATH.write_text(text, encoding="utf-8")
            LIBRARY_META.write_text(json.dumps({"name": name}), encoding="utf-8")
            self._remember(UPLOAD_ID)
            with self._lock:
                self.id = UPLOAD_ID
                self.name = name
                self.records = records
        return status(name, records)

    def use_survey(self, profile: dict) -> dict:
        """Make an uploaded survey (its profile and records) the one the chat answers from."""
        with self._switch:
            records = survey_records(profile)
            profiles.activate(profile)
            self._remember(SURVEY_PREFIX + profile["id"])
            with self._lock:
                self.id = SURVEY_PREFIX + profile["id"]
                self.name = profile["name"]
                self.records = records
        return status(profile["name"], records)

    def _remember(self, dataset_id: str) -> None:
        DATA.mkdir(exist_ok=True)
        DATASET_CHOICE.write_text(json.dumps({"id": dataset_id}), encoding="utf-8")


def datasets_payload() -> dict:
    return {
        "current": LIBRARY.current(),
        "datasets": [public_dataset(item) for item in DATASETS.scan()] + saved_surveys(),
    }


# Uploads left behind (cancelled or abandoned mapping screens) go after a day.
uploads.prune(survey_uploads())
LIBRARY = Library()
CHATS = ChatLog(DATA / "chats.json")
EVALS = EvalStore(DATA / "evals.json")


def load_env(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


ENV_KEY_NAMES = ("LLM_API_KEY", "DASH_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY")
CONNECTIONS_PATH = DATA / "connections.json"


def model_used(settings: dict, requested: str = "") -> str:
    """The model that answers: none when no key is set, since the counts are shown instead."""
    if not (settings.get("api_key") or "").strip():
        return ""
    return settings.get("model") or requested or ""


def _env_embeddings() -> str:
    """EMBEDDINGS=off (default) or local. Local re-ranks quotations only, and only if installed."""
    env = load_env(ROOT / ".env")
    mode = env.get("EMBEDDINGS") or os.environ.get("EMBEDDINGS") or "off"
    model = env.get("EMBEDDINGS_MODEL") or os.environ.get("EMBEDDINGS_MODEL")
    embeddings.configure(mode, cache_dir=DATA / "embeddings", model=model)
    return embeddings.status()


def _env_theme_naming() -> str:
    """THEME_NAMING=off (default) or llm: the LLM may suggest a theme name from at most 8 quotes."""
    env = load_env(ROOT / ".env")
    mode = (env.get("THEME_NAMING") or os.environ.get("THEME_NAMING") or "off").strip().lower()
    return "llm" if mode == "llm" else "off"


def _env_planner() -> str:
    env = load_env(ROOT / ".env")
    return (env.get("LLM_PLANNER") or DEFAULT_SETTINGS["planner"]).strip().lower()


def _legacy_settings() -> dict:
    """The old single setting: .env, then data/model.json. Used once to seed Default."""
    settings = dict(DEFAULT_SETTINGS)
    env = load_env(ROOT / ".env")
    key = next((env[name] for name in ENV_KEY_NAMES if env.get(name)), "")
    if key:
        settings["api_key"] = key
        settings["base_url"] = (
            env.get("LLM_BASE_URL") or env.get("ANTHROPIC_BASE_URL") or "https://api-llm.dashlab.studio/v1"
        ).rstrip("/")
        settings["model"] = env.get("LLM_MODEL") or env.get("ANTHROPIC_MODEL") or "gemma4:31b"
    if SETTINGS_PATH.is_file():
        try:
            stored = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            stored = {}
        settings.update({key: stored.get(key, settings[key]) for key in settings})
    return settings


def is_local_endpoint(base: str) -> bool:
    host = urlparse(base or "").hostname or ""
    return host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def _new_connection_id(name: str, taken: set) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", (name or "connection").lower()).strip("-") or "connection"
    candidate = base
    suffix = 2
    while candidate in taken:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def _public_connection(conn: dict, in_use: bool) -> dict:
    key = conn.get("api_key") or ""
    base = conn.get("base_url") or ""
    return {
        "id": conn["id"],
        "name": conn.get("name") or conn["id"],
        "base_url": base,
        "model": conn.get("model") or "",
        "hint": key[-4:] if len(key) >= 12 else "",
        "has_key": bool(key),
        "location": "local" if is_local_endpoint(base) else "remote",
        "in_use": in_use,
    }


class Connections:
    """Named LLM connections (endpoint, model, key), stored in data/ and git-ignored."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()

    def _read(self) -> dict | None:
        if not self.path.is_file():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        conns = data.get("connections")
        if not isinstance(conns, list) or not conns:
            return None
        return data

    def _write(self, data: dict) -> None:
        DATA.mkdir(exist_ok=True)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _ensure(self) -> dict:
        data = self._read()
        if data is None:
            legacy = _legacy_settings()
            data = {
                "active": "default",
                "connections": [
                    {
                        "id": "default",
                        "name": "Default",
                        "base_url": legacy["base_url"],
                        "model": legacy["model"],
                        "api_key": legacy["api_key"],
                    }
                ],
            }
            self._write(data)
        if not any(conn.get("id") == data.get("active") for conn in data["connections"]):
            data["active"] = data["connections"][0]["id"]
        return data

    def active(self) -> dict:
        with self._lock:
            data = self._ensure()
            active_id = data["active"]
            return next((dict(conn) for conn in data["connections"] if conn["id"] == active_id), dict(data["connections"][0]))

    def public(self) -> dict:
        with self._lock:
            data = self._ensure()
            return {
                "active": data["active"],
                "connections": [_public_connection(conn, conn["id"] == data["active"]) for conn in data["connections"]],
            }

    def add(self, name: str, base_url: str, model: str, api_key: str) -> dict:
        name = (name or "").strip() or "Connection"
        base_url = (base_url or "").strip().rstrip("/")
        model = (model or "").strip()
        if not base_url:
            raise ValueError("A connection needs an endpoint.")
        with self._lock:
            data = self._ensure()
            cid = _new_connection_id(name, {conn["id"] for conn in data["connections"]})
            data["connections"].append(
                {"id": cid, "name": name, "base_url": base_url, "model": model, "api_key": (api_key or "").strip()}
            )
            data["active"] = cid
            self._write(data)
            return self.public()

    def edit(self, cid: str, **fields) -> dict:
        with self._lock:
            data = self._ensure()
            conn = next((conn for conn in data["connections"] if conn["id"] == cid), None)
            if conn is None:
                raise ValueError("That connection is not saved.")
            if fields.get("name"):
                conn["name"] = str(fields["name"]).strip()
            if fields.get("base_url"):
                conn["base_url"] = str(fields["base_url"]).strip().rstrip("/")
            if fields.get("model"):
                conn["model"] = str(fields["model"]).strip()
            if fields.get("clear_key"):
                conn["api_key"] = ""
            elif str(fields.get("api_key") or "").strip():
                conn["api_key"] = str(fields["api_key"]).strip()
            self._write(data)
            return self.public()

    def delete(self, cid: str) -> dict:
        with self._lock:
            data = self._ensure()
            if len(data["connections"]) <= 1:
                raise ValueError("Keep at least one connection.")
            data["connections"] = [conn for conn in data["connections"] if conn["id"] != cid]
            if data["active"] == cid:
                data["active"] = data["connections"][0]["id"]
            self._write(data)
            return self.public()

    def activate(self, cid: str) -> dict:
        with self._lock:
            data = self._ensure()
            if not any(conn["id"] == cid for conn in data["connections"]):
                raise ValueError("That connection is not saved.")
            data["active"] = cid
            self._write(data)
            return self.public()


CONNECTIONS = Connections(CONNECTIONS_PATH)


def load_settings() -> dict:
    conn = CONNECTIONS.active()
    return {
        "api_key": conn.get("api_key") or "",
        "base_url": (conn.get("base_url") or DEFAULT_SETTINGS["base_url"]).rstrip("/"),
        "model": conn.get("model") or DEFAULT_SETTINGS["model"],
        "planner": _env_planner(),
        "embeddings": _env_embeddings(),
        "theme_naming": _env_theme_naming(),
    }


def save_settings(incoming: dict) -> dict:
    """Back-compatible: edit the active connection (used by the model menu and the LLM form)."""
    active = CONNECTIONS.active()
    CONNECTIONS.edit(
        active["id"],
        name=incoming.get("name"),
        base_url=incoming.get("base_url"),
        model=incoming.get("model"),
        api_key=incoming.get("api_key"),
        clear_key=incoming.get("clear_key"),
    )
    return public_settings()


def public_settings(settings: dict | None = None) -> dict:
    settings = settings or load_settings()
    conns = CONNECTIONS.public()
    active = next((conn for conn in conns["connections"] if conn["in_use"]), None)
    keys = [
        {"name": conn["name"], "source": "connection", "hint": conn["hint"], "in_use": conn["in_use"]}
        for conn in conns["connections"]
        if conn["has_key"]
    ]
    return {
        "has_key": bool(settings.get("api_key")),
        "base_url": settings.get("base_url") or DEFAULT_SETTINGS["base_url"],
        "model": settings.get("model") or DEFAULT_SETTINGS["model"],
        "planner": settings.get("planner") or DEFAULT_SETTINGS["planner"],
        "embeddings": settings.get("embeddings") or "off",
        "theme_naming": settings.get("theme_naming") or "off",
        "keys": keys,
        "connection": active["name"] if active else "",
        "location": active["location"] if active else "",
    }


def list_models(settings: dict, *, fetch=None, load_cache=None, save_cache=None) -> dict:
    """Menu of models the active connection can run.

    A live list is cached and returned as the menu. A rejected key or an
    inactive booking keeps the last saved names and says they are not available
    now. Pass fetch / load_cache / save_cache only from tests.
    """
    current = settings.get("model") or DEFAULT_SETTINGS["model"]
    key = (settings.get("api_key") or "").strip()
    base = (settings.get("base_url") or "").rstrip("/")
    read_cache = load_cache or _load_model_cache
    write_cache = save_cache or _save_model_cache
    if not key:
        return _model_menu(current, [], "nokey", "Save an LLM key in Library to load the model list.", live=False)
    try:
        status, raw = (fetch or _fetch_models)(base, key) if base else (0, "")
    except (urllib.error.URLError, TimeoutError, OSError):
        status, raw = 0, ""
    names, reason = _parse_model_response(status, raw)
    if names and not reason:
        write_cache(base, names)
        return _model_menu(current, names, "", "", live=True)
    cached, recorded = _fallback_names(base, read_cache)
    error = _down_error(reason, bool(cached or current), recorded, status)
    return _model_menu(current, cached, reason, error, live=False)


def _fetch_models(base: str, key: str) -> tuple[int, str]:
    request = urllib.request.Request(
        base + "/models",
        headers={"Authorization": f"Bearer {key}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def _parse_model_response(status: int, raw: str) -> tuple[list[str], str]:
    body = None
    if raw:
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = None
    if status == 200 and body is not None:
        names = _model_names(body)
        if names:
            return names, ""
    return [], _provider_reason(status, raw or "")


def _provider_reason(status: int, raw: str) -> str:
    if _is_booking_down(raw):
        return "booking"
    text = raw.lower()
    if status in (401, 403) or any(phrase in text for phrase in ("invalid api key", "incorrect api key", "unauthorized")):
        return "rejected"
    return "unreachable"


def _is_booking_down(raw: str) -> bool:
    """Dash says the GPU booking is not serving models."""
    text = (raw or "").lower()
    if "no_active_booking" in text or "gpu booking" in text:
        return True
    if "booking" in text and any(word in text for word in ("expir", "inactive", "ended", "renew", "not active", "no longer")):
        return True
    # GET /models returns this 503 when the booked GPU is down.
    if "no ollama" in text or "ollama servers" in text:
        return True
    return False


def _down_error(reason: str, showing: bool, recorded: bool, status: int) -> str:
    if reason == "booking":
        lead = "Booking inactive."
    elif reason == "rejected":
        lead = "Key rejected."
    elif status and status != 200:
        lead = f"Live model list unavailable (HTTP {status})."
    else:
        lead = "Live model list unavailable."
    if not showing:
        return lead
    if recorded:
        return lead + " Showing the names recorded for this endpoint, not the models available now."
    return lead + " Showing the last saved names, not the models available now."


def _fallback_names(base: str, load_cache) -> tuple[list[str], bool]:
    cached = load_cache(base) if base else []
    if cached:
        return list(cached), False
    if "dashlab" in (base or ""):
        return list(DASH_MODELS), True
    return [], False


def _model_menu(current: str, names: list[str], reason: str, error: str, *, live: bool) -> dict:
    names = _unique(names)
    notice = ""
    select = current
    if live and names and current not in names:
        select = names[0]
        notice = f"The saved model is not on this booking. Chat will use {select}."
    elif current and current not in names:
        names = _unique([current, *names])
        select = current
    return {
        "models": names,
        "model": current,
        "select": select,
        "error": error,
        "live": live,
        "reason": reason,
        "notice": notice,
    }


_READY = {"ready", "running", "booked", "available", "active", "online", "serving"}
_NOT_READY = {"stopped", "expired", "unavailable", "inactive", "offline", "error", "down", "absent"}


def _model_names(body: dict | list) -> list[str]:
    if isinstance(body, list):
        rows = body
    elif isinstance(body, dict):
        rows = body.get("data") or body.get("models") or []
    else:
        rows = []
    names = []
    flags: list[bool | None] = []
    for item in rows:
        if isinstance(item, str) and item.strip():
            names.append(item.strip())
            flags.append(None)
        elif isinstance(item, dict):
            name = item.get("id") or item.get("name")
            if name and str(name).strip():
                names.append(str(name).strip())
                flags.append(_model_ready(item))
    if any(flag is True for flag in flags):
        names = [name for name, flag in zip(names, flags) if flag is True]
    return names


def _model_ready(item: dict) -> bool | None:
    for field in ("ready", "running", "booked", "available"):
        if isinstance(item.get(field), bool):
            return item[field]
    for field in ("status", "state"):
        value = item.get(field)
        if isinstance(value, str) and value.strip():
            token = value.strip().lower()
            if token in _READY:
                return True
            if token in _NOT_READY:
                return False
    return None


def _save_model_cache(base: str, names: list[str]) -> None:
    if not base or not names:
        return
    DATA.mkdir(exist_ok=True)
    MODEL_CACHE.write_text(json.dumps({"base_url": base, "models": names}), encoding="utf-8")


def _load_model_cache(base: str) -> list[str]:
    if not MODEL_CACHE.is_file():
        return []
    try:
        payload = json.loads(MODEL_CACHE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, dict) or payload.get("base_url") != base:
        return []
    models = payload.get("models")
    if not isinstance(models, list):
        return []
    return [str(name) for name in models if str(name).strip()]


def _unique(names: list[str]) -> list[str]:
    seen = set()
    ordered = []
    for name in names:
        if name and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def _clean_models(incoming) -> list[dict] | str:
    if not isinstance(incoming, list) or not incoming:
        return "Choose at least one model."
    if len(incoming) > 4:
        return "Choose up to four models."
    chosen = []
    for item in incoming:
        if isinstance(item, str):
            name = item.strip()
            use_model = name != FILTERED
        elif isinstance(item, dict):
            name = str(item.get("name") or "").strip()
            use_model = bool(item.get("use_model")) and name != FILTERED
        else:
            continue
        if not name:
            continue
        if not use_model:
            name = FILTERED
        chosen.append({"name": name, "use_model": use_model})
    if not chosen:
        return "Choose at least one model."
    deduped = []
    seen = set()
    for item in chosen:
        if item["name"] in seen:
            continue
        seen.add(item["name"])
        deduped.append(item)
    return deduped


def status(name: str, records) -> dict:
    counts = Counter(record.bucket for record in records)
    preview = []
    for record in records[:12]:
        if record.bucket == "exclude":
            continue
        preview.append(record.public())
        if len(preview) == 8:
            break
    return {
        "name": name,
        "question": survey_question(),
        "n": len(records),
        "buckets": {bucket: counts[bucket] for bucket in BUCKET_LABELS},
        "bucket_labels": BUCKET_LABELS,
        "preview": preview,
        "model": public_settings(),
        "profile": public_profile(),
    }


QUESTION_TYPE_LABELS = {
    "yes_no_explain": "Yes/no + explain",
    "open": "Open question",
    "rating_explain": "Rating + explain",
}


def create_survey(body: dict) -> dict:
    """Confirm a column mapping: build and save the profile, then answer from it."""
    upload_id = str(body.get("upload") or "")
    meta, columns, rows = uploads.open_upload(upload_id)
    choices = {str(key): str(value) for key, value in dict(body.get("choices") or {}).items()}
    profile = mapping.build_profile(
        upload=meta,
        columns=columns,
        rows=rows,
        choices=choices,
        name=str(body.get("name") or ""),
        survey_question=str(body.get("survey_question") or ""),
        question_type=str(body.get("question_type") or ""),
    )
    mapping.save_profile(profile)
    library = LIBRARY.use_survey(profile)
    return {**datasets_payload(), "library": library}


def delete_survey(dataset_id: str) -> dict:
    """Remove an uploaded survey's profile and, when nothing else uses it, its upload."""
    profile_id = dataset_id[len(SURVEY_PREFIX):] if dataset_id.startswith(SURVEY_PREFIX) else dataset_id
    path = profiles.path_for(profile_id, profiles.SAVED_DIR)
    try:
        profile = profiles.load_file(path)
    except profiles.ProfileError:
        raise ValueError("That survey is not saved on this machine.") from None
    path.unlink()
    upload_id = str(profile.get("upload") or "")
    still_used = any(
        profiles.load(item["id"]).get("upload") == upload_id for item in profiles.available() if not item["built_in"]
    )
    if upload_id and not still_used:
        folder = uploads.UPLOADS_DIR / uploads._safe_id(upload_id)
        for child in folder.glob("*"):
            child.unlink()
        folder.rmdir()
    library = None
    if LIBRARY.current() == SURVEY_PREFIX + profile_id:
        library = LIBRARY.switch(DEFAULT_DATASET)
    return {**datasets_payload(), "library": library}


def _survey_profile() -> dict:
    profile = profiles.active()
    if not LIBRARY.current().startswith(SURVEY_PREFIX) or profile["id"] == profiles.DEFAULT_ID:
        raise ValueError("Themes are set in the Library for an uploaded survey. The advantage survey's themes are built in.")
    return profile


def themes_payload(refresh: bool = False) -> dict:
    """The theme builder screen: candidates with counts and quotes, the approved themes, and naming."""
    profile = _survey_profile()
    _, records = LIBRARY.snapshot()
    candidates = profile.get("theme_candidates")
    if refresh or not candidates:
        approved = {theme["id"] for theme in profile.get("themes") or []}
        candidates = [item for item in themes.propose(records, profile) if item["id"] not in approved]
        candidates = [
            {**theme_item, "status": "approved", "count": themes.count(records, theme_item["keywords"])[0],
             "quotes": themes.sample_quotes(themes.count(records, theme_item["keywords"])[1])}
            for theme_item in (
                {"id": theme["id"], "label": theme["label"], "keywords": theme.get("keywords") or []}
                for theme in profile.get("themes") or []
            )
        ] + candidates
    settings = load_settings()
    naming = settings.get("theme_naming") == "llm" and bool(settings.get("api_key"))
    return {
        "profile": profile["id"],
        "candidates": candidates,
        "approved": [theme["label"] for theme in profile.get("themes") or []],
        "naming": {"on": naming, "setting": settings.get("theme_naming"), "connection": public_settings(settings).get("connection") or "",
                   "model": model_used(settings), "max_quotes": themes.MAX_NAMING_QUOTES},
    }


def save_themes(decisions: list) -> dict:
    profile = _survey_profile()
    _, records = LIBRARY.snapshot()
    updated = themes.apply_decisions(profile, list(decisions or []), records)
    mapping.save_profile(updated)
    profiles.activate(updated)
    name, records = LIBRARY.snapshot()
    return {**themes_payload(), "library": status(name, records)}


def name_theme(body: dict) -> dict:
    profile = _survey_profile()
    settings = load_settings()
    if settings.get("theme_naming") != "llm":
        raise ValueError("LLM theme names are off. Set THEME_NAMING=llm in .env to turn them on.")
    if not settings.get("api_key"):
        raise ValueError("No LLM connection with a key is active, so no name can be suggested.")
    _, records = LIBRARY.snapshot()
    candidate = {"keywords": [str(word) for word in body.get("keywords") or []]}

    def ask(system: str, user: str) -> str:
        return _ask(system, user, settings, max_tokens=24, timeout=30)

    result = themes.llm_name(candidate, records, ask)
    return {**result, "connection": public_settings(settings).get("connection") or "", "model": model_used(settings),
            "profile": profile["id"]}


_EXPLAIN_LINE = re.compile(r"^(?P<ask>.*?\?)\s+(?P<explain>please explain\b.*)$", re.IGNORECASE)


def greeting_lines(question: str) -> list[str]:
    """Home-screen lines from the survey item: the question, then "Please explain" when it has both."""
    text = " ".join((question or "").split())
    match = _EXPLAIN_LINE.match(text)
    if not match:
        return [text] if text else []
    explain = match.group("explain").strip()
    if explain and not explain.endswith("."):
        explain += "."
    return [match.group("ask").strip(), explain]


def public_profile() -> dict:
    """What the page shows from the active profile: names, samples, placeholder, survey question."""
    profile = profiles.active()
    lines = greeting_lines(profile["survey_question"])
    return {
        "id": profile["id"],
        "name": profile["name"],
        "question_type": profile["question_type"],
        "question_type_label": QUESTION_TYPE_LABELS.get(profile["question_type"], ""),
        "survey_question": profile["survey_question"],
        "built_in": profile["id"] == profiles.DEFAULT_ID,
        "groups": profile.get("group_names") or {},
        "not_loaded": profile.get("sensitive_columns") or [],
        "placeholder": profile.get("placeholder") or "Ask about the comments",
        "greeting": lines[0] if lines else "",
        "greeting_more": lines[1] if len(lines) > 1 else "",
        "sample_questions": profile.get("sample_questions") or [],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "UDSChat/0.3"

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path == "/api/library":
            name, records = LIBRARY.snapshot()
            self._json(status(name, records))
            return
        if path == "/api/datasets":
            self._json(datasets_payload())
            return
        if path == "/api/settings":
            self._json(public_settings())
            return
        if path == "/api/themes":
            try:
                self._json(themes_payload())
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
            return
        if path == "/api/connections":
            self._json(CONNECTIONS.public())
            return
        if path == "/api/models":
            self._json(list_models(load_settings()))
            return
        if path == "/api/chats":
            chat_id = (query.get("id") or [""])[0]
            if chat_id:
                chat = CHATS.get(chat_id)
                if chat is None:
                    self._json({"error": "That chat is not saved."}, 404)
                    return
                self._json(chat)
                return
            self._json({"chats": CHATS.list_public()})
            return
        if path == "/api/evals":
            run_id = (query.get("id") or [""])[0]
            if run_id:
                run = EVALS.get(run_id)
                if run is None:
                    self._json({"error": "That evaluation is not saved."}, 404)
                    return
                self._json(run)
                return
            self._json(
                {
                    "reference": REFERENCE,
                    "task": "uds-advantage",
                    "solver": "pipeline.chat.reply",
                    "scorers": [
                        {"name": "numbers", "label": "Numbers", "detail": "Every number in the summary is in the filtered counts."},
                        {"name": "quotations", "label": "Quotations", "detail": "Each quotation matches an explanation in the file."},
                        {"name": "slice", "label": "Slice", "detail": "An insufficient slice is refused, and a supported slice is not."},
                    ],
                    "scenarios": scenarios(),
                    "scenarios_note": "" if scenarios() else (
                        "The evaluation questions are written for the UDS advantage survey. "
                        "Switch to it in the chat's Data menu to run them."
                    ),
                    "runs": EVALS.list_public(),
                }
            )
            return
        self._file(path)

    def do_POST(self) -> None:  # noqa: N802
        parsed_url = urlparse(self.path)
        path = parsed_url.path
        length = int(self.headers.get("Content-Length", "0") or 0)
        if path == "/api/upload":
            self._upload(length, parse_qs(parsed_url.query))
            return
        if length > 20_000_000:
            self._json({"error": "That file is too large."}, 400)
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._json({"error": "Send JSON."}, 400)
            return
        if path == "/api/chat":
            message = str(body.get("message") or "").strip()
            if not message:
                self._json({"error": "Type a question first."}, 400)
                return
            settings = load_settings()
            model = str(body.get("model") or "").strip() or settings.get("model") or ""
            if model and model != settings.get("model"):
                settings = save_settings({"model": model})
                settings = load_settings()
            elif model:
                settings = {**settings, "model": model}
            chat_id = str(body.get("chat_id") or "").strip() or None
            replace_last = body.get("replace_last") is True
            if replace_last:
                # Editing: only the last question of a chat that exists. Checked before the
                # answer is worked out, and again under the lock when it is saved.
                problem = CHATS.last_turn(chat_id) if chat_id else "missing"
                if problem == "missing":
                    self._json({"error": "That chat no longer exists, so its question cannot be edited."}, 404)
                    return
                if problem:
                    self._json({"error": "This chat has no question to edit."}, 400)
                    return
            dataset, records = LIBRARY.snapshot()
            # Earlier turns are passed only so "show me those comments" can reuse the
            # previous slice. The model still sees the new message on its own.
            prior = CHATS.recent_turns(chat_id, skip_last=replace_last) if chat_id else None
            if prior and dataset:
                prior = [turn for turn in prior if not turn.get("dataset") or turn["dataset"] == dataset]
            outcome = reply(records, message, settings, prior=prior)
            # The model saved and shown is the one that was used: none without a key.
            used_model = model_used(settings, model)
            if replace_last:
                try:
                    saved = CHATS.replace_last(chat_id, message, outcome, used_model, dataset)
                except LookupError as exc:
                    self._json({"error": str(exc)}, 404)
                    return
                except ValueError as exc:
                    self._json({"error": str(exc)}, 400)
                    return
            else:
                saved = CHATS.append_turn(chat_id, message, outcome, used_model, dataset)
            # A one-turn chat gets a model title, unless an edit kept a title the model wrote.
            if len(saved.get("messages") or []) == 2 and saved.get("title_source") != "model":

                def _title_later(chat_id: str, question: str, answer: str, call: dict) -> None:
                    title = chat_title(question, answer, call)
                    if title:
                        CHATS.set_title(chat_id, title, question)

                threading.Thread(
                    target=_title_later,
                    args=(saved["id"], message, outcome.get("text") or "", dict(settings)),
                    daemon=True,
                ).start()
            self._json({
                **outcome,
                "chat_id": saved["id"],
                "model": used_model,
                "title": saved.get("title") or "",
                "dataset": dataset,
                "replaced": replace_last,
            })
            return
        if path == "/api/chats":
            if str(body.get("action") or "") != "delete":
                self._json({"error": "Not found"}, 404)
                return
            chat_id = str(body.get("id") or "").strip()
            if not CHATS.delete(chat_id):
                self._json({"error": "That chat is not saved."}, 404)
                return
            self._json({"chats": CHATS.list_public()})
            return
        if path == "/api/evals":
            action = str(body.get("action") or "")
            if action == "start":
                if not scenarios():
                    self._json({"error": "This survey has no evaluation questions. Switch to the UDS advantage survey to run them."}, 400)
                    return
                chosen = _clean_models(body.get("models"))
                if isinstance(chosen, str):
                    self._json({"error": chosen}, 400)
                    return
                self._json(EVALS.start(chosen))
                return
            if action == "sample":
                run_id = str(body.get("id") or "").strip()
                scenario_id = str(body.get("scenario") or "").strip()
                if scenario_by_id(scenario_id) is None:
                    self._json({"error": "That question is not in the evaluation set."}, 400)
                    return
                model = str(body.get("model") or "").strip()
                use_model = bool(body.get("use_model")) and model != FILTERED
                if use_model and not model:
                    self._json({"error": "Choose a model."}, 400)
                    return
                settings = load_settings()
                if use_model and not settings.get("api_key"):
                    self._json({"error": "Save an LLM key in Library before scoring a model."}, 400)
                    return
                _, records = LIBRARY.snapshot()
                try:
                    sample = run_sample(
                        records,
                        scenario_id,
                        settings,
                        model=model or FILTERED,
                        use_model=use_model,
                    )
                except KeyError:
                    self._json({"error": "That question is not in the evaluation set."}, 400)
                    return
                run = EVALS.add_sample(run_id, sample)
                if run is None:
                    self._json({"error": "That evaluation is not saved."}, 404)
                    return
                self._json({"sample": sample, "run": EVALS.summary(run)})
                return
            self._json({"error": "Not found"}, 404)
            return
        if path == "/api/library":
            csv_text = str(body.get("csv") or "")
            name = Path(str(body.get("name") or "upload.csv")).name
            if not csv_text.strip():
                self._json({"error": "Choose a CSV file."}, 400)
                return
            try:
                self._json(LIBRARY.replace(name, csv_text))
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
            return
        if path == "/api/datasets":
            dataset_id = str(body.get("id") or "").strip()
            if not dataset_id:
                self._json({"error": "Choose a dataset."}, 400)
                return
            try:
                library = LIBRARY.switch(dataset_id)
            except (OSError, ValueError) as exc:
                self._json({"error": str(exc)}, 400)
                return
            self._json({**datasets_payload(), "library": library})
            return
        if path == "/api/themes":
            action = str(body.get("action") or "")
            try:
                if action == "suggest":
                    self._json(themes_payload(refresh=True))
                elif action == "preview":
                    _, records = LIBRARY.snapshot()
                    total, hits = themes.count(records, [str(word) for word in body.get("keywords") or []])
                    self._json({"count": total, "quotes": themes.sample_quotes(hits)})
                elif action == "save":
                    self._json(save_themes(body.get("decisions") or []))
                elif action == "name":
                    self._json(name_theme(body))
                else:
                    self._json({"error": "Unknown theme action."}, 400)
            except Exception as exc:  # noqa: BLE001 — plain message to the screen
                message = str(exc) if isinstance(exc, ValueError) else failure_reason(exc, load_settings())
                self._json({"error": message}, 400)
            return
        if path == "/api/survey":
            action = str(body.get("action") or "create")
            try:
                if action == "create":
                    self._json(create_survey(body))
                elif action == "delete":
                    self._json(delete_survey(str(body.get("id") or "")))
                elif action == "cancel":
                    self._json(cancel_upload(str(body.get("upload") or "")))
                else:
                    self._json({"error": "Unknown survey action."}, 400)
            except (OSError, ValueError) as exc:
                self._json({"error": str(exc)}, 400)
            return
        if path == "/api/settings":
            self._json(save_settings(body))
            return
        if path == "/api/connections":
            action = str(body.get("action") or "")
            try:
                if action == "add":
                    result = CONNECTIONS.add(
                        str(body.get("name") or ""),
                        str(body.get("base_url") or ""),
                        str(body.get("model") or ""),
                        str(body.get("api_key") or ""),
                    )
                elif action == "edit":
                    result = CONNECTIONS.edit(
                        str(body.get("id") or ""),
                        name=body.get("name"),
                        base_url=body.get("base_url"),
                        model=body.get("model"),
                        api_key=body.get("api_key"),
                        clear_key=body.get("clear_key"),
                    )
                elif action == "delete":
                    result = CONNECTIONS.delete(str(body.get("id") or ""))
                elif action == "activate":
                    result = CONNECTIONS.activate(str(body.get("id") or ""))
                else:
                    self._json({"error": "Not found"}, 404)
                    return
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
                return
            self._json(result)
            return
        self._json({"error": "Not found"}, 404)

    def _upload(self, length: int, query: dict) -> None:
        """A raw CSV or XLSX body (?name=file.xlsx), stored under data/uploads/<id>/."""
        name = Path((query.get("name") or [""])[0]).name
        try:
            uploads.check_size(length)
        except uploads.UploadError as exc:
            self.close_connection = True
            self._json({"error": str(exc)}, 413)
            return
        data = self.rfile.read(length) if length else b""
        try:
            saved = uploads.save(name, data)
        except uploads.UploadError as exc:
            self._json({"error": str(exc)}, 400)
            return
        columns, rows = saved.pop("table")
        self._json({**saved, "mapping": mapping.propose(columns, rows), "roles": mapping.ROLES,
                    "question_types": QUESTION_TYPE_LABELS})

    def _file(self, path: str) -> None:
        relative = "index.html" if path in {"", "/"} else path.split("?", 1)[0].lstrip("/")
        target = (WEB / relative).resolve()
        if WEB not in target.parents and target != WEB:
            self._json({"error": "Not found"}, 404)
            return
        if not target.is_file():
            self._json({"error": "Not found"}, 404)
            return
        kind = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
        }.get(target.suffix, "application/octet-stream")
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.address_string()} {fmt % args}")


def main() -> None:
    _env_embeddings()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    name, records = LIBRARY.snapshot()
    print(f"Library: {name} ({len(records):,} comments)")
    print(f"Open http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
