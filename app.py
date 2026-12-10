"""Chat frontend for the UDS advantage-question comments.

Run from the repo root:

    python3 app.py

Then open http://127.0.0.1:8787
"""

from __future__ import annotations

import csv
import io
import json
import threading
import urllib.error
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from pipeline.chat import chat_title, reply
from pipeline.corpus import DATA_PATH, QUESTION, load, load_reader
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
        with self._switch:
            item = DATASETS.find(dataset_id)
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

    def _remember(self, dataset_id: str) -> None:
        DATA.mkdir(exist_ok=True)
        DATASET_CHOICE.write_text(json.dumps({"id": dataset_id}), encoding="utf-8")


def datasets_payload() -> dict:
    return {"current": LIBRARY.current(), "datasets": [public_dataset(item) for item in DATASETS.scan()]}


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


def load_settings() -> dict:
    settings = dict(DEFAULT_SETTINGS)
    env = load_env(ROOT / ".env")
    key = next((env[name] for name in ENV_KEY_NAMES if env.get(name)), "")
    if key:
        settings["api_key"] = key
        settings["base_url"] = (
            env.get("LLM_BASE_URL")
            or env.get("ANTHROPIC_BASE_URL")
            or "https://api-llm.dashlab.studio/v1"
        ).rstrip("/")
        settings["model"] = env.get("LLM_MODEL") or env.get("ANTHROPIC_MODEL") or "gemma4:31b"
    if env.get("LLM_PLANNER"):
        settings["planner"] = env["LLM_PLANNER"].strip().lower()
    if SETTINGS_PATH.is_file():
        stored = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        settings.update({key: stored.get(key, settings[key]) for key in settings})
    return settings


def save_settings(incoming: dict) -> dict:
    current = load_settings()
    if incoming.get("clear_key"):
        current["api_key"] = ""
    elif str(incoming.get("api_key") or "").strip():
        current["api_key"] = str(incoming["api_key"]).strip()
    if incoming.get("base_url"):
        current["base_url"] = str(incoming["base_url"]).strip().rstrip("/")
    if incoming.get("model"):
        current["model"] = str(incoming["model"]).strip()
    DATA.mkdir(exist_ok=True)
    stored = {key: value for key, value in current.items() if key != "planner"}
    SETTINGS_PATH.write_text(json.dumps(stored), encoding="utf-8")
    return public_settings(current)


def public_settings(settings: dict | None = None) -> dict:
    settings = settings or load_settings()
    return {
        "has_key": bool(settings.get("api_key")),
        "base_url": settings.get("base_url") or DEFAULT_SETTINGS["base_url"],
        "model": settings.get("model") or DEFAULT_SETTINGS["model"],
        "planner": settings.get("planner") or DEFAULT_SETTINGS["planner"],
        "keys": key_inventory(settings.get("api_key") or ""),
    }


def key_inventory(active: str) -> list[dict]:
    """Where keys are stored. Never returns a key, only its last four characters."""
    found = []
    stored = {}
    if SETTINGS_PATH.is_file():
        stored = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    if stored.get("api_key"):
        found.append(("api_key", "data/model.json", stored["api_key"]))
    env = load_env(ROOT / ".env")
    found += [(name, ".env", env[name]) for name in ENV_KEY_NAMES if env.get(name)]
    rows = []
    in_use = False
    for name, source, value in found:
        current = bool(active) and value == active and not in_use
        in_use = in_use or current
        rows.append({
            "name": name,
            "source": source,
            "hint": value[-4:] if len(value) >= 12 else "",
            "in_use": current,
        })
    return rows


def list_models(settings: dict, *, fetch=None, load_cache=None, save_cache=None) -> dict:
    """Menu of models the saved endpoint can run.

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
        "question": QUESTION,
        "n": len(records),
        "buckets": {bucket: counts[bucket] for bucket in BUCKET_LABELS},
        "bucket_labels": BUCKET_LABELS,
        "preview": preview,
        "model": public_settings(),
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
                    "runs": EVALS.list_public(),
                }
            )
            return
        self._file(path)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > 20_000_000:
            self._json({"error": "That file is too large."}, 400)
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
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
            dataset, records = LIBRARY.snapshot()
            outcome = reply(records, message, settings)
            chat_id = str(body.get("chat_id") or "").strip() or None
            saved = CHATS.append_turn(chat_id, message, outcome, settings.get("model") or model, dataset)
            if len(saved.get("messages") or []) == 2:

                def _title_later(chat_id: str, question: str, answer: str, call: dict) -> None:
                    title = chat_title(question, answer, call)
                    if title:
                        CHATS.set_title(chat_id, title)

                threading.Thread(
                    target=_title_later,
                    args=(saved["id"], message, outcome.get("text") or "", dict(settings)),
                    daemon=True,
                ).start()
            self._json({
                **outcome,
                "chat_id": saved["id"],
                "model": settings.get("model") or model,
                "title": saved.get("title") or "",
                "dataset": dataset,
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
        if path == "/api/settings":
            self._json(save_settings(body))
            return
        self._json({"error": "Not found"}, 404)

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
