"""Dataset profiles: everything specific to one survey lives in profiles/<id>.json.

The parser, counts, planner, and copy read the survey question, columns, groups,
years, reasons, refusal text, and sample questions through the active profile.
The UDS advantage profile is the default. Standard library only.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = ROOT / "profiles"  # built-in profiles, committed
SAVED_DIR = ROOT / "data" / "profiles"  # profiles made in the app, git-ignored
DEFAULT_ID = "uds_advantage"

QUESTION_TYPES = ("yes_no_explain", "open", "rating_explain")

# Field: (type, what it is), so a missing or wrong field gets a plain message.
REQUIRED: dict[str, tuple[type | tuple, str]] = {
    "id": (str, "a short id"),
    "name": (str, "a display name"),
    "survey_question": (str, "the survey question text"),
    "question_type": (str, "the question type"),
    "allow_sensitive_fields": (bool, "true or false for race, gender, and similar columns"),
    "columns": (dict, "the column names to look for"),
    "years": (dict, "the first and last year"),
    "colleges": (list, "the colleges (may be empty)"),
    "campuses": (list, "the campuses (may be empty)"),
    "levels": (dict, "the student levels"),
    "themes": (list, "the reasons to count (may be empty)"),
    "refusals": (dict, "the refusal notes"),
    "refusal_lines": (dict, "the refusal first sentences"),
    "sample_questions": (list, "the start-screen questions"),
}


class ProfileError(ValueError):
    """A profile file that cannot be used, with a plain reason."""


def validate(data, source: str = "profile") -> dict:
    if not isinstance(data, dict):
        raise ProfileError(f"The {source} is not a JSON object.")
    for field, (kind, meaning) in REQUIRED.items():
        if field not in data:
            raise ProfileError(f"The {source} is missing the required field “{field}” ({meaning}).")
        if not isinstance(data[field], kind) or (kind is int and isinstance(data[field], bool)):
            raise ProfileError(f"The {source} field “{field}” has the wrong type; it should be {meaning}.")
    if data["question_type"] not in QUESTION_TYPES:
        raise ProfileError(
            f"The {source} question_type is “{data['question_type']}”; use one of {', '.join(QUESTION_TYPES)}."
        )
    years = data["years"]
    for key in ("first", "last"):
        if not isinstance(years.get(key), int):
            raise ProfileError(f"The {source} years needs a whole-number “{key}” year.")
    if years["first"] > years["last"]:
        raise ProfileError(f"The {source} first year comes after its last year.")
    for index, theme in enumerate(data["themes"]):
        if not isinstance(theme, dict) or not theme.get("id") or not theme.get("label") or not isinstance(theme.get("patterns"), list):
            raise ProfileError(f"The {source} theme number {index + 1} needs an id, a label, and a list of patterns.")
    for index, college in enumerate(data["colleges"]):
        if not isinstance(college, dict) or not college.get("name") or not isinstance(college.get("aliases"), list):
            raise ProfileError(f"The {source} college number {index + 1} needs a name and a list of aliases.")
    for index, campus in enumerate(data["campuses"]):
        if not isinstance(campus, dict) or not campus.get("label") or not campus.get("alias"):
            raise ProfileError(f"The {source} campus number {index + 1} needs a label and an alias.")
    return data


def load_file(path: Path | str) -> dict:
    path = Path(path)
    name = f"profile {path.name}"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ProfileError(f"The {name} was not found.") from None
    except OSError as exc:
        raise ProfileError(f"The {name} could not be read ({exc.strerror or exc}).") from None
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ProfileError(f"The {name} is not valid JSON (line {getattr(exc, 'lineno', '?')}).") from None
    return validate(data, name)


def path_for(profile_id: str, folder: Path | None = None) -> Path:
    safe = "".join(ch for ch in profile_id if ch.isalnum() or ch in "-_")
    if not safe:
        raise ProfileError("A profile id needs letters or digits.")
    return (folder or PROFILES_DIR) / f"{safe}.json"


def load(profile_id: str = DEFAULT_ID, folder: Path | None = None) -> dict:
    """A profile by id: the folder given, else a saved profile, else a built-in one."""
    if folder is not None:
        return load_file(path_for(profile_id, folder))
    saved = path_for(profile_id, SAVED_DIR)
    return load_file(saved if saved.exists() else path_for(profile_id, PROFILES_DIR))


def available() -> list[dict]:
    """Every loadable profile as {id, name, built_in}; one that fails to load is skipped."""
    found, seen = [], set()
    for folder, built_in in ((SAVED_DIR, False), (PROFILES_DIR, True)):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.json")):
            try:
                profile = load_file(path)
            except ProfileError:
                continue
            if profile["id"] not in seen:
                seen.add(profile["id"])
                found.append({"id": profile["id"], "name": profile["name"], "built_in": built_in})
    return found


_lock = threading.Lock()
_active: dict | None = None
_listeners: list[Callable[[dict], None]] = []


def active() -> dict:
    global _active
    if _active is None:
        with _lock:
            if _active is None:
                _active = load(DEFAULT_ID)
    return _active


def on_change(listener: Callable[[dict], None]) -> None:
    """Call listener with each newly activated profile (modules rebuild their tables)."""
    _listeners.append(listener)


def activate(profile: dict) -> dict:
    """Make a validated profile the active one and let every module rebuild from it."""
    global _active
    validate(profile, f"profile {profile.get('id', '')}" if isinstance(profile, dict) else "profile")
    with _lock:
        _active = profile
    for listener in list(_listeners):
        listener(profile)
    return profile


def reword(text: str, profile: dict | None = None) -> str:
    """Swap the advantage survey's words in generated copy ("students", "advantage")
    for the profile's own ("people", "theme"). A profile with no wording is unchanged."""
    import re

    words = (profile or active()).get("wording") or {}
    if not words or not text:
        return text
    for old, new in words.items():
        text = re.sub(rf"\b{re.escape(old)}\b", new, text)
        text = re.sub(rf"\b{re.escape(old.capitalize())}\b", new.capitalize(), text)
    return text


def render(template: str, profile: dict | None = None, **extra) -> str:
    """Fill {first}, {last}, {example_split}, {cant} and any extra names in a profile string."""
    profile = profile or active()
    years = profile["years"]
    values = {
        "first": years["first"],
        "last": years["last"],
        "example_split": years.get("example_split", years["first"]),
        **extra,
    }
    return template.format(**values)
