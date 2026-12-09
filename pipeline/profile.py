"""Dataset profile defaults shared by the parser.

Phase 5 profiles extend these per dataset; until then every dataset uses the
default. Keep this module standard-library only and free of comment data.
"""
from __future__ import annotations

# Question words that are never a mention topic. "What share of students say
# Northeastern gives them an advantage?" asks for the yes/no split, not for
# comments that contain the word "gives".
QUESTION_WORDS = {
    "give", "gives", "given", "giving", "gave", "say", "says", "said", "saying",
    "think", "thinks", "thinking", "thought", "feel", "feels", "feeling", "felt",
    "believe", "believes", "believed", "share", "shares", "percent", "percentage",
    "percentages", "many", "much", "how", "what", "which", "who", "whom", "whose",
    "why", "when", "where", "show", "shows", "tell", "tells", "list", "count", "counts",
    "number", "numbers", "proportion", "proportions", "fraction", "ratio", "student",
    "students", "northeastern", "neu", "advantage", "advantages", "advantaged",
    "peers", "peer", "survey", "surveys", "comment", "comments", "commented",
    "people", "person", "anyone", "someone", "everyone", "others", "main", "reason",
    "reasons", "get", "gets", "have", "has", "had",
}

# Common English stop words.
ENGLISH_STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
    "both", "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during",
    "each", "few", "for", "from", "further", "here", "if", "in", "into", "is", "it", "its",
    "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "he", "her", "him", "his", "should", "so", "some", "such", "than",
    "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we",
    "were", "while", "will", "with", "would", "you", "your", "yours", "yourself", "i",
    "also", "really", "us", "one", "ones", "way", "ways",
}

DEFAULT_PROFILE = {
    "topic_stop_words": frozenset(QUESTION_WORDS | ENGLISH_STOP_WORDS),
}


def topic_stop_words(profile: dict | None = None) -> frozenset[str]:
    """The default stop list plus any words a dataset profile adds."""
    extra = (profile or {}).get("topic_stop_words") or ()
    return DEFAULT_PROFILE["topic_stop_words"] | frozenset(word.lower() for word in extra)


# ---- Dataset profiles (step 5a) --------------------------------------------
# Everything specific to one survey lives in a profile: the question, column
# names, groups and their aliases, years, reasons, refusal text, and sample
# questions. Built-in profiles are in profiles/; profiles made in the app are
# saved in data/profiles/ (git-ignored). Code reads them through active().

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILT_IN = ROOT / "profiles"
SAVED = ROOT / "data" / "profiles"
DEFAULT_ID = "uds_advantage"

REQUIRED = ("id", "name", "survey_question", "columns", "years")

_ACTIVE: dict = {}
_HOOKS: list = []


def validate(profile: dict) -> list[str]:
    """Problems that stop a profile from loading; an empty list means it is usable."""
    problems = []
    if not isinstance(profile, dict):
        return ["the profile is not a JSON object"]
    for key in REQUIRED:
        if not profile.get(key):
            problems.append(f"the profile has no {key}")
    columns = profile.get("columns") or {}
    if not columns.get("comment"):
        problems.append("the profile names no comment column")
    years = profile.get("years") or {}
    try:
        if int(years.get("from")) > int(years.get("to")):
            problems.append("the year range runs backwards")
    except (TypeError, ValueError):
        problems.append("the year range is not two years")
    if not str(profile.get("id") or "").replace("_", "").replace("-", "").isalnum():
        problems.append("the profile id may use only letters, digits, - and _")
    for theme in profile.get("themes") or []:
        if not theme.get("id") or not theme.get("label"):
            problems.append("a theme has no id or label")
    return problems


def with_defaults(profile: dict) -> dict:
    """Fill the optional parts a new survey may not have yet."""
    full = {
        "brief_subject": "one survey item",
        "allow_sensitive_fields": False,
        "colleges": [],
        "campuses": [],
        "levels": [],
        "law": {"enabled": False},
        "themes": [],
        "theme_words": [],
        "meta_words": [],
        "topic_stop_words": [],
        "method": "Hard filter, then counts and keyword cues.",
        "cant": "I can't answer this from these comments because",
        "refusals": {},
        "refusal_lines": {},
        "measures": [],
        "campus_caveat": {"text": "", "before_year": None},
        "planner": {},
        "followups": [],
        "sample_questions": [],
    }
    full.update(profile)
    return full


def load_file(path: Path) -> dict:
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = validate(profile)
    if problems:
        raise ValueError(f"{Path(path).name}: " + "; ".join(problems))
    return with_defaults(profile)


def available() -> list[dict]:
    """Every loadable profile, built-in first, as {id, name, built_in, path}."""
    found, seen = [], set()
    for folder, built_in in ((BUILT_IN, True), (SAVED, False)):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.json")):
            try:
                profile = load_file(path)
            except (OSError, ValueError):
                continue
            if profile["id"] in seen:
                continue
            seen.add(profile["id"])
            found.append({"id": profile["id"], "name": profile["name"], "built_in": built_in, "path": str(path)})
    return found


def get(profile_id: str) -> dict:
    for item in available():
        if item["id"] == profile_id:
            return load_file(Path(item["path"]))
    raise LookupError(f"No profile named {profile_id!r}.")


def active() -> dict:
    return _ACTIVE


def survey_question() -> str:
    return _ACTIVE.get("survey_question", "")


def on_change(hook) -> None:
    """Run hook(profile) now and whenever another profile is activated."""
    _HOOKS.append(hook)
    if _ACTIVE:
        hook(_ACTIVE)


def activate(profile: dict) -> dict:
    problems = validate(profile)
    if problems:
        raise ValueError("; ".join(problems))
    profile = with_defaults(profile)
    _ACTIVE.clear()
    _ACTIVE.update(profile)
    for hook in _HOOKS:
        hook(_ACTIVE)
    return _ACTIVE


def topic_words_for_active() -> frozenset[str]:
    return topic_stop_words(_ACTIVE)


activate(load_file(BUILT_IN / f"{DEFAULT_ID}.json"))
