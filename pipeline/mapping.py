"""Column mapping for an uploaded survey, and the profile built from it.

propose() guesses what each column is from its name and sample values; the
person confirms on the mapping screen. build_profile() turns the confirmed
choices into a dataset profile (saved under data/profiles/, git-ignored).
Columns whose names look like race, gender, ethnicity or sex are never loaded
into records unless the profile allows sensitive fields. Standard library only.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pipeline import profiles

ROLES = {
    "comment": "Comment (the written answers)",
    "id": "Response id",
    "year": "Year",
    "college": "Group 1 (such as college or school)",
    "level": "Group 2 (such as level or program)",
    "campus": "Group 3 (such as campus or site)",
    "rating": "Rating (a number such as 1 to 5)",
    "ignore": "Do not use",
}
GROUP_ROLES = ("college", "level", "campus")
SINGLE_ROLES = ("comment", "id", "year", "rating") + GROUP_ROLES

_SENSITIVE = re.compile(r"race|racial|ethnic|gender|\bsex\b|^sex|sexual|pronoun|hispanic|latin[aox]", re.I)
_GROUP_HINTS = {
    "college": re.compile(r"college|school|faculty|department|dept|division|major", re.I),
    "level": re.compile(r"level|program|degree|class|cohort|status|role|type", re.I),
    "campus": re.compile(r"campus|site|location|region|city|building|hall", re.I),
}
_WORDS = re.compile(r"[A-Za-zÀ-ÿ']{2,}")
_GROUP_MAX_VALUES = 20


class MappingError(ValueError):
    """A mapping that cannot be used, with a plain reason."""


def is_sensitive(column: str) -> bool:
    return bool(_SENSITIVE.search(column or ""))


def _filled(rows: list[dict], column: str) -> list[str]:
    return [row.get(column, "").strip() for row in rows if (row.get(column) or "").strip()]


def _samples(values: list[str], limit: int = 3) -> list[str]:
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value[:80])
        if len(seen) == limit:
            break
    return seen


def _is_year(values: list[str]) -> bool:
    return bool(values) and all(re.fullmatch(r"(?:19|20)\d{2}", value) for value in values)


def _is_rating(values: list[str]) -> bool:
    if not values:
        return False
    try:
        numbers = [float(value) for value in values]
    except ValueError:
        return False
    return all(0 <= number <= 10 for number in numbers) and len(set(numbers)) <= 11


def propose(columns: list[str], rows: list[dict]) -> list[dict]:
    """Each column with sample values and a best guess at its role, with the reason in plain words."""
    from pipeline.uploads import text_columns

    comments = text_columns(columns, rows)
    taken: set[str] = set()
    out = []
    for column in columns:
        values = _filled(rows, column)
        distinct = len(set(values))
        guess, why = "ignore", "Not needed for counting."
        lowered = column.lower()
        if is_sensitive(column):
            guess, why = "ignore", "Looks like race, gender, ethnicity or sex. Not loaded."
        elif not values:
            why = "This column is empty."
        elif comments and column == comments[0] and "comment" not in taken:
            guess, why = "comment", "The longest written answers."
        elif "id" not in taken and (re.search(r"(^|[^a-z])id$|^id|respid|responseid", lowered.replace(" ", "")) or (
            distinct == len(values) == len(rows) and all(value.isdigit() for value in values)
        )):
            guess, why = "id", "One different value per row."
        elif "year" not in taken and ("year" in lowered or _is_year(values)) and _is_year(values):
            guess, why = "year", "Four-digit years."
        elif "rating" not in taken and (re.search(r"rating|score|stars|scale", lowered) or (
            distinct <= 5 and _is_rating(values))) and _is_rating(values):
            guess, why = "rating", "Small whole numbers, such as 1 to 5."
        elif distinct <= _GROUP_MAX_VALUES and distinct < max(2, len(values)) and not re.search(r"date|time|submitted", lowered):
            slot = next((role for role in GROUP_ROLES if role not in taken and _GROUP_HINTS[role].search(column)), None)
            slot = slot or next((role for role in GROUP_ROLES if role not in taken), None)
            if slot:
                guess, why = slot, f"{distinct} different values; can split the comments into groups."
        if guess != "ignore":
            taken.add(guess)
        out.append(
            {
                "column": column,
                "samples": _samples(values),
                "filled": len(values),
                "distinct": distinct,
                "guess": guess,
                "why": why,
                "sensitive": is_sensitive(column),
            }
        )
    return out


def check(choices: dict[str, str], columns: list[str], allow_sensitive: bool = False) -> dict[str, str]:
    """Role -> column for the confirmed choices, or a plain MappingError."""
    chosen: dict[str, str] = {}
    for column, role in choices.items():
        if column not in columns:
            raise MappingError(f"The column “{column}” is not in this file.")
        if role not in ROLES:
            raise MappingError(f"“{role}” is not a column role.")
        if role == "ignore":
            continue
        if is_sensitive(column) and not allow_sensitive:
            raise MappingError(
                f"“{column}” looks like race, gender, ethnicity or sex. This survey's profile does not allow "
                "those columns, so it is not loaded. Set it to “Do not use”."
            )
        if role in chosen:
            raise MappingError(f"Both “{chosen[role]}” and “{column}” are set to {ROLES[role]}. Pick one.")
        chosen[role] = column
    if "comment" not in chosen:
        raise MappingError("Choose the column that holds the written comments.")
    return chosen


def _slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return value[:40] or "survey"


def _college_aliases(name: str) -> list[str]:
    lowered = re.sub(r"[^a-z0-9 ]", " ", name.lower())
    lowered = re.sub(r"\s+", " ", lowered).strip()
    aliases = [lowered]
    short = re.sub(r"^(?:the )?(?:college|school|faculty|department|division) of (?:the )?", "", lowered)
    if short != lowered and len(short) >= 3:
        aliases.append(short)
    return aliases


def _stop_words(question: str) -> list[str]:
    from pipeline.hard_filter import FUNCTION

    words = {word.lower() for word in _WORDS.findall(question or "")}
    return sorted(word for word in words if len(word) >= 4 and word not in FUNCTION)


def _samples_for(question_type: str, topic: str, group_noun: str, has_year: bool) -> list[dict]:
    groups = [
        {"heading": "No chart", "questions": [f"What do people say about {topic}?"]},
    ]
    if question_type == "yes_no_explain":
        groups.insert(0, {"heading": "Donut chart", "questions": ["How many say yes, and how many say no?"]})
    if question_type == "rating_explain":
        groups.insert(0, {"heading": "No chart", "questions": ["What is the average rating?", "What do low raters say?"]})
    groups.append({"heading": "Bar chart", "questions": ["What are the main themes?"]})
    if group_noun:
        groups.append({"heading": "Table", "questions": [f"Compare by {group_noun}"]})
    if has_year:
        groups.append({"heading": "Line graph", "questions": ["Compare by year"]})
    return groups


def build_profile(
    *,
    upload: dict,
    columns: list[str],
    rows: list[dict],
    choices: dict[str, str],
    name: str,
    survey_question: str,
    question_type: str,
    allow_sensitive: bool = False,
) -> dict:
    """A validated profile for an uploaded survey from the confirmed column choices."""
    name = (name or "").strip() or Path(upload.get("name") or "Survey").stem
    survey_question = (survey_question or "").strip()
    if not survey_question:
        raise MappingError("Type the survey question the comments answer.")
    if question_type not in profiles.QUESTION_TYPES:
        raise MappingError("Choose the question type: yes/no + explain, open question, or rating + explain.")
    chosen = check(choices, columns, allow_sensitive)
    if question_type == "rating_explain" and "rating" not in chosen:
        raise MappingError("A rating + explain survey needs the rating column. Set one column to Rating.")
    base = profiles.load(profiles.DEFAULT_ID)
    years = sorted({int(value) for value in _filled(rows, chosen["year"]) if re.fullmatch(r"\d{4}", value)}) if "year" in chosen else []
    this_year = datetime.now(timezone.utc).year
    first, last = (years[0], years[-1]) if years else (this_year, this_year)
    group_values = {
        role: sorted(set(_filled(rows, chosen[role])), key=str.lower) for role in GROUP_ROLES if role in chosen
    }
    nouns = {role: chosen[role] for role in GROUP_ROLES if role in chosen}
    topic = name.lower()
    first_noun = (nouns.get("college") or "").lower()
    group_list = ", ".join(sorted(nouns[role].lower() for role in nouns))
    recorded = (group_list + (", and year" if years else "")) if group_list else ("year" if years else "no groups")
    profile = {
        "id": f"{_slug(name)}_{upload['id'][:6]}",
        "name": name,
        "description": f"Uploaded from {upload.get('name', 'a file')}.",
        "survey_question": survey_question,
        "topic": topic,
        "question_type": question_type,
        "allow_sensitive_fields": bool(allow_sensitive),
        "upload": upload["id"],
        "columns": {role: [column.lower().strip()] for role, column in chosen.items()},
        "group_names": nouns,
        "sensitive_columns": [column for column in columns if is_sensitive(column)],
        "has_years": bool(years),
        "years": {"first": first, "last": last, "example_split": years[len(years) // 2] if years else first},
        "colleges": [
            {"name": value, "aliases": _college_aliases(value), "short": value, "planner_words": _college_aliases(value)}
            for value in group_values.get("college", [])
        ],
        "campuses": [{"label": value, "alias": _college_aliases(value)[0]} for value in group_values.get("campus", [])],
        "levels": {"names": [], "values": group_values.get("level", []), "law_level": False, "planner_words": {}},
        "themes": [],
        "themes_approved": False,
        "breakdown_min_comments": 5,
        "wording": {"students": "people", "student": "person", "advantages": "themes", "advantage": "theme",
                    "Northeastern": "the university"},
        "short_reason_words": [],
        "question_words": sorted(set(base.get("question_words") or []) - {"advantage", "advantages", "northeastern", "neu", "peer", "peers"}),
        "stop_words": _stop_words(survey_question),
        "unmeasured": [item for item in base.get("unmeasured") or [] if question_type != "rating_explain" or item["name"] != "score"],
        "refusals": {
            "outside_years": "The file covers {first} to {last}. No comment comes from the year named in the question.",
            "needs_year": "A change needs a year to split on, such as after {example_split}.",
            "needs_two_groups": f"A comparison needs two named groups, such as two values of {first_noun or 'a group column'} or two years.",
            "no_field": f"The file records {recorded}. It has no field for that group, so the comments cannot be split that way.",
            "off_topic": f"The survey asks: {survey_question} This question is about something the comments do not cover.",
        },
        "refusal_lines": {
            "outside_years": "{cant} the survey covers {first} to {last}, and the question names a year outside that range.",
            "needs_year": "{cant} a question about change needs a year to compare, such as after {example_split}.",
            "needs_two_groups": "{cant} a comparison needs two named groups.",
            "no_field": "{cant} the survey does not record that group.",
            "off_topic": "{cant} the question is about something the comments do not cover.",
        },
        "followups": [],
        "sample_questions": _samples_for(question_type, topic, first_noun, bool(years)),
        "placeholder": f"Ask about the {topic} comments",
        "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    return profiles.validate(profile, f"profile {profile['id']}")


def save_profile(profile: dict, folder: Path | None = None) -> Path:
    folder = folder or profiles.SAVED_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = profiles.path_for(profile["id"], folder)
    path.write_text(json.dumps(profiles.validate(profile), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def loaded_rows(profile: dict, rows: list[dict]) -> list[dict]:
    """Rows with only the mapped columns kept: sensitive and ignored columns never reach the records."""
    wanted = {names[0] for names in (profile.get("columns") or {}).values() if names}
    allow = bool(profile.get("allow_sensitive_fields"))
    kept = []
    for row in rows:
        kept.append(
            {
                column: value
                for column, value in row.items()
                if column.lower().strip() in wanted and (allow or not is_sensitive(column))
            }
        )
    return kept


def value_counts(rows: list[dict], column: str) -> Counter:
    return Counter(_filled(rows, column))
