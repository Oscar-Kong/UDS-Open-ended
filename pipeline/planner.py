"""Read a question into a query plan with an LLM. The model never sees a comment.

The plan names only groups, years, reasons, and topic words from fixed lists.
Every field is checked against those lists and against the question text, so a
group or year the question does not name is dropped. Any failure returns no
plan, and the caller keeps the rule parser's reading.

    python3 pipeline/planner.py "how do khoury and enginering students compare"
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import answer as _answer  # noqa: E402
from pipeline import profiles  # noqa: E402
from pipeline.answer import (  # noqa: E402
    _REQUEST_WORDS,
    _distance_at_most,
    _focus_themes,
    _fold_marks,
    _leftover,
    _parse,
    _short,
    vocabulary,
)
from pipeline.corpus import survey_question  # noqa: E402
from pipeline.hard_filter import FUNCTION, normalize  # noqa: E402

MODES = ("themes", "stance", "compare")
TIMEOUT = 15

# Survey tables come from the active profile, read at call time so a profile
# switch takes effect. Group words are wider than the rule parser's aliases on
# purpose: they only stop a model from adding a group the question did not name.
def _levels() -> tuple[str, ...]:
    return tuple(profiles.active()["levels"].get("names") or ())


def _years() -> tuple[int, int]:
    years = profiles.active()["years"]
    return (years["first"], years["last"])


def _college_words() -> dict[str, list[str]]:
    return {college["name"]: list(college.get("planner_words") or college["aliases"]) for college in profiles.active()["colleges"]}


def _level_words() -> dict[str, list[str]]:
    return dict(profiles.active()["levels"].get("planner_words") or {})


def _theme_help() -> dict[str, str]:
    return {theme["id"]: theme.get("planner_help") or theme["label"] for theme in profiles.active()["themes"]}




_UDS_WORDING = (
    ("Each row is one graduate's comment, with college, level, campus, and graduation year",
     "Each row is one person's comment, with its groups and year"),
    ("Words like advantage, edge, perks, upper hand, benefit are the survey item itself, not a theme.\n", ""),
    ("not about Northeastern students' advantages or experience at all", "not about the survey item at all"),
)


def _system() -> str:
    """The planner prompt; for an uploaded survey, the advantage survey's wording is swapped out."""
    text = _uds_system()
    profile = profiles.active()
    if profile["id"] == profiles.DEFAULT_ID:
        return text
    for old, new in _UDS_WORDING:
        text = text.replace(old, new)
    return profiles.reword(text, profile)


def _uds_system() -> str:
    colleges = "\n".join(f'- "{name}" (also: {", ".join(aliases)})' for name, aliases in _answer.COLLEGES)
    group_hint = _group_hint()
    campuses = ", ".join(f'"{label}"' for label, _ in _answer.CAMPUSES)
    themes = "\n".join(f'- "{theme_id}": {_theme_help()[theme_id]}' for theme_id, _, _ in _answer.THEMES)
    return f"""You turn one question into a JSON query plan for a fixed survey dataset. You never see the data.

Survey item: "{survey_question()}"
Each row is one graduate's comment, with college, level, campus, and graduation year ({_years()[0]} to {_years()[1]}).

Return only one JSON object, no prose, with exactly these keys:
{{"mode": "themes", "colleges": [], "levels": [], "campuses": [], "year_from": null, "year_to": null,
"compare_years": [], "split_year": null, "themes": [], "topic_terms": [], "breakdown": null, "rank": null, "refuse": null}}

mode: "stance" for how many / what share say yes or no; "compare" when the question contrasts exactly two named groups or two periods; otherwise "themes" (what reasons or advantages students give).
colleges (exact strings, at most 2, only if the question names them; fix typos):
{colleges}
{group_hint}
levels (at most 2): "undergraduate", "graduate", "law". "graduates" that only means alumni of a year is not a level.
campuses (exact strings, at most 2): {campuses}. "Boston campus" means "Boston".
Years: year_from / year_to filter a range (after 2020 means year_from 2021; since 2020 means 2020; before 2020 means year_to 2019).
compare_years: two single years when the question compares those two years.
split_year: for "what changed" with one year, the first year of the later period (after 2020 -> 2021; before 2020 -> 2020). Leave year_from and year_to null then.
themes (ids, only reasons the question asks about; synonyms count):
{themes}
Words like advantage, edge, perks, upper hand, benefit are the survey item itself, not a theme.
topic_terms: up to 3 words copied from the question for a topic that no theme covers (for example salary, employers, pay). Correct spelling. Never generic words. If a theme covers the topic (price is cost, job hunting is career), use the theme and leave topic_terms empty; comments must contain every topic term, so extra terms shrink the answer.
breakdown: "college", "year", "level", or "campus" when the question asks which of those groups, or asks for all of them, without naming two specific ones ("which college had the most responses", "by college"). Otherwise null.
rank: "count" when that breakdown asks who had the most or fewest responses or comments; "yes" when it asks who said yes most; null otherwise.
refuse: null, or one of "off_topic" (not about Northeastern students' advantages or experience at all), "no_field" (asks about a kind of student the file has no field for, such as international, first-generation, transfer, athletes, women, or a race), "needs_two_groups" (asks to compare two groups but names neither group nor a breakdown), "needs_year" (asks what changed with no year), "outside_years" (names a year outside {_years()[0]} to {_years()[1]}). Do not refuse when breakdown is set.
For a question with several parts, plan the main part. A vague question about the survey is mode "themes" with empty lists."""


def needs_plan(question: str, result: dict, records=None) -> bool:
    """Hybrid trigger: the rules refused (other than a year outside the file), fell back to
    word mentions, or left a word they could not place, such as "campus" or a typo."""
    if result.get("error"):
        return False
    if result.get("mode") == "breakdown":
        return False  # the rules read the grouping; a plan would only turn it back into a refusal
    if result.get("mode") == "unsupported":
        return result.get("note") != _answer.REFUSALS["outside_years"]
    if result.get("basis") == "mentions":
        return True
    parsed = _parse(question, vocabulary(records) if records else None)
    focus = _focus_themes(parsed["normalized"])
    return bool(_leftover(parsed["normalized"], focus, parsed["residual"]))


def can_replace(result: dict, plan: dict) -> bool:
    """A plan that names nothing (no group, year, reason, topic, or refusal) cannot overturn a
    rules refusal. Otherwise a nonsense question would get the whole-file summary."""
    if result.get("mode") != "unsupported":
        return True
    keys = ("colleges", "levels", "campuses", "year_from", "year_to", "compare_years", "split_year", "themes", "topic_terms", "breakdown", "rank", "refuse")
    return any(plan.get(key) for key in keys)


def plan_question(question: str, settings: dict, *, timeout: int = TIMEOUT) -> tuple[dict | None, dict]:
    """A validated plan, or None with the reason in meta. One call, no retry."""
    from pipeline.chat import _post

    meta: dict = {"ok": False, "dropped": [], "error": "", "seconds": 0.0}
    if not (settings.get("api_key") or "").strip():
        meta["error"] = "no key"
        return None, meta
    started = time.monotonic()
    try:
        text = _post(_system(), "Question: " + question.strip()[:600], settings, max_tokens=300, timeout=timeout, temperature=0)
    except Exception as exc:  # noqa: BLE001 — any failure keeps the rule reading
        meta["seconds"] = round(time.monotonic() - started, 2)
        meta["error"] = str(exc)[:160]
        return None, meta
    meta["seconds"] = round(time.monotonic() - started, 2)
    meta["raw"] = text[:600]
    raw = _json_object(text)
    if raw is None:
        meta["error"] = "not JSON"
        return None, meta
    plan, dropped = validate(raw, question)
    meta["dropped"] = dropped
    meta["ok"] = True
    return plan, meta


def _json_object(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def validate(raw: dict, question: str) -> tuple[dict, list[str]]:
    """Keep only allowed values that the question itself names. Returns the plan and what was dropped."""
    tokens = normalize(_fold_marks(question)).split()
    dropped: list[str] = []

    mode = raw.get("mode") if raw.get("mode") in MODES else "themes"
    if raw.get("mode") not in MODES:
        dropped.append(f"mode {raw.get('mode')!r}")

    colleges = []
    for value in _strings(raw.get("colleges")):
        name = _college(value)
        if name is None:
            dropped.append(f"college {value!r} is not in the list")
        elif not _answer.college_named(name, question):
            dropped.append(f"college {_short(name)} is not in the question")
        elif name not in colleges:
            colleges.append(name)

    levels = []
    for value in _strings(raw.get("levels")):
        level = value.lower().rstrip("s")
        if level not in _levels():
            dropped.append(f"level {value!r} is not in the list")
        elif not _named(_level_words()[level], tokens):
            dropped.append(f"level {level} is not in the question")
        elif level not in levels:
            levels.append(level)

    campuses = []
    for value in _strings(raw.get("campuses")):
        found = next(
            ((label, alias) for label, alias in _answer.CAMPUSES if value.lower() in {label.lower(), alias, label.split(",")[0].lower()}),
            None,
        )
        if found is None:
            dropped.append(f"campus {value!r} is not in the list")
        elif not _named([found[1]], tokens):
            dropped.append(f"campus {found[0]} is not in the question")
        elif found[0] not in campuses:
            campuses.append(found[0])

    # Two groups are shown in the order the question names them, as the rules do.
    colleges.sort(key=lambda name: _first_at(_college_words()[name] + [a for n, al in _answer.COLLEGES if n == name for a in al], tokens))
    levels.sort(key=lambda level: _first_at(_level_words()[level], tokens))
    campuses.sort(key=lambda label: _first_at([alias for l, alias in _answer.CAMPUSES if l == label], tokens))

    written = [int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", question or "")]

    def year(value, name: str) -> int | None:
        if value is None or value == "":
            return None
        try:
            number = int(value)
        except (TypeError, ValueError):
            dropped.append(f"{name} {value!r} is not a year")
            return None
        if not _years()[0] <= number <= _years()[1]:
            dropped.append(f"{name} {number} is outside {_years()[0]}–{_years()[1]}")
            return None
        if not any(abs(number - seen) <= 1 for seen in written):
            dropped.append(f"{name} {number} is not in the question")
            return None
        return number

    year_from = year(raw.get("year_from"), "year_from")
    year_to = year(raw.get("year_to"), "year_to")
    if year_from and year_to and year_from > year_to:
        dropped.append("year_from is after year_to")
        year_from = year_to = None
    pair = [y for y in (year(v, "compare_years") for v in (raw.get("compare_years") or [])[:2]) if y]
    pair = sorted(set(pair)) if len(set(pair)) == 2 else []
    split_year = year(raw.get("split_year"), "split_year")
    if split_year is not None and split_year <= _years()[0]:
        dropped.append(f"split_year {split_year} leaves no earlier period")
        split_year = None
    if pair:
        year_from = year_to = split_year = None
    elif split_year is not None:
        year_from = None

    themes = []
    for value in _strings(raw.get("themes")):
        if value in {theme_id for theme_id, _, _ in _answer.THEMES} and value not in themes:
            themes.append(value)
        elif value not in themes:
            dropped.append(f"theme {value!r} is not in the list")

    terms = []
    for value in _strings(raw.get("topic_terms")):
        for term in normalize(value).split():
            theme = next((theme_id for theme_id, _, patterns in _answer.COMPILED if any(p.search(term) for p in patterns)), None)
            if theme:
                if theme not in themes:
                    themes.append(theme)
                continue
            if len(term) < 3 or term in _answer.META_WORDS or term in FUNCTION or term in _REQUEST_WORDS or term.isdigit():
                continue
            if _generic(term):
                continue
            if not _named([term], tokens):
                dropped.append(f"topic {term!r} is not in the question")
                continue
            if term not in terms:
                terms.append(term)
    terms = terms[:3]
    if terms:
        # A topic search keeps only comments that also hit every focus theme, so a theme
        # the model inferred (employers -> career) would undercount the mentions.
        text = " ".join(tokens)
        for theme_id, _, patterns in _answer.COMPILED:
            if theme_id in themes and not any(pattern.search(text) for pattern in patterns):
                themes.remove(theme_id)
                dropped.append(f"theme {theme_id} would narrow the {' '.join(terms)} mentions")

    breakdown = raw.get("breakdown")
    group_nouns = {noun for names in _answer._BREAKDOWN_NOUNS.values() for noun in names}
    if breakdown in (None, "", "null", "none"):
        breakdown = None
    elif breakdown not in {"college", "year", "level", "campus"}:
        dropped.append(f"breakdown {breakdown!r} is not a grouping")
        breakdown = None
    elif not _named(list(group_nouns), tokens):
        dropped.append(f"breakdown {breakdown} is not in the question")
        breakdown = None
    rank = raw.get("rank")
    if rank in (None, "", "null", "none"):
        rank = None
    elif rank not in {"count", "yes", "no"}:
        dropped.append(f"rank {rank!r} is not a measure")
        rank = None
    elif breakdown is None:
        dropped.append(f"rank {rank} without a breakdown")
        rank = None

    refuse = raw.get("refuse")
    if refuse in (None, "", "null", "none"):
        refuse = None
    elif refuse not in _answer.REFUSALS:
        dropped.append(f"refuse {refuse!r} is not in the list")
        refuse = None
    elif refuse == "outside_years" and not any(not _years()[0] <= y <= _years()[1] for y in written):
        dropped.append("refuse outside_years with no such year in the question")
        refuse = None

    plan = {
        "mode": mode,
        "colleges": colleges[:2],
        "levels": levels[:2],
        "campuses": campuses[:2],
        "year_from": year_from,
        "year_to": year_to,
        "compare_years": pair,
        "split_year": split_year,
        "themes": themes[:3],
        "topic_terms": terms,
        "breakdown": breakdown,
        "rank": rank,
        "refuse": None if breakdown and refuse == "needs_two_groups" else refuse,
    }
    return plan, dropped


# Words a model tends to file as a topic that only restate the survey item.
_GENERIC = {
    "edge", "perk", "perks", "upper", "hand", "advantaged", "advantageous", "benefit", "benefits",
    "thoughts", "thought", "opinion", "feel", "feelings", "experience", "experiences", "value",
    "worth", "outcome", "outcomes", "success", "unique", "special", "better", "superior",
}


def _generic(term: str) -> bool:
    return term in _GENERIC


def _strings(value) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()][:4]


def _college(value: str) -> str | None:
    folded = normalize(_fold_marks(value))
    for name, aliases in _answer.COLLEGES:
        prepared = {normalize(_fold_marks(alias)) for alias in aliases}
        if folded == normalize(_fold_marks(name)) or folded in prepared or folded == normalize(_short(name)):
            return name
    return None


def _group_hint() -> str:
    """How a short word names a college only when the question uses it as the group."""
    lines = []
    for name, words in _answer.GROUP_ONLY.items():
        sample = words[0]
        lines.append(
            f'"{sample}" is "{_short(name)}" only when it names the group of students '
            f'("{sample} students", "the {sample} college", "{sample} and" another college). '
            f'"about {sample}" is a topic, not the college.'
        )
    return "\n".join(lines)


def _named(words: list[str], tokens: list[str]) -> bool:
    """True when every word of some alias is in the question, allowing a typo or two in long words."""
    for alias in words:
        parts = normalize(_fold_marks(alias)).split()
        if parts and all(any(_close(part, token) for token in tokens) for part in parts):
            return True
    return False


def _first_at(words: list[str], tokens: list[str]) -> int:
    spots = [
        index
        for alias in words
        for part in normalize(_fold_marks(alias)).split()[:1]
        for index, token in enumerate(tokens)
        if _close(part, token)
    ]
    return min(spots, default=len(tokens))


def _close(word: str, token: str) -> bool:
    if word == token:
        return True
    if len(word) < 5 or len(token) < 4:
        return False
    if token.startswith(word) or word.startswith(token):
        return True
    return _distance_at_most(word, token, 1 if len(word) < 7 else 2) is not None


def main() -> int:
    from app import load_settings

    question = " ".join(sys.argv[1:]) or "how do khoury and enginering students compare"
    plan, meta = plan_question(question, load_settings())
    meta.pop("raw", None)
    print(json.dumps({"plan": plan, "meta": meta}, indent=2))
    return 0 if plan is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
