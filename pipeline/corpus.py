"""Load the cleaned UDS file and apply the hard filter once."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pipeline.hard_filter import BUCKET_LABELS, REASON_LABELS, classify

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "UDS_Cleaned.csv"

from pipeline import profiles  # noqa: E402

# The survey question of the default profile. Code that may run on another
# dataset calls survey_question() instead, so it follows the active profile.
QUESTION = profiles.load(profiles.DEFAULT_ID)["survey_question"]


def survey_question() -> str:
    return profiles.active()["survey_question"]


@dataclass(frozen=True)
class Record:
    id: int
    text: str
    year: int
    college: str
    campus: str
    level: str
    degree: str
    words: int
    bucket: str
    reason: str
    stance: str | None
    normalized: str
    duplicate: bool
    rating: float | None = None

    def public(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "year": self.year,
            "college": self.college,
            "campus": self.campus,
            "level": self.level,
            "degree": self.degree,
            "words": self.words,
            "bucket": self.bucket,
            "bucket_label": BUCKET_LABELS[self.bucket],
            "reason": self.reason,
            "reason_label": REASON_LABELS[self.reason],
            "stance": self.stance,
            "duplicate": self.duplicate,
        }


def _blank(value: str | None) -> str:
    text = (value or "").strip()
    if text.lower() in {"", "nan", "none", "not available"}:
        return ""
    return text


def _pick(fieldnames: list[str], options: list[str]) -> str | None:
    lookup = {name.lower().strip(): name for name in fieldnames}
    for option in options:
        if option in lookup:
            return lookup[option]
    return None


def _columns() -> dict:
    return profiles.active().get("columns") or {}


def text_column(fieldnames: list[str], profile: dict | None = None) -> str | None:
    """Find the open-ended comment column in an imported CSV."""
    columns = (profile.get("columns") or {}) if profile else _columns()
    chosen = _pick(fieldnames, list(columns.get("text") or []))
    if chosen:
        return chosen
    hints = [hint.lower() for hint in columns.get("text_hints") or []]
    for name in fieldnames:
        lowered = name.lower()
        if any(hint in lowered for hint in hints):
            return name
    return None


def load(path: Path = DATA_PATH) -> list[Record]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return load_reader(csv.DictReader(handle))


def load_reader(reader: csv.DictReader) -> list[Record]:
    return load_rows(list(reader.fieldnames or []), reader)


def load_rows(fieldnames: list[str], rows, profile: dict | None = None) -> list[Record]:
    """Records from rows of strings, read through the active (or given) profile's columns."""
    profile = profile or profiles.active()
    columns = profile.get("columns") or {}
    yes_no = profile.get("question_type", "yes_no_explain") == "yes_no_explain"
    labels = profile.get("short_reason_words")
    labels = None if labels is None else set(labels)
    comment_field = _pick(fieldnames, list(columns.get("text") or columns.get("comment") or [])) or text_column(fieldnames, profile)
    if not comment_field:
        raise ValueError("The CSV needs a comment column, such as cleaned_text or response_text.")
    id_field = _pick(fieldnames, list(columns.get("id") or []))
    year_field = _pick(fieldnames, list(columns.get("year") or []))
    college_field = _pick(fieldnames, list(columns.get("college") or []))
    campus_field = _pick(fieldnames, list(columns.get("campus") or []))
    level_field = _pick(fieldnames, list(columns.get("level") or []))
    degree_field = _pick(fieldnames, list(columns.get("degree") or []))
    words_field = _pick(fieldnames, list(columns.get("words") or []))
    rating_field = _pick(fieldnames, list(columns.get("rating") or []))

    records: list[Record] = []
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        text = _blank(row.get(comment_field))
        if not text:
            continue
        judged = classify(text) if labels is None else classify(text, labels)
        key = judged["normalized"]
        duplicate = False
        if judged["bucket"] != "exclude" and key:
            duplicate = key in seen
            seen.add(key)
        raw_id = _blank(row.get(id_field)) if id_field else ""
        try:
            row_id = int(float(raw_id)) if raw_id else index
        except ValueError:
            row_id = index
        raw_year = _blank(row.get(year_field)) if year_field else ""
        try:
            year = int(float(raw_year)) if raw_year else 0
        except ValueError:
            year = 0
        if words_field and _blank(row.get(words_field)):
            try:
                words = int(float(row.get(words_field) or 0))
            except ValueError:
                words = len(text.split())
        else:
            words = len(text.split())
        rating = None
        if rating_field:
            try:
                rating = float(_blank(row.get(rating_field)) or "x")
            except ValueError:
                rating = None
        records.append(
            Record(
                id=row_id,
                text=text,
                year=year,
                college=_blank(row.get(college_field)) or "Not recorded" if college_field else "Not recorded",
                campus=_blank(row.get(campus_field)) or "Not recorded" if campus_field else "Not recorded",
                level=_blank(row.get(level_field)) or "Not recorded" if level_field else "Not recorded",
                degree=_blank(row.get(degree_field)) or "Not recorded" if degree_field else "Not recorded",
                words=words,
                bucket=judged["bucket"],
                reason=judged["reason"],
                stance=judged["stance"] if yes_no else None,
                normalized=judged["normalized"],
                duplicate=duplicate,
                rating=rating,
            )
        )
    if not records:
        raise ValueError("That CSV has no comment text to read.")
    return records


def facet(records: list[Record], field: str) -> list[dict]:
    counts: Counter[str] = Counter()
    for record in records:
        value = getattr(record, field) or ""
        counts[value or ""] += 1
    rows = []
    for value, count in counts.most_common():
        rows.append(
            {
                "value": value,
                "label": value or "Not recorded",
                "n": count,
            }
        )
    return rows


def select(
    records: list[Record],
    *,
    bucket: str = "",
    college: str = "",
    campus: str = "",
    level: str = "",
    year_from: int | None = None,
    year_to: int | None = None,
    q: str = "",
) -> list[Record]:
    needle = q.strip().lower()
    chosen: list[Record] = []
    for record in records:
        if bucket and record.bucket != bucket:
            continue
        if college and record.college != college:
            continue
        if campus and record.campus != campus:
            continue
        if level and record.level != level:
            continue
        if year_from is not None and record.year < year_from:
            continue
        if year_to is not None and record.year > year_to:
            continue
        if needle and needle not in record.text.lower():
            continue
        chosen.append(record)
    return chosen
