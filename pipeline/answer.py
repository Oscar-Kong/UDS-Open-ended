"""Grounded answers from the hard-filtered corpus.

No generative model is called. Counts, keyword cues, and quotations are
taken from the slice the question (and the on-screen filters) select.
That is the retrieval half of the later LLM stage, with the writing half
left as a template so the claims stay checkable.
"""

from __future__ import annotations

import re
import unicodedata

from pipeline.corpus import QUESTION, Record
from pipeline.hard_filter import FUNCTION, normalize

# Patterns run on normalized text. Short theme words are whole tokens so
# "intern" does not match "internal".
THEMES: list[tuple[str, str, list[str]]] = [
    ("coop", "Co-op and internships", [r"\bcoops?\b", r"\binterns?\b", r"\binternships?\b"]),
    (
        "experience",
        "Work or industry experience",
        [r"\bwork experience\b", r"\breal world\b", r"\bhands on\b", r"\bindustry\b"],
    ),
    (
        "network",
        "Network and alumni",
        [r"\bnetworks?\b", r"\bnetworking\b", r"\balumni\b", r"\bconnections?\b"],
    ),
    (
        "reputation",
        "Name and reputation",
        [r"\breputation\b", r"\bprestigious\b", r"\bbrand\b", r"\bname recognition\b", r"\bopens doors\b"],
    ),
    (
        "career",
        "Hiring and the resume",
        [r"\bresume\b", r"\brecruit\w*\b", r"\bcareer services\b", r"\bcareer fair\b", r"\bjob offers?\b"],
    ),
    (
        "place",
        "Place and other campuses",
        [r"\bglobal campuses?\b", r"\binternational\b", r"\blocation\b", r"\bin boston\b"],
    ),
    (
        "parity",
        "No real difference",
        [
        r"\bno (real )?advantages?\b",
        r"\bno difference\b",
        r"\bnot unique\b",
        r"\bdoesnt matter\b",
        r"\bdont care\b",
        r"\bthe same as\b",
        r"\bnothing special\b",
        r"\bno better\b",
        ],
    ),
    (
        "cost",
        "Cost, time, or stress",
        [r"\btuition\b", r"\bexpensive\b", r"\bdebt\b", r"\bburnout\b", r"\bstress\w*\b"],
    ),
    (
        "faculty",
        "Faculty and courses",
        [r"\bprofessors?\b", r"\bfaculty\b", r"\bcoursework\b", r"\bcurriculum\b"],
    ),
]

COMPILED = [
    (theme_id, label, [re.compile(pattern) for pattern in patterns])
    for theme_id, label, patterns in THEMES
]

REVIEW = {
    "coop": (
        "Split co-op comments into three piles before anyone acts on them: "
        "co-op as the advantage, co-op missed or shortened, and co-op that was fine but not the main reason."
    ),
    "reputation": (
        "Check whether the Northeastern name is the advantage students name when they are not talking about co-op, and in which colleges."
    ),
    "parity": (
        "Read the comments that say there is no real difference on their own. They are a finding, not leftovers around the co-op story."
    ),
    "network": (
        "Ask whether network means alumni, classmates, or employers. In these comments the word is doing more than one job."
    ),
    "cost": (
        "Where cost or stress shows up, keep it attached to the advantage it qualifies. It is not a separate survey item."
    ),
    "experience": (
        "Work experience and co-op are easy to double-count. Treat experience-only comments separately when co-op is not named."
    ),
}

COLLEGES = [
    ("Khoury Coll of Comp Sciences", ["khoury", "computer science", "ccis"]),
    ("College of Engineering", ["college of engineering", "engineering"]),
    ("D'Amore-McKim School Business", ["damore", "mckim", "business school"]),
    ("Bouve College of Hlth Sciences", ["bouve", "health sciences", "health science"]),
    ("Coll of Soc Sci & Humanities", ["cssh", "social sciences", "social science", "humanities"]),
    ("Coll of Arts, Media & Design", ["camd", "arts media", "media and design"]),
    ("Coll of Professional Studies", ["professional studies", "cps"]),
    ("College of Science", ["college of science"]),
    ("School of Law", ["school of law", "law school"]),
]

CAMPUSES = [
    ("Boston", "boston"),
    ("Seattle, WA", "seattle"),
    ("Toronto, Canada", "toronto"),
    ("Vancouver, Canada", "vancouver"),
    ("Silicon Valley, CA", "silicon valley"),
    ("Charlotte, NC", "charlotte"),
    ("Portland, Maine", "portland"),
    ("Oakland, CA", "oakland"),
]

META_WORDS = {
    "advantage",
    "advantages",
    "student",
    "students",
    "northeastern",
    "neu",
    "peer",
    "peers",
    "feel",
    "feeling",
    "why",
    "reason",
    "reasons",
    "comment",
    "comments",
    "say",
    "says",
    "said",
    "think",
    "difference",
    "differences",
    "compare",
    "comparison",
    "college",
    "colleges",
    "year",
    "years",
    "graduate",
    "graduates",
    "undergraduate",
    "undergrad",
    "undergrads",
    "explain",
    "explanation",
    "explanations",
    "theme",
    "themes",
    "main",
    "most",
    "many",
    "people",
    "response",
    "responses",
    "versus",
    "differ",
    "different",
    "group",
    "groups",
    "across",
    "what",
    "how",
    "when",
    "where",
    "which",
    "who",
    "did",
    "does",
    "about",
    "over",
    "their",
    "there",
    "these",
    "those",
    "this",
    "that",
    "from",
    "with",
    "have",
    "has",
    "into",
    "between",
    "than",
    "your",
    "they",
    "them",
    "any",
    "some",
    "more",
    "other",
    "others",
    "non",
    "after",
    "before",
    "since",
    "through",
    "until",
    "during",
    "really",
    "actually",
    "describe",
    "described",
    "mention",
    "mentioned",
    "show",
    "tell",
    "give",
    "percent",
    "percentage",
    "share",
    "often",
    "yes",
    "no",
}

METHOD = (
    "Hard filter, then counts and keyword cues. No generative model is called. "
    "Headcounts include every respondent. Quotations are explanatory comments only, "
    "and repeated wording is quoted once."
)

FOLLOWUPS = [
    "What advantages do students actually describe?",
    "How many say yes, no, or that they are unsure?",
    "How do CPS and CAMD students differ?",
    "What do undergraduate and graduate students say differently?",
    "What changed in the reasons after 2020?",
    "Where do students say there is no real advantage?",
    "What do students say about the Northeastern name and reputation?",
    "What do 2024 and 2025 graduates say about co-op?",
]


def answer(
    records: list[Record],
    question: str,
    *,
    college: str = "",
    campus: str = "",
    level: str = "",
    year_from: int | None = None,
    year_to: int | None = None,
) -> dict:
    text = (question or "").strip()
    if not _has_words(text):
        return {
            "error": "Ask a question about the advantage comments.",
        }
    if len(text) > 2_000:
        return {"error": "Ask a shorter question."}
    parsed = _parse(text)
    spec = {
        "colleges": [college] if college else parsed["colleges"],
        "levels": [level] if level else parsed["levels"],
        "campus": campus or parsed["campus"],
        "campuses": [campus] if campus else parsed["campuses"],
        "year_from": year_from if year_from is not None else parsed["year_from"],
        "year_to": year_to if year_to is not None else parsed["year_to"],
    }
    # A dropdown choice replaces the groups parsed out of the sentence.
    if college:
        spec["colleges"] = [college]
    if level:
        spec["levels"] = [level]

    groups = _groups(spec, parsed)
    slices = [_summarize(_apply(records, group), group["label"]) for group in groups]
    mode = _mode(text, parsed, spec, slices)
    focus = _focus_themes(parsed["normalized"])
    residual = parsed["residual"]

    # A leftover topic is not one of the counted reasons. A nearby theme,
    # such as co-op in a question about co-op pay, does not answer it.
    # A year outside the file is the same kind of miss.
    bare_change = (
        re.search(r"\bchang", parsed["normalized"]) is not None
        and parsed["year_from"] is None
        and len(spec["colleges"]) < 2
        and len(spec["levels"]) < 2
        and len(spec["campuses"]) < 2
    )
    # "Differ" with one group would answer a different question. "By college"
    # without two named colleges is the same miss.
    ungrouped = len(groups) < 2 and re.search(
        r"\b(?:differ\w*|compare\w*|comparison|versus|vs)\b", parsed["normalized"]
    )
    if (
        _outside_years(text)
        or _leftover(parsed["normalized"], focus, residual)
        or bare_change
        or ungrouped
    ):
        mode = "unsupported"

    payload = _compose(text, mode, slices, focus, residual)
    payload["scope"] = _scope(spec, groups)
    payload["method"] = METHOD
    payload["survey_question"] = QUESTION
    payload["followups"] = [item for item in FOLLOWUPS if item.lower() != text.lower()][:3]
    return payload


def _has_words(text: str) -> bool:
    normalized = normalize(text)
    tokens = [token for token in normalized.split() if len(token) > 2]
    if not tokens:
        return False
    if len(tokens) == 1 and tokens[0] in {"yes", "no", "unsure"}:
        return False
    return True


def _outside_years(question: str) -> bool:
    """Years are read from the original question. Normalize collapses 1999 to 19."""
    years = [int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", question or "")]
    return any(year < 2016 or year > 2026 for year in years)


_CUE_WORDS = {
    "change",
    "changed",
    "changes",
    "differ",
    "differs",
    "differently",
    "compare",
    "compared",
    "comparison",
    "versus",
}


def _leftover(normalized: str, focus, residual: list[str]) -> list[str]:
    """Residual words that are not the matched reason and not a compare cue."""
    covered = set(_CUE_WORDS)
    for _, label, patterns in focus:
        covered.update(label.lower().split())
        for pattern in patterns:
            for match in pattern.finditer(normalized):
                covered.update(match.group(0).split())
    return [token for token in residual if token not in covered]


def _levels(normalized: str) -> list[str]:
    """Levels in the order they are written. Law graduates stay in the law slice."""
    found = []
    under = re.search(r"\bundergraduates?\b|\bundergrads?\b", normalized)
    grad = re.search(r"\bgraduates?\b|\bgrad students?\b|\bgrads?\b", normalized)
    comparing = re.search(r"\b(?:differ\w*|compare\w*|comparison|versus|vs)\b", normalized) is not None
    law = re.search(r"\blaw students?\b|\blaw school\b|\bschool of law\b", normalized)
    if law is None and comparing and (under or grad):
        law = re.search(r"\blaw\b", normalized)
    law_graduates = re.search(r"\blaw(?:\s+school)?\s+graduates?\b", normalized) is not None
    if law:
        found.append((law.start(), "law"))
    if under:
        found.append((under.start(), "undergraduate"))
    if grad and not (law_graduates and not comparing):
        found.append((grad.start(), "graduate"))
    found.sort()
    levels = []
    for _, name in found:
        if name not in levels:
            levels.append(name)
    return levels


def _year_span(year_from: int | None, year_to: int | None) -> str:
    if year_from and year_to and year_from == year_to:
        return str(year_from)
    if year_from and year_to:
        return f"{year_from}–{year_to}"
    if year_from:
        return f"{year_from}–2026"
    if year_to:
        return f"2016–{year_to}"
    return ""


def _slice_label(
    college: str,
    level: str,
    campus: str,
    year_from: int | None = None,
    year_to: int | None = None,
) -> str:
    if college:
        label = _short(college)
        level_name = {"undergraduate": "Undergraduates", "graduate": "Graduates", "law": "Law"}.get(level, "")
        if level_name and level_name.lower() not in label.lower():
            label = f"{label} · {level_name}"
    elif level:
        label = {"undergraduate": "Undergraduates", "graduate": "Graduates", "law": "Law"}.get(level, level)
    else:
        label = ""
    if campus:
        place = campus.split(",")[0]
        label = f"{label} · {place}" if label else place
    span = _year_span(year_from, year_to)
    if span:
        label = f"{label} · {span}" if label else span
    return label or "All respondents"


def _alias_at(alias: str, normalized: str) -> int | None:
    """Where a college or campus alias occurs, or None. Short aliases are whole words."""
    if " " in alias:
        at = normalized.find(alias)
        return at if at >= 0 else None
    match = re.search(rf"\b{re.escape(alias)}\b", normalized)
    return match.start() if match else None


def _fold_marks(text: str) -> str:
    """Drop accents so Bouvé matches the college alias. Corpus text is left as stored."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(character for character in decomposed if not unicodedata.combining(character))


def _parse(question: str) -> dict:
    normalized = normalize(_fold_marks(question))
    found = []
    matched_aliases: list[str] = []
    for name, aliases in COLLEGES:
        hits = [(at, alias) for alias in aliases if (at := _alias_at(alias, normalized)) is not None]
        if hits:
            hits.sort()
            found.append((hits[0][0], name))
            matched_aliases.extend(alias for _, alias in hits)
    found.sort()
    colleges = [name for _, name in found]
    levels = _levels(normalized)
    campus_hits = []
    for label, alias in CAMPUSES:
        at = _alias_at(alias, normalized)
        if at is not None:
            campus_hits.append((at, label, alias))
    campus_hits.sort()
    campuses = []
    matched_campuses = []
    for _, label, alias in campus_hits:
        if label not in campuses:
            campuses.append(label)
            matched_campuses.append(alias)
    campus = campuses[0] if len(campuses) == 1 else ""
    year_from, year_to = _years(normalized)
    consumed = set()
    for alias in matched_aliases:
        consumed.update(alias.split())
    for alias in matched_campuses:
        consumed.update(alias.split())
    if "undergraduate" in levels:
        consumed.update({"undergraduate", "undergraduates", "undergrad", "undergrads"})
    if "graduate" in levels:
        consumed.update({"graduate", "graduates", "grad", "grads"})
    if "law" in levels:
        consumed.add("law")
    residual = [
        token
        for token in normalized.split()
        if token not in META_WORDS and token not in FUNCTION and token not in consumed and not token.isdigit() and len(token) > 2
    ]
    return {
        "normalized": normalized,
        "colleges": colleges,
        "levels": levels,
        "campus": campus,
        "campuses": campuses,
        "year_from": year_from,
        "year_to": year_to,
        "residual": residual,
    }


def _named_years(normalized: str) -> list[int]:
    return [int(year) for year in re.findall(r"\b(20(?:1[6-9]|2[0-6]))\b", normalized)]


def _years(normalized: str) -> tuple[int | None, int | None]:
    after = re.search(r"\bafter\s+(20(?:1[6-9]|2[0-6]))\b", normalized)
    if after:
        return int(after.group(1)) + 1, None
    since = re.search(r"\b(?:since|from)\s+(20(?:1[6-9]|2[0-6]))\b", normalized)
    if since:
        return int(since.group(1)), None
    before = re.search(r"\bbefore\s+(20(?:1[6-9]|2[0-6]))\b", normalized)
    if before:
        return None, int(before.group(1)) - 1
    until = re.search(r"\b(?:until|through)\s+(20(?:1[6-9]|2[0-6]))\b", normalized)
    if until:
        return None, int(until.group(1))
    found = [int(year) for year in re.findall(r"\b(20(?:1[6-9]|2[0-6]))\b", normalized)]
    if len(found) >= 2:
        return min(found), max(found)
    if len(found) == 1:
        return found[0], found[0]
    return None, None


def _groups(spec: dict, parsed: dict) -> list[dict]:
    """One slice, or two when the question compares groups or two time spans."""
    base = {
        "campus": spec["campus"],
        "year_from": spec["year_from"],
        "year_to": spec["year_to"],
    }
    colleges = spec["colleges"]
    levels = spec["levels"]
    campuses = spec.get("campuses") or []
    if len(campuses) >= 2 and len(colleges) < 2 and len(levels) < 2:
        college = colleges[0] if colleges else ""
        level = levels[0] if len(levels) == 1 else ""
        return [
            {
                **base,
                "campus": place,
                "college": college,
                "level": level,
                "label": _slice_label(college, level, place, spec["year_from"], spec["year_to"]),
            }
            for place in campuses[:2]
        ]
    named = sorted(set(_named_years(parsed["normalized"])))
    year_pair = len(named) >= 2 and re.search(
        r"\bchang|\b(?:differ\w*|compare\w*|comparison|versus|vs)\b",
        parsed["normalized"],
    )
    if year_pair and len(colleges) < 2 and len(levels) < 2 and len(campuses) < 2:
        college = colleges[0] if colleges else ""
        level = levels[0] if levels else ""
        place = spec["campus"]
        return [
            {
                **base,
                "college": college,
                "level": level,
                "campus": place,
                "year_from": year,
                "year_to": year,
                "label": _span_label(college, level, place, str(year)),
            }
            for year in named[:2]
        ]
    if _wants_period_compare(parsed) and len(colleges) < 2 and len(levels) < 2:
        start = spec["year_from"] or 2021
        college = colleges[0] if colleges else ""
        level = levels[0] if levels else ""
        end = spec["year_to"]
        earlier = _span_label(college, level, spec["campus"], f"2016–{start - 1}")
        if end is None or end == 2026:
            later_span = f"{start}–2026"
        elif end == start:
            later_span = str(start)
        else:
            later_span = f"{start}–{end}"
        later = _span_label(college, level, spec["campus"], later_span)
        return [
            {**base, "college": college, "level": level, "year_from": None, "year_to": start - 1, "label": earlier},
            {**base, "college": college, "level": level, "year_from": start, "year_to": spec["year_to"], "label": later},
        ]
    if len(colleges) >= 2:
        level = levels[0] if len(levels) == 1 else ""
        return [
            {
                **base,
                "college": college,
                "level": level,
                "label": _slice_label(college, level, "", spec["year_from"], spec["year_to"]),
            }
            for college in colleges[:2]
        ]
    if len(levels) >= 2:
        college = colleges[0] if colleges else ""
        rows = []
        for level in levels[:2]:
            rows.append(
                {
                    **base,
                    "college": college,
                    "level": level,
                    "exclude_law": level != "law" and "law" in levels,
                    "label": _slice_label(
                        college,
                        level,
                        "" if college else spec["campus"],
                        spec["year_from"],
                        spec["year_to"],
                    ),
                }
            )
        return rows
    college = colleges[0] if colleges else ""
    level = levels[0] if levels else ""
    return [
        {
            **base,
            "college": college,
            "level": level,
            "label": _slice_label(college, level, spec["campus"], spec["year_from"], spec["year_to"]),
        }
    ]


def _span_label(college: str, level: str, campus: str, span: str) -> str:
    who = _slice_label(college, level, campus)
    if who == "All respondents":
        return span
    return f"{who} · {span}"


def _wants_period_compare(parsed: dict) -> bool:
    text = parsed["normalized"]
    if parsed["year_from"] is None:
        return False
    return re.search(r"\bchang", text) is not None


def _apply(records: list[Record], group: dict) -> list[Record]:
    chosen = []
    for record in records:
        if group["college"] and record.college != group["college"]:
            continue
        if group.get("exclude_law") and _is_law(record):
            continue
        if not _match_level(record, group["level"]):
            continue
        if group["campus"] and group["campus"].split(",")[0].lower() not in record.campus.lower():
            continue
        if group["year_from"] is not None and record.year < group["year_from"]:
            continue
        if group["year_to"] is not None and record.year > group["year_to"]:
            continue
        chosen.append(record)
    return chosen


def _match_level(record: Record, level: str) -> bool:
    if not level:
        return True
    if level == "undergraduate":
        return _is_undergrad(record.level)
    if level == "graduate":
        return _is_grad(record.level)
    if level == "law":
        return _is_law(record)
    return record.level == level


def _is_law(record: Record) -> bool:
    return record.level == "Law" or record.college == "School of Law"


def _is_undergrad(level: str) -> bool:
    text = level.lower()
    return "undergrad" in text


def _is_grad(level: str) -> bool:
    text = level.lower()
    return "graduate" in text and "undergrad" not in text


def _summarize(records: list[Record], label: str) -> dict:
    kept = [record for record in records if record.bucket != "exclude"]
    buckets = {name: 0 for name in ("pass", "label_only", "stance_only", "exclude")}
    stance = {name: 0 for name in ("yes", "no", "mixed", "unsure", "unlabeled")}
    for record in records:
        buckets[record.bucket] += 1
        if record.bucket == "exclude":
            continue
        stance[record.stance or "unlabeled"] += 1
    themes = []
    pass_n = buckets["pass"]
    for theme_id, theme_label, patterns in COMPILED:
        explain = 0
        short = 0
        for record in records:
            if record.bucket not in {"pass", "label_only"}:
                continue
            if any(pattern.search(record.normalized) for pattern in patterns):
                if record.bucket == "pass":
                    explain += 1
                else:
                    short += 1
        themes.append(
            {
                "id": theme_id,
                "label": theme_label,
                "explanations": explain,
                "short_labels": short,
                "share": _pct(explain, pass_n),
            }
        )
    themes.sort(key=lambda item: (item["explanations"], item["short_labels"]), reverse=True)
    return {
        "label": label,
        "n": len(records),
        "kept": len(kept),
        "buckets": buckets,
        "stance": stance,
        "themes": themes,
        "records": records,
    }


def _mode(question: str, parsed: dict, spec: dict, slices: list[dict]) -> str:
    normalized = parsed["normalized"]
    if len(slices) > 1 or any(word in normalized for word in ("compare", "comparison", "differ", "versus", "vs")):
        if len(slices) > 1:
            return "compare"
    if any(phrase in normalized for phrase in ("how many", "how often", "what percent", "what share", "yes or no", "say yes", "say no")):
        return "stance"
    return "themes"


def _focus_themes(normalized: str) -> list[tuple[str, str, list[re.Pattern[str]]]]:
    found = []
    for item in COMPILED:
        if any(pattern.search(normalized) for pattern in item[2]):
            found.append(item)
    return found


def _compose(question: str, mode: str, slices: list[dict], focus, residual: list[str]) -> dict:
    if mode == "unsupported":
        return {
            "mode": mode,
            "support": "insufficient",
            "headline": "These comments don't answer that.",
            "paragraphs": [
                f"The survey item is: {QUESTION}",
                "The hard filter can count positions, short labels, and a fixed set of reason cues. "
                "It should not stretch those into a topic the wording does not carry. "
                "A later model is held to the same line: if the quotes are not there, the answer is that the evidence is insufficient.",
            ],
            "slices": [_public_slice(piece, [], None) for piece in slices],
            "review_questions": [],
        }

    for piece in slices:
        lead = _lead(piece)
        # Leftover words only steer quotations on an open theme question.
        # In a comparison they are usually the word "differently".
        quote_residual = residual if mode == "themes" else []
        piece["quotes"] = _quotes(
            piece["records"],
            focus,
            quote_residual,
            None if lead is None else lead["id"],
        )

    support = _support(slices, mode)
    paragraphs = []
    if mode == "compare":
        headline, paragraphs = _compare_copy(slices, support, focus)
    elif mode == "stance":
        headline, paragraphs = _stance_copy(slices[0], support)
    else:
        headline, paragraphs = _theme_copy(slices[0], focus, support)

    visible_themes = []
    for piece in slices:
        for theme in piece["themes"]:
            if theme["explanations"] >= 5 or theme["short_labels"] >= 8:
                visible_themes.append(theme["id"])
    if focus and mode == "themes":
        focused = [theme_id for theme_id in visible_themes if theme_id in {item[0] for item in focus}]
        if focused:
            visible_themes = focused
    review = [REVIEW[theme_id] for theme_id in dict.fromkeys(visible_themes) if theme_id in REVIEW][:3]

    focus_ids = {item[0] for item in focus} if focus and mode in {"themes", "compare"} else None
    return {
        "mode": mode,
        "support": support,
        "headline": headline,
        "paragraphs": paragraphs,
        "slices": [_public_slice(piece, piece.get("quotes", []), focus_ids) for piece in slices],
        "review_questions": review,
    }


def _support(slices: list[dict], mode: str) -> str:
    smallest_pass = min(piece["buckets"]["pass"] for piece in slices)
    smallest_kept = min(piece["kept"] for piece in slices)
    if mode == "stance":
        if smallest_kept < 20:
            return "insufficient"
        if smallest_pass < 12:
            return "thin"
        return "enough"
    if smallest_pass < 8:
        return "insufficient"
    if smallest_pass < 40 or smallest_kept < 40:
        return "thin"
    return "enough"


def _stance_copy(piece: dict, support: str) -> tuple[str, list[str]]:
    stance = piece["stance"]
    labeled = stance["yes"] + stance["no"] + stance["mixed"] + stance["unsure"]
    yes_share = _pct(stance["yes"], labeled) if labeled else 0
    if support == "insufficient":
        return (
            "Too few comments in this slice to report a split.",
            [
                f"{piece['label']} has {piece['kept']} comments left after non-responses were set aside.",
                "Twenty is the floor used here for a headcount. Widen the year, college, or campus.",
            ],
        )
    headline = f"Where the opening position is clear, {yes_share}% say yes."
    paragraphs = [
        (
            f"{piece['label']}: {piece['n']:,} responses. "
            f"{piece['buckets']['exclude']:,} set aside as non-responses. "
            f"Of the rest, {stance['yes']:,} open with yes, {stance['no']:,} with no, "
            f"{stance['unsure']:,} with unsure, and {stance['mixed']:,} qualify a yes or no with but or however."
        ),
        (
            f"{stance['unlabeled']:,} comments do not start with a position the rules recognize. "
            "Many of those start with the reason itself. They stay in the explanation pile and out of the yes/no percentage."
        ),
        (
            f"{piece['buckets']['stance_only']:,} people gave a position and no reason. "
            f"{piece['buckets']['label_only']:,} named a reason in a few words. "
            f"{piece['buckets']['pass']:,} wrote an explanation. "
            "Only that last group is quoted below."
        ),
    ]
    if support == "thin":
        paragraphs.append("The yes/no count is usable. The explanations in this slice are still thin, so the reasons below are illustrations, not a stable ranking.")
    return headline, paragraphs


def _theme_copy(piece: dict, focus, support: str) -> tuple[str, list[str]]:
    if support == "insufficient":
        return (
            "There aren't enough explanations in this slice to say why.",
            [
                (
                    f"{piece['label']} has {piece['buckets']['pass']:,} explanatory comments and "
                    f"{piece['buckets']['stance_only']:,} yes/no-only comments. "
                    "The positions can be counted. The reasons cannot."
                ),
                "A later language model should refuse this slice too, rather than summarize five sentences into a theme.",
            ],
        )
    themes = [theme for theme in piece["themes"] if theme["explanations"] > 0]
    if focus:
        wanted = {item[0] for item in focus}
        themes = [theme for theme in piece["themes"] if theme["id"] in wanted] or themes
    lead = themes[0] if themes else None
    if lead is None:
        return (
            "The explanations in this slice don't use the reason cues this stage knows.",
            [
                f"{piece['buckets']['pass']:,} comments were long enough to keep, and none of them hit the keyword list.",
                "That is a limit of the keyword stage, not proof the comments are empty. The next stage, embeddings, is what reads those.",
            ],
        )
    if focus:
        headline = f"{lead['explanations']:,} explanations are about {lead['label'].lower()}."
    elif lead["share"] >= 35:
        headline = f"The reason these comments spell out is {lead['label'].lower()}."
    else:
        headline = "The explanations don't collapse to one reason."
    others = [theme for theme in themes[1:4] if theme["explanations"] >= 5]
    other_text = ", ".join(f"{theme['label'].lower()} ({theme['explanations']:,}, {theme['share']}%)" for theme in others)
    paragraphs = [
        (
            f"{piece['label']}: {piece['buckets']['pass']:,} explanations, "
            f"{piece['buckets']['label_only']:,} short reason-labels, "
            f"{piece['buckets']['stance_only']:,} positions with no reason."
        ),
        (
            f"Students name {lead['label'].lower()} in {lead['explanations']:,} explanations ({lead['share']}%). "
            f"Another {lead['short_labels']:,} people named it and stopped, so they count in the tally and not in the quotations."
        ),
    ]
    if other_text:
        paragraphs.append(f"Other cues in the explanations: {other_text}. A comment can carry more than one.")
    stance = piece["stance"]
    labeled = stance["yes"] + stance["no"] + stance["unsure"] + stance["mixed"]
    if labeled:
        paragraphs.append(
            f"Opening position, among comments where the rules can see one: "
            f"{stance['yes']:,} yes, {stance['no']:,} no, {stance['unsure']:,} unsure, {stance['mixed']:,} mixed. "
            f"{stance['unlabeled']:,} are unlabeled."
        )
    if support == "thin":
        paragraphs.append("This slice is small. Treat the ranking as a lead, and read the quotations before repeating it.")
    return headline, paragraphs


def _compare_copy(slices: list[dict], support: str, focus=None) -> tuple[str, list[str]]:
    left, right = slices[0], slices[1]
    left_lead = _lead(left)
    right_lead = _lead(right)
    left_yes, left_labeled = _yes_share(left)
    right_yes, right_labeled = _yes_share(right)
    same_reason = left_lead and right_lead and left_lead["id"] == right_lead["id"]
    yes_gap = abs(left_yes - right_yes) if left_labeled >= 40 and right_labeled >= 40 else 0
    if support == "insufficient":
        headline = f"{left['label']} and {right['label']} don't both have enough explanation to compare."
    elif focus and len(focus) == 1:
        theme_id, label, _patterns = focus[0]
        left_n = _theme_explanations(left, theme_id)
        right_n = _theme_explanations(right, theme_id)
        headline = (
            f"{left['label']} has {left_n:,} explanations about {label.lower()}. "
            f"{right['label']} has {right_n:,}."
        )
        if yes_gap >= 12:
            lower = left if left_yes < right_yes else right
            headline += (
                f" The {lower['label']} group opens with yes less often "
                f"({min(left_yes, right_yes)}% vs {max(left_yes, right_yes)}%)."
            )
    elif same_reason and yes_gap >= 12:
        lower = left if left_yes < right_yes else right
        headline = (
            f"Both lead with {left_lead['label'].lower()}. "
            f"The {lower['label']} group opens with yes less often ({min(left_yes, right_yes)}% vs {max(left_yes, right_yes)}%)."
        )
    elif same_reason:
        headline = f"{left['label']} and {right['label']} spell out the same leading reason."
    elif left_lead and right_lead:
        headline = f"{left['label']} leads with {left_lead['label'].lower()}. {right['label']} leads with {right_lead['label'].lower()}."
    else:
        headline = f"{left['label']} and {right['label']} are hard to compare on reasons."
    paragraphs = []
    for piece, lead in ((left, left_lead), (right, right_lead)):
        stance = piece["stance"]
        labeled = sum(stance[name] for name in ("yes", "no", "unsure", "mixed"))
        reason = (
            f"The leading cue, {lead['label'].lower()}, shows up in {lead['explanations']:,} of {piece['buckets']['pass']:,} explanations ({lead['share']}%)."
            if lead
            else "No keyword cue clears the explanations in this group."
        )
        paragraphs.append(
            f"{piece['label']}: {piece['n']:,} responses, {piece['buckets']['pass']:,} explanations. "
            f"Where an opening position is clear ({labeled:,} comments), {stance['yes']:,} say yes and {stance['no']:,} say no. {reason}"
        )
    if support == "thin":
        paragraphs.append("One side of this comparison is thin. The gap may be sample size rather than a real difference in what students wrote.")
    elif support == "enough":
        paragraphs.append("Same survey item, same hard filter, same keyword list. A difference here is a difference in wording, which is what UDS can verify from the quotations.")
    return headline, paragraphs


def _theme_explanations(piece: dict, theme_id: str) -> int:
    for theme in piece["themes"]:
        if theme["id"] == theme_id:
            return theme["explanations"]
    return 0


def _yes_share(piece: dict) -> tuple[int, int]:
    stance = piece["stance"]
    labeled = stance["yes"] + stance["no"] + stance["unsure"] + stance["mixed"]
    return _pct(stance["yes"], labeled), labeled


def _lead(piece: dict) -> dict | None:
    for theme in piece["themes"]:
        if theme["explanations"] >= 5:
            return theme
    return None


def _quotes(records: list[Record], focus, residual: list[str], lead_id: str | None) -> list[Record]:
    patterns: list[re.Pattern[str]] = []
    if focus:
        for _, _, compiled in focus:
            patterns.extend(compiled)
    elif residual:
        patterns.append(re.compile("|".join(rf"\b{re.escape(term)}\b" for term in residual[:6])))
    elif lead_id:
        for theme_id, _, compiled in COMPILED:
            if theme_id == lead_id:
                patterns.extend(compiled)
    pool = [record for record in records if record.bucket == "pass" and not record.duplicate and record.words >= 8]
    if patterns:
        matched = [record for record in pool if any(pattern.search(record.normalized) for pattern in patterns)]
        if matched:
            pool = matched
    def rank(record: Record) -> tuple:
        positions = [match.start() for pattern in patterns for match in [pattern.search(record.normalized)] if match]
        earliest = min(positions) if positions else 10_000
        return (earliest, 0 if 18 <= record.words <= 70 else 1, abs(record.words - 40), -record.year, record.id)

    pool.sort(key=rank)
    picked: list[Record] = []
    seen_colleges: set[str] = set()
    for record in pool:
        if record.college in seen_colleges and len(picked) < 3:
            continue
        picked.append(record)
        seen_colleges.add(record.college)
        if len(picked) == 3:
            break
    if len(picked) < 3:
        for record in pool:
            if record not in picked:
                picked.append(record)
            if len(picked) == 3:
                break
    return picked


def _public_slice(piece: dict, quotes: list[Record], focus_ids: set[str] | None) -> dict:
    themes = [
        {
            "id": theme["id"],
            "label": theme["label"],
            "explanations": theme["explanations"],
            "short_labels": theme["short_labels"],
            "share": theme["share"],
        }
        for theme in piece["themes"]
        if theme["explanations"] or theme["short_labels"]
    ]
    if focus_ids:
        themes = [theme for theme in themes if theme["id"] in focus_ids] or themes
    themes = themes[:6]
    return {
        "label": piece["label"],
        "n": piece["n"],
        "kept": piece["kept"],
        "buckets": piece["buckets"],
        "stance": piece["stance"],
        "themes": themes,
        "quotes": [_quote_public(record) for record in quotes],
    }


def _quote_public(record: Record) -> dict:
    text = record.text
    if len(text) > 420:
        text = text[:417].rstrip() + "…"
    return {
        "id": record.id,
        "text": text,
        "year": record.year,
        "college": record.college,
        "campus": record.campus,
        "level": record.level,
        "words": record.words,
        "stance": record.stance,
    }


def _scope(spec: dict, groups: list[dict]) -> str:
    bits = []
    if len(groups) > 1:
        bits.append(f"{groups[0]['label']} vs {groups[1]['label']}")
    else:
        group = groups[0]
        if group["college"]:
            bits.append(group["college"])
        if group["level"] == "undergraduate":
            bits.append("Undergraduates")
        elif group["level"] == "graduate":
            bits.append("Graduates")
        elif group["level"] == "law" and not group["college"]:
            bits.append("Law")
    if spec["campus"]:
        bits.append(spec["campus"])
    labels_already_name_years = len(groups) > 1 and any(character.isdigit() for character in groups[0]["label"])
    start, end = (None, None) if labels_already_name_years else (spec["year_from"], spec["year_to"])
    if start and end and start == end:
        bits.append(str(start))
    elif start and end:
        bits.append(f"{start}–{end}")
    elif start:
        bits.append(f"{start}–2026")
    elif end:
        bits.append(f"2016–{end}")
    return " · ".join(bits) if bits else "All respondents · 2016–2026"


def _short(college: str) -> str:
    short = {
        "College of Engineering": "Engineering",
        "Khoury Coll of Comp Sciences": "Khoury",
        "D'Amore-McKim School Business": "D'Amore-McKim",
        "Bouve College of Hlth Sciences": "Bouvé",
        "Coll of Soc Sci & Humanities": "CSSH",
        "Coll of Arts, Media & Design": "CAMD",
        "Coll of Professional Studies": "CPS",
        "College of Science": "Science",
        "School of Law": "Law",
    }
    return short.get(college, college)


def _pct(part: int, whole: int) -> int:
    if not whole:
        return 0
    return round(100 * part / whole)
