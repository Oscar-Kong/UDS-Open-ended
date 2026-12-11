"""Grounded answers from the hard-filtered corpus.

No generative model is called. Counts, keyword cues, and quotations are
taken from the slice the question (and the on-screen filters) select.
That is the retrieval half of the later LLM stage, with the writing half
left as a template so the claims stay checkable.
"""

from __future__ import annotations

import re
import unicodedata

from pipeline.corpus import Record, survey_question
from pipeline import embeddings, profiles, retrieve
from pipeline.profile import topic_stop_words
from pipeline.hard_filter import FUNCTION, normalize

# Everything specific to the survey comes from the active dataset profile
# (profiles/<id>.json). _apply_profile rebuilds these tables when it changes.
PROFILE = profiles.active()

# Patterns run on normalized text. Short theme words are whole tokens so
# "intern" does not match "internal".
THEMES: list[tuple[str, str, list[str]]] = [
    (theme["id"], theme["label"], list(theme["patterns"])) for theme in PROFILE["themes"]
]

COMPILED = [
    (theme_id, label, [re.compile(pattern) for pattern in patterns])
    for theme_id, label, patterns in THEMES
]

REVIEW = {theme["id"]: theme["review"] for theme in PROFILE["themes"] if theme.get("review")}

COLLEGES = [(college["name"], list(college["aliases"])) for college in PROFILE["colleges"]]

CAMPUSES = [(campus["label"], campus["alias"]) for campus in PROFILE["campuses"]]


def _group_only_table(profile: dict) -> dict[str, tuple[str, ...]]:
    """Single words that name a college only when the question uses them as the group."""
    table = {}
    for college in profile.get("colleges") or []:
        words = college.get("group_only") or ()
        if isinstance(words, str):
            words = [words]
        if words:
            table[college["name"]] = tuple(words)
    return table


# "business" and "science" are colleges in "business students" or "science and
# engineering", and topics in "about business". The names live in the profile.
GROUP_ONLY = _group_only_table(PROFILE)

_SHORT = {college["name"]: college.get("short") or college["name"] for college in PROFILE["colleges"]}

YEAR_FIRST = PROFILE["years"]["first"]
YEAR_LAST = PROFILE["years"]["last"]
# One capture group matching any year the profile covers.
_YEAR = "(" + "|".join(str(year) for year in range(YEAR_FIRST, YEAR_LAST + 1)) + ")"
LAW_LEVEL = bool(PROFILE["levels"].get("law_level"))

META_WORDS = set(PROFILE.get("question_words") or [])

METHOD = (
    "Hard filter, then counts and keyword cues. No generative model is called. "
    "Headcounts include every respondent. Quotations are explanatory comments only, "
    "and repeated wording is quoted once."
)

REFUSALS = {key: profiles.render(text, PROFILE) for key, text in PROFILE["refusals"].items()}

# The first sentence of every answer the comments cannot give. Plain words:
# what is missing, not how the filter works.
CANT = "I can't answer this from these comments because"
REFUSAL_LINES = {key: profiles.render(text, PROFILE, cant=CANT) for key, text in PROFILE["refusal_lines"].items()}

# Quantities the survey never measured. A question that asks for one is
# refused in its first sentence, even when some comments mention the word.
_QUANTITY = re.compile(
    r"\b(?:average|averages|mean|median|typical|how much|amount|amounts|rate|rates|"
    r"percent|percentage|proportion|what share|how many)\b"
)
_MEASURES = [(item["name"], item["pattern"]) for item in PROFILE.get("unmeasured") or []]
_ALWAYS_UNMEASURED = re.compile(r"\b(?:gpa|gpas|scores?)\b")


def unmeasured(normalized: str) -> dict | None:
    """The measure a question asks for that the survey does not record, or None."""
    for name, pattern in _MEASURES:
        hit = re.search(pattern, normalized)
        if hit is None:
            continue
        if not (_QUANTITY.search(normalized) or _ALWAYS_UNMEASURED.search(normalized)):
            continue
        phrase = re.search(
            rf"\b(average|mean|median|typical)\s+((?:\w+\s+){{0,2}}?){hit.group(0)}\b", normalized
        )
        if phrase:
            asked = phrase.group(0)
            asked = ("an " if asked[0] in "aeiou" else "a ") + asked
        else:
            asked = "that figure"
        asked = re.sub(r"\bgpas?\b", lambda m: m.group(0).upper().replace("S", "s"), asked)
        line = f"This survey doesn't include {name} data, so I can't give {asked}."
        term = hit.group(0).split()[-1]
        shown = {"gpa": "GPA", "gpas": "GPAs"}.get(term, term)
        return {"measure": name, "term": term, "shown": shown, "line": line}
    return None


FOLLOWUPS = list(PROFILE.get("followups") or [])


_REWORDED = ("headline", "summary", "paragraphs", "refusal", "note")


def answer(records: list[Record], question: str, **options) -> dict:
    """Counted answer for one question, in the active profile's own words."""
    payload = _answer(records, question, **options)
    if not PROFILE.get("wording"):
        return payload
    for key in _REWORDED:
        value = payload.get(key)
        if isinstance(value, str):
            payload[key] = profiles.reword(value, PROFILE)
        elif isinstance(value, list):
            payload[key] = [profiles.reword(item, PROFILE) if isinstance(item, str) else item for item in value]
    breakdown = payload.get("breakdown")
    if isinstance(breakdown, dict):
        for key in ("lead_sentence", "few_sentence"):
            if breakdown.get(key):
                breakdown[key] = profiles.reword(breakdown[key], PROFILE)
    return payload


def _answer(
    records: list[Record],
    question: str,
    *,
    college: str = "",
    campus: str = "",
    level: str = "",
    year_from: int | None = None,
    year_to: int | None = None,
    plan: dict | None = None,
) -> dict:
    """Rules read the question unless a validated plan (pipeline/planner.py) is passed."""
    text = (question or "").strip()[:2_000]
    if not _has_words(text):
        return {
            "error": f"Ask a question about the {PROFILE.get('topic') or 'survey'} comments.",
        }
    parsed = _parse(text, vocabulary(records))
    if plan is not None:
        parsed = _plan_parsed(parsed, plan)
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

    # "By college / each year / per level / across campuses" is a breakdown. It is
    # read from the question text in both paths, so a plan cannot turn it back into
    # a "needs two groups" refusal. Real refusals still come first.
    excluded = excluded_field(parsed["normalized"])
    if excluded:
        return _finish(_excluded_answer(records, spec, excluded), text, parsed, plan)
    qtype = PROFILE.get("question_type", "yes_no_explain")
    special = _question_type_answer(records, text, parsed, spec, qtype)
    if special is not None:
        return _finish(special, text, parsed, plan)

    rules_shape = _ask_shape(parsed["normalized"])
    shape = dict(rules_shape)
    if plan and plan.get("breakdown") and not shape.get("kind"):
        shape = _shape_from_plan(plan)
    by = shape.get("by") or _breakdown_by(parsed["normalized"])
    plan_refusal = (plan or {}).get("refuse")
    # A shape read from the question itself is not overturned by a planner refusal.
    allowed = bool(rules_shape.get("kind")) or plan_refusal in (None, "needs_two_groups")
    if shape.get("kind") == "rank_count" and by and not _outside_years(text) and unmeasured(parsed["normalized"]) is None and allowed:
        payload = _count_breakdown(records, by, spec, text, "yes_no_explain")
        return _finish(payload, text, parsed, plan)
    if (
        by
        and not _outside_years(text)
        and unmeasured(parsed["normalized"]) is None
        and allowed
    ):
        if qtype != "yes_no_explain":
            return _finish(_count_breakdown(records, by, spec, text, qtype), text, parsed, plan)
        payload = _breakdown(records, by, spec, text)
        if parsed.get("read_as"):
            payload["read_as"] = parsed["read_as"]
        if plan is not None:
            payload["plan"] = {"source": "llm", **plan}
        payload["method"] = METHOD
        payload["survey_question"] = survey_question()
        payload["followups"] = [item for item in FOLLOWUPS if item.lower() != text.lower()][:3]
        payload["summary"] = fallback_summary(payload)
        return payload

    if plan is None:
        groups = _groups(spec, parsed)
    else:
        groups = _group_rows(spec, plan.get("compare_years") or [], plan.get("split_year") is not None)
    slices = [_summarize(_apply(records, group), group["label"]) for group in groups]
    if plan is None:
        mode = _mode(text, parsed, spec, slices)
        if mode == "stance" and qtype != "yes_no_explain":
            # "How many" on a survey with no yes/no item is a count of comments, not stances.
            mode = "themes"
        focus = _focus_themes(parsed["normalized"])
        residual = parsed["residual"]
    else:
        mode = "compare" if len(slices) > 1 else ("stance" if plan.get("mode") == "stance" else "themes")
        wanted = set(plan.get("themes") or [])
        focus = [item for item in COMPILED if item[0] in wanted]
        residual = list(plan.get("topic_terms") or [])

    # A leftover topic is not one of the counted reasons. It is answered from
    # the comments that mention it, never from the whole file. A nearby theme,
    # such as co-op in a question about co-op pay, narrows those comments.
    refusal = ""
    if plan is None:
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
        terms = _topic_terms(_leftover(parsed["normalized"], focus, residual))
        if bare_change:
            refusal = "needs_year"
        elif ungrouped:
            refusal = "needs_two_groups"
    else:
        terms = _topic_terms(residual)
        if plan.get("refuse") in REFUSALS:
            refusal = plan["refuse"]
        elif plan.get("mode") == "compare" and len(groups) < 2:
            refusal = "needs_two_groups"
    missing = unmeasured(parsed["normalized"])
    if missing:
        # Search only for the measure itself, never for "average" or "rate".
        terms = [missing["term"]]
    note = ""
    refusal_line = ""
    mentions = None
    if _outside_years(text):
        mode = "unsupported"
        note = REFUSALS["outside_years"]
        refusal_line = REFUSAL_LINES["outside_years"]
    elif refusal:
        mode = "unsupported"
        note = REFUSALS[refusal]
        refusal_line = REFUSAL_LINES[refusal]
    elif terms:
        named = []
        for _, _, focus_patterns in focus:
            hit = next((m for p in focus_patterns if (m := p.search(parsed["normalized"]))), None)
            if hit:
                named.append(hit.group(0).replace("coop", "co-op"))
        topic = " ".join(named[:1] + terms)
        patterns = [re.compile(rf"\b{re.escape(_stem(term))}\w*") for term in terms]
        mentions = {"topic": topic, "terms": terms, "groups": []}
        narrowed = []
        for group in groups:
            chosen = _apply(records, group)
            hits = [
                record
                for record in chosen
                if record.bucket in {"pass", "label_only"}
                and all(pattern.search(record.normalized) for pattern in patterns)
                and (not focus or any(p.search(record.normalized) for _, _, ps in focus for p in ps))
            ]
            label = _mention_label(group["label"], topic)
            mentions["groups"].append({"label": label, "matched": len(hits), "of": len(chosen)})
            narrowed.append(_summarize(hits, label))
        slices = narrowed
        if not any(item["matched"] for item in mentions["groups"]):
            mode = "unsupported"
            note = f"No comment in this slice mentions {topic}."
            refusal_line = f'{CANT} no comment mentions "{topic}". If that is a typo, check the spelling.'
        else:
            note = (
                f"The survey does not count {topic} as a reason. These figures are only the comments "
                f"that mention {topic}. Do not give an average, amount, or rate that is not in the findings."
            )

    if not COMPILED and mode == "themes" and not mentions and not missing and not refusal_line:
        # No approved themes yet: answer the scope (and stance on a yes/no survey) only.
        return _finish(_no_themes(slices[0], spec, groups, qtype, mode, text), text, parsed, plan)
    payload = _compose(text, mode, slices, focus, residual)
    if mode == "compare":
        # A comparison about reasons is a table of reasons; otherwise two yes/no donuts.
        payload["about_reasons"] = bool(focus) or _asks_reasons(text)
    if mentions and mode != "unsupported":
        payload["basis"] = "mentions"
        payload["mentions"] = mentions
        payload["headline"] = _mention_headline(mentions, payload)
    if refusal_line:
        payload["headline"] = refusal_line
    if missing:
        # The survey never measured this. Refuse first, then say what is there.
        matched = sum(item["matched"] for item in (mentions or {}).get("groups") or [])
        quoted = any(piece.get("quotes") for piece in payload.get("slices") or [])
        if missing["line"] not in payload["headline"]:
            if matched:
                rest = f"{matched:,} comments mention {missing['shown']}" + ("; a few are shown below." if quoted else ".")
            else:
                rest = f"No comment mentions {missing['shown']}."
            payload["headline"] = f"{missing['line']} {rest}"
        payload["support"] = "insufficient"
        payload["unmeasured"] = missing["measure"]
        note = (
            f"The survey does not record {missing['measure']} data. Say that first, then at most one sentence "
            f"on how many comments mention {missing['shown']}. Do not rank reasons."
        )
    if payload.get("support") == "insufficient" or mode == "unsupported":
        payload["refusal"] = payload["headline"].split(". ")[0].rstrip(".") + "."
    if note:
        payload["note"] = note
    if parsed.get("read_as"):
        payload["read_as"] = parsed["read_as"]
    if plan is not None:
        payload["plan"] = {"source": "llm", **plan}
    payload["scope"] = _scope(spec, groups)
    payload["method"] = METHOD
    payload["survey_question"] = survey_question()
    payload["followups"] = [item for item in FOLLOWUPS if item.lower() != text.lower()][:3]
    payload["summary"] = fallback_summary(payload)
    return payload


def _finish(payload: dict, text: str, parsed: dict, plan: dict | None) -> dict:
    """The fields every answer carries, then the counted summary."""
    if parsed.get("read_as"):
        payload["read_as"] = parsed["read_as"]
    if plan is not None:
        payload["plan"] = {"source": "llm", **plan}
    payload["method"] = METHOD
    payload["survey_question"] = survey_question()
    payload["followups"] = [item for item in FOLLOWUPS if item.lower() != text.lower()][:3]
    payload["summary"] = payload.get("summary") or fallback_summary(payload)
    return payload


def fallback_summary(payload: dict) -> str:
    """The no-key / LLM-failed summary: 3-4 plain sentences from counted figures only.

    Sentence 1 is the headline (the direct answer). Sentence 2 is the main
    supporting fact or difference; the third and fourth add context. A
    refusal stays 1-2 sentences. Shown figures are not repeated past the
    headline, so the side panel is not read back number by number.
    """
    headline = (payload.get("summary") or payload.get("headline") or "").strip()
    slices = payload.get("slices") or []
    if payload.get("mode") == "unsupported" or payload.get("support") == "insufficient" or not slices:
        return headline
    if payload.get("basis") == "mentions":
        sentences = _split(headline)
        topic = (payload.get("mentions") or {}).get("topic") or "that word"
        sentences.append(
            f"These counts cover only the comments that mention {topic}, which the survey does not count as a reason."
        )
    elif payload.get("mode") == "breakdown":
        # Same rules as the model: the headline, the leading reason when it differs,
        # the groups too small to rank, then the campus caveat; 2 or 3 sentences.
        breakdown = payload.get("breakdown") or {}
        lead = breakdown.get("lead_sentence") or ""
        extras = [lead] if breakdown.get("lead_differs") else []
        extras += [breakdown.get("few_sentence") or "", breakdown.get("caveat") or ""]
        if not breakdown.get("lead_differs"):
            extras.append(lead)
        sentences = _split(headline) + [item for item in extras if item]
        noun = _BREAKDOWN_NAMES.get(breakdown.get("by"), "group")
        sentences.append(f"The chart shows how students answered in each {noun}.")
    elif payload.get("mode") == "compare" and len(slices) >= 2:
        sentences = _compare_fallback(headline, slices[0], slices[1])
    elif payload.get("mode") == "stance":
        sentences = _stance_fallback(headline, slices[0])
    else:
        sentences = _theme_fallback(headline, slices[0])
    cleaned = []
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence and sentence not in cleaned:
            cleaned.append(sentence)
    if len(cleaned) < 3 and any(piece.get("quotes") for piece in slices):
        cleaned.append("The quotations below show how students put it in their own words.")
    if len(cleaned) < 3:
        cleaned.append("The chart and the panel beside it give the full counts.")
    return " ".join(cleaned[:4])


def _split(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"\u201c'])", (text or "").strip())
    return [part.strip() for part in parts if part.strip()]


def _public_yes(piece: dict) -> int:
    stance = piece.get("stance") or {}
    labeled = sum(stance.get(name, 0) for name in ("yes", "no", "mixed", "unsure"))
    return round(100 * stance.get("yes", 0) / labeled) if labeled else 0


def _public_lead(piece: dict) -> dict | None:
    named = [theme for theme in piece.get("themes") or [] if theme.get("explanations")]
    return max(named, key=lambda theme: theme["explanations"], default=None)


def _stance_fallback(headline: str, piece: dict) -> list[str]:
    stance = piece.get("stance") or {}
    yes, no = stance.get("yes", 0), stance.get("no", 0)
    if yes >= no:
        second = "No answers were less common, and unsure or mixed answers made up a smaller part of the comments."
    else:
        second = "More students said no than yes, and unsure or mixed answers made up a smaller part of the comments."
    sentences = [headline, second]
    lead = _public_lead(piece)
    if lead:
        sentences.append(f"Among comments that give a reason, {lead['label'].lower()} comes up most often.")
    return sentences


def _theme_fallback(headline: str, piece: dict) -> list[str]:
    themes = [theme for theme in piece.get("themes") or [] if theme.get("explanations")]
    sentences = [headline]
    lead = themes[0] if themes else None
    if lead:
        by_count = sorted(themes, key=lambda theme: theme["explanations"], reverse=True)
        ahead = [theme for theme in by_count if theme["explanations"] > lead["explanations"]]
        behind = [theme for theme in by_count if theme is not lead and theme["explanations"] < lead["explanations"]][:2]
        strong = lead.get("share", 0) >= 35 or lead.get("focus")
        if ahead:
            names = ahead[0]["label"].lower()
            if len(ahead) > 1:
                names = ", ".join(theme["label"].lower() for theme in ahead[:2])
            sentences.append(f"{_cap(names)} {'come' if len(ahead) > 1 else 'comes'} up more often across all the comments.")
        elif not strong and len(themes) >= 2:
            sentences.append(
                f"{_cap(lead['label'])} and {themes[1]['label'].lower()} come up most often, with others close behind."
            )
        elif behind:
            tail = behind[0]["label"].lower()
            if len(behind) > 1:
                tail += " and " + behind[1]["label"].lower()
            sentences.append(f"{_cap(tail)} {'are' if len(behind) > 1 else 'is'} the next most common, well behind it.")
    yes = _public_yes(piece)
    stance = piece.get("stance") or {}
    if yes > 50:
        sentences.append("Most of these students opened their comment with yes.")
    elif stance.get("no", 0) > stance.get("yes", 0):
        sentences.append("More of these students opened their comment with no than yes.")
    elif stance.get("yes", 0) > stance.get("no", 0):
        sentences.append("More of these students opened their comment with yes than no.")
    if len(sentences) < 2:
        sentences.append("The comments do not point to one clear reason beyond this.")
    return sentences


def _compare_fallback(headline: str, left: dict, right: dict) -> list[str]:
    sentences = [headline]
    about_reason = "name" in headline.lower() or "came up" in headline.lower()
    left_lead, right_lead = _public_lead(left), _public_lead(right)
    if about_reason:
        left_yes, right_yes = _public_yes(left), _public_yes(right)
        if abs(left_yes - right_yes) <= 2:
            sentences.append(
                f"{_cap(plain_group(left['label']))} and {plain_group(right['label'])} were about equally likely to say yes."
            )
        else:
            low, high = (left, right) if left_yes < right_yes else (right, left)
            sentences.append(
                f"{_cap(plain_group(low['label']))} were also less likely to say yes than {plain_group(high['label'])}."
            )
    if left_lead and right_lead:
        if left_lead["id"] == right_lead["id"]:
            sentences.append(f"Both groups most often name {left_lead['label'].lower()}.")
        else:
            sentences.append(
                f"{_cap(plain_group(left['label']))} most often name {left_lead['label'].lower()}, "
                f"and {plain_group(right['label'])} most often name {right_lead['label'].lower()}."
            )
    return sentences


def _has_words(text: str) -> bool:
    return any(character.isalpha() for character in normalize(text))


# Words that shape a request without naming a topic to search for.
_REQUEST_WORDS = {
    "average", "typical", "usual", "usually", "starting", "start", "overall", "general",
    "generally", "common", "commonly", "like", "please", "chart", "graph", "plot", "table",
    "summary", "summarize", "summarise", "breakdown", "break", "down", "data", "number",
    "numbers", "count", "counts", "list", "top", "biggest", "best", "worst", "kind", "kinds",
    "type", "types", "thing", "things", "anything", "something", "everything", "lot", "much",
    "can", "could", "would", "should", "will", "you", "me", "let", "know", "see", "look",
    "want", "need", "get", "make", "made", "find", "found", "think", "thought", "opinion",
    "opinions", "view", "views", "overview", "insight", "insights", "survey", "item", "question",
    "questions", "answer", "answers", "respondent", "respondents", "university", "school", "now",
    "today", "currently", "current", "recent", "recently", "according", "based", "regarding",
    "specifically", "mainly", "primarily", "mostly", "usual", "often", "frequently", "commonly",
    "also", "still", "even", "ever", "very", "too", "really", "pretty", "quite", "say", "talk",
    "talking", "tell", "telling", "said", "says", "hello", "hey", "thanks", "thank",
    "rate", "rates", "rated", "rating", "ratings", "rank", "ranked", "feel", "feelings",
    "most", "fewest", "highest", "lowest", "least", "which", "answered",
    "response", "responses", "comment", "comments", "reply", "replies",
}


def _topic_terms(leftover: list[str]) -> list[str]:
    """Mention topics: leftover words that are not question wording or stop words."""
    stop = topic_stop_words(PROFILE)
    terms = []
    for token in leftover:
        if token in _REQUEST_WORDS or token in stop or len(token) < 3 or token in terms:
            continue
        terms.append(token)
    return terms[:3]


def _stem(term: str) -> str:
    """A loose stem so salary also finds salaries, and employers finds employer."""
    for suffix in ("ies", "es", "s", "y"):
        if term.endswith(suffix) and len(term) - len(suffix) >= 4:
            return term[: -len(suffix)]
    return term


def _mention_label(label: str, topic: str) -> str:
    if label == "All respondents":
        return f"Comments mentioning {topic}"
    return f"{label} · mentioning {topic}"


def _mention_headline(mentions: dict, payload: dict) -> str:
    groups = mentions["groups"]
    topic = mentions["topic"]
    if len(groups) == 1:
        opening = f"{groups[0]['matched']:,} comments mention {topic}."
    else:
        left, right = groups[:2]
        opening = (
            f"{left['matched']:,} comments from {plain_group(left['label'])} and "
            f"{right['matched']:,} from {plain_group(right['label'])} mention {topic}."
        )
    if payload.get("support") == "insufficient":
        fewest = min(item["matched"] for item in groups[:2])
        return f"{CANT} only {fewest:,} comments mention {topic}, too few to say what they have in common."
    lead = None
    slices = payload.get("slices") or []
    if len(slices) == 1:
        named = [theme for theme in slices[0].get("themes") or [] if theme.get("explanations")]
        lead = max(named, key=lambda theme: theme["explanations"], default=None)
    if lead:
        return f"{opening} The advantage they name most often is {lead['label'].lower()}."
    return f"{opening} {payload.get('headline') or ''}".strip()


def _outside_years(question: str) -> bool:
    """Years are read from the original question. Normalize collapses 1999 to 19."""
    years = [int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", question or "")]
    return any(year < YEAR_FIRST or year > YEAR_LAST for year in years)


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
    law = re.search(r"\blaw students?\b|\blaw school\b|\bschool of law\b", normalized) if LAW_LEVEL else None
    if LAW_LEVEL and law is None and comparing and (under or grad):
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
        return f"{year_from}–{YEAR_LAST}"
    if year_to:
        return f"{YEAR_FIRST}–{year_to}"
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


def _prepared_alias(alias: str) -> str:
    """An alias in the same form as a normalized question, so d'amore and Bouvé match."""
    return normalize(_fold_marks(alias))


def _alias_at(alias: str, normalized: str) -> int | None:
    """Where a college or campus alias occurs, or None. A phrase has to match as a whole."""
    prepared = _prepared_alias(alias)
    if not prepared:
        return None
    match = re.search(rf"(?<![a-z0-9]){re.escape(prepared)}(?![a-z0-9])", normalized)
    return match.start() if match else None


def _fold_marks(text: str) -> str:
    """Drop accents so Bouvé matches the college alias. Corpus text is left as stored."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(character for character in decomposed if not unicodedata.combining(character))


def _within_one(left: str, right: str) -> bool:
    """True when one string is a single insertion or substitution away from the other."""
    if abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right)) == 1
    if len(left) > len(right):
        left, right = right, left
    skipped = False
    i = 0
    for character in right:
        if i < len(left) and left[i] == character:
            i += 1
        elif skipped:
            return False
        else:
            skipped = True
    return i == len(left)


def _distance_at_most(left: str, right: str, limit: int) -> int | None:
    if abs(len(left) - len(right)) > limit:
        return None
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        low = limit + 1
        for j, right_char in enumerate(right, start=1):
            cost = 0 if left_char == right_char else 1
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + cost))
            low = min(low, current[-1])
        if low > limit:
            return None
        previous = current
    distance = previous[-1]
    return distance if distance <= limit else None


# Words a question may misspell that the parser needs to read: groups,
# places, reasons, and the words that set a comparison or a change.
_THEME_WORDS = {
    "coop", "coops", "intern", "interns", "internship", "internships", "experience", "industry", "world",
    "hands", "network", "networks", "networking", "alumni", "connection", "connections", "reputation",
    "prestigious", "brand", "recognition", "doors", "resume", "recruiting", "recruiter", "recruiters",
    "career", "services", "offers", "global", "campus", "campuses", "international", "location",
    "difference", "unique", "matter", "special", "better", "tuition", "expensive", "debt", "burnout",
    "stress", "stressful", "professor", "professors", "faculty", "coursework", "curriculum", "salary",
    "employers", "employer",
}
_CHANGE_WORDS = {"change", "changed", "changes", "compare", "compared", "comparison", "differ", "differs",
                 "different", "differently", "versus", "between"}

# Breakdown mode: a trigger word, then (after at most two filler words) the
# name of a grouping. Only the grouping's name counts, never a value such as
# "graduates", so "graduates of 2024" or "by graduate vs undergraduate" are not
# breakdowns. "as per" is read through "per".
_BREAKDOWN_NOUNS = {
    "college": ("college", "colleges"),
    "year": ("year", "years"),
    "level": ("level", "levels"),
    "campus": ("campus", "campuses"),
}
_BASE_NOUNS = {key: tuple(value) for key, value in _BREAKDOWN_NOUNS.items()}
_BREAKDOWN_TRIGGERS = {"each", "every", "all", "per", "by", "across"}
_BREAKDOWN_FILLERS = {
    "the", "of", "their", "student", "students", "graduating", "grad", "school", "single",
    "individual", "separate", "different", "various", "respective", "all", "each", "every",
}
BREAKDOWN_MIN_COMMENTS = 20
BREAKDOWN_MAX_ROWS = 10
CAMPUS_CAVEAT = (PROFILE.get("campus_caveat") or {}).get("text") or ""


def _typo_targets() -> set[str]:
    words = set(_THEME_WORDS) | _CHANGE_WORDS
    # A survey's own theme keywords (approved or suggested) are words a question may misspell.
    for theme in list(PROFILE.get("themes") or []) + list(PROFILE.get("theme_candidates") or []):
        for keyword in theme.get("keywords") or []:
            words.update(normalize(keyword).split())
    words |= {"undergraduate", "undergraduates", "graduate", "graduates", "students", "student"}
    words |= {noun for nouns in _BREAKDOWN_NOUNS.values() for noun in nouns}
    for _, aliases in COLLEGES:
        for alias in aliases:
            words.update(_prepared_alias(alias).split())
    for _, alias in CAMPUSES:
        words.update(alias.split())
    words |= {word for word in META_WORDS if len(word) >= 5}
    words |= {"response", "responses", "comment", "comments", "answered", "fewest", "highest", "lowest"}
    return {word for word in words if len(word) >= 4}


TYPO_TARGETS = _typo_targets()
# A word this common in the comments is a real word, never a typo.
_COMMON_IN_COMMENTS = 10
# A corpus word this common can be a correction target, so "salery" finds salary.
_TARGET_IN_COMMENTS = 20

_VOCABULARY: dict[int, tuple[int, dict[str, int]]] = {}


def vocabulary(records: list[Record]) -> dict[str, int]:
    """Word counts across the loaded comments, cached for the current file."""
    key = id(records)
    cached = _VOCABULARY.get(key)
    if cached and cached[0] == len(records):
        return cached[1]
    counts: dict[str, int] = {}
    for record in records:
        for token in record.normalized.split():
            counts[token] = counts.get(token, 0) + 1
    _VOCABULARY.clear()
    _VOCABULARY[key] = (len(records), counts)
    return counts


def _known_word(token: str) -> bool:
    from pipeline.hard_filter import LABELS, STANCE

    return (
        token in TYPO_TARGETS
        or token in META_WORDS
        or token in FUNCTION
        or token in _REQUEST_WORDS
        or token in STANCE
        or token in LABELS
    )


def _correction(token: str, counts: dict[str, int] | None) -> str | None:
    """The word a misspelled question word was meant to be, or None to leave it alone.

    A listed college alias is a known word, so it is not rewritten. A spelling
    that shows up often in the comments is left alone too. The alias list still
    matches either one; edit distance is not the only way a college is named.
    """
    if len(token) < 5 or any(character.isdigit() for character in token) or _known_word(token):
        return None
    seen = (counts or {}).get(token, 0)
    if seen >= _COMMON_IN_COMMENTS:
        return None
    limit = 1 if len(token) < 7 else 2
    pool = set(TYPO_TARGETS)
    if counts:
        pool |= {word for word, n in counts.items() if n >= _TARGET_IN_COMMENTS and len(word) >= 5}
    found = []
    for word in pool:
        if word[0] != token[0] or abs(len(word) - len(token)) > limit:
            continue
        # A longer or shorter form of the same word ("internal", "intern") is a different word.
        if (word.startswith(token) or token.startswith(word)) and abs(len(word) - len(token)) >= 2:
            continue
        distance = _distance_at_most(token, word, limit)
        if distance is None:
            continue
        frequency = (counts or {}).get(word, 0)
        # A rare word in the comments is only corrected toward a far more common one.
        if seen and frequency < 20 * seen:
            continue
        found.append((distance, 0 if word in TYPO_TARGETS else 1, -frequency, word))
    if not found:
        return None
    found.sort()
    best = found[0]
    rivals = [item for item in found[1:] if item[:2] == best[:2] and item[1] == 0]
    if best[1] == 0 and any(not (r[3].startswith(best[3][:-1]) or best[3].startswith(r[3][:-1])) for r in rivals):
        return None  # two different targets are equally close: do not guess
    return best[3]


def _fold_question_typos(normalized: str, counts: dict[str, int] | None = None) -> tuple[str, list[dict]]:
    """Correct near misses of words the parser reads. Known words, short words, and numbers stay put."""
    folded = []
    read_as = []
    for token in normalized.split():
        fixed = _correction(token, counts)
        if fixed and fixed != token:
            folded.append(fixed)
            if not any(item["from"] == token for item in read_as):
                read_as.append({"from": token, "to": fixed})
        else:
            folded.append(token)
    return " ".join(folded), read_as


# A group-only word ("business", "science", "cs") names the college in
# "business students", "the business college", or "business and engineering".
# "about business" stays a topic.
_GROUP_NOUNS = {"student", "students", "college", "colleges", "school", "schools"}
_GROUP_JOINERS = {"and", "or", "versus", "vs"}
_GROUP_FILLERS = {"the", "a", "an"}


def group_bare_words() -> set[str]:
    """Single-word aliases that select a college only when used as the group."""
    words = set()
    for aliases in GROUP_ONLY.values():
        for alias in aliases:
            prepared = _prepared_alias(alias)
            if prepared and " " not in prepared:
                words.add(prepared)
    return words


def _names_a_college(tokens: list[str], index: int, exclude: str) -> bool:
    """True when the tokens at index begin some other college's name."""
    if index < 0 or index >= len(tokens):
        return False
    window = " ".join(tokens[index : index + 4])
    for _name, aliases in COLLEGES:
        for alias in aliases:
            prepared = _prepared_alias(alias)
            if not prepared or prepared == exclude:
                continue
            if window == prepared or window.startswith(prepared + " "):
                return True
    for _name, short in _SHORT.items():
        prepared = _prepared_alias(short)
        if not prepared or prepared == exclude:
            continue
        if window == prepared or window.startswith(prepared + " "):
            return True
    return False


def _used_as_group(tokens: list[str], index: int) -> bool:
    """The word at index is the group, not a topic ("about business")."""
    word = tokens[index]
    if index + 1 < len(tokens) and tokens[index + 1] in _GROUP_NOUNS:
        return True
    if index + 1 < len(tokens) and tokens[index + 1] in _GROUP_JOINERS:
        probe = index + 2
        if probe < len(tokens) and tokens[probe] in _GROUP_FILLERS:
            probe += 1
        if _names_a_college(tokens, probe, word):
            return True
    prev = index - 1
    if prev >= 0 and tokens[prev] in _GROUP_FILLERS:
        prev -= 1
    if prev >= 0 and tokens[prev] in _GROUP_JOINERS:
        probe = prev - 1
        if probe >= 0 and tokens[probe] in _GROUP_FILLERS:
            probe -= 1
        if _names_a_college(tokens, probe, word):
            return True
    return False


def _inside(start: int, end: int, covered: list[tuple[int, int]]) -> bool:
    """True when this word sits inside a longer alias, such as computer science."""
    return any(start >= left and end <= right and end - start < right - left for left, right in covered)


def group_alias_spots(word: str, normalized: str, covered: list[tuple[int, int]] | None = None) -> list[int]:
    """Where a group-only college word is used as the group."""
    prepared = _prepared_alias(word)
    if not prepared or " " in prepared:
        return []
    tokens = list(re.finditer(r"[a-z0-9]+", normalized))
    words = [match.group() for match in tokens]
    spots = []
    for index, match in enumerate(tokens):
        if words[index] != prepared or (covered and _inside(match.start(), match.end(), covered)):
            continue
        if _used_as_group(words, index):
            spots.append(match.start())
    return spots


def _college_hits(normalized: str) -> list[tuple[int, str, list[str]]]:
    """Colleges named in an already-normalized question, earliest alias first."""
    skip = {
        name: {prepared for word in words if (prepared := _prepared_alias(word)) and " " not in prepared}
        for name, words in GROUP_ONLY.items()
    }
    always: list[tuple[int, str, str]] = []
    covered: list[tuple[int, int]] = []
    for name, aliases in COLLEGES:
        blocked = skip.get(name, set())
        for alias in aliases:
            prepared = _prepared_alias(alias)
            if not prepared or prepared in blocked:
                continue
            at = _alias_at(prepared, normalized)
            if at is None:
                continue
            always.append((at, name, prepared))
    spans = [(at, at + len(prepared)) for at, _name, prepared in always]
    # "science students" must not also match inside "computer science students".
    always = [
        (at, name, prepared)
        for at, name, prepared in always
        if not any(left < at < right or (left == at and right > at + len(prepared)) for left, right in spans)
    ]
    covered = [(at, at + len(prepared)) for at, _name, prepared in always]
    grouped: list[tuple[int, str, str]] = []
    for name, words in GROUP_ONLY.items():
        for word in words:
            prepared = _prepared_alias(word)
            for at in group_alias_spots(word, normalized, covered):
                grouped.append((at, name, prepared))
    by_name: dict[str, list[tuple[int, str]]] = {}
    for at, name, alias in always + grouped:
        by_name.setdefault(name, []).append((at, alias))
    found = []
    for name, hits in by_name.items():
        hits.sort()
        found.append((hits[0][0], name, [alias for _, alias in hits]))
    found.sort()
    return found


def _token_close(word: str, token: str) -> bool:
    """True when a question token is the alias word or one edit from it."""
    if word == token:
        return True
    if len(word) < 5 or len(token) < 4:
        return False
    if token.startswith(word) or word.startswith(token):
        return True
    return _distance_at_most(word, token, 1 if len(word) < 7 else 2) is not None


def college_named(name: str, question: str) -> bool:
    """True when the question names this college. A group-only word counts only as the group."""
    raw = normalize(_fold_marks(question))
    if any(found == name for _, found, _aliases in _college_hits(raw)):
        return True
    blocked = {_prepared_alias(word) for word in GROUP_ONLY.get(name, ()) if _prepared_alias(word)}
    phrases = []
    for college in PROFILE.get("colleges") or []:
        if college.get("name") != name:
            continue
        for alias in list(college.get("aliases") or []) + list(college.get("planner_words") or []):
            prepared = _prepared_alias(alias)
            if prepared and prepared not in blocked:
                phrases.append(prepared)
        break
    tokens = raw.split()
    for phrase in phrases:
        parts = phrase.split()
        if parts and all(any(_token_close(part, token) for token in tokens) for part in parts):
            return True
    return False


def _parse(question: str, counts: dict[str, int] | None = None) -> dict:
    raw = normalize(_fold_marks(question))
    normalized, read_as = _fold_question_typos(raw, counts)
    # Match the alias list on the corrected question and on the original. A
    # spelling _correction refuses (common in the comments, or already an alias)
    # still selects the college. Edit distance is not the only path.
    merged: dict[str, tuple[int, list[str]]] = {}
    for at, name, aliases in _college_hits(normalized):
        merged[name] = (at, list(aliases))
    if raw != normalized:
        for at, name, aliases in _college_hits(raw):
            if name not in merged:
                merged[name] = (at, list(aliases))
    found = sorted((at, name) for name, (at, _aliases) in merged.items())
    colleges = [name for _, name in found]
    matched_aliases = [alias for _at, aliases in merged.values() for alias in aliases]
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
    if matched_campuses:
        consumed.update({"campus", "campuses"})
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
        "read_as": read_as,
    }


def _named_years(normalized: str) -> list[int]:
    return [int(year) for year in re.findall(rf"\b{_YEAR}\b", normalized)]


def _years(normalized: str) -> tuple[int | None, int | None]:
    # "from 2018 to 2020" and "between 2018 and 2020" are closed ranges.
    closed = re.search(
        rf"\b(?:from|between)\s+{_YEAR}\s+(?:to|and|through|until)\s+{_YEAR}\b",
        normalized,
    )
    if closed:
        first, last = sorted((int(closed.group(1)), int(closed.group(2))))
        return first, last
    after = re.search(rf"\bafter\s+{_YEAR}\b", normalized)
    if after:
        return int(after.group(1)) + 1, None
    since = re.search(rf"\b(?:since|from)\s+{_YEAR}\b", normalized)
    if since:
        return int(since.group(1)), None
    before = re.search(rf"\bbefore\s+{_YEAR}\b", normalized)
    if before:
        return None, int(before.group(1)) - 1
    until = re.search(rf"\b(?:until|through)\s+{_YEAR}\b", normalized)
    if until:
        return None, int(until.group(1))
    found = [int(year) for year in re.findall(rf"\b{_YEAR}\b", normalized)]
    if len(found) >= 2:
        return min(found), max(found)
    if len(found) == 1:
        return found[0], found[0]
    return None, None


def _plan_parsed(parsed: dict, plan: dict) -> dict:
    """The parse with groups and years taken from a validated plan. Text fields stay."""
    campuses = list(plan.get("campuses") or [])
    year_from, year_to = plan.get("year_from"), plan.get("year_to")
    pair = plan.get("compare_years") or []
    if len(pair) == 2:
        year_from, year_to = min(pair), max(pair)
    elif plan.get("split_year") is not None:
        year_from = plan["split_year"]
    return {
        **parsed,
        "colleges": list(plan.get("colleges") or []),
        "levels": list(plan.get("levels") or []),
        "campus": campuses[0] if len(campuses) == 1 else "",
        "campuses": campuses,
        "year_from": year_from,
        "year_to": year_to,
    }


def _groups(spec: dict, parsed: dict) -> list[dict]:
    """One slice, or two when the question compares groups or two time spans."""
    named = sorted(set(_named_years(parsed["normalized"])))
    year_pair = len(named) >= 2 and re.search(
        r"\bchang|\b(?:differ\w*|compare\w*|comparison|versus|vs)\b",
        parsed["normalized"],
    )
    return _group_rows(spec, named[:2] if year_pair else [], _wants_period_compare(parsed))


def _group_rows(spec: dict, year_pair: list[int], period: bool) -> list[dict]:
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
    if len(year_pair) == 2 and len(colleges) < 2 and len(levels) < 2 and len(campuses) < 2:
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
            for year in year_pair
        ]
    if period and len(colleges) < 2 and len(levels) < 2:
        start = spec["year_from"] or 2021
        college = colleges[0] if colleges else ""
        level = levels[0] if levels else ""
        end = spec["year_to"]
        earlier = _span_label(college, level, spec["campus"], f"{YEAR_FIRST}–{start - 1}")
        if end is None or end == YEAR_LAST:
            later_span = f"{start}–{YEAR_LAST}"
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


_LEVEL_NOUNS = {"Undergraduates": "undergraduates", "Graduates": "graduate students", "Law": "law students"}
_CAMPUS_NAMES = {label.split(",")[0] for label, _ in CAMPUSES}


def plain_group(label: str) -> str:
    """A slice label read aloud: "Graduates" is graduate students, "Law · 2016" is law students in 2016."""
    label = re.sub(r"^Comments mentioning .*$|\s·\smentioning .*$", "", label or "").strip()
    if not label or label == "All respondents":
        return "students"
    parts = label.split(" · ")
    years = [part for part in parts if part[:1].isdigit()]
    campus = [part for part in parts if part in _CAMPUS_NAMES]
    levels = [part for part in parts if part in _LEVEL_NOUNS]
    others = [part for part in parts if part not in years and part not in campus and part not in levels]
    noun = _LEVEL_NOUNS[levels[0]] if levels else "students"
    if noun == "law students" and "Law" in others:
        others.remove("Law")
    phrase = " ".join(others + [noun])
    if campus:
        phrase += f" at the {campus[0]} campus"
    if years:
        phrase += f" in {years[0]}"
    return phrase


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _periods(left: dict, right: dict) -> bool:
    return all(piece["label"][:1].isdigit() and " · " not in piece["label"] for piece in (left, right))


def _reason_gap(left: dict, right: dict, theme_id: str, label: str) -> str:
    """How often one reason came up in each group, in everyday words, with both values."""
    a = next((theme["share"] for theme in left["themes"] if theme["id"] == theme_id), 0)
    b = next((theme["share"] for theme in right["themes"] if theme["id"] == theme_id), 0)
    if _periods(left, right):
        where = "in both periods"
        place = lambda piece: f"in {piece['label']}"  # noqa: E731
    else:
        where = f"among {plain_group(left['label'])} and {plain_group(right['label'])}"
        place = lambda piece: f"among {plain_group(piece['label'])}"  # noqa: E731
    if abs(a - b) <= 2:
        return f"{_cap(label)} came up about as often {where} ({a}% vs {b}%)."
    high, low = (left, right) if a > b else (right, left)
    return f"{_cap(label)} came up more often {place(high)} than {place(low)} ({max(a, b)}% vs {min(a, b)}%)."


def _yes_gap(left: dict, right: dict) -> str:
    left_yes, _ = _yes_share(left)
    right_yes, _ = _yes_share(right)
    if abs(left_yes - right_yes) <= 2:
        return (
            f"{_cap(plain_group(left['label']))} and {plain_group(right['label'])} were about as likely "
            f"to say yes ({left_yes}% vs {right_yes}%)."
        )
    low, high = (left, right) if left_yes < right_yes else (right, left)
    return (
        f"{_cap(plain_group(low['label']))} were less likely to say yes than {plain_group(high['label'])}: "
        f"{min(left_yes, right_yes)}% vs {max(left_yes, right_yes)}%."
    )


# How a reason reads after "N comments that give a reason ...".
THEME_PHRASES = {theme["id"]: theme["phrase"] for theme in PROFILE["themes"] if theme.get("phrase")}


# The reasons a comment's text names, worked out once per text. Counts are the
# same as running every pattern on every call; only the repeated work is saved.
_THEME_HITS: dict[str, tuple[str, ...]] = {}


def _theme_hits(normalized: str) -> tuple[str, ...]:
    hits = _THEME_HITS.get(normalized)
    if hits is None:
        if len(_THEME_HITS) > 500_000:
            _THEME_HITS.clear()
        hits = tuple(theme_id for theme_id, _, patterns in COMPILED if any(p.search(normalized) for p in patterns))
        _THEME_HITS[normalized] = hits
    return hits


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
    tally = {theme_id: [0, 0] for theme_id, _, _ in COMPILED}
    for record in records:
        if record.bucket not in {"pass", "label_only"}:
            continue
        column = 0 if record.bucket == "pass" else 1
        for theme_id in _theme_hits(record.normalized):
            tally[theme_id][column] += 1
    for theme_id, theme_label, _patterns in COMPILED:
        explain, short = tally[theme_id]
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


_COUNT_NOUNS = {"response", "responses", "comment", "comments", "answered", "reply", "replies"}
_RANK_WORDS = {"most", "highest", "fewest", "lowest", "least", "which"}


def _ask_shape(normalized: str) -> dict:
    """What a simple question is asking, from the group it names and the measure it asks for.

    One reading covers "which college had the most responses" and "which college said yes
    the most". It does not list questions. A trigger such as "by college" still means the
    yes-share table.
    """
    tokens = normalized.split()
    nouns = {noun: group for group, names in _BREAKDOWN_NOUNS.items() for noun in names}
    named = next((nouns[token] for token in tokens if token in nouns), None)
    trigger = _breakdown_by(normalized)
    by = named or trigger
    ranking = any(token in _RANK_WORDS for token in tokens) or trigger is not None
    has_yes = "yes" in tokens
    has_no = "no" in tokens
    has_count = any(token in _COUNT_NOUNS for token in tokens)
    if by and ranking and has_count and not has_yes and not has_no:
        return {"kind": "rank_count", "by": by}
    if by and ranking and has_yes:
        return {"kind": "breakdown", "by": by}
    if trigger:
        return {"kind": "breakdown", "by": trigger}
    fillers = FUNCTION | _REQUEST_WORDS | _BREAKDOWN_FILLERS | {"the", "a", "an", "of", "had", "have", "has", "was", "were", "did", "does"}
    content = [token for token in tokens if token not in fillers]
    if named and content and all(token in nouns for token in content):
        return {"kind": "breakdown", "by": named}
    return {}


def _shape_from_plan(plan: dict) -> dict:
    """The same shape when the question planner names a grouping the rules did not."""
    by = plan.get("breakdown")
    if by not in {"college", "year", "level", "campus"}:
        return {}
    if plan.get("rank") == "count":
        return {"kind": "rank_count", "by": by}
    return {"kind": "breakdown", "by": by}


def _asks_total(normalized: str) -> bool:
    """A headcount, such as "how many responses", rather than a yes or no."""
    tokens = normalized.split()
    if "yes" in tokens or "no" in tokens or _ask_shape(normalized).get("kind") == "rank_count":
        return False
    if "how many" not in normalized and "number of" not in normalized:
        return False
    return any(token in _COUNT_NOUNS or token in {"student", "students", "people"} for token in tokens)


def _asks_which(text: str) -> bool:
    tokens = set(normalize(text).split())
    return bool(tokens & _RANK_WORDS)


def _count_extreme(ranked: list[dict], noun: str, text: str) -> str:
    """The group with the most comments, or the fewest when that is what was asked."""
    high = max(ranked, key=lambda row: row["comments"])
    low = min(ranked, key=lambda row: row["comments"])
    if high["comments"] == low["comments"]:
        return f"Every {noun} here has the same number of comments ({high['comments']:,})."
    low_first = bool(set(normalize(text).split()) & {"fewest", "lowest", "least"})
    lead, other, lead_word, other_word = (low, high, "fewest", "most") if low_first else (high, low, "most", "fewest")
    verb = "have" if str(lead["label"]).endswith("s") else "has"
    return (
        f"{lead['label']} {verb} the {lead_word} comments ({lead['comments']:,}), "
        f"and {other['label']} the {other_word} ({other['comments']:,})."
    )


def _asks_no(normalized: str) -> bool:
    """The question asks how many said no, and does not also ask about yes."""
    tokens = set(normalized.split())
    if "yes" in tokens or "no" not in tokens:
        return False
    return bool(tokens & {"many", "percent", "percentage", "share", "said", "say", "says"})


def _breakdown_by(normalized: str) -> str | None:
    """The grouping a question breaks down by, or None. The first one named wins."""
    nouns = {noun: by for by, names in _BREAKDOWN_NOUNS.items() for noun in names}
    tokens = normalized.split()
    for index, token in enumerate(tokens):
        if token not in _BREAKDOWN_TRIGGERS:
            continue
        for step in range(1, 4):
            if index + step >= len(tokens):
                break
            word = tokens[index + step]
            if word in nouns:
                by = nouns[word]
                following = tokens[index + step + 1] if index + step + 1 < len(tokens) else ""
                # "by the year 2024" names one year; it is a filter, not a breakdown.
                if by == "year" and re.fullmatch(r"(?:19|20)\d{2}", following):
                    break
                return by
            if word not in _BREAKDOWN_FILLERS:
                break
    return None


_LEVEL_LABELS = {"undergraduate": "Undergraduates", "graduate": "Graduates", "law": "Law"}
_BREAKDOWN_NAMES = {"college": "college", "year": "year", "level": "level", "campus": "campus"}
_BREAKDOWN_PLURALS = {"college": "colleges", "year": "years", "level": "levels", "campus": "campuses"}


def _breakdown_key(record: Record, by: str):
    """The group a record belongs to, from the record's own value. None is missing data."""
    if by == "college":
        return record.college if record.college and record.college != "Not recorded" else None
    if by == "year":
        return record.year or None
    if by == "level":
        if _is_law(record):
            return "law"
        if _is_undergrad(record.level):
            return "undergraduate"
        if _is_grad(record.level):
            return "graduate"
        return None
    raw = record.campus or ""
    if not raw or raw == "Not recorded":
        return None
    # "Toronto" and "Toronto, Canada" are one campus, as a campus question reads them.
    lowered = raw.lower()
    for label, alias in CAMPUSES:
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            return label
    return raw


def _breakdown_label(key, by: str) -> str:
    if by == "college":
        return _short(key)
    if by == "year":
        return str(key)
    if by == "level":
        return _LEVEL_LABELS.get(key, str(key))
    return str(key).split(",")[0]


def _breakdown(records: list[Record], by: str, spec: dict, text: str = "") -> dict:
    """Counts per group for one grouping. Code does every count; nothing here is written by a model."""
    # Named groups in other groupings filter the comments; the grouping itself is split, not filtered.
    base_group = {
        "college": spec["colleges"][0] if by != "college" and len(spec["colleges"]) == 1 else "",
        "level": spec["levels"][0] if by != "level" and len(spec["levels"]) == 1 else "",
        "campus": spec["campus"] if by != "campus" else "",
        "year_from": spec["year_from"],
        "year_to": spec["year_to"],
    }
    base = _apply(records, base_group)
    parts: dict = {}
    missing = 0
    for record in base:
        key = _breakdown_key(record, by)
        if key is None:
            if record.bucket != "exclude":
                missing += 1
            continue
        parts.setdefault(key, []).append(record)

    rows = []
    for key, chosen in parts.items():
        label = _breakdown_label(key, by)
        piece = _summarize(chosen, label)
        comments = piece["kept"]
        enough = comments >= _min_comments()
        yes_share, clear = _yes_share(piece)
        lead = _lead(piece) if enough else None
        stance = piece["stance"]
        rows.append(
            {
                "key": key,
                "label": label,
                "comments": comments,
                "enough": enough,
                "yes": stance["yes"] if enough else None,
                "no": stance["no"] if enough else None,
                "unsure": stance["unsure"] if enough else None,
                "clear": clear if enough else None,
                "yes_share": yes_share if enough and clear else None,
                "no_share": _pct(stance["no"], clear) if enough and clear else None,
                "lead": lead["label"] if lead else None,
                "lead_id": lead["id"] if lead else None,
                "rank": None,
                "status": "" if enough else "not enough comments",
            }
        )

    ranked = sorted(
        (row for row in rows if row["yes_share"] is not None),
        key=lambda row: (-row["yes_share"], -row["comments"], row["label"]),
    )
    for position, row in enumerate(ranked, start=1):
        row["rank"] = position
    if by == "year":
        # Every year in range is shown, oldest first, so a change reads left to right.
        shown = sorted(rows, key=lambda row: row["key"])
        cut = []
        more = 0
    else:
        unranked = sorted(
            (row for row in rows if row["yes_share"] is None),
            key=lambda row: (-row["comments"], row["label"]),
        )
        ordered = ranked + unranked
        shown = ordered[:BREAKDOWN_MAX_ROWS]
        cut = [row["label"] for row in ordered[BREAKDOWN_MAX_ROWS:]]
        more = len(cut)
        # Ranks stay 1..k over the rows that are shown.
        kept_ranked = [row for row in shown if row["rank"] is not None]
        for position, row in enumerate(kept_ranked, start=1):
            row["rank"] = position

    ranked_shown = sorted((row for row in shown if row["rank"] is not None), key=lambda row: row["rank"])
    few = [row for row in shown if not row["enough"]]
    noun, plural = _BREAKDOWN_NAMES[by], _BREAKDOWN_PLURALS[by]
    notes = []
    if by == "campus":
        notes.append(CAMPUS_CAVEAT)
        if missing:
            notes.append(f"{missing:,} comments with no campus recorded are left out.")
    if more:
        notes.append(f"{more:,} more {plural if more != 1 else noun} not shown.")

    scope_spec = {**spec, "campus": "" if by == "campus" else spec["campus"]}
    scope = _scope(scope_spec, [base_group]) + f" · by {noun}"
    overall = _summarize(base, "All respondents" if not base_group["college"] else _short(base_group["college"]))
    breakdown = {
        "by": by,
        "label": _cap(noun),
        "rows": shown,
        "min_comments": _min_comments(),
        "max_rows": None if by == "year" else BREAKDOWN_MAX_ROWS,
        "ranked": len(ranked_shown),
        "few": len(few),
        "more": more,
        "cut": cut,
        "missing": missing if by == "campus" else 0,
        "caveat": CAMPUS_CAVEAT if by == "campus" else "",
    }

    if not ranked_shown:
        if not shown:
            headline = f"{CANT} no {noun} is recorded for these comments."
        else:
            headline = f"{CANT} every {noun} here has too few comments to count yes and no."
        support = "insufficient"
        paragraphs = []
    else:
        support = "enough"
        headline, paragraphs, extras = _breakdown_copy(by, ranked_shown, few)
        breakdown.update(extras)

    lead = _lead(overall)
    quotes = _quotes(overall["records"], [], [], None if lead is None else lead["id"], text) if support == "enough" else []
    payload = {
        "mode": "breakdown",
        "support": support,
        "headline": headline,
        "paragraphs": paragraphs,
        "slices": [_public_slice(overall, quotes, None)],
        "breakdown": breakdown,
        "review_questions": [],
        "scope": scope,
    }
    if notes:
        payload["note"] = " ".join(notes)
    if support == "insufficient":
        payload["refusal"] = headline
    return payload


def _breakdown_group(row: dict, by: str) -> str:
    """A breakdown row read aloud."""
    if by == "year":
        return f"students in {row['label']}"
    if by == "campus":
        return f"students at the {row['label']} campus"
    if by == "level":
        return _LEVEL_NOUNS.get(row["label"], row["label"].lower())
    return f"{row['label']} students"


def _breakdown_copy(by: str, ranked: list[dict], few: list[dict]) -> tuple[str, list[str], dict]:
    """Headline: the highest and lowest yes share with both values, or for years the
    direction from the first year to the last. Then the leading reason and the small groups."""
    plural = _BREAKDOWN_PLURALS[by]
    if len(ranked) == 1:
        only = ranked[0]
        headline = f"Only {only['label']} has enough comments to count yes and no ({only['yes_share']}% said yes)."
    elif by == "year":
        ordered = sorted(ranked, key=lambda row: row["key"])
        first, last = ordered[0], ordered[-1]
        a, b = first["yes_share"], last["yes_share"]
        if abs(a - b) <= 2:
            headline = (
                f"The share of students saying yes stayed about the same, "
                f"at {a}% in {first['label']} and {b}% in {last['label']}."
            )
        else:
            verb = "rose" if b > a else "fell"
            headline = f"The share of students saying yes {verb} from {a}% in {first['label']} to {b}% in {last['label']}."
    else:
        high, low = ranked[0], ranked[-1]
        if high["yes_share"] == low["yes_share"]:
            headline = f"Every {_BREAKDOWN_NAMES.get(by, by)} here had the same share of students saying yes ({high['yes_share']}%)."
        else:
            headline = (
                f"{high['label']} had the highest share of students saying yes ({high['yes_share']}%), "
                f"and {low['label']} the lowest ({low['yes_share']}%)."
            )

    named = [row for row in ranked if row["lead"]]
    lead_sentence, differs = "", False
    if named:
        tally: dict[str, int] = {}
        for row in named:
            tally[row["lead"]] = tally.get(row["lead"], 0) + 1
        common = max(tally, key=lambda label: (tally[label], label == named[0]["lead"]))
        others = [row for row in named if row["lead"] != common]
        if others:
            differs = True
            parts = [f"in {row['label']} it is {row['lead'].lower()}" for row in others[:2]]
            tail = f", and {len(others) - 2} more {plural} differ" if len(others) > 2 else ""
            lead_sentence = f"{common} is the leading reason in most {plural}; " + ", and ".join(parts) + tail + "."
        elif len(ranked) == 1:
            lead_sentence = f"The leading reason is {common.lower()}."
        elif len(named) == len(ranked):
            lead_sentence = f"{common} is the leading reason in every {_BREAKDOWN_NAMES.get(by, by)}."
        else:
            lead_sentence = f"{common} is the leading reason wherever one stands out."

    few_sentence = ""
    if few:
        names = [row["label"] for row in few]
        if len(names) <= 4:
            listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
            few_sentence = f"{listed} had too few comments to rank."
        else:
            few_sentence = f"{len(names)} {plural} had too few comments to rank."
    paragraphs = [sentence for sentence in (lead_sentence, few_sentence) if sentence]
    extras = {"lead_sentence": lead_sentence, "lead_differs": differs, "few_sentence": few_sentence}
    return headline, paragraphs, extras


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
            "headline": f"{CANT} the comments do not cover it.",
            "paragraphs": [
                f"The survey item is: {survey_question()}",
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
            question,
        )

    support = _support(slices, mode)
    paragraphs = []
    if mode == "compare":
        headline, paragraphs = _compare_copy(slices, support, focus, _asks_reasons(question))
    elif mode == "stance":
        headline, paragraphs = _stance_copy(slices[0], support, question)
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


def _stance_copy(piece: dict, support: str, question: str = "") -> tuple[str, list[str]]:
    stance = piece["stance"]
    labeled = stance["yes"] + stance["no"] + stance["mixed"] + stance["unsure"]
    yes_share = _pct(stance["yes"], labeled) if labeled else 0
    asked = normalize(question)
    if support == "insufficient":
        return (
            f"{CANT} there are too few comments from {plain_group(piece['label'])} to count yes and no.",
            [
                f"{piece['label']} has {piece['kept']} comments left after non-responses were set aside.",
                "Twenty is the floor used here for a headcount. Widen the year, college, or campus.",
            ],
        )
    no_share = _pct(stance["no"], labeled) if labeled else 0
    if _asks_total(asked):
        headline = f"There are {piece['n']:,} responses in this file."
    elif _asks_no(asked):
        headline = f"{stance['no']:,} students opened with no ({no_share}% of comments with a clear position)."
    elif yes_share > 50:
        headline = f"Most students whose comment starts with a clear answer said yes ({yes_share}%)."
    elif yes_share == 50:
        headline = f"Half of the students whose comment starts with a clear answer said yes ({yes_share}%)."
    else:
        headline = f"Fewer than half of the students whose comment starts with a clear answer said yes ({yes_share}%)."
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
            f"{CANT} too few comments from {plain_group(piece['label'])} give a reason.",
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
            "None of the comments that give a reason use the words this tool counts as reasons.",
            [
                f"{piece['buckets']['pass']:,} comments were long enough to keep, and none of them hit the keyword list.",
                "That is a limit of the keyword stage, not proof the comments are empty. The next stage, embeddings, is what reads those.",
            ],
        )
    if focus:
        phrase = THEME_PHRASES.get(lead["id"], f"name {lead['label'].lower()}")
        headline = f"{lead['explanations']:,} comments that give a reason {phrase}."
    elif lead["share"] >= 35:
        headline = f"The advantage students name most often is {lead['label'].lower()}."
    else:
        headline = "Students name several different advantages, and no single one stands out."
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


def _asks_reasons(question: str) -> bool:
    return re.search(r"\b(?:reasons?|why|benefits?|benifit\w*|cited|cite)\b", normalize(question)) is not None


def _compare_copy(slices: list[dict], support: str, focus=None, about_reasons: bool = False) -> tuple[str, list[str]]:
    """One plain sentence with the gap the question is about. The table holds the rest."""
    left, right = slices[0], slices[1]
    left_lead = _lead(left)
    right_lead = _lead(right)
    left_yes, left_labeled = _yes_share(left)
    right_yes, right_labeled = _yes_share(right)
    both_counted = left_labeled >= 40 and right_labeled >= 40
    same_reason = left_lead and right_lead and left_lead["id"] == right_lead["id"]
    if support == "insufficient":
        headline = (
            f"{CANT} {plain_group(left['label'])} or {plain_group(right['label'])} "
            "have too few comments that give a reason to compare."
        )
    elif focus and len(focus) == 1:
        theme_id, label, _patterns = focus[0]
        headline = _reason_gap(left, right, theme_id, label.lower())
    elif about_reasons and same_reason:
        headline = _reason_gap(left, right, left_lead["id"], left_lead["label"].lower())
    elif about_reasons and left_lead and right_lead:
        headline = (
            f"{_cap(plain_group(left['label']))} most often name {left_lead['label'].lower()}, "
            f"and {plain_group(right['label'])} most often name {right_lead['label'].lower()}."
        )
    elif both_counted:
        headline = _yes_gap(left, right)
    elif same_reason:
        headline = _reason_gap(left, right, left_lead["id"], left_lead["label"].lower())
    elif left_lead and right_lead:
        headline = (
            f"{_cap(plain_group(left['label']))} most often name {left_lead['label'].lower()}, "
            f"and {plain_group(right['label'])} most often name {right_lead['label'].lower()}."
        )
    else:
        headline = f"{_cap(plain_group(left['label']))} and {plain_group(right['label'])} are hard to compare on reasons."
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


def _quotes(
    records: list[Record], focus, residual: list[str], lead_id: str | None, question: str = ""
) -> list[Record]:
    """Three explanations from this slice, ranked by BM25 against the question."""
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

    def tiebreak(record: Record) -> tuple:
        positions = [match.start() for pattern in patterns for match in [pattern.search(record.normalized)] if match]
        earliest = min(positions) if positions else 10_000
        return (earliest, 0 if 18 <= record.words <= 70 else 1, abs(record.words - 40), -record.year, record.id)

    cues = residual if residual and not focus else retrieve.cue_terms([pattern.pattern for pattern in patterns])
    query = retrieve.query_terms(question, cues, FUNCTION)
    ranked = retrieve.rank(pool, query, tiebreak, FUNCTION)
    # Optional local embeddings reorder the top candidates; off, missing, or failing leaves BM25 order.
    ranked = embeddings.rerank(question, ranked)
    return retrieve.pick(ranked, 3, FUNCTION)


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
        focused = [{**theme, "focus": True} for theme in themes if theme["id"] in focus_ids]
        themes = focused + [theme for theme in themes if theme["id"] not in focus_ids]
    themes = themes[:6]
    return {
        "label": piece["label"],
        "n": piece["n"],
        "kept": piece["kept"],
        "buckets": piece["buckets"],
        "stance": piece["stance"],
        "themes": themes,
        "quotes": [_quote_public(record) for record in quotes],
        # Ids of every comment in the slice, so a checker can tell a quotation belongs to it.
        "members": frozenset(record.id for record in piece["records"]),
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


# A follow-up that only asks to see the previous answer's comments. Anything
# left over after these words (a college, a topic, a comparison) is a new question.
_FOLLOW_TARGET = re.compile(r"\b(?:comments?|quotes?|quotations?|examples?|explanations?)\b")
_FOLLOW_SHOW = re.compile(r"\b(?:show|list|see|display|give|pull|tell)\b")
_FOLLOW_BACK = re.compile(r"\b(?:those|these|that|previous|prior|earlier|above|used|showed|shown|last)\b")
_FOLLOW_NEW = re.compile(
    r"\b(?:how many|how much|how often|what percent|what share|why|compare|versus|differ)\b|\bvs\b"
)
_FOLLOW_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
}
_FOLLOW_FRAME = frozenset({
    "show", "showing", "list", "listing", "see", "seeing", "display", "give", "pull", "tell",
    "me", "us", "please", "can", "could", "would", "you", "your",
    "comment", "comments", "quote", "quotes", "quotation", "quotations",
    "example", "examples", "explanation", "explanations",
    "previous", "prior", "last", "earlier", "above", "used", "showed", "shown", "mentioned",
    "answer", "answers", "response", "responses",
    "another", "extra", "additional",
}) | set(_FOLLOW_NUMBERS)
QUOTE_FOLLOWUP_CAP = 8


def quote_followup(text: str) -> dict | None:
    """A request to show the previous answer's comments, or None when this is a new question.

    Returns {"count": int | None, "more": bool}. count is set only when the
    message asks for a number, and it is already capped at QUOTE_FOLLOWUP_CAP.
    """
    raw = " ".join((text or "").split())
    if not raw:
        return None
    norm = normalize(raw)
    if not _FOLLOW_TARGET.search(norm) or _FOLLOW_NEW.search(norm):
        return None
    if not (_FOLLOW_SHOW.search(norm) or _FOLLOW_BACK.search(norm)):
        return None
    count = None
    for token in norm.split():
        if token.isdigit():
            count = int(token)
            break
        if count is None and token in _FOLLOW_NUMBERS:
            count = _FOLLOW_NUMBERS[token]
    if count is not None and count < 1:
        count = None
    if count is not None:
        count = min(QUOTE_FOLLOWUP_CAP, count)
    stop = topic_stop_words(PROFILE)
    frame = _FOLLOW_FRAME | stop
    leftover = [
        token for token in norm.split()
        if not token.isdigit() and token not in frame and len(token) > 2
    ]
    if leftover:
        return None
    more = any(token in {"more", "another", "other", "others", "extra", "additional"} for token in norm.split())
    return {"count": count, "more": more}


def _as_id(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    text = str(value or "").strip()
    return int(text) if text.isdigit() else value


def _rank_explanations(pool: list[Record], question: str) -> list[Record]:
    """Explanations in the slice, best match to the previous question first."""
    if not pool:
        return []

    def tiebreak(record: Record) -> tuple:
        return (0 if 18 <= record.words <= 70 else 1, abs(record.words - 40), -record.year, record.id)

    query = retrieve.query_terms(question, [], FUNCTION)
    if not query:
        return sorted(pool, key=tiebreak)
    return retrieve.rank(pool, query, tiebreak, FUNCTION)


def expand_shown_quotes(
    records: list[Record], result: dict, question: str, preferred_ids: list, count: int
) -> int:
    """Replace slice quotations with up to `count` explanations from those same slices.

    Ids already shown on the previous turn come first. The rest are other
    explanations from the same slice, so every quotation is a real comment.
    """
    slices = result.get("slices") or []
    if not slices:
        return 0
    count = max(1, min(QUOTE_FOLLOWUP_CAP, int(count)))
    pools: list[dict] = []
    id_to_index: dict = {}
    for index, piece in enumerate(slices):
        members = piece.get("members") or frozenset()
        pool = {
            record.id: record
            for record in records
            if record.id in members and record.bucket == "pass" and not record.duplicate and record.words >= 8
        }
        pools.append(pool)
        for record_id in pool:
            id_to_index.setdefault(record_id, index)
    chosen: list[Record] = []
    seen: set = set()
    shapes: list[set[str]] = []

    def add(record: Record) -> None:
        chosen.append(record)
        seen.add(record.id)
        shapes.append(set(retrieve.tokens(record.normalized, FUNCTION)))

    for raw in preferred_ids or []:
        record_id = _as_id(raw)
        record = next((pool[record_id] for pool in pools if record_id in pool), None)
        if record is not None and record.id not in seen:
            add(record)
            if len(chosen) >= count:
                break
    if len(chosen) < count:
        rest = []
        for pool in pools:
            rest.extend(record for record_id, record in pool.items() if record_id not in seen)
        for record in _rank_explanations(rest, question):
            if len(chosen) >= count:
                break
            if record.id in seen:
                continue
            shape = set(retrieve.tokens(record.normalized, FUNCTION))
            if any(retrieve.near_copy(shape, other) for other in shapes):
                continue
            add(record)
    grouped: list[list[Record]] = [[] for _ in slices]
    for record in chosen:
        grouped[id_to_index[record.id]].append(record)
    for piece, group in zip(slices, grouped):
        piece["quotes"] = [_quote_public(record) for record in group]
    result["showing_quotes"] = True
    return len(chosen)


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
        bits.append(f"{start}–{YEAR_LAST}")
    elif end:
        bits.append(f"{YEAR_FIRST}–{end}")
    return " · ".join(bits) if bits else f"All respondents · {YEAR_FIRST}–{YEAR_LAST}"


def _short(college: str) -> str:
    return _SHORT.get(college, college)


def _pct(part: int, whole: int) -> int:
    if not whole:
        return 0
    return round(100 * part / whole)


# Question types (step 5d). The advantage survey is yes/no + explain, and none of
# this changes its answers: these branches run only for an open question, a rating
# + explain survey, or a survey whose themes are not approved yet.

_YES_NO_ASK = re.compile(
    r"\b(?:say|said|says|answer\w*|choose|chose|pick\w*)\s+(?:yes|no)\b|\byes\b.{0,24}\bno\b|\byes or no\b|\bopening position\b"
)
_RATING_WORD = r"(?:ratings?|rated|rate|scores?|stars?)"
_AVERAGE_ASK = re.compile(rf"\b(?:average|mean|typical|overall)\b.{{0,30}}\b{_RATING_WORD}\b|\b{_RATING_WORD}\b.{{0,30}}\b(?:average|mean)\b")
_GAVE_ASK = re.compile(
    rf"\b(?:gave|give|gives|rated|rate|rating of|ratings of|scored|chose|picked)\s+(?:it\s+)?(?:an?\s+)?([0-9]+)"
    rf"(?:\s*(?:or|and|to|through)\s*(?:an?\s+)?([0-9]+))?(?:\s*(?:or|and)\s+(higher|above|more|lower|below|less))?"
    rf"|\b([0-9]+)\s*(?:or|and)\s*([0-9]+)\s+{_RATING_WORD}"
)
_LOW_ASK = re.compile(rf"\blow(?:est)?\s+(?:raters?|{_RATING_WORD})|\b(?:rated|rate)\s+(?:it\s+)?(?:low|poorly|badly)\b|\bunhappy\b|\bdissatisfied\b")
_HIGH_ASK = re.compile(rf"\bhigh(?:est)?\s+(?:raters?|{_RATING_WORD})|\b(?:rated|rate)\s+(?:it\s+)?(?:high|highly|well)\b|\bsatisfied\b")
_SPREAD_ASK = re.compile(rf"\bhow\s+(?:did|do)\s+(?:people|students|they|respondents)\s+rate\b|\b{_RATING_WORD}\s+(?:spread|distribution|breakdown)\b|\bdistribution\b")
LOW_RATINGS = (1, 2)
HIGH_RATINGS = (4, 5)


def asks_yes_no(normalized: str) -> bool:
    return _YES_NO_ASK.search(normalized) is not None


def _question_type_answer(records, text: str, parsed: dict, spec: dict, qtype: str) -> dict | None:
    """Answers that depend on the profile's question type, or None for the usual path."""
    normalized = parsed["normalized"]
    if qtype != "yes_no_explain" and asks_yes_no(normalized):
        return _not_yes_no(records, spec)
    if qtype == "rating_explain" and _breakdown_by(normalized) is None and not _outside_years(text):
        return _rating_answer(records, text, normalized, spec)
    return None


def _all_group(spec: dict) -> dict:
    return {
        "college": spec["colleges"][0] if spec["colleges"] else "",
        "level": spec["levels"][0] if spec["levels"] else "",
        "campus": spec["campus"],
        "year_from": spec["year_from"],
        "year_to": spec["year_to"],
        "label": _slice_label(
            spec["colleges"][0] if spec["colleges"] else "",
            spec["levels"][0] if spec["levels"] else "",
            spec["campus"],
            spec["year_from"],
            spec["year_to"],
        ),
    }


# Fields no survey here records (or that a profile keeps out as "Not loaded"):
# a question about them gets the precise reason, not "needs two named groups".
_EXCLUDED_FIELDS = (
    ("gender", r"\b(?:genders?|sex|sexes|women|woman|womens|men|mens|male|males|female|females|nonbinary|non binary)\b"),
    ("race", r"\b(?:races?|racial)\b"),
    ("ethnicity", r"\b(?:ethnicity|ethnicities|ethnic)\b"),
)


def excluded_field(normalized: str) -> str | None:
    """The excluded field a question asks about, or None. A profile that allows
    sensitive fields is not limited this way."""
    if PROFILE.get("allow_sensitive_fields"):
        return None
    for field, pattern in _EXCLUDED_FIELDS:
        if re.search(pattern, normalized):
            return field
    for column in PROFILE.get("sensitive_columns") or []:
        name = normalize(str(column))
        if name and re.search(rf"\b{re.escape(name)}s?\b", normalized):
            return name
    return None


def _excluded_answer(records, spec: dict, field: str) -> dict:
    group = _all_group(spec)
    piece = _summarize(_apply(records, group), group["label"])
    headline = f"This survey doesn't include {field} data, so I can't compare by {field}."
    return {
        "mode": "unsupported",
        "support": "insufficient",
        "headline": headline,
        "summary": headline,
        "refusal": headline,
        "paragraphs": [],
        "slices": [_public_slice(piece, [], None)],
        "review_questions": [],
        "scope": _scope(spec, [group]),
        "note": f"The survey has no {field} field. Do not guess {field} from the comments.",
    }


def _not_yes_no(records, spec: dict) -> dict:
    group = _all_group(spec)
    piece = _summarize(_apply(records, group), group["label"])
    kind = "an open question" if PROFILE.get("question_type") == "open" else "a rating question"
    headline = f"This survey question isn't a yes/no question, so I can't count yes and no answers. It is {kind}."
    return {
        "mode": "unsupported",
        "support": "insufficient",
        "headline": headline,
        "summary": headline,
        "refusal": "This survey question isn't a yes/no question, so I can't count yes and no answers.",
        "paragraphs": [],
        "slices": [_public_slice(piece, [], None)],
        "review_questions": [],
        "scope": _scope(spec, [group]),
        "note": "The survey item is not a yes/no question. There are no yes or no counts.",
    }


def _rating_of(record: Record) -> int | None:
    if record.rating is None:
        return None
    return int(round(record.rating))


def rating_counts(records) -> dict:
    """Ratings counted in code: how many rows have a rating, each value's count, and the mean."""
    values = [record.rating for record in records if record.rating is not None]
    counts: dict[int, int] = {}
    for value in values:
        counts[int(round(value))] = counts.get(int(round(value)), 0) + 1
    scale = sorted(counts) or [1]
    average = round(sum(values) / len(values), 1) if values else None
    return {"n": len(values), "counts": counts, "average": average, "low": min(scale), "high": max(scale)}


def _rating_wanted(normalized: str, counted: dict) -> tuple[str, tuple[int, ...]] | None:
    """Which ratings a question asks about: ("avg", ()), ("gave", values), ("low"/"high", values), ("spread", ())."""
    top = max(counted["high"], 5)
    gave = _GAVE_ASK.search(normalized)
    if gave:
        first = int(gave.group(1) or gave.group(4))
        second = gave.group(2) or gave.group(5)
        tail = gave.group(3) or ""
        if tail in {"higher", "above", "more"}:
            return "gave", tuple(range(first, top + 1))
        if tail in {"lower", "below", "less"}:
            return "gave", tuple(range(1, first + 1))
        if second:
            low, high = sorted((first, int(second)))
            joined = re.search(r"\bto\b|\bthrough\b", gave.group(0)) is not None
            return "gave", tuple(range(low, high + 1)) if joined else (low, high)
        return "gave", (first,)
    if _AVERAGE_ASK.search(normalized):
        return "avg", ()
    if _LOW_ASK.search(normalized):
        return "low", LOW_RATINGS
    if _HIGH_ASK.search(normalized):
        return "high", HIGH_RATINGS
    if _SPREAD_ASK.search(normalized):
        return "spread", ()
    return None


def _or_list(values: tuple[int, ...]) -> str:
    words = [str(value) for value in values]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " or " + words[-1]


def _rating_answer(records, text: str, normalized: str, spec: dict) -> dict | None:
    group = _all_group(spec)
    chosen = _apply(records, group)
    counted = rating_counts(chosen)
    wanted = _rating_wanted(normalized, counted)
    if wanted is None:
        return None
    kind, values = wanted
    piece = _summarize(chosen, group["label"])
    n = counted["n"]
    rating = {**counted, "kind": kind, "selected": list(values), "matched": None}
    quotes: list[Record] = []
    if not n:
        headline = f"{CANT} no response in this slice has a rating."
        support = "insufficient"
    elif kind == "avg":
        headline = f"The average rating is {counted['average']} out of {max(counted['high'], 5)}, from {n:,} ratings."
        support = "enough"
        quotes = _quotes(chosen, [], [], None, text)
    elif kind == "spread":
        common = max(counted["counts"], key=lambda value: (counted["counts"][value], value))
        headline = (
            f"The most common rating is {common} ({counted['counts'][common]:,} of {n:,} ratings), "
            f"and the average is {counted['average']}."
        )
        support = "enough"
        quotes = _quotes(chosen, [], [], None, text)
    else:
        matched = [record for record in chosen if _rating_of(record) in values]
        rating["matched"] = len(matched)
        share = _pct(len(matched), n)
        listed = _or_list(values)
        if kind == "gave":
            headline = f"{len(matched):,} of {n:,} ratings are {listed} ({share}%)."
        else:
            who = "Low raters" if kind == "low" else "High raters"
            headline = f"{who}, who gave {listed}, are {len(matched):,} of {n:,} ratings ({share}%)."
        support = "enough" if matched else "insufficient"
        if kind in {"low", "high"} and matched:
            piece = _summarize(matched, f"Rated {listed}")
            quotes = _quotes(matched, [], [], None, text)
            headline += " Their comments are quoted below."
        elif not matched:
            headline = f"No one in this slice gave a rating of {listed}."
    slice_records = piece["records"]
    payload = {
        "mode": "rating",
        "support": support,
        "headline": headline,
        "paragraphs": [],
        "slices": [_public_slice(piece, quotes, None)],
        "rating": rating,
        "review_questions": [],
        "scope": _scope(spec, [group]),
    }
    if support == "insufficient":
        payload["refusal"] = headline
        payload["summary"] = headline
    else:
        tail = (
            "The quotations below are what these raters wrote."
            if kind in {"low", "high"}
            else "The chart shows how many people gave each rating."
        )
        extra = f"The ratings are counted in code from the {_rating_column()} column."
        payload["summary"] = " ".join([headline, extra, tail] if len(slice_records) else [headline, extra])
    return payload


def _rating_column() -> str:
    names = (PROFILE.get("columns") or {}).get("rating") or ["rating"]
    return str(names[0]).title()


def _no_themes(piece: dict, spec: dict, groups: list[dict], qtype: str, mode: str, text: str) -> dict:
    """Before any theme is approved: what the comments cover, and stance on a yes/no survey."""
    records = piece["records"]
    explained = piece["buckets"]["pass"]
    lead = "Themes aren't set up for this survey yet, so I can't rank what people say."
    scope_line = f"The file has {piece['n']:,} comments; the side panel shows how many give a reason."
    sentences = [lead, scope_line]
    stance_mode = qtype == "yes_no_explain"
    if stance_mode:
        yes, clear = _yes_share(piece)
        if clear:
            sentences.append(f"Where the opening answer is clear, {yes}% said yes.")
    sentences.append("Approve themes in the Library to count them.")
    quotes = _quotes(records, [], [], None, text) if explained else []
    payload = {
        "mode": "stance" if stance_mode else "scope",
        "support": "enough" if piece["kept"] else "insufficient",
        "headline": f"{lead} {scope_line}",
        "summary": " ".join(sentences),
        "paragraphs": [],
        "slices": [_public_slice(piece, quotes, None)],
        "themes_missing": True,
        "review_questions": [],
        "scope": _scope(spec, groups[:1]),
        "note": "No themes are approved for this survey yet. Do not name or rank reasons.",
    }
    return payload


def _min_comments() -> int:
    return int(PROFILE.get("breakdown_min_comments") or BREAKDOWN_MIN_COMMENTS)


def _count_breakdown(records, by: str, spec: dict, text: str, qtype: str) -> dict:
    """Breakdown for an open or rating survey: comments per group (and the average rating),
    plus the leading approved theme. Every figure is counted here."""
    base_group = {
        "college": spec["colleges"][0] if by != "college" and len(spec["colleges"]) == 1 else "",
        "level": spec["levels"][0] if by != "level" and len(spec["levels"]) == 1 else "",
        "campus": spec["campus"] if by != "campus" else "",
        "year_from": spec["year_from"],
        "year_to": spec["year_to"],
    }
    base = _apply(records, base_group)
    parts: dict = {}
    missing = 0
    for record in base:
        if qtype == "yes_no_explain" or by != "level":
            key = _breakdown_key(record, by)
        else:
            key = record.level if record.level != "Not recorded" else None
        if key is None:
            if record.bucket != "exclude":
                missing += 1
            continue
        if record.bucket == "exclude":
            continue
        parts.setdefault(key, []).append(record)
    floor = _min_comments()
    total = sum(len(chosen) for chosen in parts.values())
    rows = []
    for key, chosen in parts.items():
        label = _breakdown_label(key, by) if qtype == "yes_no_explain" or by != "level" else str(key)
        piece = _summarize(chosen, label)
        enough = piece["kept"] >= floor
        lead = _lead(piece) if enough and COMPILED else None
        counted = rating_counts(chosen) if qtype == "rating_explain" else None
        rows.append(
            {
                "key": key,
                "label": label,
                "comments": piece["kept"],
                "share": _pct(piece["kept"], total),
                "average": counted["average"] if counted and enough else None,
                "ratings": counted["n"] if counted else None,
                "enough": enough,
                "lead": lead["label"] if lead else None,
                "lead_id": lead["id"] if lead else None,
                "rank": None,
                "status": "" if enough else "not enough comments",
            }
        )
    metric = "average" if qtype == "rating_explain" else "comments"
    if by == "year":
        shown = sorted(rows, key=lambda row: row["key"])
    else:
        shown = sorted(rows, key=lambda row: (-(row[metric] or 0) if row["enough"] else 1, -row["comments"], row["label"]))
    cut = [row["label"] for row in shown[BREAKDOWN_MAX_ROWS:]] if by != "year" else []
    shown = shown if by == "year" else shown[:BREAKDOWN_MAX_ROWS]
    ranked = [row for row in shown if row["enough"] and row[metric] is not None]
    for position, row in enumerate(sorted(ranked, key=lambda row: (-row[metric], row["label"])), start=1):
        row["rank"] = position
    noun, plural = _BREAKDOWN_NAMES[by], _BREAKDOWN_PLURALS[by]
    if not ranked:
        headline = f"{CANT} no {noun} is recorded for these comments." if not shown else f"{CANT} every {noun} here has too few comments to compare."
        support = "insufficient"
    else:
        support = "enough"
        if metric == "average":
            high = max(ranked, key=lambda row: row["average"])
            low = min(ranked, key=lambda row: row["average"])
            if by == "year":
                first, last = ranked[0], ranked[-1]
                headline = f"The average rating went from {first['average']} in {first['label']} to {last['average']} in {last['label']}."
            elif high is low or high["average"] == low["average"]:
                headline = f"Every {noun} here has the same average rating ({high['average']})."
            else:
                headline = f"{high['label']} has the highest average rating ({high['average']}), and {low['label']} the lowest ({low['average']})."
        elif by == "year" and not _asks_which(text):
            first, last = ranked[0], ranked[-1]
            if first["comments"] == last["comments"]:
                headline = f"The number of comments stayed the same, at {first['comments']:,} in {first['label']} and {last['label']}."
            else:
                verb = "rose" if last["comments"] > first["comments"] else "fell"
                headline = f"The number of comments {verb} from {first['comments']:,} in {first['label']} to {last['comments']:,} in {last['label']}."
        else:
            headline = _count_extreme(ranked, noun, text)
    few = [row for row in shown if not row["enough"]]
    few_sentence = ""
    if few and ranked:
        names = [row["label"] for row in few]
        few_sentence = (names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]) + " had too few comments to compare."
    named = [row for row in ranked if row["lead"]]
    lead_sentence = ""
    if named:
        tally: dict[str, int] = {}
        for row in named:
            tally[row["lead"]] = tally.get(row["lead"], 0) + 1
        common = max(tally, key=lambda label: tally[label])
        if tally[common] == len(ranked):
            lead_sentence = f"{common} is the leading theme in every {noun}."
        else:
            lead_sentence = f"{common} is the leading theme in more {plural} than any other theme."
    elif ranked and not COMPILED:
        lead_sentence = "Themes aren't set up for this survey yet, so no theme is ranked."
    scope = _scope({**spec, "campus": "" if by == "campus" else spec["campus"]}, [base_group]) + f" · by {noun}"
    overall = _summarize(base, "All respondents")
    lead = _lead(overall) if COMPILED else None
    quotes = _quotes(overall["records"], [], [], None if lead is None else lead["id"], text) if support == "enough" else []
    breakdown = {
        "by": by,
        "label": _cap(noun),
        "metric": metric,
        "rows": shown,
        "min_comments": floor,
        "max_rows": None if by == "year" else BREAKDOWN_MAX_ROWS,
        "ranked": len(ranked),
        "few": len(few),
        "more": len(cut),
        "cut": cut,
        "missing": missing if by == "campus" else 0,
        "caveat": "",
        "lead_sentence": lead_sentence,
        "few_sentence": few_sentence,
        "lead_differs": False,
    }
    sentences = [headline] + ([lead_sentence, few_sentence] if support == "enough" else [])
    if support == "enough":
        what = "average rating" if metric == "average" else "number of comments"
        sentences.append(f"The chart shows the {what} in each {noun}.")
    payload = {
        "mode": "breakdown",
        "support": support,
        "headline": headline,
        "summary": " ".join(sentence for sentence in sentences if sentence),
        "paragraphs": [sentence for sentence in (lead_sentence, few_sentence) if sentence],
        "slices": [_public_slice(overall, quotes, None)],
        "breakdown": breakdown,
        "review_questions": [],
        "scope": scope,
    }
    if support == "insufficient":
        payload["refusal"] = headline
    return payload


def _set_group_nouns(profile: dict) -> None:
    """A group column's own name ("School") is a breakdown word, and labels use it."""
    _BREAKDOWN_NOUNS.clear()
    _BREAKDOWN_NOUNS.update({key: tuple(value) for key, value in _BASE_NOUNS.items()})
    _BREAKDOWN_NAMES.clear()
    _BREAKDOWN_NAMES.update({"college": "college", "year": "year", "level": "level", "campus": "campus"})
    _BREAKDOWN_PLURALS.clear()
    _BREAKDOWN_PLURALS.update({"college": "colleges", "year": "years", "level": "levels", "campus": "campuses"})
    for role, column in (profile.get("group_names") or {}).items():
        if role not in _BASE_NOUNS:
            continue
        noun = normalize(str(column)).split()[-1] if normalize(str(column)) else role
        plural = noun + ("es" if noun.endswith(("s", "sh", "ch", "x")) else "s")
        _BREAKDOWN_NOUNS[role] = tuple(_BASE_NOUNS[role]) + (noun, plural)
        _BREAKDOWN_NAMES[role] = noun
        _BREAKDOWN_PLURALS[role] = plural


def _apply_profile(profile: dict) -> None:
    """Rebuild every survey-specific table from a newly activated profile."""
    global PROFILE, THEMES, COMPILED, REVIEW, COLLEGES, CAMPUSES, _SHORT, YEAR_FIRST, YEAR_LAST, _YEAR
    global LAW_LEVEL, META_WORDS, REFUSALS, REFUSAL_LINES, _MEASURES, FOLLOWUPS, CAMPUS_CAVEAT
    global THEME_PHRASES, TYPO_TARGETS, _CAMPUS_NAMES, GROUP_ONLY
    PROFILE = profile
    THEMES = [(theme["id"], theme["label"], list(theme["patterns"])) for theme in profile["themes"]]
    COMPILED = [(theme_id, label, [re.compile(pattern) for pattern in patterns]) for theme_id, label, patterns in THEMES]
    REVIEW = {theme["id"]: theme["review"] for theme in profile["themes"] if theme.get("review")}
    COLLEGES = [(college["name"], list(college["aliases"])) for college in profile["colleges"]]
    GROUP_ONLY = _group_only_table(profile)
    CAMPUSES = [(campus["label"], campus["alias"]) for campus in profile["campuses"]]
    _SHORT = {college["name"]: college.get("short") or college["name"] for college in profile["colleges"]}
    YEAR_FIRST = profile["years"]["first"]
    YEAR_LAST = profile["years"]["last"]
    _YEAR = "(" + "|".join(str(year) for year in range(YEAR_FIRST, YEAR_LAST + 1)) + ")"
    LAW_LEVEL = bool(profile["levels"].get("law_level"))
    META_WORDS = set(profile.get("question_words") or [])
    REFUSALS = {key: profiles.render(text, profile) for key, text in profile["refusals"].items()}
    REFUSAL_LINES = {key: profiles.render(text, profile, cant=CANT) for key, text in profile["refusal_lines"].items()}
    _MEASURES = [(item["name"], item["pattern"]) for item in profile.get("unmeasured") or []]
    FOLLOWUPS = list(profile.get("followups") or [])
    CAMPUS_CAVEAT = (profile.get("campus_caveat") or {}).get("text") or ""
    THEME_PHRASES = {theme["id"]: theme["phrase"] for theme in profile["themes"] if theme.get("phrase")}
    _set_group_nouns(profile)
    TYPO_TARGETS = _typo_targets()
    _CAMPUS_NAMES = {label.split(",")[0] for label, _ in CAMPUSES}
    _THEME_HITS.clear()
    _VOCABULARY.clear()


profiles.on_change(_apply_profile)
