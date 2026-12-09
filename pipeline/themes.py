"""Theme builder for an uploaded survey (step 5e): code proposes, a person approves.

propose() finds candidate themes from word counts in the comments (pure Python):
each candidate starts from a frequent, distinctive word and takes in the words
that mostly appear in the same comments, so "rent", "cost" and "budget" end up
in one theme. Spelling variants a letter apart join the same theme. Each
candidate carries its count and three real quotations.

Nothing is counted as a theme until a person approves it. apply_decisions()
turns the approved (renamed, edited, merged) candidates into profile themes;
rejected ones are never counted. Optionally, behind a setting, an LLM may
suggest a name from at most 8 quotations; the name still needs approval.
"""
from __future__ import annotations

import re
from collections import Counter

from pipeline.hard_filter import FUNCTION, STANCE, normalize
from pipeline.profile import topic_stop_words

MAX_CANDIDATES = 8
MAX_NAMING_QUOTES = 8
MIN_COMMENTS = 3
# A word in more than this share of comments is the topic, not a theme.
MAX_SHARE = 0.35
# A word joins a theme when at least this share of its comments are already in it.
JOIN_SHARE = 0.6

# Filler that says how to improve, not what: never a theme on its own.
FILLER = {
    "would", "could", "should", "help", "helps", "helped", "better", "best", "good", "great", "bad",
    "make", "makes", "made", "lot", "lots", "really", "much", "many", "every", "never", "always",
    "keep", "keeps", "need", "needs", "want", "wants", "like", "thing", "things", "time", "times",
    "students", "student", "people", "school", "year", "years", "nothing", "everything", "something",
    "fine", "okay", "ok", "yes", "no", "not", "dont", "cant", "im", "ive", "isnt", "doesnt", "what",
    "when", "where", "which", "who", "how", "why", "if", "so", "do", "does", "did", "up", "out",
    "one", "two", "first", "last", "next", "other", "others", "same", "new", "take", "takes", "goes",
    "going", "go", "come", "back", "far", "long", "high", "low", "most", "less", "more", "made",
    "respondent", "pretend", "mock", "fake", "sample", "made-up",
}


def stem(word: str) -> str:
    """A light suffix strip, so roommate/roommates and noise/noisy share a key."""
    for suffix in ("ings", "ing", "ies", "ied", "es", "ed", "ly", "s", "y", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _near(left: str, right: str) -> bool:
    """One letter apart (typo), for words of six letters or more."""
    if min(len(left), len(right)) < 6 or abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right)) == 1
    short, long = sorted((left, right), key=len)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def _names(records) -> set[str]:
    """Words mostly written with a capital letter mid-sentence: places and people, not themes."""
    capital, lower = Counter(), Counter()
    for record in records:
        tokens = re.findall(r"[A-Za-z][A-Za-z'-]*", record.text)
        for index, token in enumerate(tokens):
            key = token.lower().replace("'", "")
            if index and token[0].isupper():
                capital[key] += 1
            elif token[0].islower():
                lower[key] += 1
    return {word for word, count in capital.items() if count > lower[word]}


def _stop(profile: dict) -> set[str]:
    words = set(FUNCTION) | FILLER | set(STANCE) | {"sure", "unsure", "maybe"} | set(topic_stop_words(profile))
    words |= {word.lower() for word in profile.get("question_words") or []}
    for item in profile.get("colleges") or []:
        words |= set(normalize(item["name"]).split())
    for item in profile.get("campuses") or []:
        words |= set(normalize(item["label"]).split())
    return words


def _docs(records) -> list:
    """Comments that say something, each wording once."""
    seen, docs = set(), []
    for record in records:
        if record.bucket not in {"pass", "label_only"} or record.duplicate or record.normalized in seen:
            continue
        seen.add(record.normalized)
        docs.append(record)
    return docs


_ENDINGS = r"(?:s|es|ed|ing|ly)?"


def keyword_patterns(keywords: list[str]) -> list[str]:
    """Each keyword matches as a word with a plain ending: "roommate" also finds
    "roommates", but "room" does not find "roommate"."""
    patterns = []
    for keyword in keywords:
        word = normalize(keyword)
        if word:
            patterns.append(rf"\b{re.escape(word)}{_ENDINGS}\b")
    return patterns


def count(records, keywords: list[str]) -> tuple[int, list]:
    """Comments (explanations and short reasons) that use any keyword, counted as answers count them."""
    compiled = [re.compile(pattern) for pattern in keyword_patterns(keywords)]
    if not compiled:
        return 0, []
    hits = [
        record
        for record in records
        if record.bucket in {"pass", "label_only"} and any(pattern.search(record.normalized) for pattern in compiled)
    ]
    return len(hits), hits


def sample_quotes(hits, limit: int = 3) -> list[dict]:
    chosen, seen = [], set()
    for record in sorted(hits, key=lambda item: (item.bucket != "pass", abs(item.words - 15), item.id)):
        # One quotation per wording, ignoring numbers, so near-copies are not shown twice.
        key = " ".join(re.sub(r"\d+", "", record.normalized).split()[:8])
        if key in seen:
            continue
        seen.add(key)
        chosen.append({"id": record.id, "text": record.text})
        if len(chosen) == limit:
            break
    return chosen


def propose(records, profile: dict, limit: int = MAX_CANDIDATES) -> list[dict]:
    """Candidate themes, most common first, each with keywords, a count, and 3 quotations."""
    docs = _docs(records)
    if not docs:
        return []
    names = _names(docs)
    stop = _stop(profile) | names
    by_stem: dict[str, set[int]] = {}
    surface: dict[str, Counter] = {}
    for index, record in enumerate(docs):
        for token in set(record.normalized.split()):
            if len(token) < 3 or token.isdigit() or token in stop:
                continue
            key = stem(token)
            by_stem.setdefault(key, set()).add(index)
            surface.setdefault(key, Counter())[token] += 1
    # Typos join the more common spelling.
    keys = sorted(by_stem, key=lambda key: -len(by_stem[key]))
    alias: dict[str, str] = {}
    for position, key in enumerate(keys):
        for bigger in keys[:position]:
            if bigger not in alias and _near(key, bigger):
                alias[key] = bigger
                break
    for key, target in alias.items():
        by_stem[target] |= by_stem.pop(key)
        surface[target].update(surface.pop(key))
    limit_docs = max(MIN_COMMENTS, int(MAX_SHARE * len(docs)))
    ranked = sorted(
        (key for key, found in by_stem.items() if MIN_COMMENTS <= len(found) <= limit_docs),
        key=lambda key: (-len(by_stem[key]), -len(key), key),
    )
    used: set[str] = set()
    candidates = []
    for seed in ranked:
        if seed in used:
            continue
        members = {seed}
        covered = set(by_stem[seed])
        changed = True
        while changed:
            changed = False
            for key, found in by_stem.items():
                if key in members or key in used or len(found) > limit_docs or len(found) < 2:
                    continue
                if len(found & covered) / len(found) >= JOIN_SHARE and len(found & covered) >= 1:
                    members.add(key)
                    covered |= found
                    changed = True
        # A seed mostly inside an earlier theme is part of it, not a new one.
        if any(len(by_stem[seed] & set(item["_docs"])) / len(by_stem[seed]) >= JOIN_SHARE for item in candidates):
            continue
        used |= members
        words = []
        for key in sorted(members, key=lambda key: (-len(by_stem[key]), -len(key), key)):
            words.extend(word for word, _ in surface[key].most_common())
        # A keyword that would also match a place or person name ("common" in "Commons") is left out.
        keywords = [
            word for word in _shortest_forms(words)
            if not any(re.fullmatch(rf"{re.escape(word)}{_ENDINGS}", name) for name in names)
        ]
        if len(keywords) < 2:
            # One shared word ("constant", "building") is not a theme by itself.
            continue
        total, hits = count(records, keywords)
        # The name is the theme's most common word; a tie goes to the longer, more specific word.
        best = max(members, key=lambda key: (len(by_stem[key]), len(key)))
        label = surface[best].most_common(1)[0][0]
        candidates.append(
            {
                "id": f"theme_{_slug(label)}",
                "label": label.capitalize(),
                "keywords": keywords,
                "count": total,
                "quotes": sample_quotes(hits),
                "status": "suggested",
                "_docs": sorted(covered),
            }
        )
        if len(candidates) == limit:
            break
    for item in candidates:
        item.pop("_docs")
    candidates.sort(key=lambda item: -item["count"])
    return candidates


def _shortest_forms(words: list[str]) -> list[str]:
    """Drop a word another kept word already covers (keyword "roommate" covers "roommates")."""
    kept: list[str] = []
    for word in sorted(dict.fromkeys(words), key=len):
        if not any(re.fullmatch(rf"{re.escape(prefix)}{_ENDINGS}", word) for prefix in kept):
            kept.append(word)
    order = {word: index for index, word in enumerate(dict.fromkeys(words))}
    return sorted(kept, key=lambda word: order.get(word, 0))


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:30] or "theme"


class ThemeError(ValueError):
    """A theme decision that cannot be applied, with a plain reason."""


def apply_decisions(profile: dict, decisions: list[dict], records) -> dict:
    """A new profile whose themes are the approved candidates (renamed, edited, merged).

    Each decision: {id, label, keywords, status: approved|rejected|suggested, merge_into?}.
    A candidate merged into another adds its keywords to that one. Only approved
    themes are counted; rejected and still-suggested ones are kept for the screen only.
    """
    by_id = {}
    for decision in decisions:
        theme_id = str(decision.get("id") or "").strip()
        if not theme_id:
            raise ThemeError("Each theme needs an id.")
        if theme_id in by_id:
            raise ThemeError(f"The theme id {theme_id} is listed twice.")
        status = decision.get("status") or "suggested"
        if status not in {"approved", "rejected", "suggested"}:
            raise ThemeError(f"“{status}” is not a theme decision.")
        keywords = [str(word).strip().lower() for word in decision.get("keywords") or [] if str(word).strip()]
        by_id[theme_id] = {
            "id": theme_id,
            "label": str(decision.get("label") or theme_id).strip()[:60],
            "keywords": list(dict.fromkeys(keywords)),
            "status": status,
            "merge_into": str(decision.get("merge_into") or "").strip(),
        }
    for item in list(by_id.values()):
        target_id = item["merge_into"]
        if not target_id:
            continue
        target = by_id.get(target_id)
        if target is None or target_id == item["id"] or target["merge_into"]:
            raise ThemeError(f"“{item['label']}” can only be merged into a theme that is not itself merged.")
        target["keywords"] = list(dict.fromkeys(target["keywords"] + item["keywords"]))
        item["status"] = "merged"
    themes, candidates = [], []
    for item in by_id.values():
        total, hits = count(records, item["keywords"])
        candidates.append({**item, "count": total, "quotes": sample_quotes(hits)})
        if item["status"] != "approved":
            continue
        if not item["keywords"]:
            raise ThemeError(f"The approved theme “{item['label']}” has no keywords.")
        themes.append(
            {
                "id": item["id"],
                "label": item["label"],
                "patterns": keyword_patterns(item["keywords"]),
                "keywords": item["keywords"],
                "phrase": f"mention {item['label'].lower()}",
                "planner_help": ", ".join(item["keywords"][:6]),
            }
        )
    return {**profile, "themes": themes, "themes_approved": bool(themes), "theme_candidates": candidates}


NAMING_SYSTEM = (
    "You name one theme in survey comments. Reply with a short name of 1 to 4 plain words, "
    "nothing else. Do not count, rank, or describe the comments."
)


def llm_name(candidate: dict, records, ask) -> dict:
    """Ask a model (ask(system, user) -> text) for a theme name from at most 8 quotations.

    The name is returned as a suggestion only; the candidate's label does not change
    until the person approves it."""
    _, hits = count(records, candidate.get("keywords") or [])
    quotes = [quote["text"] for quote in sample_quotes(hits, MAX_NAMING_QUOTES)]
    if not quotes:
        raise ThemeError("This theme matches no comments, so there is nothing to name it from.")
    user = "Comments:\n" + "\n".join(f"- {text}" for text in quotes[:MAX_NAMING_QUOTES])
    raw = ask(NAMING_SYSTEM, user) or ""
    name = re.sub(r"[^\w\s,&/'-]", "", raw.strip().splitlines()[0] if raw.strip() else "").strip()
    name = " ".join(name.split()[:4])
    if not name:
        raise ThemeError("The model did not suggest a name.")
    return {"suggested_name": name.capitalize(), "quotes_sent": len(quotes[:MAX_NAMING_QUOTES])}
