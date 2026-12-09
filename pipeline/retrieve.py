"""Quote retrieval: BM25 ranking inside a slice, then near-copy removal.

Standard library only. This only orders and picks quotations from records the
caller has already chosen; it never changes which records are counted.
"""
from __future__ import annotations

import math
import re
from collections import Counter

K1 = 1.2
B = 0.75
NEAR_COPY = 0.6  # Jaccard overlap of word sets at or above this is a near-copy.

# Words that appear in nearly every question about this survey item, so they
# say nothing about which comment fits best.
_QUESTION_NOISE = {
    "student", "students", "northeastern", "recommend", "recommends", "recommended",
    "recommending", "advantage", "advantages", "degree", "degrees", "comment", "comments",
    "why", "what", "how", "who", "which", "reason", "reasons", "say", "says", "said",
    "yes", "no", "share", "count", "give", "show", "tell", "about", "each", "every",
    "per", "by", "college", "colleges", "year", "years", "level", "campus", "campuses",
}

_WORD = re.compile(r"[a-z0-9]+")


def stem(word: str) -> str:
    for suffix in ("ing", "ies", "es", "ed", "s", "y"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def tokens(text: str, stop: set[str] | frozenset = frozenset()) -> list[str]:
    return [stem(word) for word in _WORD.findall(text.lower()) if word not in stop and len(word) > 1]


def cue_terms(patterns: list[str]) -> list[str]:
    """Plain words from theme regexes, e.g. r"\\binternships?\\b" -> internship."""
    words: list[str] = []
    for pattern in patterns:
        plain = re.sub(r"\\[bw]\*?|\\s\+?|[?()*+|^$\[\]]", " ", pattern)
        words.extend(plain.split())
    return words


def query_terms(question: str, extra: list[str], stop: set[str]) -> list[str]:
    noise = stop | _QUESTION_NOISE
    seen: list[str] = []
    for term in tokens(question, noise) + tokens(" ".join(extra), noise):
        if term not in seen:
            seen.append(term)
    return seen


def bm25(docs: list[list[str]], query: list[str]) -> list[float]:
    if not docs or not query:
        return [0.0] * len(docs)
    count = len(docs)
    average = sum(len(doc) for doc in docs) / count or 1.0
    frequency = Counter(term for doc in docs for term in set(doc))
    weights = {
        term: math.log(1 + (count - frequency[term] + 0.5) / (frequency[term] + 0.5))
        for term in set(query)
    }
    scores = []
    for doc in docs:
        tf = Counter(doc)
        norm = K1 * (1 - B + B * len(doc) / average)
        scores.append(
            sum(weights[term] * tf[term] * (K1 + 1) / (tf[term] + norm) for term in weights if tf[term])
        )
    return scores


def near_copy(a: set[str], b: set[str]) -> bool:
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= NEAR_COPY


def rank(records: list, query: list[str], tiebreak, stop: set[str]) -> list:
    """Records sorted by BM25 score (highest first), ties broken by tiebreak."""
    docs = [tokens(record.normalized, stop) for record in records]
    scores = bm25(docs, query)
    order = sorted(range(len(records)), key=lambda i: (-round(scores[i], 6), tiebreak(records[i])))
    return [records[i] for i in order]


def pick(ranked: list, limit: int, stop: set[str]) -> list:
    """Take the best-ranked quotes, skipping near-copies and preferring new colleges."""
    picked: list = []
    shapes: list[set[str]] = []
    colleges: set[str] = set()
    for strict in (True, False):
        for record in ranked:
            if len(picked) == limit:
                return picked
            if record in picked:
                continue
            shape = set(tokens(record.normalized, stop))
            if any(near_copy(shape, other) for other in shapes):
                continue
            if strict and record.college in colleges:
                continue
            picked.append(record)
            shapes.append(shape)
            colleges.add(record.college)
    return picked
