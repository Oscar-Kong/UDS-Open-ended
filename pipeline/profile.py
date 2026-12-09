"""Dataset profile defaults shared by the parser.

Phase 5 profiles extend these per dataset; until then every dataset uses the
default. Keep this module standard-library only and free of comment data.
"""
from __future__ import annotations

# Question words that are never a mention topic, in any survey. Words that
# belong to one survey (Northeastern, advantage, peers) are in its profile's
# "stop_words" list. "What share of students say
# Northeastern gives them an advantage?" asks for the yes/no split, not for
# comments that contain the word "gives".
QUESTION_WORDS = {
    "give", "gives", "given", "giving", "gave", "say", "says", "said", "saying",
    "think", "thinks", "thinking", "thought", "feel", "feels", "feeling", "felt",
    "believe", "believes", "believed", "share", "shares", "percent", "percentage",
    "percentages", "many", "much", "how", "what", "which", "who", "whom", "whose",
    "why", "when", "where", "show", "shows", "tell", "tells", "list", "count", "counts",
    "number", "numbers", "proportion", "proportions", "fraction", "ratio", "student",
    "students", "survey", "surveys", "comment", "comments", "commented",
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
    extra = (profile or {}).get("stop_words") or (profile or {}).get("topic_stop_words") or ()
    return DEFAULT_PROFILE["topic_stop_words"] | frozenset(word.lower() for word in extra)
