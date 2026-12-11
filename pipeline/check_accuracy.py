"""Check that an answer stays inside the filtered comments.

The grounded packet is the source of truth. This script checks that packet
on a few questions, and can also check a written summary against it.

    python3 pipeline/check_accuracy.py
    python3 pipeline/check_accuracy.py --llm
    python3 pipeline/check_accuracy.py --question "What is the main reason students feel they have an advantage?" --text "Students name co-op in 8,909 explanations."
"""

from __future__ import annotations

import argparse
from collections import Counter
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pipeline.corpus as corpus
from pipeline.answer import answer as _full_answer

_REAL_LOAD = corpus.load
_CORPUS: dict[str, list] = {}
_ANSWERS: dict[tuple[int, str], dict] = {}


def load(path=corpus.DATA_PATH):
    """The corpus, read once per test run. app.py's Library reuses it through corpus.load."""
    key = str(path)
    if key not in _CORPUS:
        _CORPUS[key] = _REAL_LOAD(path)
    return _CORPUS[key]


def answer(records, question, **options):
    """answer() cached per question for this run. Callers copy a result before changing it."""
    if options:
        return _full_answer(records, question, **options)
    key = (id(records), question)
    if key not in _ANSWERS:
        _ANSWERS[key] = _full_answer(records, question)
    return _ANSWERS[key]

CASES = [
    {
        "id": "main-reason",
        "question": "What is the main reason students feel they have an advantage?",
        "support": "enough",
        "lead": "coop",
        "quotes": True,
    },
    {
        "id": "yes-no",
        "question": "How many say yes, and how many say no?",
        "support": "enough",
        "mode": "stance",
        "quotes": True,
    },
    {
        "id": "level-compare",
        "question": "How do undergraduate and graduate students differ?",
        "support": "enough",
        "mode": "compare",
        "slices": 2,
        "quotes": True,
        "chart": "Undergraduates and Graduates",
    },
    {
        "id": "no-advantage",
        "question": "Where do students say there is no real advantage?",
        "support": "enough",
        "lead": "parity",
        "quotes": True,
        "chart": "No real difference among the reasons",
    },
    {
        "id": "starting-salary",
        "question": "What is the average starting salary?",
        "support": "insufficient",
        "basis": "mentions",
        "quotes": True,
        "chart": None,
        "refusal": "This survey doesn't include salary data, so I can't give an average starting salary.",
    },
    {
        "id": "law-2016",
        "question": "What do law students in 2016 say about their advantage?",
        "support": "insufficient",
        "quotes": False,
        "chart": None,
        "refusal": "I can't answer this from these comments because",
    },
]

# Wording checks for the parser. They run in the terminal and stay out of the
# six-question evaluation set.
WORDING_CASES = [
    # UI-7 item 1: question words are never mention topics.
    {
        "question": "What share of students say Northeastern gives them an advantage?",
        "support": "enough",
        "mode": "stance",
        "slices": 1,
        "no_mentions": True,
        "scope": "All respondents",
        "kind": "donut",
    },
    {
        "question": "What percent of students think they have an advantage?",
        "mode": "stance",
        "no_mentions": True,
        "scope": "All respondents",
    },
    {
        "question": "How many students say yes?",
        "mode": "stance",
        "no_mentions": True,
        "scope": "All respondents",
    },
    {
        "question": "What are the main reasons law students give?",
        "mode": "themes",
        "no_mentions": True,
        "scope": "Law",
        "lead": "coop",
        "quotes": True,
    },
    {
        "question": "What do students say about salary?",
        "basis": "mentions",
        "headline": "49 comments mention salary.",
    },
    {
        "question": "most cited benefit by graduate vs undergraduate",
        "support": "enough",
        "mode": "compare",
        "slices": 2,
        "quotes": True,
        "chart": "Graduates and Undergraduates",
    },
    {
        "question": "What's the most cited benifite of northeastern education and present that by graduate vs undergragudate",
        "support": "enough",
        "mode": "compare",
        "slices": 2,
        "quotes": True,
        "chart": "Graduates and Undergraduates",
    },
    {
        "question": "What's the main reason students feel they have an advantage?",
        "support": "enough",
        "lead": "coop",
        "quotes": True,
        "chart": "Reasons students give",
    },
    {
        "question": "What do employers say about Northeastern students?",
        "support": "enough",
        "basis": "mentions",
        "quotes": True,
        "chart": "comments that mention employers",
    },
    {
        "question": "What do students say about co-op pay?",
        "basis": "mentions",
        "quotes": True,
        "chart": "comments that mention co-op pay",
    },
    {
        "question": "What do students say about the Northeastern name and reputation?",
        "support": "enough",
        "lead": "reputation",
        "quotes": True,
        "chart": "Name and reputation among the reasons",
    },
    {
        "question": "What percent say yes in CPS?",
        "mode": "stance",
        "chart": "How students answered · CPS",
    },
    {
        "question": "yes",
        "support": "enough",
        "chart": "Reasons students give",
    },
    {
        "question": "asdf qwerty",
        "support": "insufficient",
        "quotes": False,
        "chart": None,
        "refusal": "I can't answer this from these comments because no comment mentions",
    },
    {
        "question": "What do students in 2015 say?",
        "support": "insufficient",
        "quotes": False,
        "chart": None,
        "refusal": "I can't answer this from these comments because the survey covers 2016 to 2026",
    },
    {
        "question": "What is the hiring rate for Khoury graduates?",
        "support": "insufficient",
        "chart": None,
        "refusal": "This survey doesn't include hiring or job placement data",
    },
    {
        "question": "What is the average GPA of engineering students?",
        "support": "insufficient",
        "chart": None,
        "refusal": "This survey doesn't include GPA or grade data, so I can't give an average GPA.",
    },
    {
        "question": "What do students say about salary?",
        "support": "enough",
        "basis": "mentions",
        "chart": "comments that mention salary",
    },
    # Was refused as "needs two named groups" before breakdown mode (plan step 2a).
    {
        "question": "How do students compare by college?",
        "support": "enough",
        "mode": "breakdown",
        "breakdown_by": "college",
        "chart": "Share of students saying yes, by college",
    },
    {
        "question": "How do undergraduate and graduate students differ?",
        "headline": "Graduate students were less likely to say yes than undergraduates: 49% vs 75%.",
    },
    {
        "question": "What changed in the reasons after 2020?",
        "headline": "Co-op and internships came up",
    },
    {
        "question": "How many say yes, and how many say no?",
        "headline": "Most students whose comment starts with a clear answer said yes (63%).",
    },
    {
        "question": "Which college had the most responses",
        "mode": "breakdown",
        "breakdown_by": "college",
        "metric": "comments",
        "headline": "Engineering has the most comments (6,044), and Law the fewest (605).",
        "chart": "Comments, by college",
    },
    {
        "question": "Which college had the fewest responses",
        "mode": "breakdown",
        "metric": "comments",
        "headline": "Law has the fewest comments (605), and Engineering the most (6,044).",
    },
    {
        "question": "Which year had the most comments",
        "mode": "breakdown",
        "breakdown_by": "year",
        "metric": "comments",
        "headline": "2020 has the most comments",
    },
    {
        "question": "Which college said yes the most",
        "mode": "breakdown",
        "breakdown_by": "college",
        "headline": "Science had the highest share of students saying yes (75%)",
    },
    {
        "question": "How many responses are there",
        "mode": "stance",
        "headline": "There are 23,236 responses in this file.",
    },
    {
        "question": "How many said no",
        "mode": "stance",
        "headline": "2,986 students opened with no (19% of comments with a clear position).",
    },
    {
        "question": "How many students answered",
        "mode": "stance",
        "headline": "There are 23,236 responses in this file.",
    },
    # Typos: a near miss of a word the parser reads is corrected and reported.
    {
        "question": "How do enginering and khoury students compare?",
        "mode": "compare",
        "slices": 2,
        "read_as": [("enginering", "engineering")],
    },
    {
        "question": "What do students say about netwroking?",
        "lead": "network",
        "read_as": [("netwroking", "networking")],
    },
    {
        "question": "What do students say about reputaion?",
        "lead": "reputation",
        "read_as": [("reputaion", "reputation")],
    },
    {
        "question": "How do seatle and bostn campus students compare?",
        "mode": "compare",
        "slices": 2,
        "support": "enough",
        "read_as": [("seatle", "seattle"), ("bostn", "boston")],
    },
    {
        "question": "What do students say about salery?",
        "basis": "mentions",
        "chart": "comments that mention salary",
        "read_as": [("salery", "salary")],
    },
    {
        "question": "What is the averge starting salery?",
        "support": "insufficient",
        "chart": None,
        "refusal": "This survey doesn't include salary data, so I can't give an average starting salary.",
    },
    {
        "question": "What do undergradutes in Bouve say about interships?",
        "lead": "coop",
        "scope": "Bouve College of Hlth Sciences · Undergraduates",
        "read_as": [("undergradutes", "undergraduates"), ("interships", "internships")],
    },
    # Words that must stay as written.
    {
        "question": "Is the co-op program internal or external?",
        "read_as": [],
    },
    {
        "question": "What do students say about copyright law?",
        "scope": "All respondents",
        "read_as": [],
    },
    {
        "question": "What do CPS and CAMD students say about sciences?",
        "mode": "compare",
        "read_as": [],
    },
    # Everyday college names, including a close misspelling. "about business" stays a topic.
    {
        "question": "How do dmore mckim and engineering students compare?",
        "mode": "compare",
        "slices": 2,
        "scope": "D'Amore-McKim vs Engineering",
        "no_mentions": True,
    },
    {
        "question": "How do the buisness college and engineering students compare?",
        "mode": "compare",
        "slices": 2,
        "scope": "D'Amore-McKim vs Engineering",
        "no_mentions": True,
    },
    {
        "question": "How do business and engineering students compare?",
        "mode": "compare",
        "slices": 2,
        "scope": "D'Amore-McKim vs Engineering",
        "no_mentions": True,
    },
    {
        "question": "How do science and engineering students compare?",
        "mode": "compare",
        "slices": 2,
        "scope": "Science vs Engineering",
        "no_mentions": True,
    },
    {
        "question": "What do business students say?",
        "no_mentions": True,
        "scope": "D'Amore-McKim School Business",
    },
    {
        "question": "What do science students say?",
        "no_mentions": True,
        "scope": "College of Science",
    },
    {
        "question": "What do students say about business?",
        "basis": "mentions",
        "scope": "All respondents",
    },
    {
        "question": "How do students rate co-op?",
        "lead": "coop",
        "no_mentions": True,
        "read_as": [],
    },
]

# Breakdown mode (plan step 2a): one row per group, counted by code.
BREAKDOWN_CASES = [
    {
        "question": "give me yes and no count as per colleges",
        "support": "enough",
        "mode": "breakdown",
        "breakdown_by": "college",
        "rows": 9,
        "few": 0,
        "more": 0,
        "chart": "Share of students saying yes, by college",
        "quotes": True,
    },
    {
        "question": "How has the yes share changed each year from 2016 to 2026?",
        "support": "enough",
        "mode": "breakdown",
        "breakdown_by": "year",
        "rows": 11,
        "scope": "2016–2026 · by year",
        "chart": "Share of students saying yes, by year",
    },
    {
        "question": "What is the yes share by level?",
        "support": "enough",
        "mode": "breakdown",
        "breakdown_by": "level",
        "rows": 3,
        "chart": "Share of students saying yes, by level",
    },
    {
        "question": "What is the yes share by campus?",
        "support": "enough",
        "mode": "breakdown",
        "breakdown_by": "campus",
        "rows": 10,
        "more": 3,
        "few": 2,
        "caveat": "Campus is unreliable before 2023.",
        "missing": 14406,
        "chart": "Share of students saying yes, by campus",
    },
    {
        "question": "What is the yes share by college at the Seattle campus?",
        "support": "enough",
        "mode": "breakdown",
        "breakdown_by": "college",
        "rows": 5,
        "few": 2,
        "scope": "Seattle, WA · by college",
    },
    # A typo in the grouping word is read through the existing typo rules.
    {
        "question": "What is the yes share by colege?",
        "mode": "breakdown",
        "breakdown_by": "college",
        "read_as": [("colege", "college")],
    },
    # Groups named in another grouping filter the rows; they are not a breakdown.
    {
        "question": "What do graduates of 2024 say?",
        "not_breakdown": True,
        "scope": "Graduates · 2024",
    },
    {
        "question": "What do all graduates of 2024 say?",
        "not_breakdown": True,
    },
    {
        "question": "most cited benefit by graduate vs undergraduate",
        "mode": "compare",
        "not_breakdown": True,
    },
    {
        "question": "What did students say by the year 2024?",
        "not_breakdown": True,
    },
    # "from X to Y" and "between X and Y" are closed year ranges.
    {
        "question": "yes share each year between 2018 and 2020",
        "mode": "breakdown",
        "breakdown_by": "year",
        "rows": 3,
        "scope": "2018–2020 · by year",
    },
    {
        "question": "What do students say from 2018 to 2020?",
        "scope": "2018–2020",
    },
    {
        "question": "What do students say between 2021 and 2019?",
        "scope": "2019–2021",
    },
]

# Step 2c: each question type gets the chart that fits it, and every start-screen
# sample gets the chart its heading names.
CHART_CASES = [
    {"question": "How many say yes, and how many say no?", "kind": "donut"},
    {"question": "What percent say yes in CPS?", "kind": "donut"},
    {"question": "How do CPS and CAMD students differ?", "kind": "donuts", "chart": "CPS and CAMD"},
    {"question": "How do undergraduate and graduate students differ?", "kind": "donuts"},
    {"question": "What is the main reason students feel they have an advantage?", "kind": "bars"},
    {"question": "What do students say about the Northeastern name and reputation?", "kind": "bars"},
    {"question": "give me yes and no count as per colleges", "kind": "groupbars"},
    {"question": "What is the yes share by level?", "kind": "groupbars"},
    {"question": "What is the yes share by campus?", "kind": "groupbars"},
    {"question": "How has the yes share changed each year from 2016 to 2026?", "kind": "line"},
    {"question": "How has the yes share changed each year for law students?", "kind": "line", "gaps": ["2023", "2026"]},
    {"question": "What changed in the reasons after 2020?", "kind": "table"},
    {"question": "Which reasons do undergraduate and graduate students give?", "kind": "table"},
    {"question": "What is the average starting salary?", "kind": None},
    {"question": "What do students in 2015 say?", "kind": None},
    {"question": "How do students compare by colleges in 2015?", "kind": None},
]

START_HEADINGS = {"Donut chart": {"donut", "donuts"}, "Line graph": {"line"}, "Bar chart": {"bars", "groupbars"}, "Table": {"table"}, "No chart": {None}}

# Pasted summaries scored without an LLM. "tidy" is the text after
# chat.tidy_summary; "brevity" says whether a Brevity note is expected; "ok"
# is the pass/fail of the three accuracy checks.
SUMMARY_CASES = [
    {
        "id": "short-answer",
        "question": "What is the main reason students feel they have an advantage?",
        "text": "Co-op is the advantage students explain most often, well ahead of any other reason. "
        "Work experience and the alumni network come up far less often, so co-op is the place to look first. "
        "The quotations below show how students put it in their own words.",
        "ok": True,
        "brevity": False,
    },
    {
        "id": "restates-panel",
        "question": "What is the main reason students feel they have an advantage?",
        "text": "Of {comments:,} comments, {pass:,} are explanations, and co-op leads at {lead_share}%.",
        "ok": True,
        "brevity": True,
    },
    {
        "id": "too-long",
        "question": "How many say yes, and how many say no?",
        "text": "Most students who take a clear position say yes. Few say no. Some are unsure. "
        "Others give a mixed answer. Many comments give no position at all. The rest are short.",
        # Anything past 4 sentences is cut before it is shown.
        "tidy": "Most students who take a clear position say yes. Few say no. Some are unsure. Others give a mixed answer.",
        "ok": True,
        "brevity": False,
    },
    {
        "id": "repeats-sentence",
        "question": "How many say yes, and how many say no?",
        "text": "Most students who take a clear position say yes. Most students who take a clear position say yes.",
        "tidy": "Most students who take a clear position say yes.",
        "ok": True,
        "brevity": True,
    },
    {
        "id": "bullets-stripped",
        "question": "Where do students say there is no real advantage?",
        "text": "- Some students see no real difference from peers at other schools.\n"
        "- Those comments are a finding of their own, not leftovers.\n"
        "- The quotations below show how students put it.",
        "tidy": "Some students see no real difference from peers at other schools. Those comments are a finding of their own, not leftovers. The quotations below show how students put it.",
        "ok": True,
        "brevity": False,
    },
    {
        "id": "insufficient-refusal",
        "question": "What do law students in 2016 say about their advantage?",
        "text": "These comments do not answer that: there are too few explanations from law students in 2016.",
        "ok": True,
        "brevity": False,
    },
    {
        "id": "one-sentence",
        "question": "What is the main reason students feel they have an advantage?",
        "text": "Students name co-op and internships more than any other advantage.",
        "ok": True,
        "brevity": True,
    },
    {
        "id": "spelled-number",
        "question": "How many say yes, and how many say no?",
        "text": "Nine thousand nine hundred thirty-one respondents say yes.",
        "ok": False,
    },
    {
        "id": "spelled-small-number",
        "question": "What is the main reason students feel they have an advantage?",
        "text": "Students name co-op far more often than any other advantage. Three other reasons come up much less often. "
        "The quotations below show how students put it in their own words.",
        "ok": True,
        "brevity": False,
        "language": False,
    },
    {
        "id": "salary-no-refusal",
        "question": "What is the average starting salary?",
        "text": "Forty-nine comments mention salary, and most of them name co-op.",
        "ok": False,
    },
    {
        "id": "salary-refusal",
        "question": "What is the average starting salary?",
        "text": "This survey doesn't include salary data, so I can't give an average starting salary. "
        "{mentions} comments mention salary; a few are shown below.",
        "ok": True,
        "brevity": False,
        "language": False,
    },
    {
        "id": "language-bad",
        "question": "What changed in the reasons after 2020?",
        "text": "It is surprising that the gap in mentions of co-op and internships between 2016-2020 and 2021-2026 is only 1 point.",
        "ok": True,
        "language": True,
    },
    {
        "id": "language-good",
        "question": "What changed in the reasons after 2020?",
        "text": "Co-op and internships came up about as often in both periods ({coop_a}% vs {coop_b}%). "
        "Students in the later period were a little less likely to say yes. "
        "The table gives the counts for each period.",
        "ok": True,
        "brevity": False,
        "language": False,
    },
    {
        "id": "language-jargon",
        "question": "How do undergraduate and graduate students differ?",
        "text": "The graduate slice has a lower yes share among respondents, notably.",
        "ok": True,
        "language": True,
    },
    {
        "id": "compare-gap",
        "question": "How do undergraduate and graduate students differ?",
        "text": "Graduate students were less likely to say yes than undergraduates: {yes_b}% vs {yes_a}%. "
        "Both groups most often name co-op and internships. "
        "The quotations below show how students in each group put it.",
        "ok": True,
        "brevity": False,
        "language": False,
    },
    {
        "id": "breakdown-college",
        "question": "give me yes and no count as per colleges",
        "text": "{top} had the highest share of students saying yes ({top_share}%), and {low} the lowest ({low_share}%). "
        "Co-op and internships is the leading reason in every college. "
        "The chart shows how students answered in each college.",
        "ok": True,
        "brevity": False,
        "language": False,
    },
    {
        "id": "breakdown-year",
        "question": "How has the yes share changed each year from 2016 to 2026?",
        "text": "The share of students saying yes fell from {first_share}% in 2016 to {last_share}% in 2026. "
        "Co-op and internships is the leading reason in every year. "
        "The chart shows how students answered in each year.",
        "ok": True,
        "brevity": False,
        "language": False,
    },
    {
        "id": "breakdown-few",
        "question": "What is the yes share by college at the Seattle campus?",
        "text": "{top} had the highest share of students saying yes ({top_share}%), and {low} the lowest ({low_share}%). "
        "CSSH and Science had too few comments to rank. "
        "The chart shows how students answered in each college.",
        "ok": True,
        "brevity": False,
        "language": False,
    },
    {
        "id": "breakdown-wrong-highest",
        "question": "give me yes and no count as per colleges",
        "text": "{low} had the highest share of students saying yes ({low_share}%), and {top} the lowest ({top_share}%). "
        "Co-op and internships is the leading reason in every college.",
        "ok": False,
    },
    {
        "id": "breakdown-unknown-group",
        "question": "What is the yes share by college at the Seattle campus?",
        "text": "Bouvé had the highest share of students saying yes ({top_share}%), and {low} the lowest ({low_share}%). "
        "CSSH and Science had too few comments to rank.",
        "ok": False,
    },
    {
        "id": "breakdown-wrong-direction",
        "question": "How has the yes share changed each year from 2016 to 2026?",
        "text": "The share of students saying yes rose from {first_share}% in 2016 to {last_share}% in 2026. "
        "Co-op and internships is the leading reason in every year.",
        "ok": False,
    },
    {
        "id": "breakdown-wrong-year-value",
        "question": "How has the yes share changed each year from 2016 to 2026?",
        "text": "The share of students saying yes fell from {last_share}% in 2016 to {first_share}% in 2026. "
        "Co-op and internships is the leading reason in every year.",
        "ok": False,
    },
    {
        "id": "invented-number",
        "question": "What is the main reason students feel they have an advantage?",
        "text": "Co-op leads, and 123,456 students say so.",
        "ok": False,
    },

    # Step 4b grounding: figures, names, and claims must match the packet.
    {
        "id": "grounded-compare-good",
        "question": "How do CPS and CAMD students differ?",
        "text": "CPS students were less likely to say yes than CAMD students: {yes_a}% vs {yes_b}%. "
        "Both groups most often name co-op and internships.",
        "ok": True,
    },
    {
        "id": "grounded-reason-good",
        "question": "What is the main reason students feel they have an advantage?",
        "text": "Co-op and internships is the leading reason students give. "
        "Work experience and the alumni network come up far less often.",
        "ok": True,
    },
    {
        "id": "grounded-year-good",
        "question": "What did students say by the year 2024?",
        "text": "In 2024, co-op was the reason students gave most often. "
        "More of these students opened their comment with yes than no.",
        "ok": True,
    },
    {
        "id": "grounded-wrong-group",
        "question": "How do CPS and CAMD students differ?",
        "text": "Khoury students were less likely to say yes than CAMD students: {yes_a}% vs {yes_b}%.",
        "ok": False,
    },
    {
        "id": "grounded-wrong-direction",
        "question": "How do CPS and CAMD students differ?",
        "text": "CPS students were more likely to say yes than CAMD students: {yes_a}% vs {yes_b}%.",
        "ok": False,
    },
    {
        "id": "grounded-wrong-leading",
        "question": "What is the main reason students feel they have an advantage?",
        "text": "The alumni network is the leading reason students give.",
        "ok": False,
    },
    {
        "id": "grounded-wrong-most",
        "question": "What did students say by the year 2024?",
        "text": "In 2024, most students said no.",
        "ok": False,
    },
    {
        "id": "grounded-wrong-year",
        "question": "What did students say by the year 2024?",
        "text": "In 2019, co-op was the reason students gave most often.",
        "ok": False,
    },
    {
        "id": "grounded-invented-single-digit",
        "question": "What is the main reason students feel they have an advantage?",
        "text": "Co-op and internships is the leading reason, named in 7 of every 10 comments.",
        "ok": False,
    },
    {
        "id": "grounded-count-as-percent",
        "question": "How do CPS and CAMD students differ?",
        "text": "CPS students were less likely to say yes than CAMD students: 522% vs {yes_b}%.",
        "ok": False,
    },
    {
        "id": "grounded-quote-id-as-figure",
        "question": "What is the main reason students feel they have an advantage?",
        "text": "Co-op and internships is the leading reason, and {quote_id} students say so.",
        "ok": False,
    },
    {
        "id": "grounded-word-count-as-figure",
        "question": "What is the main reason students feel they have an advantage?",
        "text": "Co-op and internships is the leading reason, and {quote_words} students say so.",
        "ok": False,
    },
]


def check_summaries(records) -> list[tuple[str, list[str]]]:
    """Score each pasted summary against its question's packet, with the side panel and chart attached."""
    from pipeline.chat import _dashboard, _findings, tidy_summary

    outcomes = []
    for case in SUMMARY_CASES:
        result = answer(records, case["question"])
        result = {**result, "findings": _findings(result), "dashboard": _dashboard(result)}
        text = case["text"].format(**_case_values(result))
        problems = []
        tidy = tidy_summary(text)
        if "tidy" in case and tidy != case["tidy"]:
            problems.append(f"tidy text is {tidy!r}, expected {case['tidy']!r}")
        scored = score_output(result, tidy, records)
        if scored["ok"] != case["ok"]:
            problems.append(f"checks ok is {scored['ok']}, expected {case['ok']}")
        for name in ("brevity", "language"):
            if name in case:
                warned = any(check.get("warn") and check["label"].lower() == name for check in scored["checks"])
                if warned != case[name]:
                    problems.append(f"{name} note is {warned}, expected {case[name]}")
        outcomes.append((case["id"], problems))
    outcomes.append(("breakdown-recount", _breakdown_recount(records)))
    outcomes.append(("breakdown-fallbacks", _breakdown_fallbacks(records)))
    outcomes.append(("chart-numbers", _chart_numbers(records)))
    outcomes.append(("start-screen-charts", _start_screen_charts(records)))
    outcomes.append(("headlines-plain", _headline_language(records)))
    outcomes.append(("spelled-retry", _spelled_retry(records)))
    outcomes.append(("failure-reasons", _failure_reasons()))
    outcomes.append(("provider-requests", _provider_requests()))
    outcomes.append(("connections", _connections()))
    outcomes.append(("history-edit", _history_edit()))
    outcomes.append(("topic-stop-list", _topic_stop_list()))
    outcomes.append(("profiles", _profiles_check(records)))
    outcomes.append(("uploads", _uploads_check()))
    outcomes.append(("column-mapping", _mapping_check()))
    outcomes.append(("question-types", _question_types_check(records)))
    outcomes.append(("theme-builder", _theme_builder_check()))
    outcomes.append(("profile-driven", _profile_driven_check()))
    outcomes.append(("survey-end-to-end", _survey_end_to_end()))
    outcomes.append(("excluded-fields", _excluded_fields_check(records)))
    outcomes.append(("upload-cleanup", _upload_cleanup_check()))
    outcomes.append(("no-llm-arithmetic", _no_llm_arithmetic(records)))
    outcomes.append(("brevity-range", _brevity_range(records)))
    outcomes.append(("history-source", _history_source()))
    outcomes.append(("model-used", _model_used()))
    outcomes.append(("greeting-lines", _greeting_lines_check()))
    outcomes.append(("quote-retrieval", _quote_retrieval(records)))
    outcomes.append(("quote-outside-slice", _quote_outside_slice(records)))
    outcomes.append(("grounding-retry", _grounding_retry(records)))
    outcomes.append(("grounded-fallbacks", _grounded_fallbacks(records)))
    outcomes.append(("embeddings-optional", _embeddings_optional(records)))
    outcomes.extend(_quote_followup_cases(records))
    return outcomes


def _embeddings_optional(records) -> list[str]:
    """Embeddings are off by default; on but not installed, or failing, they leave the BM25
    quotes; with a working (stub) encoder they reorder quotes only, never counts, and cache under data/."""
    import tempfile

    from pipeline import answer as answer_module
    from pipeline import embeddings
    from pipeline.chat import _findings

    question, expected = RETRIEVAL_CASES[2]
    problems = []
    if embeddings.mode() != "off":
        problems.append(f"embeddings mode is {embeddings.mode()} by default, expected off")

    def ids(result):
        return [quote["id"] for piece in result["slices"] for quote in piece.get("quotes") or []]

    base = answer_module.answer(records, question)
    original = embeddings.encoder_factory
    calls = {"texts": 0}

    class Stub:
        # A tiny bag-of-words vector over a few cue words: enough to reorder candidates.
        words = ["network", "alumni", "connection", "employer", "khoury", "job"]

        def encode(self, texts, normalize_embeddings=True):
            calls["texts"] += len(texts)
            return [[float(text.lower().count(word)) for word in self.words] + [0.1] for text in texts]

    def broken(name):
        raise ImportError("sentence_transformers is not installed")

    class Failing:
        def encode(self, texts, normalize_embeddings=True):
            raise RuntimeError("model crashed")

    try:
        with tempfile.TemporaryDirectory() as folder:
            embeddings.encoder_factory = broken
            embeddings.configure("local", cache_dir=folder)
            if ids(answer_module.answer(records, question)) != expected:
                problems.append("embeddings on but not installed changed the quotes")
            if embeddings.status() != "unavailable":
                problems.append(f"status is {embeddings.status()} when the package is missing, expected unavailable")

            embeddings.configure("off")
            embeddings.encoder_factory = lambda name: Failing()
            embeddings.configure("local", cache_dir=folder, model="failing-model")
            if ids(answer_module.answer(records, question)) != expected:
                problems.append("a failing embedding model changed the quotes")

            embeddings.encoder_factory = lambda name: Stub()
            embeddings.configure("local", cache_dir=folder, model="stub-model")
            ranked = answer_module.answer(records, question)
            if _findings(ranked) != _findings(base):
                problems.append("embeddings changed the counted lines")
            for left, right in zip(ranked["slices"], base["slices"]):
                if {key: left[key] for key in ("n", "kept", "buckets", "stance", "themes")} != {
                    key: right[key] for key in ("n", "kept", "buckets", "stance", "themes")
                }:
                    problems.append("embeddings changed a slice's counts")
            by_id = {record.id: record for record in records}
            for piece in ranked["slices"]:
                for quote in piece.get("quotes") or []:
                    if quote["id"] not in piece["members"] or by_id[quote["id"]].bucket != "pass":
                        problems.append(f"re-ranked quote {quote['id']} is not an explanation from the slice")
            if ids(ranked) == expected:
                problems.append("a working encoder did not change the quote order")
            cached = list(Path(folder).glob("stub-model.json"))
            if not cached:
                problems.append("vectors were not cached")
            before = calls["texts"]
            answer_module.answer(records, question)
            if calls["texts"] - before > 1:
                problems.append("cached vectors were encoded again")
    finally:
        embeddings.encoder_factory = original
        embeddings.configure("off", cache_dir=None)
        embeddings._state["cache_dir"] = None
    if ids(answer_module.answer(records, question)) != expected:
        problems.append("turning embeddings off did not restore the BM25 quotes")
    return problems


def _quote_followup_cases(records) -> list[tuple[str, list[str]]]:
    """A later "show me the comments" reuses the previous slice. A new question does not."""
    import tempfile
    from pathlib import Path

    from pipeline import chat as chat_module
    from pipeline.history import ChatLog

    problems_show: list[str] = []
    problems_new: list[str] = []
    problems_topic: list[str] = []
    question = "What is the main reason students feel they have an advantage?"
    base = answer(records, question)
    members = set()
    for piece in base.get("slices") or []:
        members.update(piece.get("members") or ())
    by_id = {record.id: record for record in records}
    first = chat_module.reply(records, question, {})
    ids = [quote["id"] for quote in first.get("quotes") or []]
    if len(ids) < 1:
        problems_show.append("the first answer had no quotes")
        return [("quote-followup", problems_show), ("quote-followup-new", ["skipped"]), ("quote-followup-topic", ["skipped"])]
    prior = {"question": question, "quote_ids": ids}
    calls: list[int] = []
    original = chat_module._complete
    chat_module._complete = lambda *args, **kwargs: calls.append(1) or "The model should not write this."
    try:
        second = chat_module.reply(
            records,
            "Show me the 5 comments from that answer",
            {"api_key": "test-not-real"},
            prior=prior,
        )
    finally:
        chat_module._complete = original
    got = [quote["id"] for quote in second.get("quotes") or []]
    if calls:
        problems_show.append("the follow-up called the model")
    if second.get("source") != "filter":
        problems_show.append(f"follow-up source is {second.get('source')}, expected the counted summary")
    if len(got) != 5:
        problems_show.append(f"follow-up returned {len(got)} quotes, expected 5")
    if got[: len(ids)] != ids:
        problems_show.append(f"follow-up did not keep the previous quote ids first ({got[:3]} vs {ids})")
    text = second.get("text") or ""
    if "previous answer" not in text.lower():
        problems_show.append("the summary does not say these comments are from the previous answer")
    if re.search(r"\d", text):
        problems_show.append("the summary includes a number")
    for quote in second.get("quotes") or []:
        qid = quote.get("id")
        record = by_id.get(qid)
        if qid not in members:
            problems_show.append(f"quote {qid} is not in the previous slice")
        if record is None or record.bucket != "pass":
            problems_show.append(f"quote {qid} is not an explanation")
            continue
        shown = str(quote.get("text") or "").rstrip("…").strip()
        if shown and not record.text.startswith(shown[:80]):
            problems_show.append(f"quote {qid} does not match the comment")
    if not (second.get("accuracy") or {}).get("ok"):
        failed = [
            f"{item['label']}: {item['detail']}"
            for item in (second.get("accuracy") or {}).get("checks") or []
            if not item.get("ok")
        ]
        problems_show.append("accuracy checks failed (" + "; ".join(failed) + ")")
    again = chat_module.reply(records, "Can you show me those 5 comments", {}, prior=prior)
    if [quote["id"] for quote in again.get("quotes") or []][: len(ids)] != ids or len(again.get("quotes") or []) != 5:
        problems_show.append("“those 5 comments” did not return the same 5 from the slice")

    fresh = chat_module.reply(records, "How do undergraduate and graduate students differ?", {}, prior=prior)
    fresh_text = fresh.get("text") or ""
    if "previous answer" in fresh_text.lower():
        problems_new.append("a new comparison reused the previous answer")
    labels = " ".join(str(block.get("label") or "") for block in fresh.get("findings") or [])
    if "Undergraduate" not in labels or "Graduate" not in labels:
        problems_new.append("the new question was not answered as the undergraduate and graduate comparison")
    if len(fresh.get("quotes") or []) > 3:
        problems_new.append("a new question returned more than the usual quotations")

    salary = chat_module.reply(records, "Show me the comments about salary", {}, prior=prior)
    salary_text = (salary.get("text") or "").lower()
    if "previous answer" in salary_text:
        problems_topic.append("a salary question reused the previous answer")
    if "salary" not in salary_text:
        problems_topic.append("the salary question was not answered as a salary question")

    with tempfile.TemporaryDirectory() as tmp:
        log = ChatLog(Path(tmp) / "chats.json")
        saved = log.append_turn(
            None,
            question,
            {"text": "counted", "quotes": [{"id": ids[0], "text": "SECRET BODY"}], "source": "filter"},
            "",
            "UDS_Cleaned.csv",
        )
        log.append_turn(
            saved["id"],
            "Show me the 5 comments from that answer",
            {"text": "more", "quotes": [{"id": 8, "text": "SECRET TOO"}], "source": "filter"},
            "",
            "UDS_Cleaned.csv",
        )
        turns = log.recent_turns(saved["id"])
        if len(turns) != 2 or turns[-1]["quote_ids"] != [8]:
            problems_show.append("saved turns did not keep the latest quote ids")
        if "SECRET" in str(turns):
            problems_show.append("saved turns passed the comment text onward")
        earlier = log.recent_turns(saved["id"], skip_last=True)
        if len(earlier) != 1 or earlier[0]["quote_ids"] != [ids[0]]:
            problems_show.append("editing the last turn did not keep the turn before it")
    return [
        ("quote-followup", problems_show),
        ("quote-followup-new", problems_new),
        ("quote-followup-topic", problems_topic),
    ]


def _quote_outside_slice(records) -> list[str]:
    """A quotation that exists in the file but belongs to the other group fails Quotations."""
    result = answer(records, "How do CPS and CAMD students differ?")
    first, second = result["slices"]
    swapped = {**result, "slices": [{**first, "quotes": second["quotes"]}, {**second, "quotes": first["quotes"]}]}
    problems = []
    if not quote_slice_problems(swapped):
        problems.append("a CAMD quotation shown for CPS was not caught")
    if quote_slice_problems(result):
        problems.append(f"the real quotations were flagged: {quote_slice_problems(result)}")
    scored = score_output(swapped, "CPS and CAMD students differ.", records)
    if next(check for check in scored["checks"] if check["label"] == "Quotations")["ok"]:
        problems.append("the Quotations check passed a quotation from the other slice")
    return problems


def _grounding_retry(records) -> list[str]:
    """A summary that fails a check is retried once with the reason; a second failure shows
    the counted summary and names the failed check under Details."""
    import pipeline.chat as chat
    from pipeline.chat import tidy_summary

    question = "How do CPS and CAMD students differ?"
    result = answer(records, question)
    wrong = "CPS students were more likely to say yes than CAMD students."
    right = "CPS students were less likely to say yes than CAMD students."
    calls: list[str] = []
    original = chat._complete
    problems = []
    try:
        replies = iter([wrong, right])
        chat._complete = lambda message, packet, settings, extra="": (calls.append(extra), next(replies))[1]
        outcome = chat._reply(records, question, {"api_key": "test"}, result)
        if outcome.get("source") != "model" or outcome.get("text") != right:
            problems.append(f"the retried summary was not used: {outcome.get('text')!r}")
        if len(calls) != 2 or "Claims check" not in calls[1]:
            problems.append(f"the retry did not give the failed check: {calls[-1:]!r}")
        calls.clear()
        chat._complete = lambda message, packet, settings, extra="": (calls.append(extra), wrong)[1]
        outcome = chat._reply(records, question, {"api_key": "test"}, result)
        accuracy = outcome.get("accuracy") or {}
        if len(calls) != 2:
            problems.append(f"{len(calls)} model calls, expected 2")
        if outcome.get("source") != "filter" or not accuracy.get("rejected"):
            problems.append("two failed summaries did not fall back to the counted summary")
        if outcome.get("text") != tidy_summary(result.get("summary") or result.get("headline") or ""):
            problems.append("the fallback text is not the counted summary")
        if accuracy.get("failed_check") != "Claims" or "Claims check" not in (accuracy.get("note") or ""):
            problems.append(f"Details does not name the failed check: {accuracy.get('note')!r}")
        if not accuracy.get("ok"):
            problems.append("the counted summary shown instead fails a check")
    finally:
        chat._complete = original
    return problems


def _no_llm_arithmetic(records) -> list[str]:
    """A summary that adds group counts into a total (7,648 = 3,143 + 4,505) fails the Numbers
    check, is retried once with the reason, and falls back to the counted summary if the retry
    fails too. A good retry is shown. A 2-sentence summary gets a Brevity note, even when it
    contains "vs.". The system prompt forbids arithmetic."""
    import pipeline.chat as chat
    from pipeline.chat import tidy_summary

    problems = []
    if "never add counts from different groups" not in chat.SYSTEM:
        problems.append("the system prompt does not forbid combining group counts")
    question = "whats the most cited benefit of northeastern education and present that by graduate v/s undergraduate"
    result = answer(records, question)
    bad = (
        "7,648 comments mention co-op and internships across both groups. "
        "Graduates and undergraduates both name co-op most often. The quotations show how they put it."
    )
    calls: list[str] = []
    original = chat._complete
    try:
        chat._complete = lambda message, packet, settings, extra="": (calls.append(extra), bad)[1]
        outcome = chat._reply(records, question, {"api_key": "test"}, result)
        accuracy = outcome.get("accuracy") or {}
        attempts = accuracy.get("attempts") or []
        if len(calls) != 2 or "Numbers check" not in calls[1] or "7,648" not in calls[1]:
            problems.append(f"the retry was not asked with the exact reason: {calls[-1:]!r}")
        if "3 to 4 sentences" not in (calls[-1] if calls else ""):
            problems.append("the retry does not ask for 3 to 4 sentences")
        counted = tidy_summary(result.get("summary") or result.get("headline") or "")
        if outcome.get("text") != counted or outcome.get("source") != "filter":
            problems.append(f"the bad summary was shown: {outcome.get('text')!r}")
        if not accuracy.get("rejected") or [a.get("check") for a in attempts] != ["Numbers", "Numbers"]:
            problems.append(f"attempts not recorded as rejected: {attempts!r}")
        if "7,648" in (outcome.get("text") or ""):
            problems.append("7,648 reached the shown answer")
        # A good retry is shown with every check passing.
        good = counted
        calls.clear()
        replies = iter([bad, good])
        chat._complete = lambda message, packet, settings, extra="": (calls.append(extra), next(replies))[1]
        outcome = chat._reply(records, question, {"api_key": "test"}, result)
        accuracy = outcome.get("accuracy") or {}
        if outcome.get("source") != "model" or outcome.get("text") != good or not accuracy.get("ok"):
            problems.append(f"the good retry was not shown with checks passing: {outcome.get('source')}, {accuracy.get('ok')}")
        if [a.get("attempt") for a in accuracy.get("attempts") or []] != [1]:
            problems.append("the failed first attempt is not listed under Details")
    finally:
        chat._complete = original
    for short in (
        "Co-op is the most cited benefit. Graduates and undergraduates both name it.",
        "Co-op leads at 64% vs. 46%. Undergraduates name it more often.",
    ):
        scored = score_output(result, short, records)
        brevity = next((c for c in scored["checks"] if c["label"] == "Brevity"), {})
        if brevity.get("ok", True) and not brevity.get("warn"):
            problems.append(f"no Brevity note for a 2-sentence summary: {short!r}")
    if len(chat.split_sentences("It is 64% vs. 46%. E.g. co-op. Done.")) != 3:
        problems.append("split_sentences breaks after vs.")
    return problems


def _grounded_fallbacks(records) -> list[str]:
    """Every counted summary in the test questions passes the stricter checks."""
    from pipeline.chat import _dashboard, _findings, _template

    questions = []
    for case in CASES + WORDING_CASES + BREAKDOWN_CASES + CHART_CASES + SUMMARY_CASES:
        question = case.get("question") if isinstance(case, dict) else case[0]
        if question and question not in questions:
            questions.append(question)
    questions += [question for question, _ in RETRIEVAL_CASES if question not in questions]
    problems = []
    for question in questions:
        result = answer(records, question)
        if result.get("error"):
            continue
        result = {**result, "findings": _findings(result), "dashboard": _dashboard(result)}
        text = _template(result)["text"]
        found = [item for items in grounding_problems(text, result).values() for item in items]
        found += quote_slice_problems(result)
        problems.extend(f"{question!r}: {item}" for item in found)
    return problems


def _greeting_lines_check() -> list[str]:
    """The home screen shows the active profile's survey item, split at "Please explain"."""
    import tempfile

    from app import greeting_lines, public_profile
    from pipeline import profiles
    from tests import synthetic

    uds = [
        "Do you feel Northeastern students have any advantages over non-Northeastern peers?",
        "Please explain.",
    ]
    problems = []
    if greeting_lines(profiles.load(profiles.DEFAULT_ID)["survey_question"]) != uds:
        problems.append(f"UDS greeting is {greeting_lines(profiles.load(profiles.DEFAULT_ID)['survey_question'])!r}")
    if greeting_lines(synthetic.ADVISING_QUESTION) != ["Did academic advising help you?", "Please explain."]:
        problems.append(f"advising greeting is {greeting_lines(synthetic.ADVISING_QUESTION)!r}")
    if greeting_lines(synthetic.DINING_QUESTION) != ["How would you rate campus dining?", "Please explain."]:
        problems.append(f"dining greeting is {greeting_lines(synthetic.DINING_QUESTION)!r}")
    if greeting_lines(synthetic.HOUSING_QUESTION) != [synthetic.HOUSING_QUESTION]:
        problems.append(f"housing greeting is {greeting_lines(synthetic.HOUSING_QUESTION)!r}")
    if greeting_lines("Did it help? please explain") != ["Did it help?", "please explain."]:
        problems.append("a missing period on the explain line was not kept with the survey's own words")
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    if uds[0] not in html or f"<span>{uds[1]}</span>" not in html:
        problems.append("the empty state does not show the UDS survey question")
    if "Ask what the advantage comments say." in html or "Answers stay inside the filtered survey file." in html:
        problems.append("the empty state still has the old greeting")
    try:
        profiles.activate(profiles.load(profiles.DEFAULT_ID))
        shown = public_profile()
        if [shown.get("greeting"), shown.get("greeting_more")] != uds:
            problems.append(f"UDS home screen is {shown.get('greeting')!r} / {shown.get('greeting_more')!r}")
        with tempfile.TemporaryDirectory() as folder:
            housing, _, _ = _synthetic_survey("housing", "open", Path(folder))
            profiles.activate(housing)
            shown = public_profile()
            if shown.get("greeting") != synthetic.HOUSING_QUESTION or shown.get("greeting_more"):
                problems.append(f"housing home screen is {shown.get('greeting')!r} / {shown.get('greeting_more')!r}")
            advising, _, _ = _synthetic_survey("advising", "yes_no_explain", Path(folder))
            profiles.activate(advising)
            shown = public_profile()
            if [shown.get("greeting"), shown.get("greeting_more")] != ["Did academic advising help you?", "Please explain."]:
                problems.append(f"advising home screen is {shown.get('greeting')!r} / {shown.get('greeting_more')!r}")
    finally:
        profiles.activate(profiles.load(profiles.DEFAULT_ID))
    return problems


def _model_used() -> list[str]:
    """With no key no model is saved or shown; with a key it is the chosen model."""
    from app import model_used

    problems = []
    if model_used({"api_key": "", "model": "gpt-4o-mini"}, "gpt-4o-mini") != "":
        problems.append("a model is reported as used when no key is set")
    if model_used({"api_key": "k", "model": "gemma3:4b"}, "gemma3:4b") != "gemma3:4b":
        problems.append("the chosen model is not reported when a key is set")
    return problems


def _history_source() -> list[str]:
    """History lists who wrote each chat's last answer, so the sidebar shows the model actually used."""
    import tempfile

    from pipeline.history import ChatLog

    problems = []
    with tempfile.TemporaryDirectory() as folder:
        log = ChatLog(Path(folder) / "chats.json")
        counted = log.append_turn(None, "How many say yes?", {"text": "Most say yes.", "source": "filter"}, "gemma3:4b")
        written = log.append_turn(None, "How many say no?", {"text": "Few say no.", "source": "model"}, "gemma3:4b")
        listed = {chat["id"]: chat for chat in log.list_public()}
        if listed[counted["id"]].get("source") != "filter":
            problems.append("a counts-only chat is not listed with source filter")
        if listed[written["id"]].get("source") != "model" or listed[written["id"]].get("model") != "gemma3:4b":
            problems.append("an LLM chat is not listed with its model and source")
    return problems


def _brevity_range(records) -> list[str]:
    """Brevity notes a summary under 3 or over 4 sentences, and a refusal over 2."""
    problems = []
    result = answer(records, "How many say yes, and how many say no?")
    refusal = answer(records, "What is the average starting salary?")
    for text, packet, noted in (
        ("Most say yes. Few say no.", result, True),
        ("Most say yes. Few say no. Some are unsure.", result, False),
        ("Most say yes. Few say no. Some are unsure. Others are mixed.", result, False),
        ("Most say yes. Few say no. Some are unsure. Others are mixed. The rest are short.", result, True),
        (refusal.get("refusal") or "", refusal, False),
        ((refusal.get("refusal") or "") + " Some mention salary. Most do not. None give a figure.", refusal, True),
    ):
        got = bool(brevity_problems(text, packet))
        if got != noted:
            problems.append(f"{text[:40]!r}: brevity note is {got}, expected {noted}")
    return problems


def _uploads_check() -> list[str]:
    """CSV and XLSX of the same made-up survey read the same; odd encodings keep names;
    bad files give plain errors; data/uploads/ is git-ignored."""
    import subprocess
    import tempfile

    from pipeline import uploads
    from tests import synthetic

    problems = []
    rows = synthetic.housing_rows()
    columns = synthetic.HOUSING_COLUMNS
    from_csv = uploads.read_table("housing.csv", synthetic.to_csv(rows, columns))
    from_xlsx = uploads.read_table("housing.xlsx", synthetic.to_xlsx(rows, columns))
    if len(from_csv[1]) != len(from_xlsx[1]):
        problems.append(f"CSV has {len(from_csv[1])} rows, XLSX has {len(from_xlsx[1])}")
    for index, (a, b) in enumerate(zip(from_csv[1], from_xlsx[1])):
        diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if (a.get(k) or "") != (b.get(k) or "")}
        if diff:
            problems.append(f"row {index}: CSV and XLSX differ {diff}")
            break
    ranked = uploads.text_columns(*from_csv)
    if not ranked or ranked[0] != "Comment":
        problems.append(f"comment column guess is {ranked[:1]}, not Comment")
    first = from_xlsx[1][0]
    if not re.fullmatch(r"20\d\d", first.get("SurveyYear", "")):
        problems.append(f"XLSX year read as {first.get('SurveyYear')!r}")
    if not re.fullmatch(r"\d{4}-\d\d-\d\d", first.get("Submitted", "")):
        problems.append(f"XLSX date read as {first.get('Submitted')!r}")
    bad = synthetic.bad_inputs()
    for key in ("bom", "latin1"):
        name, data = bad[key]
        try:
            _, table = uploads.read_table(name, data)
        except uploads.UploadError as exc:
            problems.append(f"{key} file refused: {exc}")
            continue
        text = " ".join(" ".join(row.values()) for row in table) + " ".join(table[0].keys())
        for person in ("José Núñez", "Zoë Müller"):
            if person not in text:
                problems.append(f"{key} file lost the name {person}")
    expected = {"empty": "is empty", "no_text": "no column of written comments", "wrong_extension": "Upload a CSV"}
    for key, phrase in expected.items():
        name, data = bad[key]
        try:
            uploads.read_table(name, data)
            problems.append(f"{key} file was accepted")
        except uploads.UploadError as exc:
            if phrase not in str(exc) or "Traceback" in str(exc):
                problems.append(f"{key} error is unclear: {exc}")
    saved_limit = uploads.MAX_BYTES
    uploads.MAX_BYTES = 1000
    try:
        uploads.read_table("housing.csv", synthetic.to_csv(rows, columns))
        problems.append("an over-limit file was accepted")
    except uploads.UploadError as exc:
        if "larger than the 1,000 bytes limit" not in str(exc):
            problems.append(f"over-limit error is unclear: {exc}")
    finally:
        uploads.MAX_BYTES = saved_limit
    with tempfile.TemporaryDirectory() as folder:
        saved = uploads.save("housing.xlsx", synthetic.to_xlsx(rows, columns), Path(folder))
        meta, _, again = uploads.open_upload(saved["id"], Path(folder))
        if meta["rows"] != 60 or len(again) != 60:
            problems.append(f"saved upload has {meta['rows']} rows, reopened {len(again)}")
    try:
        uploads.open_upload("../../etc")
        problems.append("an unsafe upload id was accepted")
    except uploads.UploadError:
        pass
    probe = ROOT / "data" / "uploads" / "abc123abc123" / "original.csv"
    ignored = subprocess.run(["git", "check-ignore", "-q", str(probe)], cwd=ROOT).returncode
    if ignored != 0:
        problems.append("data/uploads/ is not git-ignored")
    return problems


def _synthetic_survey(kind: str, question_type: str, folder: Path, choices: dict | None = None):
    """Upload a made-up dataset into folder, map it with the guessed roles, and return
    (profile, records). The caller restores the UDS profile."""
    from pipeline import mapping, uploads
    from pipeline.corpus import load_rows
    from tests import synthetic

    rows, columns, question = {
        "housing": (synthetic.housing_rows, synthetic.HOUSING_COLUMNS, synthetic.HOUSING_QUESTION),
        "advising": (synthetic.advising_rows, synthetic.ADVISING_COLUMNS, synthetic.ADVISING_QUESTION),
        "dining": (synthetic.dining_rows, synthetic.DINING_COLUMNS, synthetic.DINING_QUESTION),
    }[kind]
    saved = uploads.save(f"{kind}.csv", synthetic.to_csv(rows(), columns), folder)
    table_columns, table = saved.pop("table")
    guessed = {item["column"]: item["guess"] for item in mapping.propose(table_columns, table)}
    guessed.update(choices or {})
    profile = mapping.build_profile(
        upload=saved, columns=table_columns, rows=table, choices=guessed,
        name=kind.title(), survey_question=question, question_type=question_type,
    )
    kept = mapping.loaded_rows(profile, table)
    wanted = {names[0] for names in profile["columns"].values()}
    return profile, load_rows([c for c in table_columns if c.lower() in wanted], kept, profile), kept


def _mapping_check() -> list[str]:
    """Guesses for each column; sensitive columns never reach the records; plain errors."""
    import tempfile

    from pipeline import mapping, profiles, uploads
    from tests import synthetic

    problems = []
    rows = synthetic.housing_rows()
    columns, table = uploads.read_table("housing.csv", synthetic.to_csv(rows, synthetic.HOUSING_COLUMNS))
    guesses = {item["column"]: item for item in mapping.propose(columns, table)}
    expected = {"ResponseID": "id", "Comment": "comment", "SurveyYear": "year", "College": "college",
                "Campus": "campus", "Gender": "ignore", "Ethnicity": "ignore", "Notes": "ignore", "Submitted": "ignore"}
    for column, role in expected.items():
        if guesses[column]["guess"] != role:
            problems.append(f"{column} guessed as {guesses[column]['guess']}, expected {role}")
        if not isinstance(guesses[column]["samples"], list) or (column != "Notes" and not guesses[column]["samples"]):
            problems.append(f"{column} shows no sample values")
    for column in ("Gender", "Ethnicity"):
        if not guesses[column]["sensitive"]:
            problems.append(f"{column} is not marked sensitive")
    columns_b, table_b = uploads.read_table("advising.csv", synthetic.to_csv(synthetic.advising_rows(), synthetic.ADVISING_COLUMNS))
    got_b = {item["column"]: item["guess"] for item in mapping.propose(columns_b, table_b)}
    if got_b != {"ID": "id", "Response": "comment", "Year": "year", "School": "college", "Level": "level"}:
        problems.append(f"Advising guesses are {got_b}")
    for bad, phrase in (
        ({"Comment": "comment", "Gender": "college"}, "race, gender"),
        ({"College": "college"}, "written comments"),
        ({"Comment": "comment", "College": "college", "Campus": "college"}, "Pick one"),
        ({"Comment": "comment", "Nope": "id"}, "not in this file"),
    ):
        try:
            mapping.check(bad, columns)
            problems.append(f"mapping {bad} was accepted")
        except mapping.MappingError as exc:
            if phrase not in str(exc):
                problems.append(f"mapping {bad} error is unclear: {exc}")
    with tempfile.TemporaryDirectory() as folder:
        try:
            profile, records, kept = _synthetic_survey("housing", "open", Path(folder))
            if any(key in row for row in kept for key in ("Gender", "Ethnicity")):
                problems.append("a sensitive column reached the loaded rows")
            if profile["sensitive_columns"] != ["Gender", "Ethnicity"]:
                problems.append(f"profile lists sensitive columns {profile['sensitive_columns']}")
            if len(records) != 57:
                problems.append(f"Housing has {len(records)} records, expected 57 (60 minus 3 blank)")
            if {record.college for record in records} != set(synthetic.HOUSING_COLLEGES):
                problems.append("Housing colleges were not read from the College column")
            if (profile["years"]["first"], profile["years"]["last"]) != (2022, 2025):
                problems.append(f"Housing years are {profile['years']}")
            if any(record.stance for record in records):
                problems.append("an open question got yes/no stances")
            profiles.activate(profile)
            from pipeline.datasets import _count
            if not _count(corpus.DATA_PATH):
                problems.append("with an uploaded survey active, the UDS CSV no longer lists as a dataset")
            saved = mapping.save_profile(profile, Path(folder))
            again = profiles.load(profile["id"], Path(folder))
            if again != profile or not saved.name.startswith("housing_"):
                problems.append("the saved profile did not load back the same")
            try:
                mapping.build_profile(upload={"id": "abcdef123456", "name": "x.csv"}, columns=columns, rows=table,
                                      choices={"Comment": "comment"}, name="X", survey_question="", question_type="open")
                problems.append("a profile without a survey question was accepted")
            except mapping.MappingError:
                pass
        finally:
            profiles.activate(profiles.load(profiles.DEFAULT_ID))
    return problems


def _hard_failures(scored: dict) -> list[str]:
    return [f"{check['label']}: {check['detail']}" for check in scored["checks"] if not check["ok"] and not check.get("warn")]


def _question_types_check(records) -> list[str]:
    """Yes/no, open, and rating surveys each answer their own way; counts match a recount."""
    import tempfile

    from pipeline import profiles
    from pipeline.chat import reply
    from pipeline.hard_filter import classify
    from tests import synthetic

    problems = []
    uds = answer(records, "How many say yes, and how many say no?")
    if uds.get("mode") != "stance" or "isn't a yes/no" in uds.get("headline", ""):
        problems.append("the UDS stance question no longer answers with stance counts")
    with tempfile.TemporaryDirectory() as folder:
        try:
            profile, advising, _ = _synthetic_survey("advising", "yes_no_explain", Path(folder))
            profiles.activate(profile)
            out = reply(advising, "How many say yes, and how many say no?", {})
            dash = out.get("dashboard") or {}
            if dash.get("kind") != "donut":
                problems.append(f"Advising stance chart is {dash.get('kind')}, not a donut")
            recount = {"yes": 0, "no": 0}
            for row in synthetic.advising_rows():
                stance = classify(row["Response"])["stance"]
                if stance in recount:
                    recount[stance] += 1
            got = {row["label"].lower(): row["value"] for row in dash.get("rows") or []}
            if (got.get("yes"), got.get("no")) != (recount["yes"], recount["no"]):
                problems.append(f"Advising donut yes/no {got.get('yes')}/{got.get('no')}, recount {recount}")
            if not any(block["agent"] == "Stance" for block in out.get("findings") or []):
                problems.append("Advising stance answer has no Stance findings")
            problems += [f"Advising stance: {item}" for item in _hard_failures(out["accuracy"])]

            profile, housing, _ = _synthetic_survey("housing", "open", Path(folder))
            profiles.activate(profile)
            out = reply(housing, "How many say yes, and how many say no?", {})
            if not out["text"].startswith("This survey question isn't a yes/no question, so"):
                problems.append(f"Housing yes/no question did not refuse plainly: {out['text'][:90]!r}")
            if out.get("dashboard") or any(block["agent"] == "Stance" for block in out.get("findings") or []):
                problems.append("Housing yes/no refusal still shows stance counts")
            if any(record.stance for record in housing):
                problems.append("Housing records carry stances")
            problems += [f"Housing refusal: {item}" for item in _hard_failures(out["accuracy"])]

            profile, dining, _ = _synthetic_survey("dining", "rating_explain", Path(folder))
            profiles.activate(profile)
            ratings = synthetic.DINING_RATINGS
            mean = round(sum(ratings) / len(ratings), 1)
            out = reply(dining, "What is the average rating?", {})
            if f"{mean} out of 5" not in out["text"] or f"{len(ratings)} ratings" not in out["text"]:
                problems.append(f"average rating answer {out['text'][:90]!r}, expected {mean} from {len(ratings)} ratings")
            problems += [f"average rating: {item}" for item in _hard_failures(out["accuracy"])]
            out = reply(dining, "How many gave 4 or 5?", {})
            high = sum(1 for value in ratings if value in (4, 5))
            if not out["text"].startswith(f"{high} of {len(ratings)} ratings are 4 or 5"):
                problems.append(f"4-or-5 answer {out['text'][:80]!r}, expected {high} of {len(ratings)}")
            problems += [f"4 or 5: {item}" for item in _hard_failures(out["accuracy"])]
            out = reply(dining, "What do low raters say?", {})
            low_ids = {record.id for record in dining if record.rating in (1.0, 2.0)}
            low = sum(1 for value in ratings if value in (1, 2))
            if not out["quotes"] or any(quote["id"] not in low_ids for quote in out["quotes"]):
                problems.append("low-rater quotes are not all from ratings of 1 or 2")
            if f"are {low} of {len(ratings)} ratings" not in out["text"]:
                problems.append(f"low-rater answer {out['text'][:80]!r}, expected {low} of {len(ratings)}")
            problems += [f"low raters: {item}" for item in _hard_failures(out["accuracy"])]
            out = reply(dining, "How many say yes?", {})
            if "isn't a yes/no question" not in out["text"]:
                problems.append("a rating survey counted yes and no")
        finally:
            profiles.activate(profiles.load(profiles.DEFAULT_ID))
    again = answer(records, "How many say yes, and how many say no?")
    if again.get("summary") != uds.get("summary"):
        problems.append("the UDS stance answer changed after switching survey types")
    return problems


def _recount(rows: list[dict], column: str, keywords: list[str]) -> int:
    """Independent of themes.count: classify each raw comment and match the keywords' regexes."""
    from pipeline.hard_filter import classify

    patterns = [re.compile(rf"\b{re.escape(word)}(?:s|es|ed|ing|ly)?\b") for word in keywords]
    total = 0
    for row in rows:
        judged = classify(row.get(column) or "")
        if judged["bucket"] in {"pass", "label_only"} and any(p.search(judged["normalized"]) for p in patterns):
            total += 1
    return total


def _theme_builder_check() -> list[str]:
    """Suggestions match the made-up themes; only approved, merged themes are counted;
    naming by LLM is off by default and never applies a name by itself; approvals persist."""
    import json as _json
    import subprocess
    import tempfile

    from pipeline import mapping, profiles, themes
    from pipeline.chat import reply
    from tests import synthetic

    problems = []
    pool = {}
    for theme, texts in synthetic._HOUSING_TEXT.items():
        for text in texts:
            pool[text[:30]] = theme
    for text, theme in zip(synthetic.HOUSING_TYPOS, ("maintenance", "roommates", "cost")):
        pool[text[:30]] = theme
    raw = synthetic.housing_rows()
    with tempfile.TemporaryDirectory() as folder:
        try:
            profile, records, _ = _synthetic_survey("housing", "open", Path(folder))
            profiles.activate(profile)
            texts = {record.text for record in records}
            suggested = themes.propose(records, profile)
            found = {}
            for item in suggested:
                total, hits = themes.count(records, item["keywords"])
                if total != item["count"] or total != _recount(raw, "Comment", item["keywords"]):
                    problems.append(f"suggestion {item['label']} count {item['count']} does not match a recount")
                if not item["quotes"] or any(quote["text"] not in texts for quote in item["quotes"]):
                    problems.append(f"suggestion {item['label']} has a quotation that is not in the data")
                sources = Counter(pool.get(record.text[:30], "other") for record in hits)
                theme, top = sources.most_common(1)[0]
                if top / max(total, 1) >= 0.8:
                    found.setdefault(theme, item)
            for theme, item in found.items():
                if len(item["quotes"]) != 3:
                    problems.append(f"the {theme} suggestion ({item['label']}) does not have 3 quotations")
            for theme in ("cost", "distance", "maintenance", "roommates", "noise"):
                if theme not in found:
                    problems.append(f"no suggestion matches the made-up {theme} theme")
            out = reply(records, "What are the main themes?", {})
            if "aren't set up" not in out["text"] or out.get("dashboard") or any(b["agent"] == "Reasons" for b in out["findings"]):
                problems.append("before approval, a themes question ranked themes or did not say they aren't set up")
            if "noise" not in found or "cost" not in found or "maintenance" not in found:
                return problems
            cost, maintenance, noise = found["cost"], found["maintenance"], found["noise"]
            second_cost = next((item for item in suggested if item is not cost and item["id"] != cost["id"]
                                and Counter(pool.get(r.text[:30]) for r in themes.count(records, item["keywords"])[1]).most_common(1)[0][0] == "cost"), None)
            decisions = []
            for item in suggested:
                decision = {"id": item["id"], "label": item["label"], "keywords": item["keywords"], "status": "suggested"}
                if item is cost:
                    decision.update(status="approved", label="Cost of housing")
                elif item is maintenance:
                    decision["status"] = "approved"
                elif item is noise:
                    decision["status"] = "rejected"
                elif second_cost is not None and item is second_cost:
                    decision["merge_into"] = cost["id"]
                decisions.append(decision)
            if second_cost is None:
                # No second cost-like suggestion: merge distance into maintenance to exercise merging.
                for decision in decisions:
                    if decision["id"] == found["distance"]["id"]:
                        decision["merge_into"] = maintenance["id"]
            updated = themes.apply_decisions(profile, decisions, records)
            labels = [theme["label"] for theme in updated["themes"]]
            if labels != ["Cost of housing", maintenance["label"]] and sorted(labels) != sorted(["Cost of housing", maintenance["label"]]):
                problems.append(f"approved themes are {labels}")
            profiles.activate(updated)
            result = answer(records, "What are the main themes?")
            counted = {theme["label"]: theme["explanations"] + theme["short_labels"] for theme in result["slices"][0]["themes"]}
            for theme in updated["themes"]:
                expected = _recount(raw, "Comment", theme["keywords"])
                if counted.get(theme["label"], 0) != expected:
                    problems.append(f"{theme['label']} counted {counted.get(theme['label'])}, recount {expected}")
            merged_into = next(d["merge_into"] for d in decisions if d.get("merge_into"))
            merged_from = next(d for d in decisions if d.get("merge_into"))
            target = next(theme for theme in updated["themes"] if theme["id"] == merged_into)
            if not set(merged_from["keywords"]) <= set(target["keywords"]):
                problems.append("merging did not add the merged theme's keywords")
            out = reply(records, "What are the main themes?", {})
            shown = _json.dumps({"text": out["text"], "findings": out["findings"], "dashboard": out.get("dashboard")})
            if noise["label"] in shown or "Noise" in shown:
                problems.append("a rejected theme (Noise) appears in an answer")
            if "aren't set up" in out["text"]:
                problems.append("after approval, themes still read as not set up")
            problems += [f"approved themes answer: {item}" for item in _hard_failures(out["accuracy"])]
            edited = [dict(d) for d in decisions]
            for decision in edited:
                if decision["id"] == maintenance["id"]:
                    decision["keywords"] = ["maintenance"]
                    decision["merge_into"] = ""
                if decision.get("merge_into") == maintenance["id"]:
                    decision["merge_into"] = ""
            narrowed = themes.apply_decisions(profile, edited, records)
            before = next(t for t in updated["themes"] if t["id"] == maintenance["id"])
            after = next(t for t in narrowed["themes"] if t["id"] == maintenance["id"])
            if themes.count(records, after["keywords"])[0] >= themes.count(records, before["keywords"])[0]:
                problems.append("editing a theme's keywords did not change its count")
            # LLM naming: off by default; a fake model gets at most 8 quotations; the name waits for approval.
            import app as app_module

            if app_module._env_theme_naming() != "off" and "THEME_NAMING" not in __import__("os").environ:
                problems.append("LLM theme naming is not off by default")
            seen = {}

            def fake(system, user):
                seen["quotes"] = user.count("\n- ")
                return "Housing costs"

            named = themes.llm_name({"keywords": cost["keywords"] + ["room", "rent", "walk", "noise"]}, records, fake)
            if seen.get("quotes", 99) > themes.MAX_NAMING_QUOTES or named["quotes_sent"] > themes.MAX_NAMING_QUOTES:
                problems.append(f"the naming call received {seen.get('quotes')} quotations, more than 8")
            if any(theme["label"] == named["suggested_name"] for theme in updated["themes"]):
                problems.append("an LLM-suggested name was used before approval")
            # Approvals live in the saved profile and load again in a fresh process.
            path = mapping.save_profile(updated, Path(folder))
            code = (
                "import sys; sys.path.insert(0, %r); from pipeline import profiles; from pathlib import Path; "
                "p = profiles.load(%r, Path(%r)); print('|'.join(t['label'] for t in p['themes']))"
            ) % (str(ROOT), updated["id"], folder)
            restarted = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30).stdout.strip()
            if restarted.split("|") != labels:
                problems.append(f"after a restart the profile has themes {restarted!r}, expected {labels}")
            if not path.is_file():
                problems.append("the profile with approvals was not saved")
        finally:
            profiles.activate(profiles.load(profiles.DEFAULT_ID))
    return problems


def _approve(profile: dict, records, labels_or_count) -> dict:
    """Approve suggested themes by label (or the first n) and return the updated profile."""
    from pipeline import themes

    suggested = themes.propose(records, profile)
    if isinstance(labels_or_count, int):
        chosen = {item["id"] for item in suggested[:labels_or_count]}
    else:
        chosen = {item["id"] for item in suggested if item["label"] in labels_or_count}
    decisions = [
        {"id": item["id"], "label": item["label"], "keywords": item["keywords"],
         "status": "approved" if item["id"] in chosen else "suggested"}
        for item in suggested
    ]
    return themes.apply_decisions(profile, decisions, records)


def _profile_driven_check() -> list[str]:
    """On an uploaded survey, samples, prompts, typos, charts, refusals, the checker and the
    Evaluation tab all follow its profile, not the advantage survey."""
    import tempfile

    from pipeline import planner, profiles
    from pipeline.chat import reply, system_prompt
    from pipeline.evaluate import scenarios
    from tests import synthetic

    problems = []
    if len(scenarios()) != 6:
        problems.append(f"the UDS profile has {len(scenarios())} evaluation questions, expected 6")
    with tempfile.TemporaryDirectory() as folder:
        try:
            profile, records, _ = _synthetic_survey("housing", "open", Path(folder))
            profile = _approve(profile, records, ["Maintenance", "Rent", "Roommate"])
            profiles.activate(profile)
            shown = " ".join(q for group in profile["sample_questions"] for q in group["questions"]) + " " + profile["placeholder"]
            if "housing" not in shown.lower() or "advantage" in shown.lower():
                problems.append(f"Housing samples and placeholder read {shown!r}")
            for name, prompt in (("writer", system_prompt()), ("planner", planner._system())):
                if synthetic.HOUSING_QUESTION not in prompt:
                    problems.append(f"the {name} prompt does not contain the housing question")
                if re.search(r"(?i)\badvantage|northeastern", prompt):
                    problems.append(f"the {name} prompt still mentions the advantage survey")
            typo = answer(records, "What do people say about maintenence?")
            if "maintenance" not in typo["headline"].lower() or "maintenence" in typo["headline"].lower():
                problems.append(f"'maintenence' was not read as maintenance: {typo['headline']!r}")
            college = answer(records, "What do Colege of Arts students say?")
            if college.get("scope", "").split(" ·")[0] != "College of Arts" or not college.get("read_as"):
                problems.append(f"'Colege of Arts' read as {college.get('scope')!r}, {college.get('read_as')}")
            out = reply(records, "Compare by year", {})
            dash = out.get("dashboard") or {}
            if dash.get("kind") != "line" or [row["label"] for row in dash.get("rows") or []] != ["2022", "2023", "2024", "2025"]:
                problems.append(f"Compare by year gave {dash.get('kind')} over {[r['label'] for r in dash.get('rows') or []]}")
            salary = reply(records, "What is the average salary?", {})
            if "doesn't include salary" not in salary["text"]:
                problems.append(f"average salary did not refuse: {salary['text'][:80]!r}")
            for question in ("What are the main themes?", "Compare by college", "What do people say about rent?",
                             "How do College of Arts and College of Science differ?", "Compare by year",
                             "What is the average salary?"):
                result = reply(records, question, {})
                problems += [f"Housing {question!r}: {item}" for item in _hard_failures(result["accuracy"])]
                text = " ".join([result["text"], json_dumps(result.get("dashboard"))])
                if re.search(r"(?i)\badvantage|\bstudents\b", text):
                    problems.append(f"Housing {question!r} answer uses the advantage survey's words")
            if scenarios():
                problems.append("the six UDS evaluation questions run on the Housing profile")
        finally:
            profiles.activate(profiles.load(profiles.DEFAULT_ID))
    if len(scenarios()) != 6:
        problems.append("the UDS evaluation questions did not come back after switching back")
    return problems


def json_dumps(value) -> str:
    import json as _json

    return _json.dumps(value, default=str)


def _survey_end_to_end() -> list[str]:
    """Dataset B from upload to answers: map, set yes/no, approve 2 themes, then a stance,
    a theme, a breakdown by school, and a refusal question; every check passes."""
    import tempfile

    from pipeline import mapping, profiles
    from pipeline.chat import reply

    problems = []
    with tempfile.TemporaryDirectory() as folder:
        try:
            profile, records, _ = _synthetic_survey("advising", "yes_no_explain", Path(folder))
            if profile["question_type"] != "yes_no_explain" or profile["group_names"].get("college") != "School":
                problems.append(f"Advising profile mapped {profile['group_names']}")
            profile = _approve(profile, records, 2)
            if len(profile["themes"]) != 2:
                problems.append(f"{len(profile['themes'])} themes approved, expected 2")
            mapping.save_profile(profile, Path(folder))
            profiles.activate(profile)
            expectations = (
                ("How many say yes, and how many say no?", "donut"),
                ("What are the main themes?", "bars"),
                ("Compare by school", "groupbars"),
                ("How do women and men differ?", None),
            )
            for question, chart in expectations:
                out = reply(records, question, {})
                kind = (out.get("dashboard") or {}).get("kind")
                if kind != chart:
                    problems.append(f"{question!r} chart is {kind}, expected {chart}")
                problems += [f"{question!r}: {item}" for item in _hard_failures(out["accuracy"])]
                if chart is None and not out["text"].startswith("This survey doesn't include gender data"):
                    problems.append(f"{question!r} did not refuse: {out['text'][:80]!r}")
                if chart == "bars":
                    labels = {row["label"] for row in out["dashboard"]["rows"]}
                    if not labels <= {theme["label"] for theme in profile["themes"]}:
                        problems.append(f"theme answer shows unapproved themes {labels}")
        finally:
            profiles.activate(profiles.load(profiles.DEFAULT_ID))
    return problems


_EXCLUDED_QUESTIONS = (
    ("How do women and men differ?", "gender"),
    ("What do female students say?", "gender"),
    ("Compare by gender", "gender"),
    ("Do answers differ by sex?", "gender"),
    ("What do male graduates say about co-op?", "gender"),
    ("Compare by race", "race"),
    ("How does ethnicity change the answers?", "ethnicity"),
)


def _excluded_fields_check(records) -> list[str]:
    """Questions about gender, race, or ethnicity (or a column marked Not loaded) refuse with the
    precise reason, on the UDS profile and on an upload with Gender and Ethnicity excluded."""
    import tempfile

    from pipeline import profiles
    from pipeline.chat import reply

    problems = []

    def ask(label, rows, question, field):
        out = reply(rows, question, {})
        expected = f"This survey doesn't include {field} data, so I can't compare by {field}."
        if out["text"] != expected:
            problems.append(f"{label} {question!r}: {out['text'][:90]!r}")
        if out.get("dashboard") or out.get("quotes"):
            problems.append(f"{label} {question!r} still shows counts or quotations")
        problems.extend(f"{label} {question!r}: {item}" for item in _hard_failures(out["accuracy"]))

    for question, field in _EXCLUDED_QUESTIONS:
        ask("UDS", records, question, field)
    if answer(records, "What do students say about the mentors at their co-op?").get("mode") == "unsupported":
        problems.append("an ordinary question was refused as an excluded field")
    with tempfile.TemporaryDirectory() as folder:
        try:
            profile, housing, _ = _synthetic_survey("housing", "open", Path(folder))
            profiles.activate(profile)
            for question, field in _EXCLUDED_QUESTIONS[:3] + (("Compare by ethnicity", "ethnicity"),):
                ask("Housing", housing, question, field)
            # A Not loaded column with another name is refused by its own name.
            profiles.activate({**profile, "sensitive_columns": ["Gender", "Ethnicity", "Pronouns"]})
            ask("Housing", housing, "Compare by pronouns", "pronouns")
        finally:
            profiles.activate(profiles.load(profiles.DEFAULT_ID))
    return problems


def _upload_cleanup_check() -> list[str]:
    """Cancel deletes the upload right away; at start, uploads older than a day that no
    saved survey uses are deleted, and the rest are kept."""
    import os
    import tempfile
    import time

    from pipeline import uploads
    from tests import synthetic

    problems = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        data = synthetic.to_csv(synthetic.housing_rows(), synthetic.HOUSING_COLUMNS)
        cancelled = uploads.save("housing.csv", data, root)["id"]
        if not uploads.delete(cancelled, root) or (root / cancelled).exists():
            problems.append("a cancelled upload's folder was not deleted")
        old = uploads.save("advising.csv", synthetic.to_csv(synthetic.advising_rows(), synthetic.ADVISING_COLUMNS), root)["id"]
        kept_old = uploads.save("dining.csv", synthetic.to_csv(synthetic.dining_rows(), synthetic.DINING_COLUMNS), root)["id"]
        fresh = uploads.save("housing.csv", data, root)["id"]
        stale = time.time() - 25 * 3600
        for upload_id in (old, kept_old):
            for child in (root / upload_id).iterdir():
                os.utime(child, (stale, stale))
        removed = uploads.prune({kept_old}, folder=root)
        if removed != [old] or (root / old).exists():
            problems.append(f"prune removed {removed}, expected only the old unused upload")
        if not (root / kept_old).exists() or not (root / fresh).exists():
            problems.append("prune removed an upload a saved survey uses, or one under a day old")
    import app as app_module

    if "uploads.prune(survey_uploads())" not in Path(app_module.__file__).read_text(encoding="utf-8"):
        problems.append("the app does not prune old uploads at start")
    return problems


def _profiles_check(records) -> list[str]:
    """The UDS profile loads by default, a broken profile gives a plain error, and
    switching profiles and back leaves the UDS answers as they were."""
    import json as _json
    import subprocess
    import tempfile

    from pipeline import answer as answer_module
    from pipeline import profiles

    problems = []
    fresh = subprocess.run(
        [sys.executable, "-c", "import sys; sys.path.insert(0, '.'); from pipeline import profiles, answer; "
         "print(profiles.active()['id'], len(answer.THEMES), answer.YEAR_FIRST, answer.YEAR_LAST)"],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    if fresh.stdout.strip() != "uds_advantage 9 2016 2026":
        problems.append(f"a fresh start loads {fresh.stdout.strip() or fresh.stderr.strip()[-200:]!r}, expected the UDS profile")
    base = profiles.load(profiles.DEFAULT_ID)
    with tempfile.TemporaryDirectory() as folder:
        broken = {key: value for key, value in base.items() if key != "survey_question"}
        path = Path(folder) / "broken.json"
        path.write_text(_json.dumps(broken))
        try:
            profiles.load_file(path)
            problems.append("a profile with no survey_question loaded")
        except profiles.ProfileError as exc:
            if "survey_question" not in str(exc) or "missing" not in str(exc):
                problems.append(f"the missing-field error is not plain: {exc}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"a missing field crashed with {type(exc).__name__}: {exc}")
        path.write_text("{not json")
        try:
            profiles.load_file(path)
            problems.append("a profile that is not JSON loaded")
        except profiles.ProfileError:
            pass
        except Exception as exc:  # noqa: BLE001
            problems.append(f"bad JSON crashed with {type(exc).__name__}")
        wrong = {**base, "question_type": "essay"}
        path.write_text(_json.dumps(wrong))
        try:
            profiles.load_file(path)
            problems.append("a profile with an unknown question_type loaded")
        except profiles.ProfileError:
            pass
    question = "How do CPS and CAMD students differ?"
    before = answer_module.answer(records, question)["headline"]
    other = {**base, "id": "other", "years": {"first": 2022, "last": 2025}, "colleges": [], "themes": []}
    try:
        profiles.activate(other)
        if answer_module.YEAR_FIRST != 2022 or answer_module.COLLEGES:
            problems.append("activating another profile did not rebuild the tables")
    finally:
        profiles.activate(base)
    if answer_module.answer(records, question)["headline"] != before:
        problems.append("switching back to the UDS profile changed its answers")
    return problems


def _topic_stop_list() -> list[str]:
    from pipeline.profile import topic_stop_words

    from pipeline import profiles

    problems = []
    defaults = topic_stop_words()
    for word in ("give", "gives", "say", "share", "percent", "students", "the"):
        if word not in defaults:
            problems.append(f"{word!r} is not in the default topic stop list")
    uds = topic_stop_words(profiles.load(profiles.DEFAULT_ID))
    for word in ("northeastern", "neu", "peers", "advantage"):
        if word not in uds:
            problems.append(f"{word!r} is not in the UDS profile's stop list")
    if "salary" in defaults:
        problems.append("salary is in the topic stop list")
    if "tuition" not in topic_stop_words({"topic_stop_words": ["Tuition"]}):
        problems.append("a profile cannot extend the topic stop list")
    return problems


# Fixed questions and the quote ids BM25 retrieval should return, in order.
RETRIEVAL_CASES = [
    ("Why do students say co-op is an advantage?", [10279, 19365, 2953]),
    ("What do students say about cost and debt?", [13188, 4594, 15792]),
    ("What do Khoury students say about networking?", [13588, 7793, 2134]),
    ("Do students mention salary?", [7126, 22393, 21800]),
    ("give me yes and no count as per colleges", [5358, 667, 6031]),
]


def _quote_retrieval(records) -> list[str]:
    """Quotes come back as the expected ids, are explanations from the slice they were
    picked for, are shown word for word, and no two are near-copies."""
    from pipeline import answer as answer_module
    from pipeline import retrieve
    from pipeline.hard_filter import FUNCTION

    problems = []
    original = answer_module._quotes
    seen: list[tuple[list, list]] = []

    def spy(slice_records, *args, **kwargs):
        picked = original(slice_records, *args, **kwargs)
        seen.append((slice_records, picked))
        return picked

    answer_module._quotes = spy
    try:
        for question, expected in RETRIEVAL_CASES:
            seen.clear()
            result = answer_module.answer(records, question)
            shown = [quote for piece in result["slices"] for quote in piece.get("quotes") or []]
            ids = [quote["id"] for quote in shown]
            if ids != expected:
                problems.append(f"{question!r} quotes {ids}, expected {expected}")
            for slice_records, picked in seen:
                inside = {record.id for record in slice_records}
                shapes = []
                for record in picked:
                    if record.id not in inside:
                        problems.append(f"{question!r} quote {record.id} is outside its slice")
                    if record.bucket != "pass":
                        problems.append(f"{question!r} quote {record.id} is {record.bucket}, not an explanation")
                    shape = set(retrieve.tokens(record.normalized, FUNCTION))
                    if any(retrieve.near_copy(shape, other) for other in shapes):
                        problems.append(f"{question!r} quote {record.id} is a near-copy of another quote")
                    shapes.append(shape)
            by_id = {record.id: record for record in records}
            for quote in shown:
                full, text = by_id[quote["id"]].text, quote["text"]
                if text != full and not (text.endswith("…") and full.startswith(text[:-1])):
                    problems.append(f"{question!r} quote {quote['id']} is not word for word")
    finally:
        answer_module._quotes = original
    if not retrieve.near_copy(set("a b c d e".split()), set("a b c d f".split())):
        problems.append("two comments sharing 4 of 6 words are not treated as near-copies")
    return problems


def _history_edit() -> list[str]:
    """Editing the last question replaces its turn: same message count, other chats untouched,
    a missing chat or a chat with no turn is rejected, and the title follows the rules."""
    import copy
    import json as _json
    import tempfile

    from pipeline.history import ChatLog, _title

    problems = []
    answer_a = {"text": "First answer.", "source": "filter"}
    answer_b = {"text": "Second answer.", "source": "filter"}
    with tempfile.TemporaryDirectory() as folder:
        log = ChatLog(Path(folder) / "chats.json")
        two = log.append_turn(None, "What is the main reason?", answer_a, "m")
        log.append_turn(two["id"], "How many say yes?", answer_a, "m")
        other = log.append_turn(None, "What do CPS students say?", answer_a, "m")
        named = log.append_turn(None, "Where is no real advantage?", answer_a, "m")
        log.set_title(named["id"], "No real advantage comments")
        before = {chat["id"]: copy.deepcopy(chat) for chat in _json.loads(log.path.read_text())["chats"]}

        edited = log.replace_last(two["id"], "How many say no?", answer_b, "m")
        messages = edited["messages"]
        if len(messages) != len(before[two["id"]]["messages"]):
            problems.append(f"message count changed from {len(before[two['id']]['messages'])} to {len(messages)}")
        if [m["content"] for m in messages] != ["What is the main reason?", "First answer.", "How many say no?", "Second answer."]:
            problems.append(f"messages after the edit are {[m['content'] for m in messages]}")
        if edited["title"] != before[two["id"]]["title"]:
            problems.append("a chat whose title is its first question lost that title when its later question was edited")
        after = {chat["id"]: chat for chat in _json.loads(log.path.read_text())["chats"]}
        for chat_id in (other["id"], named["id"]):
            if after.get(chat_id) != before[chat_id]:
                problems.append(f"chat {chat_id} changed when another chat was edited")

        single = log.replace_last(other["id"], "What do CAMD students say?", answer_b, "m")
        if single["title"] != _title("What do CAMD students say?") or len(single["messages"]) != 2:
            problems.append(f"a title that was just the old question became {single['title']!r}")
        kept = log.replace_last(named["id"], "Where do students see no difference?", answer_b, "m")
        if kept["title"] != "No real advantage comments":
            problems.append(f"a model-written title was replaced with {kept['title']!r}")
        if log.set_title(other["id"], "Title for the old question", "What do CPS students say?") is not None:
            problems.append("a title written for an edited-away question was saved")

        for chat_id, error, label in (("nope", LookupError, "a chat that doesn't exist"),):
            try:
                log.replace_last(chat_id, "Anything?", answer_b, "m")
                problems.append(f"editing {label} was accepted")
            except error:
                pass
        if log.last_turn("nope") != "missing":
            problems.append("last_turn does not report a missing chat")
        empty = _json.loads(log.path.read_text())
        empty["chats"].append({"id": "empty", "title": "New chat", "messages": [], "updated": ""})
        log.path.write_text(_json.dumps(empty))
        try:
            log.replace_last("empty", "Anything?", answer_b, "m")
            problems.append("editing a chat with no question was accepted")
        except ValueError:
            pass
        if len(_json.loads(log.path.read_text())["chats"]) != 4:
            problems.append("a rejected edit changed the number of chats")
    return problems


def _connections():
    """Saved connections migrate, switch, guard the last one, and never expose a key."""
    import json as _json
    import tempfile
    from app import Connections, _public_connection, is_local_endpoint

    problems = []

    # Location is read from the endpoint, and the key is never returned in full.
    pub = _public_connection(
        {"id": "x", "name": "Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
         "model": "gemini-2.0-flash", "api_key": "AIzaSECRETKEY123"},
        True,
    )
    if pub["location"] != "remote":
        problems.append("a googleapis endpoint should be remote, got " + repr(pub["location"]))
    if pub["hint"] != "Y123":
        problems.append("the hint should be the last four characters, got " + repr(pub["hint"]))
    if "api_key" in pub or "AIzaSECRETKEY123" in _json.dumps(pub):
        problems.append("the key leaked through _public_connection")
    local = _public_connection(
        {"id": "y", "name": "Ollama", "base_url": "http://localhost:11434/v1", "model": "gemma3:4b", "api_key": ""},
        False,
    )
    if local["location"] != "local":
        problems.append("a localhost endpoint should be local, got " + repr(local["location"]))
    if not is_local_endpoint("http://127.0.0.1:1234/v1") or is_local_endpoint("https://api.openai.com/v1"):
        problems.append("is_local_endpoint misread an endpoint")

    with tempfile.TemporaryDirectory() as tmp:
        store = Connections(Path(tmp) / "connections.json")

        # A fresh store seeds exactly one connection and marks it active.
        first = store.public()
        if len(first["connections"]) != 1:
            problems.append("a new store should seed one connection, got " + str(len(first["connections"])))
        if first["active"] != first["connections"][0]["id"]:
            problems.append("the seeded connection should be active")

        # Adding makes the new connection active; the stored file never holds a key in plain view of the API.
        after_add = store.add("Gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.0-flash", "AIzaSECRETKEY123")
        added = next((c for c in after_add["connections"] if c["name"] == "Gemini"), None)
        if added is None or not added["in_use"]:
            problems.append("a newly added connection should be active")
        if not added or not added["has_key"] or added["hint"] != "Y123":
            problems.append("the added connection should report a saved key by its last four characters")
        if "AIzaSECRETKEY123" in _json.dumps(store.public()):
            problems.append("the key leaked through Connections.public")

        # Switching back changes which connection is in use.
        seed_id = first["connections"][0]["id"]
        switched = store.activate(seed_id)
        if switched["active"] != seed_id:
            problems.append("activate did not switch the active connection")

        # Editing an endpoint to localhost flips the location to local.
        edited = store.edit(seed_id, base_url="http://localhost:11434/v1", model="gemma3:4b")
        seed = next(c for c in edited["connections"] if c["id"] == seed_id)
        if seed["location"] != "local":
            problems.append("editing to a localhost endpoint should make it local")

        # Deleting down to one is refused.
        store.delete(added["id"]) if added else None
        try:
            store.delete(seed_id)
            problems.append("deleting the last connection should be refused")
        except ValueError:
            pass

    return problems


def _failure_reasons():
    """Each kind of failure maps to a plain cause, and the key never leaks."""
    import urllib.error
    from pipeline.chat import failure_reason

    remote = {"base_url": "https://api.openai.com/v1", "api_key": "sk-secret-value-1234"}
    local = {"base_url": "http://localhost:11434/v1", "api_key": ""}
    gemini = {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "api_key": "AIzaSECRETKEY"}
    checks = [
        (RuntimeError("HTTP 429: too many"), remote, "429"),
        (RuntimeError("HTTP 401: bad key"), gemini, "refused"),
        (RuntimeError("HTTP 404: no such model"), remote, "not found"),
        (RuntimeError("HTTP 400: model gemma9 missing"), remote, "model name"),
        (TimeoutError(), local, "loading"),
        (urllib.error.URLError("Connection refused"), local, "local model is running"),
        (urllib.error.URLError("Connection refused"), remote, "could not be reached"),
    ]
    problems = []
    for exc, settings, expected in checks:
        reason = failure_reason(exc, settings)
        if expected not in reason:
            problems.append(repr(exc) + " gave " + repr(reason) + ", expected to mention " + repr(expected))
        for secret in ("sk-secret-value-1234", "AIzaSECRETKEY"):
            if secret in reason:
                problems.append("the key leaked into the failure reason for " + repr(exc))
    return problems


def _provider_requests():
    """Each provider gets the right request body and timeout; only Dash gets think:false."""
    import io
    import json as _json
    import urllib.request
    import pipeline.chat as chat

    captured = {}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout=0):
        captured["body"] = _json.loads(request.data.decode("utf-8"))
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        return _Resp(b'{"choices":[{"message":{"content":"ok."}}]}')

    problems = []
    original = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        cases = {
            "dash": "https://api-llm.dashlab.studio/v1",
            "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "ollama": "http://localhost:11434/v1",
            "openai": "https://api.openai.com/v1",
        }
        for name, base in cases.items():
            captured.clear()
            chat._post("sys", "user", {"base_url": base, "api_key": "k", "model": "m"}, max_tokens=300, timeout=180)
            body = captured["body"]
            if "//chat/completions" in captured["url"]:
                problems.append(name + ": double slash in " + captured["url"])
            if name == "dash" and body.get("think") is not False:
                problems.append("dash: think:false not sent")
            if name != "dash" and "think" in body:
                problems.append(name + ": think was sent to a non-Dash endpoint")
            if name == "gemini":
                if body.get("reasoning_effort") != "low":
                    problems.append("gemini: reasoning_effort low not sent")
                if body.get("max_tokens", 0) <= 300:
                    problems.append("gemini: max_tokens was not raised for thinking")
            elif "reasoning_effort" in body:
                problems.append(name + ": reasoning_effort sent to a non-Gemini endpoint")
            if name == "ollama" and captured["timeout"] < 300:
                problems.append("ollama: first-call timeout " + str(captured["timeout"]) + " is too short")
            if name == "openai" and captured["timeout"] != 180:
                problems.append("openai: timeout was changed")
        captured.clear()
        chat._post("s", "u", {"base_url": "https://api.openai.com/v1/", "api_key": "k", "model": "m"}, max_tokens=10, timeout=5)
        if "//chat/completions" in captured["url"]:
            problems.append("trailing slash made a double slash")
    finally:
        urllib.request.urlopen = original
    return problems


def _case_values(result: dict) -> dict:
    """Figures from the packet that a pasted summary may quote."""
    from pipeline.chat import _yes_pct

    pieces = result.get("slices") or [{}]
    piece = pieces[0]
    themes = piece.get("themes") or []

    def coop(index: int) -> int:
        if index >= len(pieces):
            return 0
        return next((theme["share"] for theme in pieces[index].get("themes") or [] if theme["id"] == "coop"), 0)

    return {
        "comments": piece.get("n", 0),
        "pass": (piece.get("buckets") or {}).get("pass", 0),
        "lead_share": themes[0].get("share", 0) if themes else 0,
        "mentions": sum(item["matched"] for item in (result.get("mentions") or {}).get("groups") or []),
        "coop_a": coop(0),
        "coop_b": coop(1),
        "yes_a": _yes_pct(pieces[0]) if pieces[0] else 0,
        "yes_b": _yes_pct(pieces[1]) if len(pieces) > 1 else 0,
        "quote_id": next((quote["id"] for item in pieces for quote in item.get("quotes") or []), 0),
        "quote_words": next((quote["words"] for item in pieces for quote in item.get("quotes") or []), 0),
        **_breakdown_values(result),
    }


def _breakdown_values(result: dict) -> dict:
    rows = [row for row in (result.get("breakdown") or {}).get("rows") or [] if row.get("rank")]
    if not rows:
        return {}
    by_rank = sorted(rows, key=lambda row: row["rank"])
    by_key = sorted(rows, key=lambda row: str(row["key"]))
    return {
        "top": by_rank[0]["label"],
        "top_share": by_rank[0]["yes_share"],
        "low": by_rank[-1]["label"],
        "low_share": by_rank[-1]["yes_share"],
        "first_share": by_key[0]["yes_share"],
        "last_share": by_key[-1]["yes_share"],
    }


def _headline_language(records) -> list[str]:
    """Every no-key headline and fallback summary follows the language rules, and the fallback is 2-3 sentences."""
    from pipeline.chat import split_sentences

    problems = []
    for case in CASES + WORDING_CASES + BREAKDOWN_CASES:
        result = answer(records, case["question"])
        if result.get("error"):
            continue
        for field in ("headline", "summary"):
            text = result.get(field) or ""
            for problem in language_problems(text) + [
                item for item in check_summary(text, result) if item.startswith("number written")
            ]:
                problems.append(f"{case['question']!r} {field}: {problem}")
        summary = result.get("summary") or ""
        refusal = bool(result.get("refusal")) or result.get("support") == "insufficient" or result.get("mode") == "unsupported"
        count = len(split_sentences(summary))
        if refusal:
            if not 1 <= count <= 2:
                problems.append(f"{case['question']!r}: refusal summary has {count} sentences, expected 1 or 2")
        elif not 3 <= count <= 4:
            problems.append(f"{case['question']!r}: summary has {count} sentences, expected 3 or 4")
    return problems


def _spelled_retry(records) -> list[str]:
    """A spelled-out number is retried once with a fix-up line, then the counted headline is used."""
    import pipeline.chat as chat

    question = "How many say yes, and how many say no?"
    result = answer(records, question)
    calls: list[str] = []
    original = chat._complete
    problems = []
    try:
        replies = iter(["Nine thousand students say yes.", "Most students who answered clearly said yes."])
        chat._complete = lambda message, packet, settings, extra="": (calls.append(extra), next(replies))[1]
        outcome = chat._reply(records, question, {"api_key": "test"}, result)
        if outcome.get("source") != "model" or "Nine" in outcome.get("text", ""):
            problems.append("a spelled number was not replaced by the retry")
        if len(calls) != 2 or not calls[1]:
            problems.append("the retry did not ask for digits")
        calls.clear()
        chat._complete = lambda message, packet, settings, extra="": (calls.append(extra), "Forty students say yes.")[1]
        outcome = chat._reply(records, question, {"api_key": "test"}, result)
        if outcome.get("source") != "filter" or not (outcome.get("accuracy") or {}).get("rejected"):
            problems.append("two spelled numbers did not fall back to the counted headline")
        from pipeline.chat import tidy_summary

        expected = tidy_summary(result.get("summary") or result.get("headline") or "")
        if outcome.get("text") != expected:
            problems.append("the fallback text is not the counted summary")
    finally:
        chat._complete = original
    return problems


REFUSAL = (
    "can't count",
    "cannot count",
    "can't answer",
    "cannot answer",
    "can't give",
    "cannot give",
    "doesn't include",
    "does not include",
    "don't answer",
    "do not answer",
    "does not answer",
    "not enough",
    "aren't enough",
    "insufficient",
    "cannot say",
    "can't say",
    "too few",
)

MENTION_WORDS = (
    "mention",
    "mentions",
    "mentioned",
    "bring up",
    "brought up",
    "refer",
    "talk about",
    "discuss",
    "raise",
    "cite",
    "does not count",
    "doesn't count",
    "not count",
    "not a survey",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check answer accuracy against the filtered comments.")
    parser.add_argument("--llm", action="store_true", help="Also score a live LLM summary for each question.")
    parser.add_argument("--question", help="Score one question instead of the built-in list.")
    parser.add_argument("--text", help="Score this summary against the question's packet.")
    args = parser.parse_args()

    corpus.load = load  # app.py, imported by the connection checks, reads the same copy
    records = load()
    by_id = {record.id: record for record in records}
    cases = CASES + WORDING_CASES + BREAKDOWN_CASES + CHART_CASES
    if args.question:
        cases = [{"question": args.question, "quotes": None}]

    failures = 0
    for case in cases:
        result = answer(records, case["question"])
        problems = check_packet(result, by_id, case)
        text = args.text
        source = "pasted"
        if args.llm and not text:
            text, source = live_summary(records, case["question"])
            if source == "error":
                problems.append("LLM was not scored: " + _first_line(text))
                text = None
        if text:
            problems.extend(check_summary(text, result))
        status = "pass" if not problems else "fail"
        if problems:
            failures += 1
        label = "llm" if source == "model" else ("summary" if args.text else "packet")
        print(f"{status:4}  {label:7}  {case['question']}")
        for problem in problems:
            print(f"        {problem}")
    total = len(cases)
    if not args.question:
        for case_id, problems in check_summaries(records):
            total += 1
            if problems:
                failures += 1
            print(f"{'pass' if not problems else 'fail':4}  summary  {case_id}")
            for problem in problems:
                print(f"        {problem}")
    print(f"\n{total - failures}/{total} passed")
    return 1 if failures else 0


def check_packet(result: dict, by_id: dict, case: dict) -> list[str]:
    problems = []
    expected = case.get("support")
    if expected and result.get("support") != expected:
        problems.append(f"support is {result.get('support')}, expected {expected}")
    if case.get("mode") and result.get("mode") != case["mode"]:
        problems.append(f"mode is {result.get('mode')}, expected {case['mode']}")
    if case.get("basis") and result.get("basis") != case["basis"]:
        problems.append(f"basis is {result.get('basis')}, expected {case['basis']}")
    if "chart" in case:
        from pipeline.chat import _dashboard

        chart = _dashboard(result)
        title = (chart or {}).get("title") or ""
        if case["chart"] is None and chart:
            problems.append(f"expected no chart, found {title!r}")
        elif case["chart"] and case["chart"].lower() not in title.lower():
            problems.append(f"chart title is {title!r}, expected it to include {case['chart']!r}")
    if "kind" in case:
        from pipeline.chat import _dashboard

        kind = (_dashboard(result) or {}).get("kind")
        if kind != case["kind"]:
            problems.append(f"chart kind is {kind}, expected {case['kind']}")
    if case.get("refusal"):
        headline = result.get("headline") or ""
        if not headline.startswith(case["refusal"]):
            problems.append(f"headline is {headline!r}, expected it to start with {case['refusal']!r}")
        if not result.get("refusal"):
            problems.append("the packet has no refusal sentence")
    if "read_as" in case:
        got = [(item["from"], item["to"]) for item in result.get("read_as") or []]
        if got != list(case["read_as"]):
            problems.append(f"read the question as {got}, expected {list(case['read_as'])}")
    if case.get("scope") and not str(result.get("scope") or "").startswith(case["scope"]):
        problems.append(f"scope is {result.get('scope')!r}, expected it to start with {case['scope']!r}")
    if case.get("no_mentions") and result.get("basis") == "mentions":
        problems.append(f"answered from comments that mention {(result.get('mentions') or {}).get('topic')!r}")
    if case.get("headline") and not (result.get("headline") or "").startswith(case["headline"]):
        problems.append(f"headline is {result.get('headline')!r}, expected it to start with {case['headline']!r}")
    if case.get("not_breakdown") and result.get("mode") == "breakdown":
        problems.append(f"read as a breakdown by {(result.get('breakdown') or {}).get('by')}")
    if result.get("mode") == "breakdown":
        problems.extend(_breakdown_problems(result, case))
    slices = result.get("slices") or []
    if case.get("slices") and len(slices) != case["slices"]:
        problems.append(f"{len(slices)} slices, expected {case['slices']}")
    if case.get("lead"):
        themes = (slices[0].get("themes") if slices else None) or []
        focused = [theme for theme in themes if theme.get("focus")]
        lead = (focused or themes)[0]["id"] if themes else None
        if lead != case["lead"]:
            problems.append(f"leading theme is {lead}, expected {case['lead']}")
    quotes = [quote for piece in slices for quote in piece.get("quotes") or []]
    if case.get("quotes") is True and not quotes:
        problems.append("expected quotations, found none")
    if case.get("quotes") is False and quotes:
        problems.append("expected no quotations")
    for quote in quotes:
        record = by_id.get(quote.get("id"))
        if record is None:
            problems.append(f"quote id {quote.get('id')} is not in the file")
            continue
        if record.bucket != "pass":
            problems.append(f"quote id {quote.get('id')} is {record.bucket}, not an explanation")
        shown = str(quote.get("text") or "").rstrip("…").strip()
        if shown and not record.text.startswith(shown[:80]):
            problems.append(f"quote id {quote.get('id')} does not match the comment text")
    return problems


def _breakdown_problems(result: dict, case: dict) -> list[str]:
    """Rules every breakdown keeps, plus the case's expected grouping and row counts."""
    from pipeline.answer import BREAKDOWN_MAX_ROWS, BREAKDOWN_MIN_COMMENTS

    problems = []
    breakdown = result.get("breakdown") or {}
    rows = breakdown.get("rows") or []
    by = breakdown.get("by")
    if case.get("breakdown_by") and by != case["breakdown_by"]:
        problems.append(f"breakdown is by {by}, expected {case['breakdown_by']}")
    if "rows" in case and len(rows) != case["rows"]:
        problems.append(f"{len(rows)} breakdown rows, expected {case['rows']}")
    for key in ("few", "more", "missing"):
        if key in case and breakdown.get(key) != case[key]:
            problems.append(f"breakdown {key} is {breakdown.get(key)}, expected {case[key]}")
    if case.get("caveat") and case["caveat"] not in (result.get("note") or ""):
        problems.append(f"note {result.get('note')!r} does not include {case['caveat']!r}")
    if by != "year" and len(rows) > BREAKDOWN_MAX_ROWS:
        problems.append(f"{len(rows)} rows, more than {BREAKDOWN_MAX_ROWS}")
    if by == "campus" and any(row["label"] == "Not recorded" for row in rows):
        problems.append("campus breakdown lists Not recorded as a campus")
    floor = breakdown.get("min_comments") or BREAKDOWN_MIN_COMMENTS
    metric = breakdown.get("metric") or "yes_share"
    for row in rows:
        if row["comments"] < floor:
            if row["rank"] is not None or row.get(metric) is not None or row["status"] != "not enough comments":
                problems.append(f"{row['label']} has {row['comments']} comments but is ranked")
        elif row["rank"] is None and row.get(metric) is not None:
            problems.append(f"{row['label']} has {row['comments']} comments but no rank")
    ranks = sorted(row["rank"] for row in rows if row["rank"] is not None)
    if ranks != list(range(1, len(ranks) + 1)):
        problems.append(f"ranks are {ranks}, expected 1 to {len(ranks)}")
    by_rank = sorted((row for row in rows if row["rank"] is not None), key=lambda row: row["rank"])
    if any(a[metric] < b[metric] for a, b in zip(by_rank, by_rank[1:])):
        problems.append(f"ranks do not follow the {metric.replace('_', ' ')}")
    if by == "year" and [row["key"] for row in rows] != sorted(row["key"] for row in rows):
        problems.append("years are not in order")
    return problems


def _breakdown_fallbacks(records) -> list[str]:
    """The no-key summary of each breakdown passes every check with no Brevity or Language note."""
    from pipeline.chat import _dashboard, _findings

    problems = []
    for case in BREAKDOWN_CASES:
        result = answer(records, case["question"])
        if result.get("mode") != "breakdown":
            continue
        result = {**result, "findings": _findings(result), "dashboard": _dashboard(result)}
        scored = score_output(result, result["summary"], records)
        for check in scored["checks"]:
            if not check["ok"] or check.get("warn"):
                problems.append(f"{case['question']!r}: {check['label']}: {check['detail']}")
        if "Breakdown" not in {block["agent"] for block in result["findings"]}:
            problems.append(f"{case['question']!r}: the packet has no Breakdown block")
    return problems


def _chart_values(chart: dict) -> list[str]:
    """The figures a chart draws or writes: its rows, its groups' rows, and its counts table."""
    cells = []
    rows = list(chart.get("rows") or [])
    for group in chart.get("groups") or []:
        rows += group.get("rows") or []
    for row in rows:
        cells.append(str(row.get("text") or ""))
        cells += [str(value) for value in row.get("values") or []]
        for key in ("value", "yes_share", "no_share", "comments"):
            if isinstance(row.get(key), int) and not isinstance(row.get(key), bool):
                cells.append(f"{row[key]:,}")
    for row in (chart.get("table") or {}).get("rows") or []:
        cells += [str(value) for value in row.get("values") or []]
    return cells


def _chart_numbers(records) -> list[str]:
    """Every number a chart shows is a number in the packet's counted lines, and a year with
    too few comments is a gap in the line, not a point."""
    from pipeline.chat import _dashboard, _findings

    problems = []
    for case in CHART_CASES:
        result = answer(records, case["question"])
        chart = _dashboard(result)
        if not chart:
            continue
        packet = set()
        for block in _findings(result):
            for line in block.get("lines") or []:
                packet.update(_numbers_in_text(line))
        for cell in _chart_values(chart):
            for number in _numbers_in_text(cell):
                if number not in packet:
                    problems.append(f"{case['question']!r}: chart shows {number:,}, which is not in the packet")
        if case.get("gaps"):
            gaps = [row["label"] for row in chart.get("rows") or [] if row.get("value") is None]
            if gaps != case["gaps"]:
                problems.append(f"{case['question']!r}: gaps are {gaps}, expected {case['gaps']}")
        if chart.get("kind") in {"groupbars", "line"}:
            few = [row for row in chart.get("rows") or [] if not row.get("enough")]
            if any(row.get("value") is not None or row.get("text") != "Not enough comments" for row in few):
                problems.append(f"{case['question']!r}: a group with too few comments has a value")
            if chart["kind"] == "groupbars":
                shown = [row.get("value") for row in chart["rows"] if row.get("enough")]
                if shown != sorted(shown, reverse=True):
                    problems.append(f"{case['question']!r}: bars are not sorted by yes share")
                kinds = [row.get("enough") for row in chart["rows"]]
                if kinds != sorted(kinds, reverse=True):
                    problems.append(f"{case['question']!r}: a group with too few comments is not at the bottom")
        if not (chart.get("title") or "").strip():
            problems.append(f"{case['question']!r}: chart has no title")
    return problems


def _start_screen_charts(records) -> list[str]:
    """Each sample question on the opening screen gets the chart its heading names."""
    import html as _html

    from pipeline.chat import _dashboard

    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    starters = page[page.index('id="starters"') : page.index('class="composer-wrap"')]
    problems = []
    headings = re.findall(r"<h2>(.*?)</h2>(.*?)</div>", starters, flags=re.S)
    if [name for name, _ in headings] != list(START_HEADINGS):
        problems.append(f"start screen headings are {[name for name, _ in headings]}, expected {list(START_HEADINGS)}")
    for name, body in headings:
        for question in re.findall(r"<button[^>]*>(.*?)</button>", body):
            question = _html.unescape(question)
            kind = (_dashboard(answer(records, question)) or {}).get("kind")
            if kind not in START_HEADINGS.get(name, set()):
                problems.append(f"{question!r} is under {name} but gets chart kind {kind}")
    for required in ("give me yes and no count as per colleges", "How has the yes share changed each year from 2016 to 2026?"):
        if required not in starters:
            problems.append(f"start screen is missing {required!r}")
    return problems


def _breakdown_recount(records) -> list[str]:
    """Each breakdown row matches a count made directly from the file, without the answer code."""
    from pipeline.answer import _breakdown_key

    problems = []
    for question, by in (
        ("give me yes and no count as per colleges", "college"),
        ("How has the yes share changed each year from 2016 to 2026?", "year"),
        ("What is the yes share by level?", "level"),
    ):
        result = answer(records, question)
        for row in (result.get("breakdown") or {}).get("rows") or []:
            mine = [r for r in records if r.bucket != "exclude" and _breakdown_key(r, by) == row["key"]]
            expected = {
                "comments": len(mine),
                "yes": sum(r.stance == "yes" for r in mine),
                "no": sum(r.stance == "no" for r in mine),
                "unsure": sum(r.stance == "unsure" for r in mine),
            }
            clear = sum(r.stance in {"yes", "no", "unsure", "mixed"} for r in mine)
            expected_share = round(100 * expected["yes"] / clear) if clear else None
            for key, value in expected.items():
                if row[key] != value:
                    problems.append(f"{by} {row['label']}: {key} is {row[key]}, recount gives {value}")
            if row["yes_share"] != expected_share:
                problems.append(f"{by} {row['label']}: yes share {row['yes_share']}, recount gives {expected_share}")
    return problems


# Words that put a breakdown group on the top or bottom, and words for a year trend.
_HIGH = r"\b(?:highest|most likely|top)\b"
_LOW = r"\b(?:lowest|least likely|bottom)\b"
_ROSE = r"\b(?:rose|risen|increased|grew|went up|climbed)\b"
_FELL = r"\b(?:fell|fallen|dropped|declined|decreased|went down)\b"


def _group_names(by: str, breakdown: dict) -> dict[str, str]:
    """Every name a summary could use for a group of this kind, as a pattern, mapped to its label."""
    from pipeline.answer import CAMPUSES, COLLEGES, _fold_marks, _short
    from pipeline.hard_filter import normalize

    labels = [row["label"] for row in breakdown.get("rows") or []] + list(breakdown.get("cut") or [])
    if by == "college":
        labels += [_short(name) for name, _ in COLLEGES]
    elif by == "campus":
        labels += [label.split(",")[0] for label, _ in CAMPUSES]
    names = {}
    if by == "level":
        return {
            r"\bundergrad\w*": "Undergraduates",
            r"(?<!under)\bgrad(?:uate)?s?\b(?! students)|\bgraduate students\b": "Graduates",
            r"\blaw\b": "Law",
        }
    if by == "year":
        return {r"\b(20\d{2})\b": ""}
    for label in labels:
        folded = normalize(_fold_marks(label))
        if not folded:
            continue
        guard = r"(?<!computer )(?<!health )(?<!social )" if folded == "science" else ""
        names[guard + rf"\b{re.escape(folded)}\b"] = label
    return names


def _mentions_in(sentence: str, names: dict[str, str]) -> list[tuple[int, str]]:
    found = []
    for pattern, label in names.items():
        for match in re.finditer(pattern, sentence):
            found.append((match.start(), label or match.group(1)))
    return sorted(found)


def breakdown_summary_problems(text: str, result: dict) -> list[str]:
    """A breakdown summary names only groups in the Breakdown block, and its highest, lowest,
    rose, and fell match the counted yes figures."""
    from pipeline.answer import _fold_marks
    from pipeline.chat import split_sentences
    from pipeline.hard_filter import normalize

    breakdown = result.get("breakdown") or {}
    if result.get("mode") != "breakdown" or result.get("support") == "insufficient":
        return []
    by = breakdown.get("by")
    rows = breakdown.get("rows") or []
    known = {row["label"] for row in rows} | set(breakdown.get("cut") or [])
    ranked = [row for row in rows if row.get("rank")]
    metric = breakdown.get("metric") or "yes_share"
    shown = {"yes_share": "yes figure", "comments": "comment count", "average": "average rating"}[metric]
    unit = "%" if metric == "yes_share" else ""
    shares = {row["label"]: row[metric] for row in ranked}
    names = _group_names(by, breakdown)
    problems = []
    for sentence in split_sentences(text):
        folded = normalize(_fold_marks(sentence))
        mentions = _mentions_in(folded, names)
        for _, label in mentions:
            if label not in known:
                problems.append(f"the summary names {label}, which is not in the Breakdown block")
        for words, pick, name in ((_HIGH, max, "highest"), (_LOW, min, "lowest")):
            if not ranked:
                break
            target = pick(shares.values())
            for hit in re.finditer(words, folded):
                before = [label for at, label in mentions if at < hit.start()]
                after = [label for at, label in mentions if at > hit.start()]
                said = before[-1] if before else (after[0] if after else None)
                if said is None or said not in known:
                    continue
                if shares.get(said) != target:
                    actual = ", ".join(label for label, share in shares.items() if share == target)
                    problems.append(f"the summary says {said} is the {name}, but the {name} {shown} is {actual} ({target}{unit})")
        if by == "year" and metric == "yes_share":
            for value, year in re.findall(r"(\d+)%\s+in\s+(20\d{2})", sentence):
                if year in shares and shares[year] != int(value):
                    problems.append(f"the summary gives {value}% for {year}, but the Breakdown block has {shares[year]}%")
    if by == "year" and len(ranked) >= 2:
        ordered = sorted(ranked, key=lambda row: row["key"])
        first, last = ordered[0][metric], ordered[-1][metric]
        lowered = text.lower()
        if re.search(_ROSE, lowered) and last <= first:
            problems.append(f"the summary says the {shown} rose, but it went from {first}{unit} to {last}{unit}")
        if re.search(_FELL, lowered) and last >= first:
            problems.append(f"the summary says the {shown} fell, but it went from {first}{unit} to {last}{unit}")
    return problems


def score_output(result: dict, text: str, records) -> dict:
    """Checks for the chat panel. Numbers, quotations, and the refusal line."""
    by_id = {record.id: record for record in records}
    quotes = [quote for piece in result.get("slices") or [] for quote in piece.get("quotes") or []]
    quote_problems = check_packet(result, by_id, {"quotes": None})
    quote_problems = [item for item in quote_problems if item.startswith("quote")] + quote_slice_problems(result)
    if quotes and not quote_problems:
        quotations = {"ok": True, "label": "Quotations", "detail": "Each quotation is an explanation from this slice, shown word for word."}
    elif quote_problems:
        quotations = {"ok": False, "label": "Quotations", "detail": quote_problems[0][:1].upper() + quote_problems[0][1:] + "."}
    else:
        quotations = {"ok": True, "label": "Quotations", "detail": "No quotation is shown for this answer."}

    number_problems = [
        item for item in check_summary(text, result) if item.startswith("number")
    ]
    if number_problems:
        numbers = {"ok": False, "label": "Numbers", "detail": number_problems[0][:1].upper() + number_problems[0][1:] + "."}
    else:
        numbers = {"ok": True, "label": "Numbers", "detail": "Every number in the summary is a counted figure in the packet, as a count or a percent."}

    slice_problems = [
        item for item in check_summary(text, result) if not item.startswith("number") and "quotation" not in item
    ]
    if slice_problems:
        fit = {"ok": False, "label": "Slice", "detail": slice_problems[0][:1].upper() + slice_problems[0][1:] + "."}
    elif result.get("showing_quotes"):
        fit = {"ok": True, "label": "Slice", "detail": "The quotations are explanations from the previous answer's slice."}
    elif result.get("support") == "insufficient":
        fit = {"ok": True, "label": "Slice", "detail": "The summary says these comments do not answer."}
    else:
        fit = {"ok": True, "label": "Slice", "detail": "The summary does not refuse a slice that has enough comments."}

    named = name_problems(text, result)
    if named:
        names = {"ok": False, "label": "Names", "detail": named[0][:1].upper() + named[0][1:] + "."}
    else:
        names = {"ok": True, "label": "Names", "detail": "Every group, year, and reason the summary names is in the packet."}
    claimed = breakdown_summary_problems(text, result) + claim_problems(text, result)
    if claimed:
        claims = {"ok": False, "label": "Claims", "detail": claimed[0][:1].upper() + claimed[0][1:] + "."}
    else:
        claims = {"ok": True, "label": "Claims", "detail": "Most, leading, highest, lowest, and higher or lower match the counts."}

    checks = [numbers, names, claims, quotations, fit]
    ok = all(item["ok"] for item in checks)
    notes = brevity_problems(text, result)
    if notes:
        detail = notes[0][:1].upper() + notes[0][1:] + "."
        checks.append({"ok": True, "warn": True, "label": "Brevity", "detail": detail})
    else:
        checks.append({"ok": True, "label": "Brevity", "detail": "The summary is short and does not repeat the side panel or chart."})
    words = language_problems(text)
    if words:
        detail = words[0][:1].upper() + words[0][1:] + "."
        checks.append({"ok": True, "warn": True, "label": "Language", "detail": detail})
    else:
        checks.append({"ok": True, "label": "Language", "detail": "The summary uses plain words, with no statistics jargon or opinion words."})
    return {"ok": ok, "checks": checks}


# Words a university reader should not have to decode, and words that turn a
# count into an opinion. A hit is a note, never a failure.
JARGON = [
    r"percentage points?", r"points?", r"shares?", r"slices?", r"stances?", r"support", r"explanations?",
    r"short labels?", r"respondents?", r"distributions?",
]
OPINION = [
    r"surprising(?:ly)?", r"notabl[ey]", r"interesting(?:ly)?", r"remarkabl[ey]", r"(?:it is )?worth noting",
    r"striking(?:ly)?", r"unfortunately",
]


def language_problems(text: str) -> list[str]:
    lowered = (text or "").lower()
    # "share of students saying yes" is the plain breakdown phrase, not statistics wording.
    lowered = re.sub(r"\bshare of students saying (?:yes|no)\b", "students saying yes", lowered)
    problems = []
    jargon = sorted({m.group(0) for pattern in JARGON for m in re.finditer(rf"\b{pattern}\b", lowered)})
    if re.search(r"\bn\s*=", lowered):
        jargon.append("n=")
    if jargon:
        problems.append("the summary uses statistics words (" + ", ".join(jargon[:4]) + ")")
    opinion = sorted({m.group(0) for pattern in OPINION for m in re.finditer(rf"\b{pattern}\b", lowered)})
    if opinion:
        problems.append("the summary uses opinion words (" + ", ".join(opinion[:4]) + ")")
    if "!" in (text or ""):
        problems.append("the summary uses an exclamation mark")
    return problems


# Number words above ten. A summary that spells one out cannot be checked.
_NUMBER_WORDS = re.compile(
    r"\b(?:eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fourty|fifty|sixty|seventy|eighty|ninety|"
    r"hundreds?|thousands?|millions?|billions?|dozens?)\b",
    re.IGNORECASE,
)


def spelled_numbers(text: str) -> list[str]:
    """Spelled-out numbers above ten, such as "forty-nine" or "nine thousand"."""
    return [match.group(0) for match in _NUMBER_WORDS.finditer(text or "")]


# A summary longer than this, or one that restates more than one figure the
# reader already sees, gets a Brevity note. It never fails the answer.
BREVITY_SENTENCES = 4
BREVITY_MIN_SENTENCES = 3
REFUSAL_MAX_SENTENCES = 2
BREVITY_SHOWN_FIGURES = 1


def brevity_problems(text: str, result: dict) -> list[str]:
    """Notes for a long or repetitive summary. Figures count only if the side panel or chart shows them."""
    from pipeline.chat import _same_point, split_sentences
    from pipeline.hard_filter import normalize

    problems = []
    sentences = split_sentences(text or "")
    refusal = bool(result.get("refusal")) or result.get("support") == "insufficient" or result.get("mode") == "unsupported"
    if refusal:
        if len(sentences) > REFUSAL_MAX_SENTENCES:
            problems.append(f"the refusal has {len(sentences)} sentences, more than {REFUSAL_MAX_SENTENCES}")
    elif len(sentences) > BREVITY_SENTENCES:
        problems.append(f"the summary has {len(sentences)} sentences, more than {BREVITY_SENTENCES}")
    elif len(sentences) < BREVITY_MIN_SENTENCES:
        problems.append(f"the summary has {len(sentences)} sentence{'s' if len(sentences) != 1 else ''}; it should be 3 or 4")
    seen: list[set[str]] = []
    for sentence in sentences:
        words = set(normalize(sentence).split())
        if words and any(_same_point(words, earlier) for earlier in seen):
            problems.append("the summary repeats a sentence")
            break
        seen.append(words)
    shown = displayed_numbers(result)
    repeated = sorted({number for number in _numbers_in_text(text or "") if number in shown})
    # A comparison may give both values of the one gap it is about.
    paired = len(result.get("slices") or []) == 2 or result.get("mode") == "breakdown"
    allowed = BREVITY_SHOWN_FIGURES * (2 if paired else 1)
    if len(repeated) > allowed:
        listed = ", ".join(f"{number:,}" for number in repeated[:4])
        problems.append(f"the summary restates {len(repeated)} figures already in the side panel or chart ({listed})")
    return problems


def displayed_numbers(result: dict) -> set[int]:
    """Numbers the reader sees beside the summary: the side panel rows and the chart or table."""
    shown: set[int] = set()
    for block in result.get("findings") or []:
        agent = block.get("agent")
        lines = block.get("lines") or []
        if agent == "Scope":
            for line in lines:
                match = re.match(r"([\d,]+) comments in this slice", line) or re.match(r"([\d,]+) explanations", line)
                if match:
                    shown.add(int(match.group(1).replace(",", "")))
        elif agent == "Stance":
            for line in lines:
                clear = re.search(r"clear \(([\d,]+) comments\)", line)
                yes = re.search(r"(\d+)% say yes", line)
                no = re.search(r"([\d,]+) say no", line)
                if yes:
                    shown.add(int(yes.group(1)))
                if clear and no:
                    total = int(clear.group(1).replace(",", ""))
                    if total:
                        shown.add(round(100 * int(no.group(1).replace(",", "")) / total))
        elif agent == "Reasons":
            for line in lines[:3]:
                share = re.search(r"\((\d+)% of explanations\)", line)
                if share:
                    shown.add(int(share.group(1)))
    chart = result.get("dashboard") or {}
    for row in chart.get("rows") or []:
        for cell in [row.get("text") or ""] + list(row.get("values") or []):
            shown.update(_numbers_in_text(str(cell)))
        if isinstance(row.get("value"), int) and not isinstance(row.get("value"), bool):
            shown.add(row["value"])
    return shown


def check_summary(text: str, result: dict) -> list[str]:
    from pipeline.chat import split_sentences

    problems = []
    lowered = text.lower()
    support = result.get("support")
    mentions = result.get("basis") == "mentions"
    first = (split_sentences(text) or [""])[0].lower()
    # A request to see the previous comments is not a new answer, so it does not
    # have to open with the earlier refusal or repeat that the figures are mentions.
    showing = bool(result.get("showing_quotes"))
    if (support == "insufficient" or result.get("refusal")) and not showing and not any(phrase in first for phrase in REFUSAL):
        problems.append("the question cannot be answered here, but the first sentence does not say so")
    words = spelled_numbers(text)
    if words:
        problems.append(f"number written in words ({', '.join(words[:3])}) cannot be checked; write it as digits")
    if support == "enough" and not mentions and any(phrase in lowered for phrase in ("don't answer", "do not answer", "does not answer")):
        problems.append("the slice has enough comments, but the summary refuses the question")
    if mentions and support != "insufficient" and not showing and not any(word in lowered for word in MENTION_WORDS):
        problems.append("the figures are comments that mention the topic, but the summary does not say so")

    problems.extend(figure_problems(text, result))

    quotes = [quote.get("text") or "" for piece in result.get("slices") or [] for quote in piece.get("quotes") or []]
    for span in re.findall(r"[\"“](.{24,}?)[\"”]", text):
        snippet = span.rstrip("…").strip()
        if not any(snippet[:80] in quote for quote in quotes):
            problems.append("a quotation is not one of the packet quotations")
    return problems


def live_summary(records, question: str) -> tuple[str | None, str]:
    from app import load_settings
    from pipeline.chat import reply

    settings = load_settings()
    if not settings.get("api_key"):
        return "The summary cannot be checked because no LLM key is set.", "error"
    outcome = reply(records, question, settings)
    text = outcome.get("text") or ""
    if outcome.get("source") != "model" or "The model call failed" in text:
        return text, "error"
    return text, "model"


def _first_line(text: str | None) -> str:
    line = (text or "no reply").strip().splitlines()
    return line[-1] if line else "no reply"


def _numbers(node) -> set[int]:
    found: set[int] = set()

    def walk(value) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, int):
            found.add(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(node)
    return found


def _numbers_in_text(text: str) -> list[int]:
    values = []
    for match in re.finditer(r"\b\d{1,3}(?:,\d{3})+\b|\b\d{2,}%|\b\d{2,}\b", text):
        raw = match.group().replace(",", "").rstrip("%")
        values.append(int(raw))
    return values


# ---- Grounding checks (step 4b) -------------------------------------------
# The summary may only use figures, names, and claims the packet supports.

_FIGURE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(\s*%|\s*percent\b)?")
_COUNT_NOUNS = r"\s+(?:comments?|students?|explanations?|people|respondents?|graduates?|groups?|reasons?)\b"
# Theme cues a summary may use for a reason. Generic phrases ("the same as",
# "international", "location") are left out: they are ordinary prose.
_REASON_CUES = {
    "coop": r"\bco ?ops?\b|\bintern(?:s|ships?)?\b",
    "experience": r"\bwork experience\b|\breal world\b|\bhands on\b|\bindustry experience\b|\bpractical experience\b",
    "network": r"\bnetwork(?:s|ing)?\b|\balumni\b",
    "reputation": r"\breputation\b|\bprestig\w*\b|\bname recognition\b|\bbrand\b",
    "career": r"\bresumes?\b|\brecruit\w*\b|\bcareer services\b|\bhiring\b",
    "parity": r"\bno real (?:advantage|difference)\b|\bno advantage\b|\bno difference\b",
    "cost": r"\bcost\b|\btuition\b|\bexpensive\b|\bdebt\b|\bstress\b|\bburnout\b",
    "faculty": r"\bfaculty\b|\bprofessors?\b|\bcourses?\b|\bcoursework\b|\bcurriculum\b",
}
def _reason_cues() -> dict[str, str]:
    """The advantage survey's hand-written cues; for another survey, its approved themes' keywords."""
    from pipeline import profiles

    profile = profiles.active()
    if profile["id"] == profiles.DEFAULT_ID:
        return _REASON_CUES
    return {theme["id"]: "|".join(theme["patterns"]) for theme in profile.get("themes") or [] if theme.get("patterns")}


_LEAD_WORDS = r"\b(?:leading|most common|most commonly|most often|most cited|most frequent|top reason|main reason|biggest reason|primary reason|chief reason)\b"
_MORE = r"\b(?:more likely|higher|more|greater)\b"
_LESS = r"\b(?:less likely|lower|fewer|less|smaller)\b"


def _packet_texts(result: dict) -> list[str]:
    """What the writer is given that carries figures: counted lines, notes, scope, and labels."""
    texts = [str(result.get(key) or "") for key in ("scope", "note", "refusal")]
    for block in result.get("findings") or []:
        texts.append(str(block.get("label") or ""))
        texts.extend(str(line) for line in block.get("lines") or [])
    for piece in result.get("slices") or []:
        texts.append(str(piece.get("label") or ""))
    chart = result.get("dashboard") or {}
    texts.append(str(chart.get("title") or ""))
    return [text for text in texts if text]


def _figures(text: str) -> list[tuple[str, int, str]]:
    """Each number as (kind, value, as written): kind is percent, year, or count."""
    found = []
    for match in _FIGURE.finditer(text):
        raw = match.group(1)
        value = int(raw.replace(",", ""))
        if match.group(2):
            kind = "percent"
        elif re.fullmatch(r"20\d\d", raw) and 2000 <= value <= 2099 and not re.match(_COUNT_NOUNS, text[match.end():]):
            kind = "year"
        else:
            kind = "count"
        found.append((kind, value, match.group(0).strip()))
    return found


def packet_figures(result: dict) -> dict[str, set[int]]:
    allowed: dict[str, set[int]] = {"percent": set(), "count": set(), "year": set()}
    for text in _packet_texts(result):
        for kind, value, _ in _figures(text):
            allowed[kind].add(value)
    return allowed


def figure_problems(text: str, result: dict) -> list[str]:
    allowed = packet_figures(result)
    problems = []
    for kind, value, written in _figures(text):
        if value in allowed[kind]:
            continue
        if kind == "count" and value in allowed["percent"]:
            problems.append(f"number {written} is a percent in the packet, not a count")
        elif kind == "percent" and value in allowed["count"]:
            problems.append(f"number {written} is a count in the packet, not a percent")
        elif kind == "year":
            problems.append(f"number {written} is a year that is not in the packet")
        else:
            problems.append(f"number {written} is not in the packet")
    return problems


def _entities(text: str) -> list[tuple[int, tuple[str, str]]]:
    """Colleges, levels, campuses, years, and reasons named in a text, with their positions."""
    from pipeline.answer import CAMPUSES, COLLEGES, _fold_marks, _short, group_alias_spots, group_bare_words
    from pipeline.hard_filter import normalize

    folded = normalize(_fold_marks(text))
    found: list[tuple[int, tuple[str, str]]] = []
    for name, aliases in COLLEGES:
        if name == "School of Law":
            continue
        short = normalize(_fold_marks(_short(name)))
        options = list(aliases) + [short, normalize(_fold_marks(name))]
        bare = group_bare_words()
        for alias in set(options):
            prepared = normalize(_fold_marks(alias))
            if not prepared:
                continue
            # "science" stays the college's short name. "business" and "cs" count
            # only when the sentence uses them as the group, so a topic does not.
            if prepared == "science":
                pattern = r"(?<!computer )(?<!health )(?<!social )\bscience\b(?! students)?"
                spots = [match.start() for match in re.finditer(pattern, folded)]
            elif prepared in bare and " " not in prepared:
                spots = group_alias_spots(prepared, folded)
            else:
                spots = [m.start() for m in re.finditer((r"\b" if " " not in prepared else "") + re.escape(prepared) + (r"\b" if " " not in prepared else ""), folded)]
            found.extend((at, ("college", name)) for at in spots)
    for label, alias in CAMPUSES:
        found.extend((m.start(), ("campus", label)) for m in re.finditer(rf"\b{re.escape(alias)}\b", folded))
    for pattern, level in (
        (r"\bundergrad\w*", "undergraduate"),
        (r"(?<!under)\bgrad(?:uate)?s?\b(?! (?:of|in) 20)|\bgraduate students\b|\bmasters?\b", "graduate"),
        (r"\blaw\b(?! (?:firms?|degree))", "law"),
    ):
        found.extend((m.start(), ("level", level)) for m in re.finditer(pattern, folded))
    found.extend((m.start(), ("year", m.group())) for m in re.finditer(r"\b20\d\d\b", folded))
    for theme_id, pattern in _reason_cues().items():
        found.extend((m.start(), ("reason", theme_id)) for m in re.finditer(pattern, folded))
    unique = {}
    for at, entity in found:
        unique.setdefault((at, entity), (at, entity))
    return sorted(unique.values())


def _packet_reasons(result: dict) -> set[str]:
    from pipeline.answer import THEMES

    labels = {label.lower(): theme_id for theme_id, label, _ in THEMES}
    text = " ".join(_packet_texts(result)).lower()
    return {theme_id for label, theme_id in labels.items() if label in text}


def name_problems(text: str, result: dict) -> list[str]:
    """A college, level, campus, year, or reason named in the summary must be in the packet."""
    packet = " ".join(_packet_texts(result))
    known = {entity for _, entity in _entities(packet)} | {("reason", theme) for theme in _packet_reasons(result)}
    years = {str(year) for year in packet_figures(result)["year"]}
    problems = []
    for _, (kind, value) in _entities(text):
        if kind == "year":
            if value not in years:
                problems.append(f"the summary names {value}, which is not in the packet")
            continue
        if (kind, value) in known:
            continue
        if kind == "level" and ("college", "School of Law") in known and value == "law":
            continue
        label = value if kind != "reason" else _reason_label(value)
        message = f"the summary names the {kind} {label}, which is not in the packet"
        if message not in problems:
            problems.append(message)
    return problems


def _reason_label(theme_id: str) -> str:
    from pipeline.answer import THEMES

    return next((label for key, label, _ in THEMES if key == theme_id), theme_id)


def _slice_entities(result: dict) -> list[set[tuple[str, str]]]:
    return [
        {entity for _, entity in _entities(str(piece.get("label") or "")) if entity[0] != "reason"}
        for piece in result.get("slices") or []
    ]


def _slice_values(piece: dict) -> dict[str, int]:
    stance = piece.get("stance") or {}
    clear = sum(stance.get(name, 0) for name in ("yes", "no", "mixed", "unsure"))
    values = {
        "yes": round(100 * stance.get("yes", 0) / clear) if clear else None,
        "no": round(100 * stance.get("no", 0) / clear) if clear else None,
    }
    for theme in piece.get("themes") or []:
        values[theme["id"]] = theme.get("share")
    return values


def _slice_lead(piece: dict) -> str | None:
    themes = [theme for theme in piece.get("themes") or [] if theme.get("explanations", 0) > 0]
    if not themes:
        return None
    return max(themes, key=lambda theme: theme["explanations"])["id"]


def claim_problems(text: str, result: dict) -> list[str]:
    """Most, leading, highest, lowest, and comparison words must match the counted numbers."""
    from pipeline.answer import _fold_marks
    from pipeline.chat import split_sentences
    from pipeline.hard_filter import normalize

    if result.get("support") == "insufficient":
        return []
    slices = result.get("slices") or []
    groups = _slice_entities(result)
    values = [_slice_values(piece) for piece in slices]
    leads = [_slice_lead(piece) for piece in slices]
    breakdown = result.get("breakdown") or {}
    row_leads = {row.get("lead_id") for row in breakdown.get("rows") or [] if row.get("lead_id")}
    problems = []
    for sentence in split_sentences(text):
        folded = normalize(_fold_marks(sentence))
        entities = _entities(sentence)
        named = [index for index, group in enumerate(groups) if group and any(entity in group for _, entity in entities)]
        reasons = [value for _, (kind, value) in entities if kind == "reason"]

        # A reason called leading or most common has to lead the slice it names.
        # "The next most common" is a runner-up, not the lead.
        leading = re.sub(r"\b(?:next|second|third) most \w+", " ", folded)
        if re.search(_LEAD_WORDS, leading) and reasons and result.get("basis") != "mentions":
            reason = reasons[0]
            if result.get("mode") == "breakdown":
                allowed = set(leads) | row_leads
                if reason not in allowed:
                    problems.append(f"the summary calls {_reason_label(reason)} the leading reason, but it does not lead any group")
            else:
                targets = named or list(range(len(slices)))
                # "A most often name rent, and B most often name maintenance": each group
                # is held to the reason written after it, not to the first reason.
                paired = {}
                if len(named) >= 2 and len(reasons) >= 2:
                    spots = sorted(
                        [(at, "group", index) for index in named for at, entity in entities if entity in groups[index]]
                        + [(at, "reason", value) for at, (kind, value) in entities if kind == "reason"]
                    )
                    current = None
                    for _, kind, value in spots:
                        if kind == "group":
                            current = value
                        elif current is not None and current not in paired:
                            paired[current] = value
                for index in targets:
                    reason = paired.get(index, reasons[0])
                    if leads[index] and leads[index] != reason:
                        group = slices[index].get("label") or "this slice"
                        problems.append(
                            f"the summary calls {_reason_label(reason)} the leading reason for {group}, but the leading reason is {_reason_label(leads[index])}"
                        )

        # "Most students say yes" needs more than half of the clear answers.
        most = re.search(r"\b(?:most|majority of)\b(?:\s+\w+){0,4}?\s+(?:say|said|saying|answer(?:ed)?|opened their comments? with)\s+(yes|no)\b", folded)
        if most and result.get("mode") != "breakdown":
            side = most.group(1)
            for index in named or list(range(len(slices))):
                share = values[index].get(side)
                if share is not None and share <= 50:
                    group = slices[index].get("label") or "this slice"
                    problems.append(f"the summary says most {group} comments say {side}, but {share}% do")

        # "More opened with no than yes" has to match the slice's own split.
        split = re.search(r"\bmore\b[^.]*?\b(yes|no) than (yes|no)\b", folded)
        if split and split.group(1) != split.group(2) and result.get("mode") != "breakdown":
            for index in named or list(range(len(slices))):
                high, low = values[index].get(split.group(1)), values[index].get(split.group(2))
                if high is not None and low is not None and high <= low:
                    group = slices[index].get("label") or "this slice"
                    problems.append(f"the summary says more {group} comments say {split.group(1)} than {split.group(2)}, but it is {high}% to {low}%")

        # In a comparison, more/higher/rose must point the right way.
        if result.get("mode") == "compare" and len(slices) == 2:
            order = []
            for _, entity in entities:
                for index, group in enumerate(groups):
                    if entity in group and index not in order:
                        order.append(index)
            more = [m.start() for m in re.finditer(_MORE, folded)]
            less = [m.start() for m in re.finditer(_LESS, folded)]
            if len(order) == 2 and len(more) + len(less) == 1:
                metric = reasons[0] if reasons else ("yes" if re.search(r"\byes\b", folded) else "no" if re.search(r"\bsay no\b|\bsaid no\b", folded) else None)
                first, second = order
                left, right = values[first].get(metric), values[second].get(metric)
                if metric and left is not None and right is not None and left != right:
                    says_more = bool(more)
                    if says_more != (left > right):
                        word = "higher" if says_more else "lower"
                        topic = f"saying {metric}" if metric in ("yes", "no") else _reason_label(metric)
                        problems.append(
                            f"the summary puts {slices[first]['label']} {word} than {slices[second]['label']} on {topic}, "
                            f"but the figures are {left}% and {right}%"
                        )
        if result.get("mode") == "breakdown" and breakdown.get("by") != "year":
            names = _group_names(breakdown.get("by"), breakdown)
            metric = breakdown.get("metric") or "yes_share"
            shares = {row["label"]: row[metric] for row in breakdown.get("rows") or [] if row.get("rank")}
            mentions = []
            for _, label in _mentions_in(folded, names):
                if label in shares and label not in mentions:
                    mentions.append(label)
            more = re.findall(_MORE, folded)
            less = re.findall(_LESS, folded)
            if len(mentions) == 2 and len(more) + len(less) == 1 and re.search(r"\bthan\b", folded):
                left, right = shares[mentions[0]], shares[mentions[1]]
                if left != right and bool(more) != (left > right):
                    problems.append(
                        f"the summary says {mentions[0]} is {'higher' if more else 'lower'} than {mentions[1]}, but the {'yes figures' if metric == 'yes_share' else metric.replace('_', ' ')} are {left}{'%' if metric == 'yes_share' else ''} and {right}{'%' if metric == 'yes_share' else ''}"
                    )
    return problems


def quote_slice_problems(result: dict) -> list[str]:
    """Each quotation must come from the slice it is shown for, not just from the file."""
    problems = []
    for piece in result.get("slices") or []:
        members = piece.get("members")
        if members is None:
            continue
        for quote in piece.get("quotes") or []:
            if quote.get("id") not in members:
                problems.append(f"quote id {quote.get('id')} is not in the {piece.get('label') or 'slice'} slice")
    return problems


def grounding_problems(text: str, result: dict) -> dict[str, list[str]]:
    return {
        "Numbers": figure_problems(text, result),
        "Names": name_problems(text, result),
        "Claims": claim_problems(text, result),
    }


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        sys.stdout = None
        raise SystemExit(1)
