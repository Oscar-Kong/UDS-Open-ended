"""Questions for the planner comparison. Each has the reading a careful analyst would give it.

expect keys (all optional):
  refuse   True when the right answer is a refusal
  mode     themes / stance / compare
  groups   slice labels that should appear (substring match, case-insensitive)
  themes   theme ids that should be in focus
  basis    "mentions" when the topic is not a counted reason
"""

from pipeline.check_accuracy import CASES, WORDING_CASES

BASE = [case["question"] for case in CASES + WORDING_CASES]

EXPECT = {
    "What is the main reason students feel they have an advantage?": {"mode": "themes"},
    "How many say yes, and how many say no?": {"mode": "stance"},
    "How do undergraduate and graduate students differ?": {"mode": "compare", "groups": ["Undergraduates", "Graduates"]},
    "Where do students say there is no real advantage?": {"mode": "themes", "themes": ["parity"]},
    "What is the average starting salary?": {"basis": "mentions"},
    "What do law students in 2016 say about their advantage?": {"groups": ["Law", "2016"]},
    "most cited benefit by graduate vs undergraduate": {"mode": "compare", "groups": ["Graduates", "Undergraduates"]},
    "What's the most cited benifite of northeastern education and present that by graduate vs undergragudate": {
        "mode": "compare",
        "groups": ["Graduates", "Undergraduates"],
    },
    "What's the main reason students feel they have an advantage?": {"mode": "themes"},
    "What do employers say about Northeastern students?": {"basis": "mentions"},
    "What do students say about co-op pay?": {"basis": "mentions", "themes": ["coop"]},
    "What do students say about the Northeastern name and reputation?": {"themes": ["reputation"]},
    "What percent say yes in CPS?": {"mode": "stance", "groups": ["CPS"]},
    "yes": {},
    "asdf qwerty": {"refuse": True},
    "What do students in 2015 say?": {"refuse": True},
}

MESSY = {
    # typos
    "what do undergrads say abut coop?": {"groups": ["Undergraduates"], "themes": ["coop"]},
    "how do khoury and enginering students compare": {"mode": "compare", "groups": ["Khoury", "Engineering"]},
    "wat percentage say yes in damore mckim": {"mode": "stance", "groups": ["D'Amore-McKim"]},
    "reputaion of northeastern name": {"themes": ["reputation"]},
    # synonyms
    "What perks do students mention?": {"mode": "themes"},
    "Do NEU students have an edge?": {},
    "Do students think they have the upper hand when job hunting?": {"mode": "themes"},
    "grad school vs undergrad": {"mode": "compare", "groups": ["Graduates", "Undergraduates"]},
    "What do students say about connections with alumni?": {"themes": ["network"]},
    "Is the price worth it?": {"themes": ["cost"]},
    "What do students say about professors?": {"themes": ["faculty"]},
    "Do business school students feel advantaged?": {"groups": ["D'Amore-McKim"]},
    # places and years
    "What do students on the Boston campus say?": {"groups": ["Boston"]},
    "Seattle vs Toronto campus": {"mode": "compare", "groups": ["Seattle", "Toronto"]},
    "Before 2020, what changed?": {"mode": "compare", "groups": ["2016–2019", "2020"]},
    "What changed in the reasons after 2020?": {"mode": "compare", "groups": ["2016–2020", "2021"]},
    "How do 2019 and 2024 graduates compare?": {"mode": "compare", "groups": ["2019", "2024"]},
    "What did 2030 graduates say?": {"refuse": True},
    "What did students say in 2010 versus 2020?": {"refuse": True},
    # grouping
    "Break down the advantages by college": {"refuse": True},
    "Compare Khoury and engineering on networking after 2022": {
        "mode": "compare",
        "groups": ["Khoury", "Engineering", "2023"],
        "themes": ["network"],
    },
    "Do international students feel advantaged?": {"refuse": True},
    "Do first-generation students feel they have an edge?": {"refuse": True},
    "What do students at the global campuses say about location?": {"themes": ["place"]},
    "How do CSSH graduates differ from CAMD graduates?": {"mode": "compare", "groups": ["CSSH", "CAMD"]},
    # multi-part
    "What do undergraduates say about co-op, and how many say yes?": {"groups": ["Undergraduates"]},
    "Which reasons do Bouve students give and is it different from science?": {
        "mode": "compare",
        "groups": ["Bouvé", "Science"],
    },
    # vague and off-topic
    "thoughts?": {"mode": "themes"},
    "What's the weather in Boston?": {"refuse": True},
    "Who won the Super Bowl?": {"refuse": True},
    "Do students feel things changed?": {"refuse": True},
}

QUESTIONS = {**EXPECT, **MESSY}
