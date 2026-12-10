"""Fix round 2: cases from teammate testing of the UDS advantage survey.

Each case returns (case, expected, actual, ok). No network: the LLM is faked by
replacing chat._complete. Run `python -m tests.round2` for the table, or
`python -m tests.round2 --stress` for the college wording stress test alone.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import chat  # noqa: E402
from pipeline.answer import answer  # noqa: E402

MULTI_NOTE = "I answered your first question. Please send the others one at a time."
BASE_NOTE = "Yes % = yes answers ÷ comments that start with a clear yes, no, mixed or unsure answer."
SALARY_REFUSAL = "This survey doesn't include salary data, so I can't give an average starting salary."

# Each college by official name, short name, informal name, lowercase, no accents, a typo, and a possessive.
COLLEGE_WORDING = {
    "Engineering": [
        "College of Engineering", "engineering students", "COE", "enginering", "college of engineering",
        "Engineering's students",
    ],
    "D'Amore-McKim": [
        "D'Amore-McKim School of Business", "D'Amore-McKim", "DMSB", "business school", "D'Amore Mckim",
        "damore mckim", "D'Amore-Mckim's students", "Damore-Mckimm",
    ],
    "Science": ["College of Science", "COS", "science students", "college of science", "College of Sciense"],
    "Khoury": [
        "Khoury College of Computer Sciences", "Khoury", "CS majors", "Kohury", "Khoury's students", "khoury",
    ],
    "Bouvé": [
        "Bouvé College of Health Sciences", "Bouve", "bouve", "nursing students", "health sciences students",
        "Bouvé's students", "Bouvee",
    ],
    "CAMD": [
        "College of Arts, Media and Design", "CAMD", "arts and design students", "camd", "CAMD's students",
    ],
    "CPS": ["College of Professional Studies", "CPS", "professional studies", "cps", "Profesional Studies"],
    "CSSH": [
        "College of Social Sciences and Humanities", "CSSH", "social sciences", "cssh", "CSSH's students",
    ],
    "Law": ["School of Law", "law students", "law school", "Law School's students"],
}


def _dash(result: dict) -> dict:
    return chat._dashboard(result) or {}


def _rail(result: dict) -> str:
    return " | ".join(f"{piece['label']} ({piece['n']:,})" for piece in result.get("slices") or [])


def _labels(result: dict) -> list[str]:
    return [piece["label"] for piece in result.get("slices") or []]


def _focus(result: dict) -> set[str]:
    return {theme["id"] for piece in result.get("slices") or [] for theme in piece.get("themes") or [] if theme.get("focus")}


def _wording_question(phrase: str) -> str:
    if any(word in phrase.lower() for word in ("students", "majors")):
        return f"What do {phrase} say?"
    return f"What do {phrase} students say?"


def _one_college(records, question: str, short: str, n: int | None = None, focus: set[str] | None = None,
                 chart: str | None = None) -> tuple[str, bool]:
    result = answer(records, question)
    labels = _labels(result)
    actual = f"{_rail(result)}; mode {result.get('mode')}"
    ok = (
        len(labels) == 1
        and labels[0].split(" · ")[0] == short
        and "mentioning" not in labels[0]
        and result.get("basis") != "mentions"
        and result.get("mode") != "unsupported"
    )
    if n is not None:
        ok = ok and result["slices"][0]["n"] == n
    if focus:
        found = _focus(result)
        actual += f"; focus {sorted(found)}"
        ok = ok and focus <= found
    if chart:
        kind = _dash(result).get("kind")
        actual += f"; chart {kind}"
        ok = ok and kind == chart
    return actual, ok


def _compare(records, question: str, shorts: list[str]) -> tuple[str, bool]:
    result = answer(records, question)
    labels = _labels(result)
    dash = _dash(result)
    actual = f"{_rail(result)}; chart {dash.get('kind')}"
    ok = (
        result.get("mode") == "compare"
        and [label.split(" · ")[0] for label in labels] == shorts
        and dash.get("kind") == "donuts"
        and len(dash.get("groups") or []) == 2
        and not any("mentioning" in label for label in labels)
    )
    return actual, ok


def _breakdown(records, question: str) -> tuple[str, bool]:
    result = answer(records, question)
    dash = _dash(result)
    table = dash.get("table") or {}
    columns = table.get("columns") or []
    rows = dash.get("rows") or []
    based = (
        "Clear answers" in columns
        and columns.index("Clear answers") < columns.index("Yes")
        and all("of clear answers" in row.get("text", "") for row in rows)
        and BASE_NOTE in (dash.get("note") or "")
    )
    actual = f"mode {result.get('mode')}, by {(result.get('breakdown') or {}).get('by')}, {len(rows)} bars, base {'shown' if based else 'missing'}"
    ok = result.get("mode") == "breakdown" and (result.get("breakdown") or {}).get("by") == "college" and len(rows) >= 8 and based
    return actual, ok


def _fake_reply(records, question: str, replies: list[str]) -> tuple[dict, list[str]]:
    calls: list[str] = []
    stream = iter(replies)
    last = {"text": replies[-1]}

    def fake(message, packet, settings, extra=""):
        calls.append(extra)
        last["text"] = next(stream, last["text"])
        return last["text"]

    original = chat._complete
    chat._complete = fake
    try:
        outcome = chat._reply(records, question, {"api_key": "test", "model": "fake"}, answer(records, question))
    finally:
        chat._complete = original
    return outcome, calls


def _refusal(records, question: str, starts: str, llm: bool = False) -> tuple[str, bool]:
    result = answer(records, question)
    dash = chat._dashboard(result)
    if llm:
        good = f"{starts.rstrip('.')}." if starts.endswith(".") else starts
        outcome, _ = _fake_reply(records, question, [f"{result.get('refusal') or good} Nothing more can be said from these comments."])
        shown = outcome.get("text") or ""
        bad, _ = _fake_reply(records, question, ["Co-op and internships come up most often in these comments, and many students praise them."])
        shown_bad = bad.get("text") or ""
        actual = f"LLM good: {shown[:70]!r}; LLM off-topic: {shown_bad[:70]!r}; chart {(dash or {}).get('kind')}"
        ok = shown.startswith(starts) and shown_bad.startswith(starts) and not dash and not outcome.get("dashboard")
        return actual, ok
    headline = result.get("headline") or ""
    actual = f"{headline[:110]!r}; chart {(dash or {}).get('kind')}"
    return actual, headline.startswith(starts) and not dash


def cases(records) -> list[tuple[str, str, str, bool]]:
    rows: list[tuple[str, str, str, bool]] = []

    def add(case: str, expected: str, outcome: tuple[str, bool]) -> None:
        rows.append((case, expected, outcome[0], bool(outcome[1])))

    # 1-3. Correct college, full slice, no leaked topic words.
    add("How many D'Amore-McKim School of Business students say yes?", "D'Amore-McKim, all comments, donut, no 'mentioning'",
        _one_college(records, "How many D'Amore-McKim School of Business students say yes?", "D'Amore-McKim", 3450, chart="donut"))
    add("What do Khoury College of Computer Sciences students say about co-op?", "Khoury (2,511), co-op highlighted",
        _one_college(records, "What do Khoury College of Computer Sciences students say about co-op?", "Khoury", 2511, {"coop"}))
    add("What do DMSB students say about networking?", "D'Amore-McKim, Network and alumni highlighted",
        _one_college(records, "What do DMSB students say about networking?", "D'Amore-McKim", 3450, {"network"}))
    add("What do Khoury students say?", "Khoury, 2,511", _one_college(records, "What do Khoury students say?", "Khoury", 2511))
    add("How many CPS students say yes?", "CPS, 2,192, donut",
        _one_college(records, "How many CPS students say yes?", "CPS", 2192, chart="donut"))
    add("What do CSSH students think?", "CSSH, 1,673", _one_college(records, "What do CSSH students think?", "CSSH", 1673))

    for short, phrases in COLLEGE_WORDING.items():
        for phrase in phrases:
            question = _wording_question(phrase)
            add(question, short, _one_college(records, question, short))

    # Filters.
    add("What did Khoury students say in 2024?", "Khoury · 2024",
        _filtered(records, "What did Khoury students say in 2024?", "Khoury · 2024"))
    add("What do graduate engineering students say?", "Engineering · Graduates",
        _filtered(records, "What do graduate engineering students say?", "Engineering · Graduates"))
    add("How did CPS students answer between 2019 and 2021?", "CPS · 2019–2021",
        _filtered(records, "How did CPS students answer between 2019 and 2021?", "CPS · 2019–2021"))

    # Comparisons.
    add("How do Khoury and engineering students differ?", "two donuts: Khoury, Engineering",
        _compare(records, "How do Khoury and engineering students differ?", ["Khoury", "Engineering"]))
    add("Compare business and law students", "two donuts: D'Amore-McKim, Law",
        _compare(records, "Compare business and law students", ["D'Amore-McKim", "Law"]))
    add("Khoury vs Bouve: who says yes more?", "two donuts: Khoury, Bouvé",
        _compare(records, "Khoury vs Bouve: who says yes more?", ["Khoury", "Bouvé"]))

    # Breakdowns.
    for question in ("Give me yes and no counts by college", "Which college says yes the most?", "Show the yes share for each school"):
        add(question, "per-college bars with a Clear answers base", _breakdown(records, question))

    # 3. Theme words focus the reason theme; they are not a mention search.
    for word, theme in (
        ("networking", "network"), ("network", "network"), ("alumni", "network"), ("co-op", "coop"),
        ("coop", "coop"), ("internships", "coop"), ("reputation", "reputation"), ("resume", "career"),
        ("experience", "experience"),
    ):
        question = f"What do students say about {word}?"
        result = answer(records, question)
        found = _focus(result)
        add(question, f"focus {theme}, no mention search",
            (f"{_rail(result)}; basis {result.get('basis')}; focus {sorted(found)}",
             result.get("basis") != "mentions" and theme in found and result.get("mode") != "unsupported"))

    # 4. Several questions in one message.
    multi = "How many CPS students say yes? What do CSSH students think? What do DMSB students say about networking?"
    result = answer(records, multi)
    outcome, _ = _fake_reply(records, multi, [
        "Fewer than half of CPS students who give a clear answer say yes (34%). Most comments give a reason. "
        "The quotations show how they put it."
    ])
    add(multi, "CPS only + 'send the others one at a time' note",
        (f"{_rail(result)}; notice {result.get('notice')!r}; reply notice {outcome.get('notice')!r}",
         _labels(result) == ["CPS"] and result.get("notice") == MULTI_NOTE and outcome.get("notice") == MULTI_NOTE))

    # 5. Checker: a number with the wrong label.
    rows.extend(_checker_cases(records))

    # 6-7. Clear-answer base and group quotes.
    rows.extend(_base_cases(records))

    # 8. Refusals.
    add("What is the average starting salary? (LLM off)", "exact refusal first, no chart",
        _refusal(records, "What is the average starting salary?", SALARY_REFUSAL))
    add("What is the average starting salary? (LLM on)", "exact refusal first, no chart",
        _refusal(records, "What is the average starting salary?", SALARY_REFUSAL, llm=True))
    add("What is the average GPA of engineering students?", "refusal, no chart",
        _refusal(records, "What is the average GPA of engineering students?", "This survey doesn't include GPA"))
    add("What is the average GPA of engineering students? (LLM on)", "refusal, no chart",
        _refusal(records, "What is the average GPA of engineering students?", "This survey doesn't include GPA", llm=True))
    add("How do women in engineering differ from men?", "gender refusal",
        _refusal(records, "How do women in engineering differ from men?", "This survey doesn't include gender data"))
    result = answer(records, "What do medical school students say?")
    head = result.get("headline") or ""
    add("What do medical school students say?", "refusal: no such college",
        (f"{head[:110]!r}; chart {(_dash(result)).get('kind')}",
         result.get("mode") == "unsupported" and "no college" in head.lower() and "medical school" in head.lower()
         and not chat._dashboard(result)))

    # 9. Plan hint on 403 and 429.
    for code in (403, 429):
        # chat._post turns an HTTPError into this RuntimeError.
        error = RuntimeError(f'HTTP {code}: {{"error": {{"message": "model not available"}}}}')
        reason = chat.failure_reason(error, {"base_url": "https://example.test/v1"})
        hint = "This model may not be available on your key's plan; try a Flash model or another connection."
        add(f"Provider returns HTTP {code}", "plan hint in Details", (reason, hint in reason))
    return rows


def _enriched(result: dict) -> dict:
    """The result as chat._reply scores it: with the findings and the chart."""
    return {**result, "findings": chat._findings(result), "dashboard": chat._dashboard(result)}


def _filtered(records, question: str, label: str) -> tuple[str, bool]:
    result = answer(records, question)
    labels = _labels(result)
    return f"{_rail(result)}; mode {result.get('mode')}", labels == [label] and result.get("basis") != "mentions"


def _checker_cases(records) -> list[tuple[str, str, str, bool]]:
    from pipeline.check_accuracy import score_output

    rows = []
    question = "What do CSSH students think?"
    result = _enriched(answer(records, question))
    counted = chat.tidy_summary(chat._template(result)["text"])
    wrong = (
        "1,268 comments mention co-op and internships, the reason CSSH students name most often. "
        "Work experience and the alumni network follow. The quotations show how they put it."
    )
    scored = score_output(result, wrong, records)
    failed = [check["label"] for check in scored["checks"] if not check["ok"]]
    outcome, calls = _fake_reply(records, question, [wrong, wrong])
    attempts = (outcome.get("accuracy") or {}).get("attempts") or []
    rows.append((
        "CSSH summary '1,268 comments mention co-op and internships'",
        "hard fail (co-op is 704), retry, then counted fallback",
        f"failed {failed}; calls {len(calls)}; shown {'counted' if outcome.get('text') == counted else 'LLM'}; attempts {[a['check'] for a in attempts]}",
        bool(failed) and len(calls) == 2 and "704" in (calls[1] if len(calls) > 1 else "")
        and outcome.get("text") == counted and (outcome.get("accuracy") or {}).get("rejected"),
    ))
    right = (
        "Co-op and internships lead for CSSH students: 704 comments mention them. "
        "Work experience and the alumni network follow. The quotations show how they put it."
    )
    scored = score_output(result, right, records)
    failed = [check["label"] for check in scored["checks"] if not check["ok"]]
    rows.append(("CSSH summary '704 comments mention co-op'", "passes", f"failed {failed}", not failed))
    q2 = "whats the most cited benefit of northeastern education and present that by graduate v/s undergraduate"
    r2 = _enriched(answer(records, q2))
    added = (
        "7,648 comments mention co-op and internships across both groups. "
        "Graduates and undergraduates both name co-op most often. The quotations show how they put it."
    )
    scored = score_output(r2, added, records)
    failed = [check["label"] for check in scored["checks"] if not check["ok"]]
    rows.append(("Summary adding two group counts (7,648)", "fails", f"failed {failed}", "Numbers" in failed))
    total = (
        "1,673 comments mention the topic for CSSH students. Co-op and internships lead. "
        "The quotations show how they put it."
    )
    scored = score_output(result, total, records)
    failed = [check["label"] for check in scored["checks"] if not check["ok"]]
    rows.append(("CSSH summary '1,673 comments mention the topic' (1,673 is all CSSH comments)",
                 "fails the label check", f"failed {failed}", "Numbers" in failed))
    rows.extend(_rounding_cases(records))
    return rows


def _rounding_cases(records) -> list[tuple[str, str, str, bool]]:
    """One rounding rule everywhere: halves round up, as the chart in the browser does (17 of 40 = 43%)."""
    from pipeline import answer as answer_module
    from pipeline.check_accuracy import score_output

    rows = []
    values = {
        "answer._pct": answer_module._pct(17, 40),
        "chat._share": chat._share(17, 40),
    }
    piece = {
        "label": "D'Amore-McKim", "n": 40, "kept": 40,
        "buckets": {"pass": 30, "label_only": 0, "stance_only": 10, "exclude": 0},
        "stance": {"yes": 17, "no": 13, "mixed": 6, "unsure": 4, "unlabeled": 0},
        "themes": [{"id": "coop", "label": "Co-op and internships", "explanations": 12, "short_labels": 0, "share": 40}],
        "quotes": [], "members": frozenset(),
    }
    result = {"mode": "stance", "support": "enough", "headline": "", "slices": [piece], "scope": "D'Amore-McKim"}
    result = {**result, "findings": chat._findings(result), "dashboard": chat._dashboard(result)}
    donut = {row["label"]: row["text"] for row in (result["dashboard"] or {}).get("rows") or []}
    values["chart Yes"] = donut.get("Yes")
    rows.append(("17 of 40 rounds the same everywhere", "43 in every module and the chart",
                 str(values), values["answer._pct"] == 43 and values["chat._share"] == 43 and "43%" in str(donut.get("Yes"))))
    text = "Fewer than half of D'Amore-McKim students say yes: 42% say yes. Co-op leads. The quotations show how they put it."
    scored = score_output(result, text, records)
    failed = [check["label"] for check in scored["checks"] if not check["ok"]]
    rows.append(("D'Amore-McKim summary '42% say yes' while the chart shows 43%", "fails Numbers",
                 f"failed {failed}", "Numbers" in failed))
    text = text.replace("42%", "43%")
    scored = score_output(result, text, records)
    failed = [check["label"] for check in scored["checks"] if not check["ok"]]
    rows.append(("D'Amore-McKim summary '43% say yes'", "passes", f"failed {failed}", not failed))
    return rows


def _base_cases(records) -> list[tuple[str, str, str, bool]]:
    rows = []
    question = "How do undergraduate and graduate students differ?"
    result = answer(records, question)
    dash = _dash(result)
    table = dash.get("table") or {}
    body = {row["label"]: row["values"] for row in table.get("rows") or []}
    clear = body.get("Clear answers") or []
    yes = body.get("Yes") or []
    labels = [row["label"] for row in table.get("rows") or []]
    packet = chat._packet(_enriched(result))
    packet_text = str(packet)
    rows.append((
        f"{question} (base)",
        "Clear answers 6,526 and 7,326 above Yes; 75%/49% of clear answers; note; in packet",
        f"rows {labels}; clear {clear}; yes {yes}; note {'yes' if BASE_NOTE in (dash.get('note') or '') else 'no'}",
        clear == ["6,526", "7,326"]
        and labels.index("Clear answers") < labels.index("Yes")
        and any("75% of clear answers" in value for value in yes)
        and any("49% of clear answers" in value for value in yes)
        and BASE_NOTE in (dash.get("note") or "")
        and "6,526" in packet_text and "7,326" in packet_text,
    ))
    rows.append(_group_quotes(result, f"{question} (quotes)", "labeled Undergraduate/Graduate, at least one each, inside own slice"))
    breakdown = answer(records, "Give me yes and no counts by college")
    rows.append(_group_quotes(breakdown, "Give me yes and no counts by college (quotes)", "each quote shows its college group, inside it"))
    return rows


def _group_quotes(result: dict, case: str, expected: str) -> tuple[str, str, str, bool]:
    quotes = chat._quotes(result)
    groups = [piece for piece in result.get("slices") or []]
    if result.get("mode") == "breakdown":
        names = {row["label"] for row in (result.get("breakdown") or {}).get("rows") or []}
        ok = bool(quotes) and all(quote.get("group") in names for quote in quotes)
        keys = {row["label"]: row["key"] for row in (result.get("breakdown") or {}).get("rows") or []}
        ok = ok and all(quote.get("college") == keys.get(quote.get("group")) for quote in quotes)
        ok = ok and len({quote.get("group") for quote in quotes}) == len([r for r in result["breakdown"]["rows"] if r.get("enough")])
        return case, expected, f"{[(q.get('group'), q['id']) for q in quotes]}", ok
    by_label = {piece["label"]: piece for piece in groups}
    seen = {quote.get("group") for quote in quotes}
    inside = all(quote["id"] in by_label.get(quote.get("group"), {}).get("members", ()) for quote in quotes)
    shown = [f"{quote.get('group')}: {quote.get('meta')}" for quote in quotes]
    ok = bool(quotes) and seen == set(by_label) and inside and all(quote.get("meta") for quote in quotes)
    return case, expected, "; ".join(shown)[:160], ok


def stress(records) -> tuple[int, int, list[str]]:
    """The college wording stress test: (passed, total, failures)."""
    passed, total, failures = 0, 0, []
    for short, phrases in COLLEGE_WORDING.items():
        for phrase in phrases:
            question = _wording_question(phrase)
            actual, ok = _one_college(records, question, short)
            total += 1
            passed += ok
            if not ok:
                failures.append(f"{question} -> {actual}")
    return passed, total, failures


def main() -> int:
    from pipeline.corpus import load

    records = load()
    if "--stress" in sys.argv:
        passed, total, failures = stress(records)
        print(f"college wording stress: {passed}/{total} ({round(100 * passed / total)}%)")
        for item in failures:
            print("  ", item)
        return 0 if passed == total else 1
    rows = cases(records)
    print("| # | Case | Expected | Actual | Result |")
    print("|---|---|---|---|---|")
    for index, (case, expected, actual, ok) in enumerate(rows, 1):
        actual = actual.replace("|", "/")
        print(f"| {index} | {case} | {expected} | {actual[:150]} | {'pass' if ok else 'FAIL'} |")
    passed = sum(ok for *_, ok in rows)
    print(f"\n{passed}/{len(rows)} passed")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
