"""Turn a grounded packet into a short chat reply.

With no model key, the reply is written from the hard-filter counts and
quotations. With a key, those same facts are handed to an OpenAI-compatible
chat endpoint and the model writes the short summary.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from pipeline.numbers import percent
from pipeline import profiles
from pipeline.answer import answer
from pipeline.check_accuracy import score_output, spelled_numbers
from pipeline.corpus import Record, survey_question
from pipeline.hard_filter import normalize
from pipeline.planner import can_replace, needs_plan, plan_question

SYSTEM = (
    "You write a short brief for a university leader about one Northeastern survey item. "
    "Code has already counted the comments; the reader sees those counts in a side panel and a chart beside your text. "
    "Write one paragraph in plain, professional English that a reader with no statistics training can follow: 3 or 4 short, precise sentences, never fewer than 3 and never more than 4. "
    "If the packet has a refusal, begin with that sentence word for word, then write at most one more sentence "
    "about what the note or the Mentions finding says is available (a refusal may be one or two sentences). Do not rank reasons after a refusal. "
    "Otherwise, answer the question the reader asked, in its own terms, in the first sentence. "
    "Do not repeat figures the reader can already see in the side panel or chart: no comment counts and no list of percentages. "
    "Use a figure only when the question asks for it or when it shows a difference, and then give both values, "
    "as in 'Graduate students were less likely to say yes than undergraduates: 49% vs 75%.' "
    "Explain differences in everyday words, such as 'came up about as often', 'more often', or 'less likely'. "
    "Write every number as digits, with a comma for thousands, such as 9,931. Never spell a number out in words, "
    "even at the start of a sentence; rephrase the sentence instead. "
    "Use only numbers that appear in the findings, each exactly as written there. "
    "Never add, subtract, multiply, average, or otherwise combine numbers, and never add counts from different groups into a total. "
    "In a comparison, give each group's own figure side by side, as in '64% vs 46%'. "
    "Do not use statistics words: points, percentage points, share, slice, stance, support, explanations, short labels, "
    "respondents, n=, or distribution. Say students or comments instead; in the findings, explanations means comments that give a reason. "
    "Do not give opinions or judgments: never write surprising, notably, interestingly, remarkably, or it is worth noting. "
    "Do not claim anything that is not a counted figure in the findings. Do not describe what some students believe "
    "from the quotations; the quotations are shown separately. "
    "When the findings compare two groups, name both groups. "
    "When the findings have a Breakdown block, write 3 to 4 sentences from that block only. "
    "Name the group with the highest yes figure and the group with the lowest, with both values, as in "
    "'Bouve had the highest share of students saying yes (81%), and CPS the lowest (52%).' "
    "For a breakdown by year, describe the direction from the first year to the last instead, as in "
    "'The share of students saying yes fell from 78% in 2016 to 45% in 2026.' Do not list every year or group. "
    "Add one sentence on the leading reason only if it differs across groups. "
    "If the block lists groups with too few comments, say in plain words that they had too few comments to rank. "
    "Name only groups that appear in the Breakdown block, spelled as it spells them. "
    "In a breakdown, the phrase 'share of students saying yes' is allowed. "
    "When basis is mentions, the first sentence must say how many comments mention the topic, using the word mention. "
    "If the packet has a note, follow it. "
    "Say each point once. Do not open with filler such as 'Based on the findings'. "
    "No bullet points, headings, slang, or exclamation marks. Do not invent themes, percentages, or quotations."
)

def system_prompt() -> str:
    """The writer's instructions for the active survey. The advantage survey's are SYSTEM as is."""
    from pipeline import profiles as _profiles

    profile = _profiles.active()
    if profile["id"] == _profiles.DEFAULT_ID:
        return SYSTEM
    text = _profiles.reword(SYSTEM.replace("one Northeastern survey item", "one survey item"), profile)
    kind = {"yes_no_explain": "a yes/no question with an explanation", "open": "an open question",
            "rating_explain": "a rating with an explanation"}[profile["question_type"]]
    return f"{text} The survey item is {kind}: {survey_question()}"


# The summary is a paragraph of a few sentences. Anything longer is cut here,
# after duplicate sentences are dropped, so a wordy model still reads short.
MAX_SENTENCES = 4

TITLE = (
    "Name one saved chat about a Northeastern survey. "
    "Use 4 to 7 words. Do not use quotation marks. Do not end with a period."
)


def reply(records: list[Record], message: str, settings: dict) -> dict:
    result = answer(records, message)
    if result.get("error"):
        return {"text": result["error"], "quotes": [], "source": "filter", "accuracy": None}
    notice = result.get("notice")
    message = result.get("answered_question") or message
    result, planner = _planned(records, message, settings, result)
    if notice:
        result = {**result, "notice": notice, "answered_question": message}
    outcome = _reply(records, message, settings, result)
    if planner:
        outcome["planner"] = planner
    return outcome


def _planned(records: list[Record], message: str, settings: dict, result: dict) -> tuple[dict, dict | None]:
    """Settings planner: off (default), hybrid (only when the rules refuse or fall back to mentions), or on."""
    mode = str(settings.get("planner") or "off").strip().lower()
    if mode not in {"hybrid", "on"} or not (settings.get("api_key") or "").strip():
        return result, None
    if mode == "hybrid" and not needs_plan(message, result, records):
        return result, {"mode": mode, "used": False, "reason": "rules answered"}
    plan, meta = plan_question(message, settings)
    info = {"mode": mode, "used": False, "seconds": meta["seconds"], "dropped": meta["dropped"]}
    if plan is None:
        return result, {**info, "reason": "planner failed, rules kept: " + meta["error"]}
    if not can_replace(result, plan):
        return result, {**info, "reason": "empty plan, rules refusal kept"}
    planned = answer(records, message, plan=plan)
    if planned.get("error"):
        return result, {**info, "reason": "plan gave no answer, rules kept"}
    return planned, {**info, "used": True}


def _reply(records: list[Record], message: str, settings: dict, result: dict) -> dict:
    outcome = _reply_one(records, result.get("answered_question") or message, settings, result)
    if result.get("notice"):
        # Several questions in one message: only the first was answered, and the reader is told.
        outcome["notice"] = result["notice"]
    return outcome


def _reply_one(records: list[Record], message: str, settings: dict, result: dict) -> dict:
    findings = _findings(result)
    dashboard = _dashboard(result)
    result = {**result, "findings": findings, "dashboard": dashboard}
    packet = _packet(result)
    key = (settings.get("api_key") or "").strip()
    if not key:
        return _with_accuracy(_template(result), result, records, "Filtered counts")
    attempts: list = []
    try:
        text = _written_summary(message, packet, settings, result, records, attempts)
    except SummaryRejected as exc:
        return _rejected(result, records, str(exc), exc.check, exc.attempts)
    except Exception as exc:  # noqa: BLE001 — one retry already ran inside _complete
        grounded = _template(result)
        reason = failure_reason(exc, settings)
        note = f"The LLM did not respond: {reason.rstrip('.')}. This answer is the counted summary instead."
        return _with_accuracy(grounded, result, records, "Filtered counts", note)
    payload = {
        "text": text,
        "quotes": packet["quotes"],
        "source": "model",
        "support": result.get("support"),
        "findings": findings,
        "dashboard": result.get("dashboard"),
    }
    outcome = _with_accuracy(payload, result, records, "LLM")
    # Last guard: whatever path got here, a summary that fails a hard check is never shown.
    hard = [check for check in outcome["accuracy"]["checks"] if not check["ok"]]
    if hard:
        attempts.append({"attempt": len(attempts) + 1, "check": hard[0]["label"], "detail": hard[0]["detail"]})
        reason = f"it failed the {hard[0]['label']} check ({hard[0]['detail'].rstrip('.')})"
        return _rejected(result, records, reason, hard[0]["label"], attempts)
    if attempts:
        outcome["accuracy"]["attempts"] = attempts
    return outcome


def _rejected(result: dict, records, reason: str, check: str, attempts: list) -> dict:
    """The counted summary, with why the LLM summary was not used and each failed attempt."""
    grounded = _template(result)
    note = f"The LLM summary was not used because {reason}. The counted summary is shown instead."
    outcome = _with_accuracy(grounded, result, records, "Filtered counts", note, rejected=True)
    outcome["accuracy"]["failed_check"] = check
    outcome["accuracy"]["attempts"] = attempts
    return outcome


class SummaryRejected(Exception):
    """The model answered, but twice in a form the checks cannot verify."""

    def __init__(self, reason: str, check: str = "Numbers", attempts: list | None = None):
        super().__init__(reason)
        self.check = check
        self.attempts = list(attempts or [])


FIX_NUMBERS = (
    "\n\nYour last summary wrote a number in words. Write it again with every number as digits, "
    "such as 9,931, and rephrase any sentence that starts with a number. Write 3 to 4 sentences (a refusal may be 1 to 2)."
)

FIX_CHECK = (
    "\n\nYour last summary failed the {check} check: {detail} "
    "Write it again using only the figures, groups, and reasons in the packet, "
    "and make every comparison word match the numbers. "
    "Copy every number exactly as it appears in the packet: do not add, subtract, average, or combine numbers, "
    "and never total counts from different groups; give each group's own figure side by side. "
    "Write 3 to 4 sentences (a refusal may be 1 to 2)."
)


def _written_summary(
    message: str, packet: dict, settings: dict, result: dict | None = None, records=None, attempts: list | None = None
) -> str:
    """The model's paragraph, tidied. A summary that fails a hard check is retried once with
    the exact reason, then rejected so the counted summary is shown instead. Each failed
    attempt is added to attempts as {attempt, check, detail}."""
    attempts = [] if attempts is None else attempts
    text = tidy_summary(_complete(message, packet, settings))
    failed = _failed_check(text, result, records)
    if text and not failed:
        return text
    if failed:
        attempts.append({"attempt": 1, "check": failed[0], "detail": failed[1]})
    extra = (FIX_NUMBERS if spelled_numbers(text) else FIX_CHECK.format(check=failed[0], detail=failed[1])) if text else ""
    text = tidy_summary(_complete(message, packet, settings, extra=extra))
    if not text:
        raise RuntimeError("The LLM response did not include a summary.")
    failed = _failed_check(text, result, records)
    if failed:
        attempts.append({"attempt": 2, "check": failed[0], "detail": failed[1]})
        if spelled_numbers(text):
            raise SummaryRejected("it wrote a number in words twice", "Numbers", attempts)
        raise SummaryRejected(f"it failed the {failed[0]} check twice ({failed[1].rstrip('.')})", failed[0], attempts)
    return text


def _failed_check(text: str, result: dict | None, records) -> tuple[str, str] | None:
    """The first hard check the summary fails, as (label, detail), or None."""
    if not text:
        return None
    if spelled_numbers(text):
        return ("Numbers", "a number is written in words")
    if result is None or records is None:
        return None
    for check in score_output(result, text, records)["checks"]:
        if not check["ok"]:
            return (check["label"], check["detail"])
    return None


def tidy_summary(text: str) -> str:
    """One plain paragraph: no bullets or headings, each sentence once, at most MAX_SENTENCES."""
    lines = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:#{1,6}\s+|[-*\u2022]\s+|\d+[.)]\s+)", "", line).strip()
        line = line.replace("**", "").replace("__", "")
        if line:
            lines.append(line)
    flat = " ".join(" ".join(lines).split())
    kept: list[str] = []
    seen: list[set[str]] = []
    for sentence in split_sentences(flat):
        words = set(normalize(sentence).split())
        if not words:
            continue
        if any(_same_point(words, earlier) for earlier in seen):
            continue
        kept.append(sentence)
        seen.append(words)
        if len(kept) == MAX_SENTENCES:
            break
    return " ".join(kept)


# "64% vs. 46%" and "e.g. co-op" do not end a sentence.
_ABBREVIATIONS = re.compile(r"(?:\b(?:vs|e\.g|i\.e|approx|cf)\.)$", re.I)


def split_sentences(text: str) -> list[str]:
    """Split after . ! or ? followed by a space and a capital letter, digit, or quotation mark,
    but not after an abbreviation such as vs. or e.g."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"\u201c'])", (text or "").strip())
    sentences: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if sentences and _ABBREVIATIONS.search(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences


def _same_point(left: set[str], right: set[str]) -> bool:
    """Near-identical wording: most words shared, or one sentence inside the other."""
    small, large = sorted((left, right), key=len)
    shared = len(small & large)
    if shared == len(small) and len(small) >= 4:
        return True
    return shared / len(small | large) >= 0.8


# A 403 or 429 for one model often means the key's plan does not include it.
PLAN_HINT = "This model may not be available on your key's plan; try a Flash model or another connection."


def failure_reason(exc: Exception, settings: dict) -> str:
    """One plain sentence on why the call failed. Never contains the key."""
    base = settings.get("base_url") or ""
    text = str(exc)
    lowered = text.lower()
    if _booking_failure(text):
        detail = _short_error(exc)
        if detail and "booking inactive" not in detail.lower():
            return "Booking inactive. " + detail
        return "Booking inactive"
    if isinstance(exc, TimeoutError) or "timed out" in lowered or "timeout" in lowered:
        if is_local(base):
            return "the local model did not answer in time; it may still be loading"
        return "the request timed out"
    code = re.search(r"http (\d{3})", lowered)
    if code:
        number = code.group(1)
        if number == "429":
            return "the service is limiting requests (HTTP 429); wait and try again. " + PLAN_HINT
        if number == "403":
            return "the key was refused for this model (HTTP 403). " + PLAN_HINT
        if number == "401":
            return "the key was refused (HTTP 401); check the key for this endpoint"
        if number == "404":
            return "the endpoint path or model name was not found (HTTP 404); check the endpoint and model"
        if number == "400" and "model" in lowered:
            return "the model name was not accepted (HTTP 400); check the model name"
        if number == "400":
            return "the service rejected the request (HTTP 400)"
        detail = _short_error(exc)
        return f"the service returned HTTP {number}" + (f": {detail}" if detail and not detail.startswith("HTTP") else "")
    if isinstance(exc, urllib.error.URLError) or "urlopen error" in lowered or "connection refused" in lowered or "name or service not known" in lowered or "failed to establish" in lowered:
        if is_local(base):
            return "nothing is serving that local endpoint; check the local model is running"
        return "the endpoint could not be reached; check the endpoint address"
    message = _short_error(exc)
    return message or "the service did not return a summary"


def _booking_failure(text: str) -> bool:
    lowered = (text or "").lower()
    if "no_active_booking" in lowered or "gpu booking" in lowered:
        return True
    return "booking" in lowered and "expir" in lowered


def _short_error(exc: Exception) -> str:
    text = str(exc)
    start = text.find("{")
    if start != -1:
        try:
            body = json.loads(text[start:])
        except json.JSONDecodeError:
            body = None
        if isinstance(body, dict):
            message = body.get("message") or body.get("error") or body.get("detail")
            if isinstance(message, dict):
                message = message.get("message") or message.get("detail") or ""
            if message:
                return str(message)[:240]
    return text


def _with_accuracy(
    payload: dict, result: dict, records: list[Record], source_label: str, note: str = "", rejected: bool = False
) -> dict:
    accuracy = score_output(result, payload["text"], records)
    accuracy["source"] = source_label
    if note:
        accuracy["note"] = note
    if rejected:
        accuracy["rejected"] = True
    if result.get("read_as"):
        accuracy["read_as"] = result["read_as"]
    payload["accuracy"] = accuracy
    return payload


def _template(result: dict) -> dict:
    return {
        "text": tidy_summary(result.get("summary") or result.get("headline") or ""),
        "quotes": _quotes(result),
        "source": "filter",
        "support": result.get("support"),
        "findings": result.get("findings") or [],
        "dashboard": result.get("dashboard"),
    }


def _packet(result: dict) -> dict:
    packet = {
        "survey_question": survey_question(),
        "support": result.get("support"),
        "scope": result.get("scope"),
        "findings": result.get("findings") or [],
        "quotes": _quotes(result),
    }
    if result.get("basis"):
        packet["basis"] = result["basis"]
    if result.get("note"):
        packet["note"] = result["note"]
    if result.get("refusal"):
        packet["refusal"] = result["refusal"]
    chart = result.get("dashboard")
    if chart:
        packet["chart"] = {"title": chart.get("title"), "kind": chart.get("kind")}
    return packet


def _findings(result: dict) -> list[dict]:
    """Stat passes. The writer may use these figures and no others."""
    blocks = []
    show_reasons = result.get("support") != "insufficient"
    # Stance figures exist only for a yes/no survey item (step 5d).
    yes_no = profiles.active().get("question_type", "yes_no_explain") == "yes_no_explain"
    for piece in result.get("slices") or []:
        label = piece.get("label") or "All respondents"
        buckets = piece.get("buckets") or {}
        stance = piece.get("stance") or {}
        labeled = sum(stance.get(name, 0) for name in ("yes", "no", "mixed", "unsure"))
        yes_share = percent(stance.get("yes", 0), labeled) if labeled else 0
        blocks.append(
            {
                "agent": "Scope",
                "label": label,
                "lines": [
                    f"{piece.get('n', 0):,} comments in this slice.",
                    (
                        f"{buckets.get('pass', 0):,} explanations, "
                        f"{buckets.get('label_only', 0):,} short reasons, "
                        f"{buckets.get('stance_only', 0):,} position-only."
                    ),
                ],
            }
        )
        if yes_no:
            blocks.append(
            {
                "agent": "Stance",
                "label": label,
                "lines": [
                    (
                        f"Where the opening position is clear ({labeled:,} comments), "
                        f"{yes_share}% say yes ({stance.get('yes', 0):,}), "
                        f"{stance.get('no', 0):,} say no ({_share(stance.get('no', 0), labeled)}%), "
                        f"{stance.get('mixed', 0):,} are mixed ({_share(stance.get('mixed', 0), labeled)}%), and "
                        f"{stance.get('unsure', 0):,} are unsure ({_share(stance.get('unsure', 0), labeled)}%)."
                    )
                ],
            }
        )
        if not show_reasons:
            continue
        lines = []
        for theme in (piece.get("themes") or [])[:4]:
            if not theme.get("explanations"):
                continue
            lines.append(
                f"{theme['label']}: {theme['explanations']:,} explanations "
                f"({theme.get('share', 0)}% of explanations), "
                f"plus {theme.get('short_labels', 0):,} short labels."
            )
        if lines:
            blocks.append({"agent": "Reasons", "label": label, "lines": lines})
    if result.get("rating"):
        blocks.append({"agent": "Rating", "label": "Ratings", "lines": _rating_lines(result["rating"])})
    if result.get("mode") == "breakdown" and show_reasons:
        blocks.append({"agent": "Breakdown", "label": f"By {_noun((result.get('breakdown') or {}).get('by', 'group'))}", "lines": _breakdown_lines(result["breakdown"])})
    pieces = result.get("slices") or []
    if len(pieces) == 2 and show_reasons:
        blocks.append({"agent": "Compare", "label": "Both groups", "lines": _compare_lines(pieces)})
    mentions = result.get("mentions") or {}
    if mentions.get("groups"):
        lines = [
            f"{item['matched']:,} of {item['of']:,} comments in {_who(item['label'], mentions['topic'])} mention {mentions['topic']}."
            for item in mentions["groups"]
        ]
        blocks.append({"agent": "Mentions", "label": "All slices", "lines": lines})
    support = result.get("support") or "unknown"
    if support == "insufficient":
        evidence = "Support is insufficient. These comments do not answer the question."
    elif support == "thin":
        evidence = "Support is thin. Treat the reasons as illustrations, not a stable ranking."
    else:
        evidence = "Support is enough to summarize the leading reasons."
    if mentions.get("groups") and support != "insufficient":
        evidence += f" Figures are comments that mention {mentions['topic']}, not a counted survey answer."
    blocks.append({"agent": "Evidence", "label": "All slices", "lines": [evidence]})
    return blocks


def _rating_lines(rating: dict) -> list[str]:
    """Every rating figure the writer may use, counted in code."""
    n = rating.get("n") or 0
    if not n:
        return ["No response in this slice has a rating."]
    counts = rating.get("counts") or {}
    lines = [f"{n:,} ratings. Average rating {rating.get('average')} out of {max(rating.get('high') or 5, 5)}."]
    for value in sorted(counts):
        lines.append(f"Rating {value}: {counts[value]:,} ({_share(counts[value], n)}%).")
    if rating.get("matched") is not None:
        values = rating.get("selected") or []
        listed = " or ".join(str(value) for value in values)
        lines.append(f"Ratings of {listed}: {rating['matched']:,} of {n:,} ({_share(rating['matched'], n)}%).")
    return lines


# The base of every yes share, shown wherever a yes % is.
BASE_NOTE = "Yes % = yes answers ÷ comments that start with a clear yes, no, mixed or unsure answer."


def _clear(piece: dict) -> int:
    stance = piece.get("stance") or {}
    return sum(stance.get(name, 0) for name in ("yes", "no", "mixed", "unsure"))


def _breakdown_lines(breakdown: dict) -> list[str]:
    """Every figure a breakdown summary may use: one line per ranked group, then the small,
    cut, and missing groups. Groups under the floor carry no yes figure."""
    rows = breakdown.get("rows") or []
    ranked = sorted((row for row in rows if row.get("rank")), key=lambda row: row["rank"])
    if breakdown.get("metric") in {"comments", "average"}:
        return _count_breakdown_lines(breakdown, rows, ranked)
    lines = []
    for row in rows:
        if not row.get("rank"):
            continue
        lead = (row.get("lead") or "none clears the floor").lower()
        lines.append(
            f"{row['label']}: {row['comments']:,} comments, {row['clear']:,} clear answers, "
            f"{row['yes']:,} yes, {row['no']:,} no, {row['unsure']:,} unsure, "
            f"{row['yes_share']}% say yes and {row['no_share']}% say no, leading reason {lead}."
        )
    if ranked:
        high, low = ranked[0], ranked[-1]
        lines.append(f"Highest yes: {high['label']} ({high['yes_share']}%). Lowest yes: {low['label']} ({low['yes_share']}%).")
        if breakdown.get("by") == "year":
            ordered = sorted(ranked, key=lambda row: row["key"])
            lines.append(
                f"First year: {ordered[0]['label']} ({ordered[0]['yes_share']}%). "
                f"Last year: {ordered[-1]['label']} ({ordered[-1]['yes_share']}%)."
            )
    few = [row for row in rows if not row.get("enough")]
    if few:
        listed = ", ".join(f"{row['label']} ({row['comments']:,} comments)" for row in few)
        lines.append(f"Too few comments to rank (under {breakdown.get('min_comments', 20)}): {listed}.")
    if breakdown.get("cut"):
        lines.append(f"Not shown ({breakdown.get('max_rows')}-row limit): {', '.join(breakdown['cut'])}.")
    if breakdown.get("missing"):
        lines.append(f"{breakdown['missing']:,} comments with no campus recorded are left out.")
    if breakdown.get("caveat"):
        lines.append(breakdown["caveat"])
    return lines


def _count_breakdown_lines(breakdown: dict, rows: list[dict], ranked: list[dict]) -> list[str]:
    lines = []
    for row in rows:
        if not row.get("enough"):
            continue
        text = f"{row['label']}: {row['comments']:,} comments ({row['share']}% of comments)"
        if row.get("average") is not None:
            text += f", average rating {row['average']} from {row['ratings']:,} ratings"
        if row.get("lead"):
            text += f", leading theme {row['lead'].lower()}"
        lines.append(text + ".")
    few = [row for row in rows if not row.get("enough")]
    if few:
        listed = ", ".join(f"{row['label']} ({row['comments']:,} comments)" for row in few)
        lines.append(f"Too few comments to compare (under {breakdown.get('min_comments', 5)}): {listed}.")
    if breakdown.get("cut"):
        lines.append(f"Not shown ({breakdown.get('max_rows')}-row limit): {', '.join(breakdown['cut'])}.")
    if breakdown.get("missing"):
        lines.append(f"{breakdown['missing']:,} comments with no campus recorded are left out.")
    return lines


def _who(label: str, topic: str) -> str:
    for suffix in (f" · mentioning {topic}", f"Comments mentioning {topic}"):
        if label.endswith(suffix):
            label = label[: -len(suffix)]
    return label or "the file"


def _compare_lines(pieces: list[dict]) -> list[str]:
    left, right = pieces
    lines = []
    left_yes, right_yes = _yes_pct(left), _yes_pct(right)
    if left_yes is not None and right_yes is not None:
        lines.append(
            f"Say yes: {left['label']} {left_yes}%, {right['label']} {right_yes}%, "
            f"a gap of {_points(abs(left_yes - right_yes))}."
        )
    shared = {}
    for piece in (left, right):
        for theme in piece.get("themes") or []:
            if theme.get("explanations"):
                shared.setdefault(theme["id"], {"label": theme["label"], "focus": False, "values": {}})
                shared[theme["id"]]["values"][piece["label"]] = theme.get("share", 0)
                shared[theme["id"]]["focus"] = shared[theme["id"]]["focus"] or bool(theme.get("focus"))
    ranked = sorted(
        (item for item in shared.values() if len(item["values"]) == 2),
        key=lambda item: (not item["focus"], -sum(item["values"].values())),
    )
    for item in ranked[:2]:
        a, b = item["values"][left["label"]], item["values"][right["label"]]
        lines.append(
            f"{item['label']}: {left['label']} {a}% of explanations, {right['label']} {b}%, "
            f"a gap of {_points(abs(a - b))}."
        )
    return lines


def _points(value: int) -> str:
    return "1 point" if value == 1 else f"{value} points"


def _yes_pct(piece: dict) -> int | None:
    stance = piece.get("stance") or {}
    labeled = sum(stance.get(name, 0) for name in ("yes", "no", "mixed", "unsure"))
    if not labeled:
        return None
    return _share(stance.get("yes", 0), labeled)


def _dashboard(result: dict) -> dict | None:
    """A chart or table for count, comparison, and reason questions, titled in the survey's own words."""
    chart = _chart(result)
    if chart and profiles.active().get("wording"):
        for key in ("title", "note"):
            if chart.get(key):
                chart[key] = profiles.reword(chart[key])
    return chart


def _chart(result: dict) -> dict | None:
    """A chart or table for count, comparison, and reason questions. Refusals stay text."""
    mode = result.get("mode")
    support = result.get("support")
    if support == "insufficient" or mode not in {"stance", "compare", "themes", "breakdown", "rating"}:
        return None
    if mode == "rating":
        return _rating_chart(result.get("rating") or {})
    if mode == "breakdown":
        return _breakdown_chart(result.get("breakdown") or {})
    slices = result.get("slices") or []
    mentions = result.get("mentions") or {}
    if mode == "compare" and len(slices) >= 2:
        if mentions.get("groups") or result.get("about_reasons"):
            return _compare_table(slices[:2], support, mentions)
        return _compare_donuts(slices[:2], support)
    if mode == "stance" and slices:
        return _stance_bars(slices[0])
    if mode == "themes" and slices:
        return _reason_bars(slices[0], mentions)
    return None


def _stance_bars(piece: dict) -> dict | None:
    stance = piece.get("stance") or {}
    order = (("Yes", "yes"), ("No", "no"), ("Mixed", "mixed"), ("Unsure", "unsure"))
    labeled = sum(stance.get(key, 0) for _, key in order)
    if not labeled:
        return None
    rows = []
    for label, key in order:
        value = int(stance.get(key, 0))
        rows.append({"label": label, "value": value, "text": f"{value:,} · {_share(value, labeled)}%"})
    rows[max(range(len(rows)), key=lambda index: rows[index]["value"])]["lead"] = True
    note = f"Of {labeled:,} comments with a clear opening position."
    label = piece.get("label") or "All respondents"
    title = "How students answered" if label == "All respondents" else f"How students answered · {label}"
    return {"kind": "donut", "title": title, "note": note, "rows": rows}


def _compare_donuts(slices: list[dict], support: str) -> dict | None:
    """Two small yes/no donuts side by side, one per group, from the Stance lines."""
    groups = []
    for piece in slices:
        donut = _stance_bars(piece)
        if donut is None:
            return _compare_table(slices, support)
        groups.append({"label": piece.get("label") or "Group", "rows": donut["rows"]})
    names = [group["label"] for group in groups]
    note = "Of the comments in each group with a clear opening answer."
    if support == "thin":
        note += " One side is thin, so the gap may be the sample size."
    note += " " + BASE_NOTE

    def cell(piece: dict, name: str) -> str:
        count = int((piece.get("stance") or {}).get(name, 0))
        return f"{count:,} · {_share(count, _clear(piece))}%"

    table = {
        "columns": names,
        "rows": [
            {"label": "Clear answers", "values": [f"{_clear(piece):,}" for piece in slices]},
            {"label": "Yes", "values": [_yes_cell(piece) for piece in slices]},
            {"label": "No", "values": [cell(piece, "no") for piece in slices]},
            {"label": "Mixed", "values": [cell(piece, "mixed") for piece in slices]},
            {"label": "Unsure", "values": [cell(piece, "unsure") for piece in slices]},
        ],
    }
    return {
        "kind": "donuts",
        "title": f"How students answered: {names[0]} and {names[1]}",
        "note": note,
        "table": table,
        "groups": groups,
        "rows": [dict(row, label=f"{group['label']} · {row['label']}") for group in groups for row in group["rows"]],
    }


def _reason_bars(piece: dict, mentions: dict | None = None) -> dict | None:
    named = [theme for theme in (piece.get("themes") or []) if theme.get("explanations")]
    if not named:
        return None
    focused = [theme for theme in named if theme.get("focus")]
    ranked = sorted(named, key=lambda theme: theme["explanations"], reverse=True)
    themes = focused + [theme for theme in ranked if not theme.get("focus")]
    themes = sorted(themes[: max(4, len(focused))], key=lambda theme: theme["explanations"], reverse=True)
    lead_ids = {theme["id"] for theme in focused} or {ranked[0]["id"]}
    rows = [
        {
            "label": theme["label"],
            "value": int(theme["explanations"]),
            "text": f"{theme['explanations']:,} · {theme.get('share', 0)}%",
            "lead": theme["id"] in lead_ids,
        }
        for theme in themes
    ]
    label = piece.get("label") or "All respondents"
    if mentions and mentions.get("topic"):
        title = f"Reasons named in comments that mention {mentions['topic']}"
    elif focused:
        title = f"{focused[0]['label']} among the reasons"
        if label != "All respondents":
            title += f" · {label}"
    else:
        title = "Reasons students give" if label == "All respondents" else f"Reasons students give · {label}"
    note = "Share of explanations. A comment can name more than one reason."
    if focused:
        note += " The reason you asked about is highlighted."
    return {"kind": "bars", "title": title, "note": note, "rows": rows}


def _compare_table(slices: list[dict], support: str, mentions: dict | None = None) -> dict:
    columns = [piece.get("label") or "Group" for piece in slices]
    rows = []
    if mentions and mentions.get("groups"):
        groups = mentions["groups"][:2]
        rows.append(
            {
                "label": f"Mention {mentions['topic']}",
                "values": [f"{item['matched']:,} of {item['of']:,}" for item in groups],
            }
        )
    rows += [
        {"label": "Comments", "values": [f"{piece.get('n', 0):,}" for piece in slices]},
        {"label": "Explanations", "values": [f"{(piece.get('buckets') or {}).get('pass', 0):,}" for piece in slices]},
        {"label": "Clear answers", "values": [f"{_clear(piece):,}" for piece in slices]},
        {"label": "Yes", "values": [_yes_cell(piece) for piece in slices]},
        {"label": "No", "values": [f"{(piece.get('stance') or {}).get('no', 0):,}" for piece in slices]},
    ]
    focus_ids = []
    for piece in slices:
        for theme in piece.get("themes") or []:
            if theme.get("focus") and theme["id"] not in focus_ids:
                focus_ids.append(theme["id"])
    for theme_id in focus_ids:
        cells = []
        label = theme_id
        for piece in slices:
            theme = next((item for item in piece.get("themes") or [] if item["id"] == theme_id), None)
            if theme:
                label = theme["label"]
                cells.append(f"{theme['explanations']:,} · {theme.get('share', 0)}%")
            else:
                cells.append("0")
        rows.append({"label": label, "values": cells, "lead": True})
    rows.append({"label": "Leading reason", "values": [_lead_cell(piece) for piece in slices]})
    note = "One side is thin, so the gap may be the sample size." if support == "thin" else "Same survey item and the same hard filter on each group."
    if mentions and mentions.get("topic"):
        note += f" Each column is the comments that mention {mentions['topic']}."
    note += " " + BASE_NOTE
    title = f"Comments that mention {mentions['topic']}: " if mentions and mentions.get("topic") else "Reasons students give: "
    return {"kind": "table", "title": f"{title}{columns[0]} and {columns[1]}", "note": note, "columns": columns, "rows": rows}


def _noun(by: str) -> str:
    """The profile's own name for a grouping ("school"), else the grouping."""
    from pipeline.answer import _BREAKDOWN_NAMES

    return _BREAKDOWN_NAMES.get(by, by)


def _rating_chart(rating: dict) -> dict | None:
    """One bar per rating value; the values asked about are highlighted."""
    counts = rating.get("counts") or {}
    n = rating.get("n") or 0
    if not n:
        return None
    selected = set(rating.get("selected") or [])
    rows = [
        {
            "label": f"Rating {value}",
            "value": int(counts[value]),
            "text": f"{counts[value]:,} · {_share(counts[value], n)}%",
            "lead": value in selected if selected else counts[value] == max(counts.values()),
        }
        for value in sorted(counts)
    ]
    note = f"Of {n:,} ratings. Average {rating.get('average')}."
    if selected:
        note += " The ratings you asked about are highlighted."
    return {"kind": "bars", "title": "How people rated it", "note": note, "rows": rows}


def _count_breakdown_chart(breakdown: dict) -> dict | None:
    rows = breakdown.get("rows") or []
    by = breakdown.get("by") or "group"
    metric = breakdown.get("metric")
    average = metric == "average"
    points = []
    for row in rows:
        value = row.get("average") if average else row.get("comments")
        shown = row.get("enough") and value is not None
        points.append(
            {
                "label": row["label"],
                "value": value if shown else None,
                "comments": row["comments"],
                "enough": bool(row.get("enough")),
                "text": (f"{value} average" if average else f"{value:,} comments") if shown else "Not enough comments",
                "lead": row.get("rank") == 1,
            }
        )
    notes = []
    few = [point["label"] for point in points if not point["enough"]]
    if few:
        notes.append(f"Too few comments to show: {', '.join(few)}.")
    if breakdown.get("cut"):
        notes.append(f"{len(breakdown['cut']):,} more groups are not shown.")
    title = f"Average rating, by {_noun(by)}" if average else f"Comments, by {_noun(by)}"
    columns = ["Comments", "Share"] + (["Average rating"] if average else []) + ["Leading theme"]
    table_rows = []
    for row in rows:
        values = [f"{row['comments']:,}", f"{row['share']}%"]
        if average:
            values.append(str(row["average"]) if row.get("average") is not None else "—")
        values.append(row.get("lead") or "—")
        table_rows.append({"label": row["label"], "values": values})
    kind = "line" if by == "year" else "bars"
    counted = [point["value"] for point in points if point["value"] is not None]
    scale = 5 if average else max(counted or [1])
    chart = {"kind": kind, "title": title, "note": " ".join(notes), "unit": "average" if average else "comments",
             "max": max(scale, 5) if average else scale, "rows": points if kind == "line" else [
        point for point in points if point["value"] is not None
    ], "table": {"columns": columns, "rows": table_rows}}
    return chart


def _breakdown_chart(breakdown: dict) -> dict | None:
    """A bar per group (college, level, campus) or a line by year, plus the counts table.
    Every figure is a Breakdown line in the packet."""
    rows = breakdown.get("rows") or []
    if not rows:
        return None
    if breakdown.get("metric") in {"comments", "average"}:
        return _count_breakdown_chart(breakdown)
    by = breakdown.get("by") or "group"
    points = []
    for row in rows:
        if row.get("enough") and row.get("yes_share") is not None:
            text = f"{row['yes_share']}% of clear answers"
        else:
            text = "Not enough comments"
        points.append(
            {
                "label": row["label"],
                "value": row.get("yes_share") if row.get("enough") else None,
                "yes_share": row.get("yes_share"),
                "no_share": row.get("no_share"),
                "comments": row["comments"],
                "enough": bool(row.get("enough")),
                "text": text,
            }
        )
    few = [point["label"] for point in points if not point["enough"]]
    notes = []
    if by == "year":
        kind = "line"
        counted = [point for point in points if point["value"] is not None]
        if counted:
            first, last = counted[0], counted[-1]
            notes.append(f"{first['label']}: {first['value']}%. {last['label']}: {last['value']}%.")
        if few:
            notes.append(f"Too few comments to show: {', '.join(few)}.")
    else:
        kind = "groupbars"
        notes.append("Red is yes, black is no, grey is mixed or unsure, among comments with a clear opening answer.")
        if few:
            notes.append("Groups with too few comments are listed last, with no bar.")
    notes.append(BASE_NOTE)
    if breakdown.get("caveat"):
        notes.append(breakdown["caveat"])
    if breakdown.get("missing"):
        notes.append(f"{breakdown['missing']:,} comments with no campus recorded are left out.")
    if breakdown.get("more"):
        notes.append(f"{breakdown['more']:,} more groups are not shown: {', '.join(breakdown.get('cut') or [])}.")
    table_rows = []
    for row in rows:
        if row.get("enough"):
            values = [
                f"{row['comments']:,}", f"{row['clear']:,}", f"{row['yes']:,}", f"{row['no']:,}", f"{row['unsure']:,}",
                f"{row['yes_share']}% of clear answers" if row.get("yes_share") is not None else "—", row.get("lead") or "—",
            ]
        else:
            values = [f"{row['comments']:,}", f"{row.get('clear') or 0:,}", "—", "—", "—", "Not enough comments", "—"]
        table_rows.append({"label": row["label"], "values": values})
    return {
        "kind": kind,
        "title": f"Share of students saying yes, by {_noun(by)}",
        "note": " ".join(notes),
        "rows": points,
        "table": {
            "columns": ["Comments", "Clear answers", "Yes", "No", "Unsure", "Yes share", "Leading reason"],
            "rows": table_rows,
        },
    }


def _yes_cell(piece: dict) -> str:
    stance = piece.get("stance") or {}
    labeled = sum(stance.get(name, 0) for name in ("yes", "no", "mixed", "unsure"))
    yes = int(stance.get("yes", 0))
    if not labeled:
        return f"{yes:,}"
    return f"{yes:,} · {_share(yes, labeled)}% of clear answers"


def _lead_cell(piece: dict) -> str:
    named = [theme for theme in piece.get("themes") or [] if theme.get("explanations")]
    if not named:
        return "—"
    lead = max(named, key=lambda theme: theme["explanations"])
    return f"{lead['label']} · {lead['explanations']:,}"


def _share(part: int, whole: int) -> int:
    return percent(part, whole)


def _quote_meta(quote: dict) -> str:
    """Level · college · year · #id, as in "Undergraduate · Bouve College of Hlth Sciences · 2024 · #6910"."""
    bits = [str(quote[key]) for key in ("level", "college", "year") if quote.get(key)]
    return " · ".join(bits + [f"#{quote['id']}"])


def _quote_out(quote: dict, group: str) -> dict:
    out = {key: quote.get(key) for key in ("id", "text", "year", "college", "level", "campus", "words")}
    out["group"] = group
    out["meta"] = _quote_meta(quote)
    return out


def _quotes(result: dict) -> list[dict]:
    """Up to three quotations; a comparison or breakdown takes turns so every group appears,
    each labeled with its group and drawn from inside it."""
    rows = (result.get("breakdown") or {}).get("rows") or []
    if result.get("mode") == "breakdown" and any(row.get("quotes") for row in rows):
        ranked = sorted((row for row in rows if row.get("quotes")), key=lambda row: row.get("rank") or 999)
        return [_quote_out(row["quotes"][0], row["label"]) for row in ranked]
    pools = []
    for piece in result.get("slices") or []:
        pool = [_quote_out(quote, piece.get("label") or "") for quote in piece.get("quotes") or []]
        if pool:
            pools.append(pool)
    limit = max(3, len(pools))
    chosen = []
    while len(chosen) < limit and any(pools):
        for pool in pools:
            if pool and len(chosen) < limit:
                chosen.append(pool.pop(0))
    return chosen


def chat_title(question: str, answer: str, settings: dict) -> str | None:
    """A short sidebar name, written once the chat has been saved. One retry."""
    if not (settings.get("api_key") or "").strip():
        return None
    user = "Question:\n" + question.strip() + "\n\nAnswer:\n" + (answer or "").strip()[:600]
    try:
        text = _ask(TITLE, user, settings, max_tokens=32, timeout=45)
    except Exception:  # noqa: BLE001 — keep the question text when both tries fail
        return None
    return _tidy_title(text)


def _complete(message: str, packet: dict, settings: dict, extra: str = "") -> str:
    user = "Question:\n" + message + "\n\nPacket:\n" + json.dumps(packet, ensure_ascii=False) + extra
    return _ask(system_prompt(), user, settings, max_tokens=300, timeout=180)


def _ask(system: str, user: str, settings: dict, *, max_tokens: int, timeout: int) -> str:
    last: Exception | None = None
    for attempt in range(2):
        try:
            return _post(system, user, settings, max_tokens=max_tokens, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 — the second try is the retry
            last = exc
            if attempt == 0 and _retry_pause(exc):
                time.sleep(8)
    raise last if last else RuntimeError("The LLM did not respond.")


def _retry_pause(exc: Exception) -> bool:
    """A cold model asks the caller to wait. A dead host should fail without the pause."""
    text = str(exc).lower()
    return "starting" in text or "wait a moment" in text


def is_local(base: str) -> bool:
    host = urllib.parse.urlparse(base or "").hostname or ""
    return host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def is_gemini(base: str) -> bool:
    return "generativelanguage.googleapis.com" in (base or "")


def _post(system: str, user: str, settings: dict, *, max_tokens: int, timeout: int, temperature: float = 0.2) -> str:
    base = (settings.get("base_url") or "https://api.openai.com/v1").rstrip("/")
    model = settings.get("model") or "gpt-4o-mini"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if "dashlab" in base:
        # Dash-only: turn off the model's hidden reasoning pass.
        payload["think"] = False
    elif is_gemini(base):
        # Gemini thinks before it answers; keep that short and leave room for the reply.
        payload["reasoning_effort"] = "low"
        payload["max_tokens"] = max_tokens + 1024
    if is_local(base):
        # The first call to a local server loads the model into memory.
        timeout = max(timeout, 300)
    request = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {settings['api_key']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:240]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    return _message_text(body)


def _tidy_title(text: str) -> str | None:
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = " ".join(line.split()).strip(" \"'`“”")
    if line.endswith("."):
        line = line[:-1].rstrip()
    if len(line) < 3:
        return None
    if len(line) > 60:
        line = line[:57].rstrip() + "…"
    return line


def _message_text(body: dict) -> str:
    if body.get("error"):
        raise RuntimeError(str(body["error"])[:240])
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
    message = body.get("message")
    if isinstance(message, dict):
        content = str(message.get("content") or "").strip()
        if content:
            return content
    if isinstance(message, str) and message.strip():
        return message.strip()
    raise RuntimeError("The LLM response did not include a summary.")
