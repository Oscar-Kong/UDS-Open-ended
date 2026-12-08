"""Compare the rule parser, the LLM planner, and the hybrid on varied questions.

    python3 scripts/compare_planner.py                 # plans, scores, latency
    python3 scripts/compare_planner.py --runs 3        # repeat planner calls to see drift
    python3 scripts/compare_planner.py --summaries 12  # also score live LLM summaries (hybrid)
    python3 scripts/compare_planner.py --fallback      # prove a dead endpoint keeps the rule answer

Writes the full record to /tmp/planner/compare.json. Never prints the key.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app import load_settings  # noqa: E402
from pipeline.answer import answer  # noqa: E402
from pipeline.chat import _dashboard  # noqa: E402
from pipeline.corpus import load  # noqa: E402
from pipeline.planner import can_replace, needs_plan, plan_question  # noqa: E402
from planner_questions import QUESTIONS  # noqa: E402

OUT = Path("/tmp/planner")


def view(result: dict) -> dict:
    slices = result.get("slices") or []
    chart = _dashboard(result) if not result.get("error") else None
    focus = sorted({t["id"] for s in slices for t in s.get("themes") or [] if t.get("focus")})
    return {
        "mode": result.get("mode"),
        "support": result.get("support"),
        "basis": result.get("basis"),
        "slices": [s.get("label") for s in slices],
        "focus": focus,
        "chart": (chart or {}).get("title"),
        "note": (result.get("note") or "")[:90],
        "mentions": [(g["label"], g["matched"]) for g in (result.get("mentions") or {}).get("groups") or []],
    }


def score(v: dict, expect: dict) -> float:
    refused = v["mode"] == "unsupported"
    if expect.get("refuse"):
        return 1.0 if refused else 0.0
    if refused:
        return 0.0
    checks = []
    if "mode" in expect:
        checks.append(v["mode"] == expect["mode"])
    labels = " | ".join(v["slices"]).lower()
    for group in expect.get("groups", []):
        checks.append(group.lower() in labels)
    for theme in expect.get("themes", []):
        checks.append(theme in v["focus"])
    if "basis" in expect:
        checks.append(v["basis"] == expect["basis"])
    if not expect.get("basis") and v["basis"] == "mentions":
        checks.append(False)
    return sum(checks) / len(checks) if checks else 1.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summaries", type=int, default=0)
    parser.add_argument("--fallback", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    records = load()
    OUT.mkdir(exist_ok=True)
    questions = list(QUESTIONS)

    if args.fallback:
        return fallback(records, questions, settings)

    rules = {q: answer(records, q) for q in questions}

    calls = [(q, run) for run in range(args.runs) for q in questions]
    gate = threading.Lock()
    last = [0.0]

    def throttled(item):
        # Dash allows 60 requests a minute per key, shared with the live demo.
        with gate:
            wait = last[0] + 1.25 - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            last[0] = time.monotonic()
        return item, plan_question(item[0], settings)

    with ThreadPoolExecutor(args.workers) as pool:
        planned = list(pool.map(throttled, calls))

    rows = []
    latencies, failures, drops = [], [], []
    cache: dict[str, dict] = {}
    worst: dict[str, dict] = {}
    for (q, run), (plan, meta) in planned:
        if plan is not None:
            latencies.append(meta["seconds"])
        if plan is None:
            failures.append((q, meta["error"]))
        for item in meta["dropped"]:
            drops.append((q, item))
        key = q + json.dumps(plan, sort_keys=True)
        if plan and key not in cache:
            cache[key] = view(answer(records, q, plan=plan))
        rv = view(rules[q])
        lv = cache.get(key)
        trigger = needs_plan(q, rules[q])
        hv = lv if (trigger and lv and can_replace(rules[q], plan)) else rv
        expect = QUESTIONS[q]
        low = worst.setdefault(q, {"llm": 1.0, "hybrid": 1.0})
        low["llm"] = min(low["llm"], score(lv or rv, expect))
        low["hybrid"] = min(low["hybrid"], score(hv, expect))
        if run:
            continue
        rows.append(
            {
                "question": q,
                "rules": rv,
                "llm": lv,
                "plan": plan,
                "dropped": meta["dropped"],
                "trigger": trigger,
                "scores": {
                    "rules": score(rv, expect),
                    "llm": score(lv, expect) if lv else score(rv, expect),
                    "hybrid": score(hv, expect),
                },
            }
        )

    # Drift across runs: does the same question get the same plan?
    drift = 0
    if args.runs > 1:
        by_q: dict[str, set] = {}
        for (q, _), (plan, _) in planned:
            if plan is not None:
                by_q.setdefault(q, set()).add(json.dumps(plan, sort_keys=True))
        drifted = [q for q, plans in by_q.items() if len(plans) > 1]
        drift = len(drifted)
        for q in drifted:
            print("drift:", q)
            for item in sorted(by_q[q]):
                print("    ", {k: v for k, v in json.loads(item).items() if v})

    def tally(a: str, b: str) -> tuple[int, int, int]:
        win = sum(1 for r in rows if r["scores"][a] > r["scores"][b])
        loss = sum(1 for r in rows if r["scores"][a] < r["scores"][b])
        return win, loss, len(rows) - win - loss

    print(f"{'score':>17}  rules  llm  hyb  trig  question")
    for r in rows:
        s = r["scores"]
        mark = "*" if r["trigger"] else " "
        print(f"{'':>17}  {s['rules']:.2f}  {s['llm']:.2f}  {s['hybrid']:.2f}   {mark}   {r['question'][:70]}")
    print()
    for name in ("rules", "llm", "hybrid"):
        print(f"{name:7} mean score {statistics.mean(r['scores'][name] for r in rows):.3f}  "
              f"perfect {sum(1 for r in rows if r['scores'][name] == 1)}/{len(rows)}")
    rule_score = {r["question"]: r["scores"]["rules"] for r in rows}
    for name in ("llm", "hybrid"):
        bad = [q for q, low in worst.items() if low[name] < rule_score[q]]
        print(f"{name:7} worst run over {args.runs}: perfect {sum(1 for low in worst.values() if low[name] == 1)}/{len(rows)}, "
              f"below rules on {len(bad)}" + (f" ({'; '.join(b[:40] for b in bad)})" if bad else ""))
    w, l, t = tally("llm", "rules")
    print(f"LLM vs rules:    LLM better {w}, rules better {l}, tie {t}")
    w, l, t = tally("hybrid", "rules")
    print(f"hybrid vs rules: hybrid better {w}, rules better {l}, tie {t}")
    w, l, t = tally("hybrid", "llm")
    print(f"hybrid vs LLM:   hybrid better {w}, LLM better {l}, tie {t}")
    for r in rows:
        rm, lm = r["rules"]["mentions"], (r["llm"] or {}).get("mentions")
        if rm and lm and rm[0][0] == lm[0][0] and rm != lm:
            print(f"MENTION COUNT MISMATCH {r['question'][:50]}: rules {rm} llm {lm}")
    print(f"hybrid trigger fired on {sum(r['trigger'] for r in rows)}/{len(rows)} questions")
    lat = sorted(latencies)
    print(f"planner latency over {len(lat)} successful calls: median {statistics.median(lat):.2f}s, "
          f"p90 {lat[int(0.9 * (len(lat) - 1))]:.2f}s, max {lat[-1]:.2f}s")
    print(f"planner failures (fallback to rules): {len(failures)}/{len(calls)}")
    for q, error in failures[:8]:
        print(f"    {q[:60]}: {error[:80]}")
    print(f"fields dropped by validation: {len(drops)}")
    for q, item in drops:
        print(f"    {q[:60]}: {item}")
    if args.runs > 1:
        print(f"questions whose plan changed across {args.runs} runs: {drift}/{len(questions)}")

    summaries = []
    if args.summaries:
        summaries = live_summaries(records, rows, settings, args.summaries)

    (OUT / "compare.json").write_text(
        json.dumps({"rows": rows, "latency": latencies, "failures": failures, "drops": drops, "summaries": summaries},
                   indent=1, default=str),
        encoding="utf-8",
    )
    return 0


def live_summaries(records, rows, settings, count: int) -> list[dict]:
    """Full chat.reply with the hybrid planner on the questions where it changes the answer, plus refusals."""
    from pipeline.chat import reply

    picked = [r["question"] for r in rows if r["trigger"]][:count]
    hybrid = {**settings, "planner": "hybrid"}
    out = []
    print(f"\nlive summaries (planner=hybrid) on {len(picked)} questions")
    for q in picked:
        started = time.monotonic()
        outcome = reply(records, q, hybrid)
        seconds = round(time.monotonic() - started, 1)
        acc = outcome.get("accuracy") or {}
        failed = [c["label"] for c in acc.get("checks") or [] if not c["ok"]]
        status = "pass" if acc.get("ok") else "FAIL " + ",".join(failed)
        planner = (outcome.get("planner") or {}).get("used")
        print(f"  {status:22} {outcome.get('source'):6} plan={planner!s:5} {seconds:5}s  {q[:60]}")
        out.append({"question": q, "text": outcome.get("text"), "accuracy": acc, "source": outcome.get("source"),
                    "planner": outcome.get("planner"), "seconds": seconds})
    ok = sum(1 for item in out if (item["accuracy"] or {}).get("ok"))
    print(f"  {ok}/{len(out)} summaries pass numbers, quotations, and slice checks")
    return out


def fallback(records, questions, settings) -> int:
    """A dead endpoint, a bad key, and a junk reply must all leave the rule answer in place."""
    from unittest import mock

    from pipeline import chat
    from pipeline.chat import reply

    cases = {
        "unreachable host": {**settings, "base_url": "http://127.0.0.1:9/v1", "planner": "hybrid"},
        "bad key": {**settings, "api_key": "invalid-key", "planner": "hybrid"},
    }
    sample = [q for q in questions if needs_plan(q, answer(records, q))][:5]
    bad = 0
    for name, broken in cases.items():
        for q in sample:
            plan, meta = plan_question(q, broken, timeout=5)
            same = plan is None
            print(f"  {name:16} plan=None:{same}  {meta['seconds']:.2f}s  {q[:50]}")
            bad += not same
    real_post = chat._post
    for junk in ("I think the answer is co-op.", '{"mode": "compare", "colleges": ["Harvard"], "themes": ["vibes"]}'):
        with mock.patch.object(chat, "_post", lambda *a, **k: junk):
            plan, meta = plan_question("how do khoury and enginering students compare", settings)
        print(f"  junk reply -> plan={plan and {k: v for k, v in plan.items() if v}} dropped={meta['dropped']} error={meta['error']!r}")
    assert chat._post is real_post
    # End to end: planner fails, then the summary call is skipped too (no key path) so the reply is the rule answer.
    q = sample[0]
    outcome = reply(records, q, {"api_key": "", "planner": "hybrid"})
    rule = answer(records, q)
    print(f"  no-key reply source={outcome['source']} headline matches rules: {outcome['text'] == rule['headline']}")
    print("fallback OK" if not bad else f"fallback FAILED on {bad} calls")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
