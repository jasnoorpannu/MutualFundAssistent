"""Run the JSONL evaluation set against the assistant."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.config import settings
from src.generation.answerer import Answerer
from src.market.mock_adapter import MockAdapter


def _load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_eval(use_mock: bool = True, path: Path | None = None) -> str:
    cases = _load_cases(path or settings.eval_path)
    answerer = Answerer(adapter=MockAdapter() if use_mock else None, llm=False)
    counts: Counter = Counter()
    failures: list[str] = []

    for case in cases:
        answer = answerer.answer(case["query"])
        parsed = answer.parsed
        counts["total"] += 1

        expected_house = case.get("expected_fund_house")
        if expected_house:
            counts["fund_house_total"] += 1
            if parsed.fund_house == expected_house:
                counts["fund_house_correct"] += 1
            else:
                failures.append(f"{case['id']}: fund house {parsed.fund_house!r} != {expected_house!r}")

        expected_company = case.get("expected_company")
        if expected_company:
            counts["company_total"] += 1
            if parsed.company == expected_company:
                counts["company_correct"] += 1
            else:
                failures.append(f"{case['id']}: company {parsed.company!r} != {expected_company!r}")

        expected_intent = case.get("expected_intent")
        if expected_intent:
            counts["intent_total"] += 1
            if parsed.intent == expected_intent:
                counts["intent_correct"] += 1
            else:
                failures.append(f"{case['id']}: intent {parsed.intent!r} != {expected_intent!r}")

        expected_period = case.get("expected_period")
        if expected_period:
            counts["period_total"] += 1
            if parsed.period == expected_period:
                counts["period_correct"] += 1
            else:
                failures.append(f"{case['id']}: period {parsed.period!r} != {expected_period!r}")

        expected_status = case.get("expected_quote_status")
        if expected_status:
            counts["quote_status_total"] += 1
            status = answer.quotes[0].status if answer.quotes else "none"
            if status == expected_status:
                counts["quote_status_correct"] += 1
            else:
                failures.append(f"{case['id']}: quote status {status!r} != {expected_status!r}")

        expected_behavior = case.get("expected_behavior")
        if expected_behavior == "clarify":
            counts["clarify_total"] += 1
            if parsed.needs_clarification:
                counts["clarify_correct"] += 1
            else:
                failures.append(f"{case['id']}: expected clarification")

        keywords = case.get("expected_keywords", [])
        if keywords:
            counts["keywords_total"] += 1
            text = answer.text.lower()
            missing = [word for word in keywords if word.lower() not in text]
            if not missing:
                counts["keywords_correct"] += 1
            else:
                failures.append(f"{case['id']}: missing keywords {missing}")

        # Groundedness: every numeric token in the answer must exist in supplied context.
        import re

        context_text = case["query"]
        if answer.context:
            context_text += " " + " ".join(source["text"] for source in answer.context.contexts)
            context_text += " " + " ".join(json.dumps(q.to_dict()) for q in answer.context.quotes)
            context_text += " " + answer.context.facts
        allowed = {f"{float(n):.2f}" for n in re.findall(r"\d+(?:\.\d+)?", context_text)}
        used = {f"{float(n):.2f}" for n in re.findall(r"\d+(?:\.\d+)?", answer.text)}
        counts["grounded_total"] += 1
        if used <= allowed:
            counts["grounded_correct"] += 1
        else:
            failures.append(f"{case['id']}: ungrounded numbers {sorted(used - allowed)}")

    lines = ["EVALUATION REPORT", "=" * 60, f"Cases: {counts['total']}"]
    for label, total_key, correct_key in [
        ("Fund-house identification", "fund_house_total", "fund_house_correct"),
        ("Company identification", "company_total", "company_correct"),
        ("Intent classification", "intent_total", "intent_correct"),
        ("Period extraction", "period_total", "period_correct"),
        ("Market-data status", "quote_status_total", "quote_status_correct"),
        ("Ambiguity handling", "clarify_total", "clarify_correct"),
        ("Answer keywords", "keywords_total", "keywords_correct"),
        ("Numeric groundedness", "grounded_total", "grounded_correct"),
    ]:
        total = counts[total_key]
        if total:
            lines.append(f"{label:28s} {counts[correct_key]}/{total} ({counts[correct_key]/total:.0%})")

    if failures:
        lines.extend(["", f"FAILURES ({len(failures)})", "-" * 60])
        lines.extend(failures)
    else:
        lines.append("\nAll checks passed.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_eval())
