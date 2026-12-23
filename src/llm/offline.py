"""Demo mode: simple written rules in place of a language model. It understands far less than a real model."""

from __future__ import annotations

import re

import pandas as pd

from src.checks.claims import Claim
from src.data.loading import column_kinds, is_binary, level_text
from src.llm.planner import Plan, complete
from src.tools.base import ToolError, ToolResult
from src.tools.describe import MAX_GROUPS

AUTHOR = "Demo rules (no AI)"
WHY = re.compile(r"\b(why|caus\w+|because|should|effects? of|impacts?|makes?|improves?)\b", re.IGNORECASE)
FUTURE = re.compile(r"\b(tomorrow|next (week|month|year)|forecast|in the future|(?:19|20)\d\d)\b", re.IGNORECASE)
PREDICT = re.compile(r"\b(predict\w*|estimate|classify|guess|tell which)\b", re.IGNORECASE)
DESCRIBE = re.compile(r"\b(describe|average|typical|usual|how many|how much|most common|look like|distribution|median|spread)\b", re.IGNORECASE)


def _stem(word: str) -> str:
    word = word.lower()
    for ending in ("ing", "ies", "ed", "es", "s", "e"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[: -len(ending)]
    return word


def mentioned(frame: pd.DataFrame, question: str) -> list[str]:
    """Columns the question names, in the order they appear."""
    words = [_stem(w) for w in re.findall(r"[A-Za-z0-9]+", question)]
    spots = {}
    for name, kind in column_kinds(frame).items():
        if kind not in {"number", "category"}:
            continue
        parts = [_stem(w) for w in re.findall(r"[A-Za-z0-9]+", str(name))]
        hits = [words.index(p) for p in parts if p in words]
        if hits and len(hits) >= len(parts) / 2:
            spots[name] = (min(hits), -len(hits) / len(parts), set(hits))
        elif kind == "category":
            levels = {_stem(level_text(v)) for v in frame[name].dropna().unique()} - {"yes", "no", "unknown", "other"}
            found = [words.index(x) for x in levels if x in words]
            if found:
                spots[name] = (min(found), 0, set(found))
    # "housing loan" fully names housing_loan, so it should not also half-match personal_loan.
    full = {i for n, (_, share, used) in spots.items() if share == -1 for i in used}
    spots = {n: s for n, s in spots.items() if s[1] in (-1, 0) or not s[2] <= full}
    return sorted(spots, key=lambda n: spots[n][:2])


def _decline(reason: str, why: str) -> Plan:
    return Plan(False, why=why, decline=reason, author=AUTHOR)


def plan_offline(frame: pd.DataFrame, question: str) -> Plan:
    years = {level_text(v) for c in frame for v in frame[c].dropna().unique()[:MAX_GROUPS]}
    if WHY.search(question):
        return _decline("cause_or_advice", "The question uses cause, reason or advice words.")
    if (hit := FUTURE.search(question)) and hit.group() not in years:
        return _decline("future_or_other_place", f"The question mentions “{hit.group()}”, which this data does not cover.")
    columns, kinds = mentioned(frame, question), column_kinds(frame)
    if not columns:
        return _decline("not_in_data", "No column name matches the words in the question.")

    def grouping(c: str) -> bool:
        return kinds[c] == "category" or frame[c].nunique() <= MAX_GROUPS

    if verb := PREDICT.search(question):
        after = mentioned(frame, question[verb.end():])
        target = (after or columns)[0]
        named = tuple(c for c in after[1:] if c != target)
        tool = "classification" if kinds[target] == "category" or is_binary(frame[target]) else "regression"
        tries = [Plan(True, tool, target, named, f"The question asks to predict {target}.", author=AUTHOR)]
    elif len(columns) == 1 or DESCRIBE.search(question):
        numbers = [c for c in columns if kinds[c] == "number"]
        target = (numbers or columns)[0]
        group = tuple(c for c in columns if c != target and kinds[target] == "number" and grouping(c))[:1]
        tries = [Plan(True, "summarize", target, group, f"The question asks what {target} looks like.", author=AUTHOR)]
    else:
        a, b = columns[:2]
        if kinds[a] == kinds[b] == "number":
            tries = [Plan(True, "correlate", a, (b,), f"{a} and {b} are both numbers.", author=AUTHOR)]
        elif "number" in (kinds[a], kinds[b]):
            number, group = (a, b) if kinds[a] == "number" else (b, a)
            tries = [Plan(True, "compare_groups", number, (group,), f"{number} is a number and {group} makes groups.", author=AUTHOR)]
        else:
            outcome, group = (a, b) if is_binary(frame[a]) and not is_binary(frame[b]) else (b, a)
            tries = [Plan(True, "compare_rates", outcome, (group,), f"{outcome} and {group} are both categories.", author=AUTHOR)]
    try:
        return complete(frame, tries[0])
    except ToolError as exc:
        return _decline("not_in_data", f"The demo rules could not build a valid plan. {exc}")


def explain_offline(result: ToolResult) -> list[Claim]:
    """Template sentences. They pass through the same checker as a model's words."""
    keys = {f.key: f for f in result.facts}
    claims = [Claim(result.headline, tuple(keys))]
    if result.significant is False:
        claims.append(Claim("That is not proof that there is no difference or link. It means this data cannot tell it apart from chance."))
    elif {"ci_low", "ci_high"} <= set(keys):
        low, high = keys["ci_low"].display, keys["ci_high"].display
        what = "true correlation" if result.tool == "correlate" else "true difference"
        claims.append(Claim(f"Allowing for chance, the {what} plausibly lies between {low} and {high} (95% interval).", ("ci_low", "ci_high")))
    if result.significant:
        claims.append(Claim("This shows a pattern in the data. It does not show that one thing causes the other."))
    if result.beats_baseline is False:
        claims.append(Claim("Any advantage was missing or did not hold up in every check, so Stu would not rely on this prediction."))
    return claims
