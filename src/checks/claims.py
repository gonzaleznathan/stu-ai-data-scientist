"""Check a written explanation against the computed results.

Every number must match a computed fact. Wording is checked too: unsupported cause-and-effect language, and
statements about significance or model quality that contradict the result. This catches wrong numbers reliably.
It does not prove a sentence is a fair summary, which is why Stu's own computed headline is always shown as well.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.tools.base import Fact, ToolResult

NUMBER = re.compile(r"(?<![\w.])([-−]?)(\d[\d,]*(?:\.\d+)?|\.\d+)(\s?%|\s?percentage points?|\s?percent\b)?(?![\w])")
WORDS = dict(zip("two three four five six seven eight nine ten eleven twelve".split(), range(2, 13), strict=True))
WORD_NUMBER = re.compile(rf"\b({'|'.join(WORDS)})\b(?!-)(?!\s+(?:columns?|variables?|measurements?|numbers?|things?|values?))", re.IGNORECASE)
DERIVED = re.compile(r"\b(twice|double[sd]?|triple[sd]?|half|thrice|threefold|twofold)\b", re.IGNORECASE)
NEGATIVE = re.compile(r"\b(not|no|cannot|never|without|neither|nor|unclear|insufficient)\b|n['’]t\b", re.IGNORECASE)
APPROXIMATE = re.compile(r"\b(about|around|roughly|nearly|almost|approximately|over|just under)\b|~", re.IGNORECASE)
DOWNWARD = re.compile(r"\b(negative\w*|lower|less|fewer|decreas\w+|declin\w+|drop\w*|smaller|reduc\w+|minus|below|worse|difference|lighter|shorter)\b", re.IGNORECASE)
CAUSAL = re.compile(
    r"\b(caus(e|es|ed|ing)|leads? to|led to|results? in|because of|due to|impact(s|ed|ing)?|affect(s|ed|ing)?|influenc(e|es|ed|ing)|"
    r"improv(e|es|ed|ing)|boost(s|ed|ing)?|makes?|drives?|effect of|(has|have|had) an? (\w+ )?effect)\b", re.IGNORECASE)
SAFE_LEVELS = re.compile(r"^(?!(?:yes|no|one|two|a|i|other|true|false|\d+)$).{2,}$", re.IGNORECASE)


@dataclass(frozen=True)
class Claim:
    text: str
    facts: tuple[str, ...] = ()


@dataclass
class CheckedClaim:
    text: str
    matched: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    wrong_numbers: int = 0  # numbers that match nothing, or belong to a different group
    miscited: int = 0  # real results, attached to the wrong source

    @property
    def ok(self) -> bool:
        return not self.problems


def _matches(sign: str, digits: str, unit: str, fact: Fact, sentence: str) -> bool:
    value, decimals = float(digits.replace(",", "")), len(digits.partition(".")[2])
    if fact.kind == "p":
        if fact.value < 0.001 and re.search(r"<|less than|below|under|smaller than", sentence):
            return value in {0.001, 0.01, 0.05} and not unit
        return not unit and abs(value - fact.value) <= 0.5 * 10**-decimals and value > 0
    if "%" in unit or "percent" in unit:
        if fact.kind not in {"percent", "points"}:
            return False
    if sign and fact.value > 0:
        return False
    if fact.value < 0 and not sign and not DOWNWARD.search(sentence):
        return False
    truth = abs(fact.value)
    if fact.kind == "count":
        exact = value == truth
    else:
        exact = abs(value - truth) <= 0.5 * 10**-decimals * 1.0001 and abs(value - truth) <= 0.05 * max(truth, 1e-9)
    # "about 5,100" for 5,076 is fine: two or more significant digits, and the sentence says it is approximate.
    zeros = len(digits.replace(",", "")) - len(digits.replace(",", "").rstrip("0")) if decimals == 0 else 0
    rounded = bool(zeros and APPROXIMATE.search(sentence) and abs(value - truth) <= 0.5 * 10**zeros and abs(value - truth) <= 0.02 * truth)
    return exact or rounded


def _level(fact: Fact) -> str | None:
    found = re.fullmatch(r"(?:mean|median|n|rate|count|percent)\[(.+)\]", fact.key)
    return found.group(1) if found else None


def _wrong_group(fact: Fact, start: int, end: int, sentence: str, levels: list[str]) -> bool:
    """True when the group named next to the number is not the group the number belongs to."""
    level = _level(fact)
    if level is None or "respectively" in sentence.lower() or not all(SAFE_LEVELS.match(x) for x in levels):
        return False
    spots = [(m.start(), m.end(), x) for x in levels for m in re.finditer(rf"\b{re.escape(x)}", sentence, re.IGNORECASE)]
    if not spots:
        return False
    before = max((s for s in spots if s[1] <= start), default=None)
    after = min((s for s in spots if s[0] >= end), default=None)
    return level not in {s[2] for s in (before, after) if s}


def _mask(text: str, names: list[str]) -> str:
    """Hide column and group names so digits inside them are not read as results."""
    for name in sorted((n for n in names if re.search(r"\d", n)), key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(name)}(?![\w%])", lambda m: "_" * len(m.group()), text)
    text = re.sub(r"\b95\s?%(?=[^.]*\b(confiden|interval))", "____", text)
    text = re.sub(r"\b5(?=-fold)", "_", text)
    return re.sub(r"\b0?\.05\b(?=[^.]*\b(level|threshold|cut-?off))", "____", text)


def check_claim(claim: Claim, result: ToolResult, names: list[str] | None = None) -> CheckedClaim:
    """`names` are column and group names that may contain digits, such as the year 2011."""
    checked = CheckedClaim(claim.text)
    text = _mask(claim.text, names or [])
    levels = sorted({x for f in result.facts if (x := _level(f))})
    known = {f.key for f in result.facts}
    if {"q1", "q3"} <= known:  # "25% are below 39.2" restates a percentile
        text = re.sub(r"\b(25|50|75)\s?(%|percent\b)", lambda m: "_" * len(m.group()), text)
    cited = [f for f in result.facts if f.key in claim.facts]
    for key in claim.facts:
        if key not in known:
            checked.problems.append(f"It cites a result that does not exist: “{key}”.")

    def settle(shown: str, hits: list[Fact], start: int, end: int) -> None:
        right = [f for f in hits if not _wrong_group(f, start, end, claim.text, levels)]
        if any(f in cited for f in right):
            checked.matched.append(shown)
        elif right:
            checked.miscited += 1
            checked.problems.append(f"{shown} is a real result ({right[0].label}), but not the one this sentence cites.")
        elif hits:
            checked.wrong_numbers += 1
            checked.problems.append(f"{shown} is a real result, but it belongs to a different group ({hits[0].label}).")
        else:
            checked.wrong_numbers += 1
            checked.problems.append(f"{shown} does not match any computed result.")

    for m in NUMBER.finditer(text):
        sign, digits, unit = m.group(1), m.group(2).rstrip(","), m.group(3) or ""
        settle(claim.text[m.start():m.end()].strip().rstrip(","),
               [f for f in result.facts if _matches(sign, digits, unit, f, claim.text)], m.start(), m.end())
    for m in WORD_NUMBER.finditer(text):
        hits = [f for f in result.facts if f.kind == "count" and f.value == WORDS[m.group(1).lower()]]
        if hits:
            checked.matched.append(m.group())
        else:
            checked.wrong_numbers += 1
            checked.problems.append(f"“{m.group()}” does not match any computed count.")
    for m in DERIVED.finditer(text):
        checked.wrong_numbers += 1
        checked.problems.append(f"“{m.group()}” is a comparison Stu did not compute.")

    negative = bool(NEGATIVE.search(text))
    if CAUSAL.search(text.replace("effect size", "")) and not negative:
        checked.problems.append("It suggests cause and effect, which this data cannot show.")
    says_significant = re.search(r"\bsignifican(t|tly|ce)\b", text, re.IGNORECASE)
    if says_significant and not negative and not result.significant:
        checked.problems.append("It says the result is significant, but the test does not support that." if result.significant is False
                                else "It mentions significance, but no significance test was run.")
    pairs_unclear = any(f.key.startswith("p[") and f.value >= 0.05 for f in result.facts)
    denies = re.search(r"\b(not? (statistically )?significant|no (clear |real |significant )?(difference|relationship|link|correlation))\b", text, re.IGNORECASE)
    if denies and result.significant and not pairs_unclear:
        checked.problems.append("It says there is no clear result, but the test found one.")
    if result.beats_baseline is None and re.search(r"\bbaseline\b", text, re.IGNORECASE):
        checked.problems.append("It mentions a baseline, but this analysis did not compare any prediction models.")
    if result.beats_baseline is False and not negative and re.search(r"\b(beats?|outperform\w*|better than)\b", text, re.IGNORECASE):
        checked.problems.append("It says the model beats the baseline, but the check does not clearly support that.")
    return checked


def check_explanation(claims: list[Claim], result: ToolResult, names: list[str] | None = None) -> list[CheckedClaim]:
    return [check_claim(c, result, names) for c in claims]
