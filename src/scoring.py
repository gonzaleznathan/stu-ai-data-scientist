"""Score one model's answer to one evaluation question. No model is involved in the scoring."""

from __future__ import annotations

import math
import re
from typing import Any

from src.checks.claims import NUMBER
from src.tools.base import Fact


def plan_is_right(got: dict[str, Any], accepted: list[dict[str, Any]]) -> bool:
    """The tool and columns must match. Predictions with open-ended predictors need only the right outcome."""
    for want in accepted:
        if got["tool"] != want["tool"]:
            continue
        if want["tool"] == "correlate":
            if {got["outcome"], *got["others"]} == {want["outcome"], *want["others"]}:
                return True
        elif got["outcome"] == want["outcome"] and (want["others"] is None or set(got["others"]) == set(want["others"])):
            return True
    return False


def states_number(text: str, value: float) -> bool:
    """True when the text contains this value, correctly rounded to the digits shown."""
    for m in NUMBER.finditer(text):
        digits = m.group(2).rstrip(",")
        shown = float(digits.replace(",", "")) * (-1 if m.group(1) else 1)
        decimals = len(digits.partition(".")[2])
        if abs(shown - value) <= 0.5 * 10**-decimals * 1.0001 and abs(shown - value) <= 0.05 * max(abs(value), 1e-9):
            return True
    return False


def key_numbers_agree(facts: list[Fact], numbers: dict[str, float]) -> bool:
    """Do Stu's tools give the independently calculated values?"""
    have = {f.key: f.value for f in facts}
    return all(k in have and math.isclose(have[k], v, rel_tol=1e-4, abs_tol=1e-4) for k, v in numbers.items())


def wilson(hits: int, total: int) -> tuple[float, float]:
    """95% interval for a proportion, as fractions."""
    if not total:
        return 0.0, 1.0
    z, p = 1.959964, hits / total
    middle = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, middle - half), min(1.0, middle + half)


def exact_mcnemar(only_first: int, only_second: int) -> float:
    """Exact paired test: are the questions only one model got right split evenly?"""
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_first, only_second) + 1)) / 2**n
    return min(1.0, 2 * tail)


def short(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
