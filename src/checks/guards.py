"""Warnings raised by Python before a plan runs. They do not depend on the language model noticing anything."""

from __future__ import annotations

import re
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.data.loading import column_kinds, level_text
from src.tools.base import Caution

PREDICTIONS = {"regression", "classification"}
CAUSAL_QUESTION = re.compile(
    r"\b(caus(e|es|ed|ing|al)|because|why|effects? of|impacts?|influences?|affects?|leads? to|results? in|due to|"
    r"make[s]?|improves?|boosts?|if (we|i|they|you)|should (we|i|they|you))\b", re.IGNORECASE)


def find_leaks(frame: pd.DataFrame, outcome: str, predictors: list[str], known: dict[str, str] | None = None) -> dict[str, str]:
    """Predictor columns that give the answer away, with the reason."""
    leaks = {c: why for c, why in (known or {}).items() if c in predictors}
    rest = [c for c in predictors if c not in leaks]
    target = frame[outcome]
    numbers = [c for c in rest if pd.api.types.is_numeric_dtype(frame[c])]
    if pd.api.types.is_numeric_dtype(target) and target.nunique() > 10:
        for c in numbers:
            pair = frame[[c, outcome]].dropna()
            if len(pair) > 5 and pair[c].nunique() > 2 and abs(np.corrcoef(pair[c], pair[outcome])[0, 1]) > 0.995:
                leaks[c] = "it is almost a copy of the outcome"
        for a, b in combinations([c for c in numbers if c not in leaks], 2):
            rows = frame[[a, b, outcome]].dropna()
            for sign, word in ((1, "add up to"), (-1, "subtract to give")):
                if len(rows) > 5 and np.allclose(rows[a] + sign * rows[b], rows[outcome]) or (
                        sign == -1 and len(rows) > 5 and np.allclose(rows[b] - rows[a], rows[outcome])):
                    leaks[a] = leaks[b] = f"“{a}” and “{b}” {word} the outcome exactly"
        return leaks
    answer = target.dropna().map(level_text)
    if answer.nunique() < 2 or len(answer) < 20:
        return leaks
    common = answer.value_counts(normalize=True).iloc[0]
    for c in rest:
        column = frame.loc[answer.index, c]
        values = column if c in numbers else pd.Series(pd.factorize(column)[0], index=column.index)
        values = values.fillna(values.min() - 1).to_numpy().reshape(-1, 1)
        tree = DecisionTreeClassifier(max_leaf_nodes=max(2, min(20, column.nunique() if c not in numbers else answer.nunique())), random_state=0)
        right = tree.fit(values, answer).score(values, answer)
        if right > 0.995 and right > common + 0.5 * (1 - common):
            leaks[c] = "it matches the outcome almost perfectly on its own"
    return leaks


def plan_cautions(frame: pd.DataFrame, question: str, tool: str, outcome: str, others: list[str],
                  leaks: dict[str, str] | None = None) -> list[Caution]:
    found = []
    if tool in PREDICTIONS:
        for column, why in (leaks or {}).items():
            if column in others:
                found.append(Caution("leakage", f"“{column}” gives the answer away: {why}. Scores will look better than they really are."))
    if CAUSAL_QUESTION.search(question):
        found.append(Caution("causal", "This question is about cause and effect or about what to do. This data was observed, not "
                             "collected in an experiment, so Stu can show that things go together but not that one causes the other."))
    complete = int(frame[[outcome, *others]].notna().all(axis=1).sum())
    if complete < 30:
        found.append(Caution("small_sample", f"Only {complete} rows have every value this plan needs."))
    if complete < 0.8 * len(frame):
        found.append(Caution("missing_data", f"{1 - complete / len(frame):.0%} of rows are missing at least one value this plan needs."))
    if tool in {"compare_groups", "compare_rates", "correlate"} and "date" in column_kinds(frame).values():
        found.append(Caution("time_order", "Rows are dated, and nearby dates tend to be alike. These tests treat every row as "
                             "independent, so p-values are probably too small. Trends over time could also explain a link."))
    return found
