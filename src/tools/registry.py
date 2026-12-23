"""The fixed list of approved tools. Nothing outside this list can run."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from src.data.loading import column_kinds
from src.tools.base import ToolError, ToolResult
from src.tools.correlation import correlate
from src.tools.describe import MAX_GROUPS, summarize
from src.tools.groups import compare_groups, compare_rates
from src.tools.models import classification, regression

MAX_PREDICTORS = 30


@dataclass(frozen=True)
class Tool:
    title: str
    use_for: str  # shown to the language model
    outcome: str  # "number", "category" or "any"
    others: str  # "optional_group", "group", "number" or "predictors"
    run: Callable[..., ToolResult]


TOOLS: dict[str, Tool] = {
    "summarize": Tool("Describe a column", "describing one column: its average, spread, or how often each value appears. "
                      "No test. `others` is empty, or one grouping column.", "any", "optional_group",
                      lambda f, o, c: summarize(f, o, c[0] if c else None)),
    "compare_groups": Tool("Compare averages between groups", "testing whether a NUMBER differs between groups. "
                           "`outcome` is the number column, `others` is one grouping column.", "number", "group",
                           lambda f, o, c: compare_groups(f, o, c[0])),
    "compare_rates": Tool("Compare rates between groups", "testing whether a CATEGORY (such as yes/no) differs between groups. "
                          "`outcome` is the category column, `others` is one grouping column.", "category", "group",
                          lambda f, o, c: compare_rates(f, o, c[0])),
    "correlate": Tool("Measure a relationship", "testing whether two NUMBER columns are related. "
                      "`outcome` is one number column, `others` is the other.", "number", "number",
                      lambda f, o, c: correlate(f, o, c[0])),
    "regression": Tool("Predict a number", "predicting a NUMBER column from other columns. "
                       "`outcome` is the number to predict, `others` lists the predictor columns.", "number", "predictors", regression),
    "classification": Tool("Predict a category", "predicting a CATEGORY column from other columns. "
                           "`outcome` is the category to predict, `others` lists the predictor columns.", "category", "predictors",
                           classification),
}


def _groupable(frame: pd.DataFrame, name: str, kinds: dict[str, str]) -> bool:
    return kinds[name] == "category" or (kinds[name] == "number" and frame[name].nunique() <= MAX_GROUPS)


def usable_predictors(frame: pd.DataFrame, outcome: str) -> list[str]:
    return [c for c, kind in column_kinds(frame).items() if c != outcome and kind in {"number", "category"}][:MAX_PREDICTORS]


def check_choice(frame: pd.DataFrame, tool: str, outcome: str, others: list[str]) -> None:
    """Raise ToolError unless this tool can take these columns."""
    if tool not in TOOLS:
        raise ToolError(f"“{tool}” is not one of Stu's approved tools.")
    spec, kinds = TOOLS[tool], column_kinds(frame)
    for name in [outcome, *others]:
        if name not in kinds:
            raise ToolError(f"There is no column called “{name}”.")
        if kinds[name] in {"empty", "constant", "id", "text", "date"}:
            raise ToolError(f"“{name}” cannot be analyzed because it looks like: {kinds[name]}.")
    if outcome in others or len(set(others)) != len(others):
        raise ToolError("The same column was chosen twice.")
    if spec.outcome == "number" and kinds[outcome] != "number":
        raise ToolError(f"“{outcome}” is not a number column, and {spec.title.lower()} needs one.")
    if spec.outcome == "category" and not _groupable(frame, outcome, kinds):
        raise ToolError(f"“{outcome}” is not a category column, and {spec.title.lower()} needs one.")
    if spec.others == "optional_group" and len(others) > 1:
        raise ToolError("Choose at most one grouping column.")
    if spec.others in {"group", "number"} and len(others) != 1:
        raise ToolError("Choose exactly one other column.")
    if spec.others in {"group", "optional_group"} and others and not _groupable(frame, others[0], kinds):
        raise ToolError(f"“{others[0]}” has too many different values to use as groups.")
    if spec.others == "number" and kinds[others[0]] != "number":
        raise ToolError(f"“{others[0]}” is not a number column, and a correlation needs two.")
    if spec.others == "predictors" and not 1 <= len(others) <= MAX_PREDICTORS:
        raise ToolError(f"Choose between 1 and {MAX_PREDICTORS} predictor columns.")


def run_tool(frame: pd.DataFrame, tool: str, outcome: str, others: list[str]) -> ToolResult:
    check_choice(frame, tool, outcome, others)
    return TOOLS[tool].run(frame, outcome, others)
