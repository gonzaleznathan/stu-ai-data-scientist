"""Summaries of one column, optionally split by group."""

from __future__ import annotations

import pandas as pd
from scipy import stats

from src.data.loading import column_kind, level_text
from src.data.quality import outlier_count
from src.tools.base import Caution, Fact, ToolError, ToolResult, rows_note

MAX_GROUPS = 12


def summarize(frame: pd.DataFrame, outcome: str, group: str | None = None) -> ToolResult:
    kind = column_kind(frame[outcome])
    if kind not in {"number", "category", "constant"}:
        raise ToolError(f"“{outcome}” cannot be summarized because it looks like: {kind}.")
    numeric = pd.api.types.is_numeric_dtype(frame[outcome]) and not pd.api.types.is_bool_dtype(frame[outcome])
    data = frame[[outcome] + ([group] if group else [])].dropna()
    if group and data[group].nunique() > MAX_GROUPS:
        raise ToolError(f"“{group}” has more than {MAX_GROUPS} groups, which is too many to compare clearly.")
    cautions = rows_note(len(frame), len(data))
    return (_numbers if numeric else _categories)(data, outcome, group, cautions)


def _numbers(data: pd.DataFrame, outcome: str, group: str | None, cautions: list[Caution]) -> ToolResult:
    x = data[outcome]
    q1, median, q3 = x.quantile([0.25, 0.5, 0.75])
    facts = [
        Fact("n", "Rows used", len(x), "count"), Fact("mean", f"Average {outcome}", x.mean()),
        Fact("median", f"Median {outcome}", median), Fact("sd", "Standard deviation", x.std()),
        Fact("min", "Smallest value", x.min()), Fact("max", "Largest value", x.max()),
        Fact("q1", "25th percentile", q1), Fact("q3", "75th percentile", q3),
    ]
    if abs(stats.skew(x)) > 1:
        cautions.append(Caution("skewed", "The values are lopsided, so the median describes a typical row better than the average."))
    if far := outlier_count(x):
        cautions.append(Caution("outliers", f"{far:,} far-out values pull on the average."))
    f = {fact.key: fact.display for fact in facts}
    headline = f"The average {outcome} is {f['mean']} and the median is {f['median']}, across {f['n']} rows."
    tables = {}
    if group:
        table = data.groupby(group)[outcome].agg(["count", "mean", "median", "std"])
        table.index = [level_text(i) for i in table.index]
        for level, row in table.iterrows():
            facts += [Fact(f"mean[{level}]", f"Average {outcome} for {group} = {level}", row["mean"]),
                      Fact(f"median[{level}]", f"Median {outcome} for {group} = {level}", row["median"]),
                      Fact(f"n[{level}]", f"Rows with {group} = {level}", row["count"], "count")]
        top, low = table["mean"].idxmax(), table["mean"].idxmin()
        by = {fact.key: fact.display for fact in facts}
        headline = (f"Average {outcome} is highest for {group} = {top} ({by[f'mean[{top}]']}) and lowest for "
                    f"{group} = {low} ({by[f'mean[{low}]']}). This describes the data; it is not a test of the difference.")
        tables["By group"] = table.round(3).rename_axis(group).reset_index()
    return ToolResult("summarize", "Descriptive summary", "The question asks what the data looks like, so no test is needed.",
                      headline, facts, cautions, tables,
                      {"type": "box" if group else "histogram", "data": data, "x": group, "y": outcome})


def _categories(data: pd.DataFrame, outcome: str, group: str | None, cautions: list[Caution]) -> ToolResult:
    if group:
        raise ToolError(f"To compare {outcome} between groups, use the comparison of rates instead.")
    counts = data[outcome].map(level_text).value_counts()
    facts = [Fact("n", "Rows used", len(data), "count"), Fact("levels", f"Different values of {outcome}", len(counts), "count")]
    for level, count in counts.head(MAX_GROUPS).items():
        facts += [Fact(f"count[{level}]", f"Rows with {outcome} = {level}", count, "count"),
                  Fact(f"percent[{level}]", f"Share of rows with {outcome} = {level}", 100 * count / len(data), "percent")]
    top = counts.index[0]
    share = next(f for f in facts if f.key == f"percent[{top}]").display
    table = counts.rename_axis(outcome).reset_index(name="Rows")
    return ToolResult("summarize", "Counts", "The question asks how often each value appears, so no test is needed.",
                      f"The most common {outcome} is {top}, with {counts.iloc[0]:,} of {len(data):,} rows ({share}).",
                      facts, cautions, {"Counts": table}, {"type": "bar", "data": table, "x": outcome, "y": "Rows"})
