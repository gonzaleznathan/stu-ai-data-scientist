"""How two number columns move together."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.data.quality import outlier_count
from src.tools.base import Caution, Fact, ToolError, ToolResult, p_text, rows_note


def strength_word(r: float) -> str:
    size = abs(r)
    return "very weak" if size < 0.1 else "weak" if size < 0.3 else "moderate" if size < 0.6 else "strong"


def correlate(frame: pd.DataFrame, outcome: str, other: str) -> ToolResult:
    data = frame[[outcome, other]].dropna().astype(float)
    if len(data) < 5:
        raise ToolError("Fewer than 5 rows have both values, which is too few to measure a relationship.")
    if data.nunique().min() < 2:
        raise ToolError("One of these columns never changes, so a relationship cannot be measured.")
    cautions = rows_note(len(frame), len(data))
    x, y = data[other], data[outcome]
    pearson, spearman = stats.pearsonr(x, y), stats.spearmanr(x, y)
    rough = [c for c in (outcome, other) if abs(stats.skew(data[c])) > 2 or outlier_count(data[c])]
    if rough:
        method, r, p = "Spearman rank correlation", spearman.statistic, spearman.pvalue
        why = "Both columns are numbers, but far-out or lopsided values would distort the usual correlation, so Stu used ranks."
        cautions.append(Caution("assumptions", f"Far-out or lopsided values in: {', '.join(rough)}. Ranks were used instead of raw values."))
        ends = []
    else:
        method, r, p = "Pearson correlation", pearson.statistic, pearson.pvalue
        why = "Both columns are numbers without extreme values."
        ci = pearson.confidence_interval(0.95)
        ends = [Fact("ci_low", "Correlation, low end of the 95% interval", ci.low),
                Fact("ci_high", "Correlation, high end of the 95% interval", ci.high)]
    if len(data) < 30:
        cautions.append(Caution("small_sample", f"Only {len(data)} rows have both values, so this estimate is uncertain."))
    if abs(pearson.statistic - spearman.statistic) > 0.15:
        cautions.append(Caution("assumptions", "The straight-line and rank correlations disagree, so the relationship may be curved or "
                                "driven by a few rows. Look at the chart."))
    facts = [Fact("n", "Rows used", len(data), "count"), Fact("r", f"Correlation ({method.split()[0]})", r), *ends,
             Fact("p", "p-value", p, "p")]
    if not rough:
        facts.append(Fact("slope", f"Change in {outcome} for each extra 1 of {other}", np.polyfit(x, y, 1)[0]))
    significant = bool(p < config.ALPHA)
    r_text = facts[1].display
    if significant:
        direction = "tends to be higher" if r > 0 else "tends to be lower"
        headline = (f"When {other} is higher, {outcome} {direction}. The relationship is {strength_word(r)} "
                    f"(correlation {r_text}, {p_text(p)}).")
    else:
        headline = f"The data does not show a clear relationship between {other} and {outcome} (correlation {r_text}, {p_text(p)})."
    return ToolResult("correlate", method, why, headline, facts, cautions,
                      chart={"type": "scatter", "data": data, "x": other, "y": outcome}, significant=significant)
