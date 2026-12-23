"""What every analysis tool returns."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


class ToolError(ValueError):
    """The analysis cannot run on these columns, worded for the person using the app."""


@dataclass(frozen=True)
class Fact:
    """One computed number. `kind` is number, count, percent (0 to 100), points (percentage points) or p."""

    key: str
    label: str
    value: float
    kind: str = "number"

    @property
    def display(self) -> str:
        v = self.value
        if self.kind == "count":
            return f"{int(v):,}"
        if self.kind == "percent":
            return f"{v:.1f}%"
        if self.kind == "points":
            return f"{v:.1f} percentage points"
        if self.kind == "p":
            return "less than 0.001" if v < 0.001 else f"{v:.3f}"
        size = abs(v)
        if size >= 1000:
            return f"{v:,.0f}"
        if 0 < size < 0.01:  # keep two meaningful digits, so a small slope is not shown as 0.000
            return f"{v:.{min(8, 1 - math.floor(math.log10(size)))}f}"
        return f"{v:.1f}" if size >= 100 else f"{v:.2f}" if size >= 1 else f"{v:.3f}"


@dataclass(frozen=True)
class Caution:
    code: str
    message: str


@dataclass
class ToolResult:
    tool: str
    method: str
    why: str
    headline: str  # written by Python from the facts, never by a model
    facts: list[Fact]
    cautions: list[Caution] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    chart: dict[str, Any] = field(default_factory=dict)
    significant: bool | None = None  # None when no hypothesis test was run
    beats_baseline: bool | None = None  # None when no prediction was made

    def fact(self, key: str) -> Fact:
        return next(f for f in self.facts if f.key == key)

    def __post_init__(self) -> None:
        keys = [f.key for f in self.facts]
        if len(set(keys)) != len(keys):
            raise AssertionError("fact keys must be unique")
        self.facts = [f for f in self.facts if math.isfinite(f.value)]


def p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def rows_note(total: int, used: int) -> list[Caution]:
    lost = total - used
    if not lost:
        return []
    return [Caution("missing_data", f"{lost:,} of {total:,} rows were left out because a needed value was missing. "
                    "If those rows differ from the rest, the result could be off.")]
