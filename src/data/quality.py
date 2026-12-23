"""The automatic data quality report. It describes problems and never changes the data."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.data.loading import column_kinds

PLACEHOLDERS = {"unknown", "n/a", "na", "none", "null", "missing", "?", "-", "not available"}


@dataclass(frozen=True)
class Finding:
    level: str  # "problem", "caution" or "note"
    column: str | None
    message: str


@dataclass(frozen=True)
class QualityReport:
    rows: int
    columns: int
    missing_cells: int
    duplicate_rows: int
    table: pd.DataFrame
    findings: list[Finding]


def outlier_count(series: pd.Series) -> int:
    """Values more than 3 interquartile ranges outside the middle half: far out, not just unusual."""
    values = series.dropna()
    low, high = values.quantile([0.25, 0.75])
    spread = high - low
    return int(((values < low - 3 * spread) | (values > high + 3 * spread)).sum()) if spread > 0 else 0


def check_quality(frame: pd.DataFrame) -> QualityReport:
    kinds = column_kinds(frame)
    found: list[Finding] = []
    n = len(frame)
    duplicates = int(frame.duplicated().sum())
    if duplicates:
        found.append(Finding("caution", None, f"{duplicates:,} rows are exact copies of another row."))
    if n < 30:
        found.append(Finding("caution", None, f"There are only {n} rows, so results will be very uncertain."))

    details = []
    for name, kind in kinds.items():
        series = frame[name]
        missing = int(series.isna().sum())
        share = missing / n
        details.append({"Column": name, "Kind": kind, "Missing": missing, "Missing %": round(100 * share, 1),
                        "Different values": int(series.nunique())})
        if kind == "empty":
            found.append(Finding("problem", name, "Every value is missing."))
            continue
        if kind == "constant":
            found.append(Finding("problem", name, "Every value is the same, so it cannot explain anything."))
        elif kind == "id":
            found.append(Finding("note", name, "Every value is different, like an ID. Stu will not analyze it."))
        elif kind == "text":
            found.append(Finding("note", name, "Mostly free text. Stu does not analyze free text."))
        if share >= 0.4:
            found.append(Finding("problem", name, f"{share:.0%} of values are missing."))
        elif share >= 0.05:
            found.append(Finding("caution", name, f"{share:.0%} of values are missing."))
        elif missing:
            found.append(Finding("note", name, f"{missing} missing {'value' if missing == 1 else 'values'}."))
        if kind in {"category", "text"}:
            text = series.dropna().astype(str).str.strip()
            hidden = int(text.str.lower().isin(PLACEHOLDERS).sum())
            if hidden:
                found.append(Finding("caution", name, f"{hidden:,} values say things like “unknown”, which may be hidden missing data."))
            numeric = pd.to_numeric(text, errors="coerce").notna().mean()
            if 0.5 < numeric < 1:
                found.append(Finding("problem", name, "Mostly numbers, but some entries are text, so it cannot be used as a number."))
            counts = text.value_counts(normalize=True)
            if kind == "category" and len(counts) > 1:
                if counts.iloc[0] >= 0.8:
                    found.append(Finding("caution", name, f"Lopsided: {counts.iloc[0]:.0%} of values are “{counts.index[0]}”."))
                if text.str.lower().nunique() < text.nunique():
                    found.append(Finding("caution", name, "Some values differ only by capital letters and count as separate groups."))
        if kind == "number" and (far := outlier_count(series)):
            found.append(Finding("caution", name, f"{far:,} {'value is' if far == 1 else 'values are'} far from the rest."))

    order = {"problem": 0, "caution": 1, "note": 2}
    found.sort(key=lambda f: order[f.level])
    return QualityReport(n, len(frame.columns), int(frame.isna().sum().sum()), duplicates, pd.DataFrame(details), found)
