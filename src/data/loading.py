"""Turn uploaded bytes into a table, or explain clearly why that is not possible."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


class DataError(ValueError):
    """A problem with the file, worded for the person who uploaded it."""


def load_csv(raw: bytes, name: str = "file.csv") -> pd.DataFrame:
    if Path(name).suffix.lower() not in {".csv", ".tsv", ".txt"}:
        raise DataError("Stu reads CSV files only. In Excel or Google Sheets, export the sheet as CSV first.")
    if not raw.strip():
        raise DataError("This file is empty.")
    if len(raw) > config.MAX_BYTES:
        raise DataError(f"This file is {len(raw) / 1024**2:.1f} MB. The limit is {config.MAX_BYTES // 1024**2} MB.")
    if b"\x00" in raw or raw[:2] == b"PK":
        raise DataError("This does not look like a text CSV. If it is a spreadsheet, export it as CSV first.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")

    first_line = text.lstrip().splitlines()[0]
    separator = max(",;\t", key=first_line.count)
    try:
        rows = [row for row in csv.reader(io.StringIO(text), delimiter=separator, strict=True) if any(c.strip() for c in row)]
    except csv.Error as exc:
        raise DataError(f"This file could not be read as a CSV ({exc}). Check for an unclosed quotation mark.") from exc

    header = [cell.strip() for cell in rows[0]]
    if len(header) < 2:
        raise DataError("Only one column was found. Columns should be separated by commas, semicolons or tabs.")
    if len(header) > config.MAX_COLUMNS:
        raise DataError(f"This file has {len(header)} columns. The limit is {config.MAX_COLUMNS}.")
    if "" in header:
        raise DataError(f"Column {header.index('') + 1} has no name. Give every column a name in the first row.")
    repeated = sorted({h for h in header if header.count(h) > 1})
    if repeated:
        raise DataError(f"These column names appear more than once: {', '.join(repeated)}.")
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise DataError(f"Data row {number - 1} has {len(row)} values, but the header has {len(header)} columns.")
    count = len(rows) - 1
    if count < config.MIN_ROWS:
        raise DataError(f"This file has {count} data rows. Stu needs at least {config.MIN_ROWS}.")
    if count > config.MAX_ROWS:
        raise DataError(f"This file has {count:,} data rows. The limit is {config.MAX_ROWS:,}.")

    buffer = io.StringIO()
    csv.writer(buffer).writerows([header, *rows[1:]])
    buffer.seek(0)
    frame = pd.read_csv(buffer, skipinitialspace=True, low_memory=False)
    return frame.replace([np.inf, -np.inf], np.nan)


def column_kind(series: pd.Series) -> str:
    """One of: empty, constant, number, date, id, category, text."""
    values = series.dropna()
    if values.empty:
        return "empty"
    distinct = values.nunique()
    if distinct == 1:
        return "constant"
    if pd.api.types.is_bool_dtype(values):
        return "category"
    if pd.api.types.is_numeric_dtype(values):
        named_id = str(series.name).lower() in {"id", "index", "row"} or str(series.name).lower().endswith(("_id", " id"))
        return "id" if named_id and distinct == len(values) else "number"
    text = values.astype(str)
    if text.str.match(r"^\d{4}-\d{1,2}-\d{1,2}|^\d{1,2}/\d{1,2}/\d{2,4}").mean() > 0.95:
        return "date"
    if distinct == len(values) and distinct > 20:
        return "id"
    return "category" if distinct <= max(20, 0.05 * len(values)) else "text"


def column_kinds(frame: pd.DataFrame) -> dict[str, str]:
    return {name: column_kind(frame[name]) for name in frame.columns}


def is_binary(series: pd.Series) -> bool:
    return series.dropna().nunique() == 2


def level_text(value: object) -> str:
    """Show 2007.0 as 2007, so group names read naturally."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)
