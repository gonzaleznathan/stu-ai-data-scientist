import numpy as np
import pandas as pd
import pytest

from scripts.build_datasets import study_habits
from src import config
from src.data.loading import DataError, column_kinds, load_csv
from src.data.quality import check_quality
from src.data.samples import SAMPLES, load_sample


def csv_bytes(rows=12, header="a,b"):
    return (header + "\n" + "\n".join(f"{i},x{i % 3}" for i in range(rows))).encode()


@pytest.mark.parametrize(("raw", "name", "words"), [
    (b"", "a.csv", "empty"),
    (b"  \n ", "a.csv", "empty"),
    (csv_bytes(), "a.xlsx", "CSV files only"),
    (b"PK\x03\x04abc", "a.csv", "does not look like"),
    (csv_bytes(3), "a.csv", "at least 10"),
    (csv_bytes(header="a,a"), "a.csv", "more than once"),
    (csv_bytes(header="a,"), "a.csv", "no name"),
    (b"a\n1\n2", "a.csv", "Only one column"),
    (csv_bytes() + b"\n1,2,3", "a.csv", "row 13 has 3 values"),
    (csv_bytes() + b'\n1,"open', "a.csv", "quotation mark"),
    (b"x" * (config.MAX_BYTES + 1), "a.csv", "limit is 5 MB"),
    (",".join(f"c{i}" for i in range(101)).encode(), "a.csv", "101 columns"),
    (csv_bytes(config.MAX_ROWS + 1), "a.csv", "limit is 50,000"),
])
def test_bad_files_get_a_clear_error(raw, name, words):
    with pytest.raises(DataError, match=words):
        load_csv(raw, name)


@pytest.mark.parametrize("separator", [",", ";", "\t"])
def test_common_separators_load_the_same(separator):
    frame = load_csv(csv_bytes().replace(b",", separator.encode()))
    assert list(frame.columns) == ["a", "b"] and len(frame) == 12 and frame["a"].sum() == 66


def test_windows_text_and_byte_order_mark_load():
    assert list(load_csv(b"\xef\xbb\xbf" + csv_bytes()).columns) == ["a", "b"]
    assert "é" in load_csv(csv_bytes() + b"\n5,caf\xe9")["b"].iloc[-1]


def test_infinity_becomes_missing():
    assert load_csv(csv_bytes() + b"\ninf,x")["a"].isna().sum() == 1


def test_column_kinds():
    n = 60
    frame = pd.DataFrame({
        "num": np.arange(n) / 7, "row_id": range(n), "code": [f"K{i}" for i in range(n)], "group": ["a", "b"] * 30,
        "same": 1, "blank": np.nan, "day": pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"),
    })
    assert column_kinds(frame) == {"num": "number", "row_id": "id", "code": "id", "group": "category", "same": "constant",
                                   "blank": "empty", "day": "date"}


def test_quality_report_finds_planted_problems():
    n = 100
    frame = pd.DataFrame({
        "gap": [np.nan] * 50 + list(range(50)), "same": "x", "lopsided": ["no"] * 90 + ["yes"] * 10,
        "hidden": ["unknown"] * 5 + ["a", "b", "c", "d", "e"] * 19, "far": [*range(99), 10_000],
        "mixed": [str(i % 9) for i in range(95)] + ["oops"] * 5,
    })
    report = check_quality(frame)
    said = {(f.column, f.level) for f in report.findings}
    assert {("gap", "problem"), ("same", "problem"), ("lopsided", "caution"), ("hidden", "caution"), ("far", "caution"),
            ("mixed", "problem")} <= said
    assert (report.rows, report.missing_cells, report.duplicate_rows) == (n, 50, 0)
    assert check_quality(pd.concat([frame, frame.tail(1)])).duplicate_rows == 1


def test_quality_report_is_quiet_on_clean_data():
    rng = np.random.default_rng(0)
    clean = pd.DataFrame({"x": rng.normal(size=200), "g": rng.choice(["a", "b"], 200)})
    assert check_quality(clean).findings == []


def test_samples_match_their_published_facts():
    penguins, bank, bikes = (load_sample(k) for k in ("penguins", "bank_marketing", "bike_sharing"))
    assert len(penguins) == 344 and penguins["sex"].isna().sum() == 11
    assert len(bank) == 4521 and (bank["subscribed"] == "yes").sum() == 521
    assert len(bikes) == 731 and (bikes["casual_riders"] + bikes["registered_riders"] == bikes["total_riders"]).all()
    assert set(bikes.loc[bikes["date"].str[5:7] == "01", "season"]) == {"winter"}


def test_synthetic_sample_is_labeled_and_reproducible():
    assert SAMPLES["study_habits"].synthetic and "synthetic" in SAMPLES["study_habits"].title
    pd.testing.assert_frame_equal(load_sample("study_habits"), study_habits(), check_dtype=False)


def test_every_leak_names_real_columns():
    for key, sample in SAMPLES.items():
        columns = set(load_sample(key).columns)
        for target, leaks in sample.leaks.items():
            assert {target, *leaks} <= columns
