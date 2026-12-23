"""Prediction tools, checked against planted effects and pure noise."""

import numpy as np
import pandas as pd
import pytest

from src.data.samples import load_sample
from src.tools.base import ToolError
from src.tools.registry import run_tool
from tests.test_tools import SLEEP, codes


def test_regression_recovers_planted_effects():
    r = run_tool(load_sample("study_habits"), "regression", "exam_score", ["hours_studied", "study_method", "coffee_cups"])
    table = r.tables["Linear model: change in the outcome for each column, others held equal"].set_index("Column")
    hours, practice, coffee = (table.loc[k] for k in ("hours_studied", "study_method_practice tests", "coffee_cups"))
    assert hours["95% low"] < 2 < hours["95% high"] and practice["95% low"] < 8 < practice["95% high"]
    assert coffee["95% low"] < 0 < coffee["95% high"]
    assert "predicts better" in r.headline and "small_sample" in codes(r)


def test_models_do_not_beat_the_baseline_on_noise():
    rng = np.random.default_rng(3)
    noise = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcy"))
    assert "does not clearly beat" in run_tool(noise, "regression", "y", ["a", "b", "c"]).headline
    noise["k"] = rng.choice(["p", "q"], 300)
    assert "does not clearly beat" in run_tool(noise, "classification", "k", ["a", "b", "c"]).headline


def test_dated_rows_are_tested_on_the_future():
    bikes = load_sample("bike_sharing").sample(frac=1, random_state=0)  # shuffled on purpose
    r = run_tool(bikes, "regression", "total_riders", ["temperature", "humidity", "windspeed"])
    assert "time_order" in codes(r)
    last = load_sample("bike_sharing").tail(147)["total_riders"].tolist()
    assert r.chart["data"]["Actual"].tolist() == last


def test_too_little_data_is_refused():
    with pytest.raises(ToolError, match="at least 40"):
        run_tool(SLEEP, "regression", "extra", ["drug"])
    frame = pd.DataFrame({"x": range(60), "rare": ["a"] * 55 + ["b"] * 5})
    with pytest.raises(ToolError, match="at least 10 rows"):
        run_tool(frame, "classification", "rare", ["x"])
