"""Predicting categories, checked for fairness and repeatability."""

import pytest

from src.data.samples import load_sample
from src.tools.registry import run_tool
from tests.test_tools import codes


def test_imbalanced_classes_are_judged_fairly():
    frame = load_sample("bank_marketing")
    r = run_tool(frame, "classification", "subscribed", ["age", "balance", "housing_loan", "poutcome"])
    assert "imbalanced" in codes(r) and r.beats_baseline
    assert r.fact("test_balanced_baseline").value == pytest.approx(50)
    assert r.fact("test_accuracy_baseline").value == pytest.approx(88.5, abs=0.3)


def test_results_repeat_exactly():
    frame = load_sample("penguins")
    first, second = (run_tool(frame, "classification", "species", ["bill_length_mm", "island"]) for _ in range(2))
    assert first.facts == second.facts
