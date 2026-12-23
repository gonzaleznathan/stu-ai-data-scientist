"""Answers are checked against hand-worked numbers, textbook formulas or planted effects, not against the tools themselves."""

import math

import pandas as pd
import pytest

from src.data.samples import load_sample
from src.tools.base import Fact, ToolError
from src.tools.registry import check_choice, run_tool

# Gosset's own 1908 sleep data: extra hours slept by ten patients on two drugs.
SLEEP = pd.DataFrame({"extra": [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0, 1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4],
                      "drug": ["one"] * 10 + ["two"] * 10})


def codes(result):
    return {c.code for c in result.cautions}


def test_welch_matches_the_published_sleep_result():
    r = run_tool(SLEEP, "compare_groups", "extra", ["drug"])
    assert r.method == "Welch's t-test" and r.significant is False
    assert r.fact("t").value == pytest.approx(1.8608, abs=1e-4)  # R documentation: t = -1.8608, p = 0.07939
    assert r.fact("p").value == pytest.approx(0.07939, abs=1e-5)
    assert (r.fact("ci_low").value, r.fact("ci_high").value) == pytest.approx((-0.2054832, 3.3654832), abs=1e-5)
    assert r.fact("difference").value == pytest.approx(1.58) and "small_sample" in codes(r)


def test_small_lopsided_groups_use_ranks_and_hide_the_t_interval():
    frame = pd.DataFrame({"y": [1, 1, 2, 2, 3, 3, 4, 90, 5, 6, 7, 8, 9, 10, 11, 200], "g": ["a"] * 8 + ["b"] * 8})
    r = run_tool(frame, "compare_groups", "y", ["g"])
    assert r.method == "Mann-Whitney U test" and "assumptions" in codes(r)
    assert not {"ci_low", "difference", "t"} & {f.key for f in r.facts}


def test_three_groups_and_planted_effect():
    r = run_tool(load_sample("study_habits"), "compare_groups", "exam_score", ["study_method"])
    assert r.method == "Welch's ANOVA" and r.significant
    means = load_sample("study_habits").groupby("study_method")["exam_score"].mean()
    assert r.fact("mean[practice tests]").value == pytest.approx(means["practice tests"]) and means.idxmax() == "practice tests"
    assert len(r.tables["Every pair of groups"]) == 3


def test_adjusted_p_values_are_never_smaller_than_raw():
    from scipy import stats
    frame = load_sample("penguins")
    r = run_tool(frame, "compare_groups", "body_mass_g", ["species"])
    parts = {k: v["body_mass_g"].dropna() for k, v in frame.groupby("species")}
    raw = stats.ttest_ind(parts["Adelie"], parts["Chinstrap"], equal_var=False).pvalue
    assert r.fact("p[Adelie vs Chinstrap]").value >= raw


def test_chi_square_by_hand():
    frame = pd.DataFrame({"g": ["a"] * 100 + ["b"] * 100, "y": ["yes"] * 30 + ["no"] * 70 + ["yes"] * 50 + ["no"] * 50})
    r = run_tool(frame, "compare_rates", "y", ["g"])
    assert r.fact("statistic").value == pytest.approx(200 * (30 * 50 - 70 * 50) ** 2 / (100 * 100 * 80 * 120))
    assert (r.fact("rate[a]").value, r.fact("rate[b]").value, r.fact("difference").value) == pytest.approx((30, 50, 20))
    assert r.fact("effect_size").value == pytest.approx(math.sqrt(8.3333333 / 200))


def test_fisher_tea_tasting():
    frame = pd.DataFrame({"truth": ["milk"] * 4 + ["tea"] * 4, "guess": ["milk"] * 3 + ["tea"] + ["milk"] + ["tea"] * 3})
    r = run_tool(frame, "compare_rates", "guess", ["truth"])
    assert r.method == "Fisher's exact test" and r.fact("p").value == pytest.approx(34 / 70)


def test_correlation_by_hand_and_no_effect():
    frame = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2, 4, 5, 4, 5]})
    r = run_tool(frame, "correlate", "y", ["x"])
    assert r.fact("r").value == pytest.approx(6 / math.sqrt(60)) and r.fact("slope").value == pytest.approx(0.6)
    coffee = run_tool(load_sample("study_habits"), "correlate", "exam_score", ["coffee_cups"])
    assert coffee.significant is False and "does not show" in coffee.headline


def test_correlation_switches_to_ranks_for_far_out_values():
    r = run_tool(load_sample("bank_marketing"), "correlate", "balance", ["age"])
    assert r.method.startswith("Spearman") and "assumptions" in codes(r)


def test_summary_numbers():
    frame = pd.DataFrame({"x": [1, 2, 3, 4, 10], "g": list("aabbb")})
    r = run_tool(frame, "summarize", "x", [])
    assert [r.fact(k).value for k in ("n", "mean", "median", "min", "max")] == [5, 4, 3, 1, 10]
    counts = run_tool(frame, "summarize", "g", [])
    assert counts.fact("percent[b]").value == pytest.approx(60)


def test_missing_rows_are_reported():
    r = run_tool(load_sample("penguins"), "compare_groups", "body_mass_g", ["sex"])
    assert r.fact("n").value == 333 and "missing_data" in codes(r)


@pytest.mark.parametrize(("tool", "outcome", "others", "words"), [
    ("exec", "exam_score", [], "approved tools"),
    ("summarize", "nope", [], "no column"),
    ("summarize", "student_id", [], "looks like: id"),
    ("compare_groups", "study_method", ["tutored"], "not a number"),
    ("compare_groups", "exam_score", ["hours_studied"], "too many"),
    ("compare_groups", "exam_score", [], "exactly one"),
    ("compare_rates", "exam_score", ["tutored"], "not a category"),
    ("correlate", "exam_score", ["tutored"], "not a number"),
    ("correlate", "exam_score", ["exam_score"], "twice"),
    ("regression", "exam_score", [], "between 1 and"),
])
def test_bad_choices_are_refused(tool, outcome, others, words):
    with pytest.raises(ToolError, match=words):
        check_choice(load_sample("study_habits"), tool, outcome, others)


def test_number_display():
    shown = [Fact("k", "", v, kind).display for v, kind in
             [(1234.5, "number"), (123.45, "number"), (1.234, "number"), (0.1234, "number"), (0.00001, "p"), (12.34, "percent"), (4521, "count"), (0.000123, "number"), (-0.0045, "number")]]
    assert shown == ["1,234", "123.5", "1.23", "0.123", "less than 0.001", "12.3%", "4,521", "0.00012", "-0.0045"]
