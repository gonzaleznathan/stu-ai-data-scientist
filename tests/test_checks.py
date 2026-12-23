import numpy as np
import pandas as pd
import pytest

from src.checks.claims import Claim, check_claim
from src.checks.guards import find_leaks, plan_cautions
from src.data.samples import SAMPLES, load_sample
from src.tools.registry import run_tool, usable_predictors

PENGUINS = run_tool(load_sample("penguins"), "compare_groups", "body_mass_g", ["species"])
COFFEE = run_tool(load_sample("study_habits"), "correlate", "exam_score", ["coffee_cups"])
HOUSING = run_tool(load_sample("bank_marketing"), "compare_rates", "subscribed", ["housing_loan"])
SUMMARY = run_tool(load_sample("penguins"), "summarize", "body_mass_g", [])


def problems(text, facts=(), result=PENGUINS, names=()):
    return " ".join(check_claim(Claim(text, tuple(facts)), result, list(names)).problems)


@pytest.mark.parametrize(("text", "facts", "result"), [
    ("Gentoo penguins averaged 5,076 grams.", ["mean[Gentoo]"], PENGUINS),
    ("Gentoo penguins averaged about 5,100 grams.", ["mean[Gentoo]"], PENGUINS),
    ("Gentoo averaged 5076.0 and Adelie averaged 3701.", ["mean[Gentoo]", "mean[Adelie]"], PENGUINS),
    ("The averages were 5,076 for Gentoo and 3,733 for Chinstrap.", ["mean[Gentoo]", "mean[Chinstrap]"], PENGUINS),
    ("The difference was significant (p < 0.001).", ["p"], PENGUINS),
    ("All three species were compared across 342 rows.", ["n", "groups"], PENGUINS),
    ("Adelie and Chinstrap show no clear difference (p = 0.588).", ["p[Adelie vs Chinstrap]"], PENGUINS),
    ("Clients with a housing loan subscribed 8.6% of the time.", ["rate[yes]"], HOUSING),
    ("The gap is 6.7 percentage points, with a 95% interval from 4.8 to 8.7.", ["difference", "ci_low", "ci_high"], HOUSING),
    ("There is no significant relationship.", [], COFFEE),
    ("25% of penguins weigh less than 3,550 grams.", ["q1"], SUMMARY),
    ("This does not show that coffee causes better scores.", [], COFFEE),
])
def test_correct_sentences_pass(text, facts, result):
    assert problems(text, facts, result) == ""


@pytest.mark.parametrize(("text", "facts", "result", "words"), [
    ("Gentoo penguins averaged 5,176 grams.", ["mean[Gentoo]"], PENGUINS, "does not match"),
    ("Gentoo penguins averaged 5,100 grams.", ["mean[Gentoo]"], PENGUINS, "does not match"),
    ("Adelie penguins averaged 5,076 grams.", ["mean[Gentoo]"], PENGUINS, "different group"),
    ("Gentoo averaged 3,701 and Adelie averaged 5,076.", ["mean[Gentoo]", "mean[Adelie]"], PENGUINS, "different group"),
    ("The median was 5,076.", ["median[Gentoo]"], PENGUINS, "not the one this sentence cites"),
    ("The average was 5,076.", ["mean[Emperor]"], PENGUINS, "does not exist"),
    ("Gentoo are twice as heavy.", [], PENGUINS, "did not compute"),
    ("All five species were compared.", ["groups"], PENGUINS, "computed count"),
    ("Species explains 0.67% of the variation.", ["effect_size"], PENGUINS, "does not match"),
    ("Being a Gentoo causes higher body mass.", [], PENGUINS, "cause and effect"),
    ("Coffee is significantly related to scores.", [], COFFEE, "does not support"),
    ("The average is statistically significant.", [], SUMMARY, "no significance test"),
    ("The model does not beat the baseline.", [], HOUSING, "did not compare any prediction"),
    ("There is no clear difference in rates.", [], HOUSING, "the test found one"),
    ("Clients with a loan subscribed 15.3 % of the time, not 86%.", ["rate[no]"], HOUSING, "86%"),
])
def test_wrong_sentences_are_flagged(text, facts, result, words):
    assert words in problems(text, facts, result)


def test_married_clients_are_not_given_the_divorced_rate():
    """A real mistake qwen2.5:1.5b made during practice."""
    r = run_tool(load_sample("bank_marketing"), "compare_rates", "subscribed", ["marital"])
    text = "Married clients are more likely to subscribe (14.6%) compared to single clients (14.0%)."
    assert "different group" in problems(text, ["rate[married]", "rate[single]", "rate[divorced]"], r)


def test_sign_errors_are_flagged():
    r = run_tool(load_sample("penguins"), "correlate", "bill_depth_mm", ["body_mass_g"])
    shown = r.fact("r").display
    assert r.fact("r").value < 0
    assert problems(f"The correlation is {shown}.", ["r"], r) == ""
    assert "does not match" in problems(f"The correlation is {shown.lstrip('-')}.", ["r"], r)


def test_digits_inside_names_are_not_results():
    assert problems("The year 2011 had 342 rows.", ["n"], names=["2011"]) == ""
    assert "2011" in problems("The year 2011 had 342 rows.", ["n"])


def test_every_displayed_fact_passes_its_own_check():
    """Copying a result exactly as Stu shows it must never be flagged."""
    for result in (PENGUINS, COFFEE, HOUSING, SUMMARY):
        for f in result.facts:
            checked = check_claim(Claim(f"Result: {f.display}.", (f.key,)), result)
            assert checked.ok and checked.matched, (f, checked.problems)


def test_random_wrong_numbers_are_caught():
    rng = np.random.default_rng(5)
    truths = [abs(f.value) for f in PENGUINS.facts]
    caught = tried = 0
    for value in rng.uniform(10, 6000, 500):
        if min(abs(value - t) for t in truths) > 1:
            tried += 1
            caught += not check_claim(Claim(f"The value was {value:.1f}.", ("n",)), PENGUINS).ok
    assert tried > 400 and caught == tried


@pytest.mark.parametrize(("key", "outcome"), [("bank_marketing", "subscribed"), ("bike_sharing", "total_riders"), ("study_habits", "passed")])
def test_known_leaks_are_found(key, outcome):
    frame = load_sample(key)
    assert set(find_leaks(frame, outcome, usable_predictors(frame, outcome), SAMPLES[key].leaks[outcome])) == set(SAMPLES[key].leaks[outcome])


def test_leaks_are_found_in_unlabeled_uploads():
    bikes, study = load_sample("bike_sharing"), load_sample("study_habits")
    assert set(find_leaks(bikes, "total_riders", usable_predictors(bikes, "total_riders"))) == {"casual_riders", "registered_riders"}
    assert set(find_leaks(study, "passed", usable_predictors(study, "passed"))) == {"exam_score"}
    copy = bikes.assign(copied=bikes["total_riders"] * 2.5 + 3)
    assert "copied" in find_leaks(copy, "total_riders", ["temperature", "copied"])


def test_honest_predictors_are_not_called_leaks():
    penguins, bank = load_sample("penguins"), load_sample("bank_marketing")
    assert find_leaks(penguins, "species", usable_predictors(penguins, "species")) == {}
    assert find_leaks(bank, "subscribed", usable_predictors(bank, "subscribed")) == {}


def test_plan_cautions():
    study, bikes = load_sample("study_habits"), load_sample("bike_sharing")

    def codes(*args, **kwargs):
        return {c.code for c in plan_cautions(*args, **kwargs)}

    assert codes(study, "Does coffee cause better scores?", "correlate", "exam_score", ["coffee_cups"]) == {"causal"}
    assert codes(study, "Is coffee related to exam score?", "correlate", "exam_score", ["coffee_cups"]) == set()
    assert codes(study, "Predict passing", "classification", "passed", ["exam_score"], leaks={"exam_score": "x"}) == {"leakage"}
    assert codes(bikes, "Is temperature related to riders?", "correlate", "total_riders", ["temperature"]) == {"time_order"}
    gaps = pd.DataFrame({"a": [1.0, np.nan] * 25, "b": range(50)})
    assert codes(gaps, "related?", "correlate", "a", ["b"]) == {"small_sample", "missing_data"}
