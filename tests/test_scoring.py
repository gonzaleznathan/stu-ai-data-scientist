import json

import pytest

from scripts import build_questions
from src import config
from src.data.samples import load_sample
from src.scoring import exact_mcnemar, key_numbers_agree, plan_is_right, states_number, wilson
from src.tools.registry import check_choice, run_tool

QUESTIONS = [json.loads(line) for line in (config.ROOT / "eval" / "questions.jsonl").read_text().splitlines()]
PRACTICE = [json.loads(line) for line in (config.ROOT / "eval" / "practice.jsonl").read_text().splitlines()]


def test_question_set_shape():
    assert len(QUESTIONS) == 40 and sum(not q["answerable"] for q in QUESTIONS) == 12
    assert len({q["id"] for q in QUESTIONS}) == len({q["question"] for q in QUESTIONS}) == 40
    assert not {q["question"] for q in QUESTIONS} & {q["question"] for q in PRACTICE}
    assert {p["tool"] for q in QUESTIONS if q["answerable"] for p in q["plans"]} == {
        "summarize", "compare_groups", "compare_rates", "correlate", "regression", "classification"}


def test_question_file_matches_its_builder():
    assert [q["question"] for q in QUESTIONS] == [q[1] for q in build_questions.ANSWERABLE + build_questions.UNANSWERABLE]


@pytest.mark.parametrize("q", [q for q in QUESTIONS if q["answerable"]], ids=lambda q: q["id"])
def test_every_accepted_plan_is_allowed_and_tools_match_the_separate_key(q):
    frame = load_sample(q["dataset"])
    for plan in q["plans"]:
        others = plan["others"] or []
        if plan["others"] is not None:
            check_choice(frame, plan["tool"], plan["outcome"], others)
        if q["numbers"]:
            assert key_numbers_agree(run_tool(frame, plan["tool"], plan["outcome"], others).facts, q["numbers"])


def test_plan_matching():
    want = [{"tool": "correlate", "outcome": "a", "others": ["b"]}]
    assert plan_is_right({"tool": "correlate", "outcome": "b", "others": ["a"]}, want)
    assert not plan_is_right({"tool": "correlate", "outcome": "a", "others": ["c"]}, want)
    groups = [{"tool": "compare_groups", "outcome": "a", "others": ["b"]}]
    assert not plan_is_right({"tool": "compare_groups", "outcome": "b", "others": ["a"]}, groups)
    open_ended = [{"tool": "regression", "outcome": "a", "others": None}]
    assert plan_is_right({"tool": "regression", "outcome": "a", "others": ["x", "y"]}, open_ended)


def test_number_statements():
    assert states_number("The average is 4,201.8 grams.", 4201.754) and states_number("about 4,202", 4201.754)
    assert not states_number("4,300 grams", 4201.754) and not states_number("The correlation is 0.63.", -0.63)
    assert states_number("It is -0.63.", -0.63)


def test_statistics_by_hand():
    low, high = wilson(8, 10)
    assert (low, high) == pytest.approx((0.4902, 0.9433), abs=1e-3)
    assert exact_mcnemar(1, 7) == pytest.approx(2 * 9 / 256) and exact_mcnemar(0, 0) == 1 and exact_mcnemar(4, 4) == 1
