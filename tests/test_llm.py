"""The model layer, tested with simulated replies. No test here contacts a real model."""

import json

import httpx
import pytest

from src.data.samples import SAMPLES, load_sample
from src.llm.offline import plan_offline
from src.llm.ollama import ModelError, Ollama
from src.llm.planner import describe_data, plan_schema, plan_with_model, system_prompt
from src.pipeline import NotApproved, approve, propose, revise, run
from src.tools.base import ToolError
from src.tools.registry import TOOLS

MODEL = "qwen2.5:7b"
STUDY = load_sample("study_habits")
GOOD = {"why": "Scores are numbers.", "can_answer": True, "decline": "none", "tool": "compare_groups",
        "outcome": "exam_score", "others": ["study_method"]}


def fake(*replies, seen=None, capabilities=()):
    """An Ollama whose chat replies are given in advance. Dicts become JSON; strings are sent as they are."""
    queue = list(replies)

    def handle(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": MODEL, "capabilities": list(capabilities)}, {"name": "other"}]})
        if seen is not None:
            seen.append(json.loads(request.content))
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json={"message": {"content": reply if isinstance(reply, str) else json.dumps(reply)}})

    return Ollama(allowed=[MODEL], transport=httpx.MockTransport(handle))


def test_only_local_addresses_and_listed_models():
    for url in ("http://example.com:11434", "https://localhost:11434", "http://user@localhost:11434", "http://localhost/x"):
        with pytest.raises(ValueError, match="on this computer"):
            Ollama(url)
    with pytest.raises(ModelError, match="allowed models"):
        fake(GOOD).ask("other", "", "", {})
    assert list(fake().installed()) == [MODEL]


@pytest.mark.parametrize(("reply", "words"), [
    (httpx.ConnectError("x"), "Is the Ollama app open"), (httpx.ReadTimeout("x"), "too long"),
    (httpx.Response(404), "not have this model"), (httpx.Response(500, text="secret trace"), "HTTP 500"),
    (httpx.Response(200, text="<html>"), "unreadable"), ("not json", "not valid JSON"), ("[1]", "wrong shape"),
])
def test_model_failures_are_explained(reply, words):
    with pytest.raises(ModelError, match=words) as caught:
        fake(reply).ask(MODEL, "", "", {})
    assert "secret" not in str(caught.value)


def test_thinking_is_off_only_where_it_exists():
    seen = []
    fake(GOOD, seen=seen, capabilities=["thinking"]).ask(MODEL, "s", "u", {})
    fake(GOOD, seen=seen).ask(MODEL, "s", "u", {})
    assert seen[0]["think"] is False and "think" not in seen[1]
    assert seen[0]["options"]["temperature"] == 0


def test_model_can_only_pick_approved_tools_and_real_columns():
    schema = plan_schema(list(STUDY.columns))["properties"]
    assert set(schema["tool"]["enum"]) == {"none", *TOOLS}
    assert set(schema["others"]["items"]["enum"]) == set(STUDY.columns)
    assert all(name in system_prompt() for name in TOOLS)


def test_an_unapproved_tool_is_rejected_even_if_the_schema_is_ignored():
    bad = {**GOOD, "tool": "python", "why": "import os"}
    with pytest.raises(ModelError, match="approved tools"):
        plan_with_model(fake(bad, bad), MODEL, STUDY, "q")


def test_one_retry_with_the_reason():
    seen = []
    plan = plan_with_model(fake({**GOOD, "outcome": "study_method", "others": ["exam_score"]}, GOOD, seen=seen), MODEL, STUDY, "q")
    assert plan.attempts == 2 and plan.outcome == "exam_score"
    assert "rejected" in seen[1]["messages"][1]["content"]


def test_model_can_decline_and_nothing_can_run():
    p = propose(STUDY, "Who is nicest?", "study_habits", MODEL, fake({**GOOD, "can_answer": False, "decline": "not_in_data"}))
    assert not p.plan.answerable and p.plan.decline == "not_in_data"
    with pytest.raises(NotApproved):
        approve(p)


def test_nothing_runs_without_approval():
    p = propose(STUDY, "Do study methods differ in exam score?", "study_habits")
    with pytest.raises(NotApproved):
        run(STUDY, p)
    p = revise(STUDY, p, "correlate", "exam_score", ["hours_studied"], "study_habits")
    assert not p.approved
    approve(p)
    assert run(STUDY, p).result.tool == "correlate"


def test_wrong_numbers_from_a_model_are_flagged():
    words = {"sentences": [{"text": "Practice tests averaged 74.16.", "facts": ["mean[practice tests]"]},
                           {"text": "Rereading averaged 99.9.", "facts": ["mean[rereading]"]}]}
    client = fake(GOOD, words)
    p = propose(STUDY, "Do methods differ?", "study_habits", MODEL, client)
    approve(p)
    a = run(STUDY, p, MODEL, client)
    assert [c.ok for c in a.explanation] == [True, False] and a.flagged == 1 and a.explained_by == MODEL


def test_model_never_sees_rows_when_explaining():
    seen = []
    client = fake(GOOD, {"sentences": [{"text": "They differ.", "facts": []}]}, seen=seen)
    p = propose(STUDY, "Do methods differ?", "study_habits", MODEL, client)
    approve(p)
    run(STUDY, p, MODEL, client)
    assert "S001" not in json.dumps(seen)


def test_explanation_failure_falls_back_to_built_in_wording():
    client = fake(GOOD, "oops")
    p = propose(STUDY, "Do methods differ?", "study_habits", MODEL, client)
    approve(p)
    a = run(STUDY, p, MODEL, client)
    assert a.explained_by == "Demo rules (no AI)" and a.flagged == 0
    assert any("Could not write" in s.title for s in p.record.steps)


def test_giveaway_columns_are_removed_but_a_person_can_put_them_back():
    bank = load_sample("bank_marketing")
    p = propose(bank, "Can you predict who will subscribe?", "bank_marketing")
    assert p.removed == ("call_seconds",) and "call_seconds" not in p.plan.others
    p = revise(bank, p, "classification", "subscribed", ["age", "call_seconds"], "bank_marketing")
    assert "call_seconds" in p.plan.others and "leakage" in {c.code for c in p.cautions}


def test_record_names_who_did_what():
    p = propose(STUDY, "Do study methods differ in exam score?", "study_habits")
    approve(p)
    run(STUDY, p)
    who = [s.who for s in p.record.steps]
    assert who[0] == "You" and {"Python", "Demo rules (no AI)", "You"} == set(who)


EXPECTED = {
    "penguins": ["compare_groups", "correlate", "classification", "not_in_data"],
    "bank_marketing": ["classification", "compare_rates", "summarize", "cause_or_advice"],
    "bike_sharing": ["regression", "compare_groups", "correlate", "future_or_other_place"],
    "study_habits": ["compare_groups", "correlate", "compare_groups", "cause_or_advice"],
}


@pytest.mark.parametrize("key", list(SAMPLES))
def test_demo_mode_handles_every_suggested_question(key):
    frame = load_sample(key)
    plans = [plan_offline(frame, q) for q in SAMPLES[key].questions]
    assert [p.tool or p.decline for p in plans] == EXPECTED[key]
    for question, plan in zip(SAMPLES[key].questions, plans, strict=True):
        if plan.answerable and plan.tool not in {"classification", "regression"}:  # predictions are covered elsewhere
            p = propose(frame, question, key)
            approve(p)
            assert run(frame, p).flagged == 0


def test_housing_loan_is_not_confused_with_personal_loan():
    plan = plan_offline(load_sample("bank_marketing"), "Is having a housing loan related to subscribing?")
    assert (plan.outcome, plan.others) == ("subscribed", ("housing_loan",))


def test_blank_question_and_description():
    with pytest.raises(ToolError, match="Type a question"):
        propose(STUDY, "  ")
    text = describe_data(STUDY, "Students")
    assert '"student_id": ID, cannot be analyzed' in text and '"passed": CATEGORY with values "yes", "no"' in text
