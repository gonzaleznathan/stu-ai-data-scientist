"""Saved model answers: the words are stored, and Python repeats the math and checks."""

import pytest
from streamlit.testing.v1 import AppTest

from src.llm.ollama import ModelError
from src.llm.replay import Replay, replay, saved_answers

SAVED = {s["title"]: s for s in saved_answers()}


@pytest.mark.parametrize("title", list(SAVED))
def test_each_title_tells_the_truth(title):
    proposal, analysis = replay(SAVED[title])
    if "refusal" in title:
        assert analysis is None and not proposal.plan.answerable
    else:
        assert analysis.explained_by == SAVED[title]["model"]
        assert bool(analysis.flagged) == title.startswith("Caught")


def test_there_are_catches_a_good_answer_and_a_refusal():
    assert sum(t.startswith("Caught") for t in SAVED) == 3
    assert sum(t.startswith("A good answer") for t in SAVED) == 7 and len(SAVED) == 11


def test_replay_runs_out_politely():
    with pytest.raises(ModelError, match="no saved reply"):
        Replay([]).ask()


def test_screen_shows_the_caught_mistake(monkeypatch):
    monkeypatch.setenv("STU_PUBLIC_DEMO", "1")
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.radio(key="page").set_value("Real AI answers").run()
    assert not app.exception and any("other group" in e.value for e in app.error)
