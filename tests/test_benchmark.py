import json

from streamlit.testing.v1 import AppTest

from src.benchmark import MEASURES, compare, details, render_report, tally
from src.ui import evaluation


def row(model, i, ok, answerable=True, **extra):
    base = {"model": model, "id": i, "question": f"Question {i}?", "answerable": answerable, "error": "", "declined": not answerable and ok,
            "plan": {"tool": "summarize", "outcome": "x", "others": []}, "plan_seconds": 1.0, "attempts": 1, "right_analysis": None,
            "right_decline": None}
    if answerable:
        bad = [] if ok else ["9 does not match any computed result."]
        base |= {"right_analysis": ok, "numbers_right": ok, "states_key_number": ok, "explain_seconds": 2.0,
                 "explanation": [{"text": "It is 9.", "facts": [], "problems": bad, "wrong_numbers": len(bad), "miscited": 0}]}
    else:
        base["right_decline"] = ok
    return base | extra


RUN = {"started": "2026-01-01T00:00:00+00:00", "question_file": "q", "models": {"m1": {}, "m2": {}},
       "rows": [row("m1", "a1", True), row("m1", "a2", False), row("m1", "u1", True, False),
                row("m2", "a1", True), row("m2", "a2", True), row("m2", "u1", False, False)]}


def test_tallies_and_pairs():
    assert tally(RUN, "m1", "right_analysis") == (1, 2) and tally(RUN, "m2", "right_decline") == (0, 1)
    assert compare(RUN, "right_analysis", "m1", "m2")[:2] == (0, 1)
    assert details(RUN, "m1")["flagged"] == 1


def test_report_lists_every_failure():
    text = render_report(RUN)
    assert "`m1` a2" in text and "`m2` u1" in text and "does not match" in text and all(label in text for label in MEASURES.values())


def test_failed_model_is_counted_not_hidden():
    broken = row("m1", "a3", False, plan=None, error="The model could not make a valid plan.", explanation=[], plan_seconds=None, explain_seconds=None)
    run = RUN | {"rows": [*RUN["rows"], broken]}
    assert tally(run, "m1", "right_analysis") == (1, 3) and "could not make a valid plan" in render_report(run)


def test_evaluation_screen(monkeypatch, tmp_path):
    path = tmp_path / "results.json"
    monkeypatch.setattr(evaluation, "PATH", path)
    monkeypatch.setenv("STU_PUBLIC_DEMO", "1")
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.radio(key="page").set_value("Evaluation").run()
    assert any("No evaluation" in i.value for i in app.info)
    path.write_text(json.dumps(RUN))
    app.run()
    assert not app.exception and len(app.table) == 2 and not app.dataframe  # tables that wrap, not ones that scroll sideways
    main = app.table[0].value
    assert list(main.columns) == list(RUN["models"]) and main.map(len).max().max() <= 24
