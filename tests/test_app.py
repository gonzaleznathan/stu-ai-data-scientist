"""The app and report, driven the way a person would use them. Demo mode only."""

import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.data.quality import check_quality
from src.data.samples import load_sample
from src.pipeline import approve, propose, run
from src.report import build_report
from src.ui.ask import DEMO, plain


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("STU_PUBLIC_DEMO", "1")
    test = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not test.exception
    return test


def press(app, label):
    return next(b for b in app.button if b.label == label).click().run()


def text(app):
    return " ".join(e.value for kind in (app.markdown, app.caption, app.info, app.warning, app.error, app.subheader, app.title) for e in kind)


def test_first_screen(app):
    assert config.TAGLINE in text(app) and any(b.label == "Ask Stu" for b in app.button)
    assert app.selectbox(key="model").options == [DEMO] and "no AI is being used" in text(app)


def test_ask_approve_answer(app):
    app.text_input(key="question").set_value("Do the three species differ in body mass?")
    press(app, "Ask Stu")
    assert "Nothing has been calculated yet" in text(app) and "5. The answer" not in text(app)
    press(app, "Approve and run")
    assert not app.exception and "5. The answer" in text(app) and "Approved the plan" in text(app)
    assert "4 of 4" in text(app) or "3 of 3" in text(app) or "2 of 2" in text(app)


def test_decline_offers_no_run_button(app):
    app.text_input(key="question").set_value("Which penguins live the longest?")
    press(app, "Ask Stu")
    assert "This data can't answer that" in text(app)
    assert not any(b.label == "Approve and run" for b in app.button)


def test_blank_question_and_bad_edit_give_messages(app):
    press(app, "Ask Stu")
    assert any("Type a question" in e.value for e in app.error)
    app.text_input(key="question").set_value("Do the three species differ in body mass?")
    press(app, "Ask Stu")
    app.selectbox(key="edit-tool").set_value("correlate")
    press(app, "Use this plan")
    assert any("not a number" in e.value for e in app.error)


def test_changing_data_clears_the_old_answer(app):
    app.text_input(key="question").set_value("Do the three species differ in body mass?")
    press(app, "Ask Stu")
    app.selectbox(key="sample").set_value("study_habits").run()
    assert "4. Review the plan" not in text(app) and "Synthetic data" in text(app)


def test_other_page(app):
    app.radio(key="page").set_value("How it works").run()
    assert not app.exception and "Gosset" in text(app)


def test_untrusted_text_cannot_become_markup():
    assert "![" not in plain("![x](http://evil)") and "\\$" in plain("$x$") and "\\:red" in plain(":red[x]")


def test_report_is_complete_and_escapes_uploaded_names():
    frame = load_sample("study_habits").rename(columns={"exam_score": "<script>alert(1)</script>"})
    p = propose(frame, "Is script alert related to hours studied?")
    assert p.plan.tool == "correlate"
    approve(p)
    page = build_report(run(frame, p), check_quality(frame), "study", synthetic=True)
    body = page[page.index("<body>"):]
    assert "<script>alert(1)" not in body and "&lt;script&gt;alert(1)" in body
    for part in (config.TAGLINE, "synthetic", "Approved the plan", "Limits and warnings", "All computed results", "scikit-learn"):
        assert part in body
