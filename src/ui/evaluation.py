"""The saved evaluation: how well real models did, including where they failed."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src import config
from src.benchmark import MEASURES, details, percent, rechecked, tally
from src.ui.ask import plain

PATH = config.ROOT / "docs" / "benchmark" / "results.json"


def page() -> None:
    st.subheader("How well does Stu do?")
    if not PATH.exists():
        st.info("No evaluation has been saved yet.")
        return
    run = json.loads(PATH.read_text(encoding="utf-8"))
    models = list(run["models"])
    st.markdown("Each model answered the same 40 questions: 28 the data can answer, and 12 it cannot. The right answers were worked out "
                f"separately, before any model ran. These are saved results from real models on {run['started'][:10]}, run on one Mac.")
    measures = dict(MEASURES)
    if rechecked(run):
        measures["numbers_right_rechecked"] = "Reported correct numbers, after reading every sentence"
    st.dataframe(pd.DataFrame([{"Measure": label, **{m: percent(*tally(run, m, key)) for m in models}} for key, label in measures.items()]),
                 hide_index=True, width="stretch")
    st.caption("The interval shows how far chance could move each score. When intervals overlap a lot, the difference may not be real. "
               "“Correct numbers” means the explanation quoted at least one number and none was wrong.")
    info = {m: details(run, m) for m in models}

    def cells(show) -> dict[str, str]:
        return {m: show(info[m]) for m in models}

    st.markdown("**More detail**")
    st.dataframe(pd.DataFrame([
        {"Detail": "Median time to plan", **cells(lambda d: f"{d['plan_seconds']:.1f} s")},
        {"Detail": "Median time to explain", **cells(lambda d: f"{d['explain_seconds']:.1f} s")},
        {"Detail": "Declined a question the data can answer", **cells(lambda d: f"{d['wrongly_declined']} / {d['answerable']}")},
        {"Detail": "No valid plan after one retry", **cells(lambda d: f"{d['invalid_plans']} / {d['questions']}")},
        {"Detail": "Sentences flagged by the checker", **cells(lambda d: f"{d['flagged']} / {d['sentences']}")},
    ]), hide_index=True, width="stretch")

    st.markdown("**Look at one question**")
    questions = {r["id"]: r["question"] for r in run["rows"]}
    chosen = st.selectbox("Question", list(questions), format_func=lambda i: f"{i}: {questions[i]}")
    for r in (r for r in run["rows"] if r["id"] == chosen):
        right = r["right_analysis"] if r["answerable"] else r["right_decline"]
        plan = r["plan"] or {}
        did = r["error"] or ("Declined: this data can't answer that." if r["declined"]
                             else f"{plan['tool']} with outcome {plan['outcome']} and {', '.join(plan['others']) or 'no other columns'}")
        with st.container(border=True):
            st.markdown(f"**{plain(r['model'])}** · {'✅ right plan' if right else '❌ wrong plan'}  \n{plain(did)}")
            for s in r.get("explanation", []):
                problems = s.get("problems_rechecked", s["problems"])
                st.markdown(("🚩 " if problems else "✅ ") + plain(s["text"]))
                if problems:
                    st.caption("Flagged: " + plain(" ".join(problems)))
