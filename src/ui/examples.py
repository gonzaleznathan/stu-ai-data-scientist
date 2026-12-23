"""Real model answers, saved from a Mac, with Python's checks run again live."""

from __future__ import annotations

import streamlit as st

from src.data.quality import check_quality
from src.data.samples import SAMPLES, load_sample
from src.llm.planner import DECLINES
from src.llm.replay import replay, saved_answers
from src.tools.registry import TOOLS
from src.ui.ask import plain, show_answer, show_record


def page() -> None:
    st.subheader("Real AI answers")
    saved = saved_answers()
    if not saved:
        st.info("No answers have been saved yet.")
        return
    st.markdown("These plans and explanations came from real Qwen models running on a Mac. **The AI's words are saved. The calculations and "
                "checks run again now**, on this page. They were picked to show good answers, an honest refusal and mistakes that Stu caught. "
                "The Evaluation screen has the full scores.")
    index = st.selectbox("Example", range(len(saved)), format_func=lambda i: saved[i]["title"], key="example")
    item = saved[index]
    sample = SAMPLES[item["dataset"]]
    st.caption(f"Model: {item['model']}. Recorded {item['recorded']}. Data: {plain(sample.title)}.")
    with st.spinner("Recalculating and checking..."):
        proposal, analysis = replay(item)
    st.markdown(f"**Question:** {plain(item['question'])}")
    if analysis is None:
        st.info(f"**This data can't answer that.** {DECLINES[proposal.plan.decline]}")
        st.write(f"The model's reason: {plain(proposal.plan.why)}")
    else:
        plan = proposal.plan
        st.markdown(f"**The model's plan:** {TOOLS[plan.tool].title}. Outcome: {plain(plan.outcome)}. Other columns: {plain(', '.join(plan.others)) or 'none'}.")
        show_answer(analysis, check_quality(load_sample(item["dataset"])), sample.title, item["dataset"], heading="The answer")
    show_record(proposal)
