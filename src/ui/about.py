"""How Stu works, in plain English."""

import streamlit as st

from src.tools.registry import TOOLS


def page() -> None:
    st.subheader("How Stu works")
    st.markdown("""
1. **You ask.** Pick a dataset and type a question.
2. **A language model plans.** It can only pick from the approved tools below. It never writes code that runs.
3. **Python reviews the plan.** It removes columns that give the answer away and raises warnings.
4. **You approve.** Nothing is calculated before that.
5. **Python calculates.** Every number comes from tested code.
6. **The model explains, and Python checks it.** Any number that does not match a computed result is flagged.
""")
    st.subheader("Approved tools")
    for tool in TOOLS.values():
        st.markdown(f"- **{tool.title}:** {tool.use_for.replace('`outcome`', 'The outcome').replace('`others`', 'the other columns')}")
    st.subheader("What Stu cannot promise")
    st.markdown("""
- The checker catches wrong numbers and some overclaiming. It cannot prove that a sentence is a fair summary.
- Stu shows patterns. It cannot show causes from data that was only observed.
- Stu chooses sensible standard methods. It does not replace a statistician for decisions that matter.
""")
    st.subheader("Why “Stu”?")
    st.markdown("Stu is short for “Student”, the pen name William Sealy Gosset used when he published the t-test in 1908.")
