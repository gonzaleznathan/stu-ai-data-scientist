"""The main screen: data, question, plan, approval, answer."""

from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from src import config
from src.data.loading import DataError, column_kinds, load_csv
from src.data.quality import QualityReport, check_quality
from src.data.samples import SAMPLES, load_sample
from src.llm.ollama import ModelError, Ollama
from src.llm.planner import DECLINES, MAX_QUESTION
from src.pipeline import Analysis, Proposal, approve, propose, revise, run
from src.report import build_report
from src.tools.base import ToolError
from src.tools.registry import MAX_PREDICTORS, TOOLS
from src.ui.charts import figure

DEMO = "Demo mode (no AI)"
LEVELS = {"problem": "🔴 Problem", "caution": "🟠 Caution", "note": "⚪ Note"}


def plain(text: object) -> str:
    """Show uploaded or model-written text as text: no links, images, math or color codes."""
    return re.sub(r"([\\`*_{}\[\]()#+!|~$<>:])", r"\\\1", str(text).replace("\n", " "))


@st.cache_resource
def client() -> Ollama:
    return Ollama()


@st.cache_data(ttl=20, show_spinner=False)
def models() -> tuple[list[str], str]:
    if config.public_demo():
        return [], "This public copy runs in demo mode only. Real models run on your own computer."
    try:
        found = list(client().installed())
    except ModelError as exc:
        return [], str(exc)
    return found, "" if found else "Ollama is running, but none of Stu's models are installed."


def _reset() -> None:
    for key in ("proposal", "analysis", "error"):
        st.session_state.pop(key, None)


def _choose_data() -> tuple[pd.DataFrame, str, str | None] | None:
    st.subheader("1. Choose data")
    source = st.segmented_control("Data source", ["Sample dataset", "Upload a CSV"], default="Sample dataset", key="source",
                                  on_change=_reset, label_visibility="collapsed")
    if source == "Upload a CSV":
        st.caption(f"Up to {config.MAX_BYTES // 1024**2} MB, {config.MAX_ROWS:,} rows and {config.MAX_COLUMNS} columns. "
                   + ("This is a public server, so do not upload private data. Files are kept in memory for this visit only."
                      if config.public_demo() else "Your file stays on this computer."))
        file = st.file_uploader("CSV file", type=["csv", "tsv", "txt"], on_change=_reset, key="upload")
        if file is None:
            return None
        try:
            return load_csv(file.getvalue(), file.name), file.name, None
        except DataError as exc:
            st.error(plain(exc))
            return None
    key = st.selectbox("Sample dataset", list(SAMPLES), format_func=lambda k: SAMPLES[k].title, key="sample", on_change=_reset)
    sample = SAMPLES[key]
    if sample.synthetic:
        st.info("**Synthetic data.** These students are invented for practice.")
    st.caption(f"{plain(sample.about)} License: {sample.license}. {plain(sample.credit)}")
    return load_sample(key), sample.title, key


def _quality(frame: pd.DataFrame) -> QualityReport:
    report = check_quality(frame)
    st.subheader("2. Check the data")
    for box, (label, value) in zip(st.columns(4), [("Rows", report.rows), ("Columns", report.columns), ("Missing cells", report.missing_cells),
                                                   ("Duplicate rows", report.duplicate_rows)], strict=True):
        box.metric(label, f"{value:,}")
    serious = [f for f in report.findings if f.level != "note"]
    with st.expander(f"Data quality report: {len(serious)} {'thing' if len(serious) == 1 else 'things'} to watch"):
        if report.findings:
            st.dataframe(pd.DataFrame([{"Level": LEVELS[f.level], "Column": f.column or "Whole table", "What Stu found": f.message}
                                       for f in report.findings]), hide_index=True, width="stretch")
        else:
            st.write("No problems found.")
        st.write("**Columns**")
        st.dataframe(report.table, hide_index=True, width="stretch")
        st.write("**First rows**")
        st.dataframe(frame.head(8), hide_index=True, width="stretch")
    return report


def _question(frame: pd.DataFrame, sample: str | None) -> str | None:
    st.subheader("3. Ask a question")
    if sample:
        picked = st.pills("Try one of these", SAMPLES[sample].questions, key=f"pick-{sample}")
        if picked and picked != st.session_state.get("last_pick"):
            st.session_state.question = picked
        st.session_state.last_pick = picked
    found, problem = models()
    options = [DEMO, *found]
    best = next((m for m in ("qwen3.5:9b", "qwen2.5:7b") if m in options), DEMO)  # best scores in the evaluation first
    default = options.index(best)
    left, right = st.columns([3, 1])
    question = left.text_input("Your question", key="question", max_chars=MAX_QUESTION, placeholder="For example: do these groups differ?")
    choice = right.selectbox("Who plans and explains", options, index=default, key="model")
    model = None if choice == DEMO else choice
    if model is None:
        st.warning(f"**Demo mode: no AI is being used.** Simple written rules stand in for the language model. "
                   f"To see what real models wrote, open **Real AI answers** in the sidebar. {plain(problem)}")
    if st.button("Ask Stu", type="primary", icon="🔎"):
        _reset()
        try:
            with st.spinner("Stu is choosing an analysis..."):
                st.session_state.proposal = propose(frame, question, sample, model, client() if model else None)
        except (ToolError, ModelError) as exc:
            st.session_state.error = str(exc)
    if error := st.session_state.get("error"):
        st.error(plain(error))
        st.caption("Try naming the columns you mean, or pick a different model.")
    return model


def _show_cautions(items: list) -> None:
    for c in items:
        st.warning(plain(c.message), icon="⚠️")


def _plan(frame: pd.DataFrame, proposal: Proposal, sample: str | None, model: str | None) -> None:
    plan = proposal.plan
    st.subheader("4. Review the plan")
    if not plan.answerable:
        st.info(f"**This data can't answer that.** {DECLINES[plan.decline]}")
        st.write(f"Reason given by {plain(plan.author)}: {plain(plan.why)}")
        st.caption("You can reword the question, or choose an analysis yourself below.")
    else:
        with st.container(border=True):
            st.markdown(f"**{TOOLS[plan.tool].title}** · proposed by {plain(plan.author)}")
            st.markdown(f"**Outcome:** {plain(plan.outcome)}")
            st.markdown(f"**Other columns:** {plain(', '.join(plan.others)) or 'none'}")
            st.markdown(f"**Why:** {plain(plan.why)}")
            if proposal.removed:
                st.markdown("**Left out because they give the answer away:** "
                            + "; ".join(f"{plain(c)} ({plain(proposal.leaks[c])})" for c in proposal.removed))
        _show_cautions(proposal.cautions)
    with st.expander("Change the plan" if plan.answerable else "Choose an analysis yourself"):
        kinds = column_kinds(frame)
        usable = [c for c, k in kinds.items() if k in {"number", "category"}]
        if len(usable) < 1:
            st.write("No columns in this data can be analyzed.")
        else:
            tools = list(TOOLS)
            tool = st.selectbox("Analysis", tools, index=tools.index(plan.tool) if plan.tool in tools else 0,
                                format_func=lambda t: TOOLS[t].title, key="edit-tool")
            outcome = st.selectbox("Outcome", usable, index=usable.index(plan.outcome) if plan.outcome in usable else 0, key="edit-outcome")
            others = st.multiselect("Other columns", usable, default=[c for c in plan.others if c in usable],
                                    max_selections=MAX_PREDICTORS, key="edit-others")
            if st.button("Use this plan"):
                try:
                    st.session_state.proposal = revise(frame, proposal, tool, outcome, others, sample)
                    st.session_state.pop("analysis", None)
                    st.rerun()
                except ToolError as exc:
                    st.error(plain(exc))
    if plan.answerable and "analysis" not in st.session_state:
        st.caption("Nothing has been calculated yet. Stu waits for your approval.")
        if st.button("Approve and run", type="primary", icon="✅"):
            approve(proposal)
            try:
                with st.spinner("Calculating, explaining and checking..."):
                    st.session_state.analysis = run(frame, proposal, model, client() if model else None)
                st.rerun()
            except ToolError as exc:
                proposal.approved = False
                st.error(plain(exc))


def show_answer(analysis: Analysis, quality: QualityReport, title: str, sample: str | None, heading: str = "5. The answer") -> None:
    result = analysis.result
    st.subheader(heading)
    st.markdown(f"#### {plain(result.headline)}")
    st.caption(f"Computed by Python. Method: {result.method}. {result.why}")
    fig, note = figure(result)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption(plain(note))

    st.markdown(f"**In plain English**, written by {plain(analysis.explained_by)}")
    for c in analysis.explanation:
        if c.ok:
            st.markdown(f"✅ {plain(c.text)}")
        else:
            st.markdown(f"🚩 {plain(c.text)}")
            st.error("Stu flagged this sentence. " + plain(" ".join(c.problems)))
        if c.notes:
            st.info(plain(" ".join(c.notes)))
    total = len(analysis.explanation)
    st.caption(f"Python checked every number and claim: {total - analysis.flagged} of {total} sentences passed. "
               "Passing means the numbers match the results. It does not guarantee that the wording is perfect.")

    st.markdown("**Limits and warnings**")
    if analysis.cautions:
        _show_cautions(analysis.cautions)
    else:
        st.write("No specific warnings were raised.")

    with st.expander("All computed results"):
        st.dataframe(pd.DataFrame({"Result": [f.label for f in result.facts], "Value": [f.display for f in result.facts]}),
                     hide_index=True, width="stretch")
    for name, table in result.tables.items():
        with st.expander(plain(name)):
            st.dataframe(table, hide_index=True, width="stretch")
    credit = SAMPLES[sample].credit if sample else ""
    st.download_button("Download the report", build_report(analysis, quality, title, credit, bool(sample and SAMPLES[sample].synthetic)),
                       "stu-report.html", "text/html", icon="⬇️", on_click="ignore")


def page() -> None:
    chosen = _choose_data()
    if chosen is None:
        return
    frame, title, sample = chosen
    quality = _quality(frame)
    model = _question(frame, sample)
    proposal: Proposal | None = st.session_state.get("proposal")
    if proposal is None:
        return
    _plan(frame, proposal, sample, model)
    if analysis := st.session_state.get("analysis"):
        show_answer(analysis, quality, title, sample)
    show_record(proposal)


def show_record(proposal: Proposal) -> None:
    st.subheader("Step-by-step record")
    for number, step in enumerate(proposal.record.steps, start=1):
        st.markdown(f"{number}. **{plain(step.title)}** · {plain(step.who)} · {plain(step.at)}  \n{plain(step.detail)}")
