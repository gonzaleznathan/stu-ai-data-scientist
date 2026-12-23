"""The whole job in order: plan, warn, wait for approval, calculate, explain, check."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import pandas as pd

from src.checks.claims import CheckedClaim, check_explanation
from src.checks.guards import PREDICTIONS, find_leaks, plan_cautions
from src.data.loading import column_kinds, level_text
from src.data.samples import SAMPLES
from src.llm.explainer import explain_with_model
from src.llm.offline import AUTHOR, explain_offline, plan_offline
from src.llm.ollama import ModelError, Ollama
from src.llm.planner import DECLINES, Plan, complete, plan_with_model
from src.record import Record
from src.tools.base import Caution, ToolError, ToolResult
from src.tools.registry import TOOLS, run_tool


class NotApproved(RuntimeError):
    """Raised if anything tries to run a plan a person has not approved."""


@dataclass
class Proposal:
    question: str
    plan: Plan
    record: Record
    cautions: list[Caution] = field(default_factory=list)
    leaks: dict[str, str] = field(default_factory=dict)
    removed: tuple[str, ...] = ()
    approved: bool = False


@dataclass
class Analysis:
    proposal: Proposal
    result: ToolResult
    explanation: list[CheckedClaim]
    explained_by: str

    @property
    def cautions(self) -> list[Caution]:
        """Plan and result warnings, without repeats."""
        return list(dict.fromkeys([*self.proposal.cautions, *self.result.cautions]))

    @property
    def flagged(self) -> int:
        return sum(not c.ok for c in self.explanation)


def _describe(plan: Plan) -> str:
    text = f"{TOOLS[plan.tool].title}: outcome “{plan.outcome}”"
    return text + (f", with {', '.join(f'“{c}”' for c in plan.others)}" if plan.others else "")


def _review(frame: pd.DataFrame, question: str, plan: Plan, sample: str | None, record: Record, drop_leaks: bool) -> Proposal:
    """Python's own look at the plan: remove giveaway columns and add warnings."""
    leaks: dict[str, str] = {}
    removed: tuple[str, ...] = ()
    if plan.tool in PREDICTIONS:
        known = SAMPLES[sample].leaks.get(plan.outcome) if sample else None
        leaks = find_leaks(frame, plan.outcome, list(plan.others), known)
        if leaks and drop_leaks:
            kept = tuple(c for c in plan.others if c not in leaks)
            if kept:
                removed, plan = tuple(leaks), replace(plan, others=kept)
                record.add("Python", "Removed columns that give the answer away", "; ".join(f"“{c}”: {why}" for c, why in leaks.items()))
    cautions = plan_cautions(frame, question, plan.tool, plan.outcome, list(plan.others), leaks)
    record.add("Python", "Checked the plan", f"The tool and columns are allowed. Warnings raised: {len(cautions) or 'none'}.")
    return Proposal(question, plan, record, cautions, leaks, removed)


def propose(frame: pd.DataFrame, question: str, sample: str | None = None, model: str | None = None,
            client: Ollama | None = None) -> Proposal:
    """Make a plan. Nothing is calculated for the answer yet."""
    question = question.strip()
    if not question:
        raise ToolError("Type a question first.")
    record = Record()
    record.add("You", "Asked a question", question)
    if model:
        about = SAMPLES[sample].about if sample else ""
        plan = plan_with_model(client or Ollama(), model, frame, question, about)
    else:
        plan = plan_offline(frame, question)
    if not plan.answerable:
        record.add(plan.author, "Declined the question", DECLINES[plan.decline])
        return Proposal(question, plan, record)
    record.add(plan.author, "Proposed a plan", f"{_describe(plan)}. {plan.why}".strip())
    return _review(frame, question, plan, sample, record, drop_leaks=True)


def revise(frame: pd.DataFrame, proposal: Proposal, tool: str, outcome: str, others: list[str], sample: str | None = None) -> Proposal:
    """A person changed the plan. Their columns are kept, but leaks still raise a warning."""
    plan = complete(frame, Plan(True, tool, outcome, tuple(others), "Chosen by you.", author="You"))
    proposal.record.add("You", "Changed the plan", _describe(plan))
    return _review(frame, proposal.question, plan, sample, proposal.record, drop_leaks=False)


def approve(proposal: Proposal) -> None:
    if not proposal.plan.answerable:
        raise NotApproved("There is no plan to approve.")
    proposal.approved = True
    proposal.record.add("You", "Approved the plan", _describe(proposal.plan))


def context_names(frame: pd.DataFrame) -> list[str]:
    """Column and group names, so digits inside them are not mistaken for results."""
    names = [str(c) for c in frame.columns]
    for column, kind in column_kinds(frame).items():
        if kind == "category":
            names += [level_text(v) for v in frame[column].dropna().unique()]
    return names


def run(frame: pd.DataFrame, proposal: Proposal, model: str | None = None, client: Ollama | None = None) -> Analysis:
    if not proposal.approved:
        raise NotApproved("A person must approve the plan before it runs.")
    plan, record = proposal.plan, proposal.record
    result = run_tool(frame, plan.tool, plan.outcome, list(plan.others))
    record.add("Python", "Ran the analysis", f"{result.method}. {result.why}")
    author = AUTHOR
    claims = None
    if model:
        try:
            claims, _ = explain_with_model(client or Ollama(), model, proposal.question, result)
            author = model
        except ModelError as exc:
            record.add(model, "Could not write an explanation", f"{exc} Stu used its built-in wording instead.")
    if claims is None:
        claims = explain_offline(result)
    record.add(author, "Wrote the explanation", f"{len(claims)} sentences.")
    checked = check_explanation(claims, result, context_names(frame))
    bad = sum(not c.ok for c in checked)
    record.add("Python", "Checked every number and claim",
               f"{sum(len(c.matched) for c in checked)} numbers matched. " + (f"Sentences flagged: {bad}." if bad else "Nothing flagged."))
    return Analysis(proposal, result, checked, author)
