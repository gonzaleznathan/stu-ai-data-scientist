"""Saved replies from real models. Python repeats the calculation and every check live; only the model's words are stored."""

from __future__ import annotations

import json
from typing import Any

from src import config
from src.data.samples import load_sample
from src.llm.ollama import ModelError, Ollama, Reply
from src.pipeline import Analysis, Proposal, approve, propose, run

PATH = config.ROOT / "data" / "saved_answers.json"


class Recorder:
    """Passes requests to a real model and keeps each reply."""

    def __init__(self, client: Ollama):
        self.client, self.replies = client, []

    def ask(self, model: str, system: str, user: str, schema: dict[str, Any], timeout_s: float = 180) -> Reply:
        reply = self.client.ask(model, system, user, schema, timeout_s)
        self.replies.append({"data": reply.data, "seconds": round(reply.seconds, 2)})
        return reply


class Replay:
    """Gives back the saved replies in order."""

    def __init__(self, replies: list[dict[str, Any]]):
        self._replies = list(replies)

    def ask(self, *_: Any, **__: Any) -> Reply:
        if not self._replies:
            raise ModelError("There is no saved reply for this step.")
        saved = self._replies.pop(0)
        return Reply(saved["data"], saved["seconds"])


def saved_answers() -> list[dict[str, Any]]:
    return json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else []


def replay(saved: dict[str, Any]) -> tuple[Proposal, Analysis | None]:
    """The proposal, and the analysis unless the model declined."""
    frame, client = load_sample(saved["dataset"]), Replay(saved["replies"])
    proposal = propose(frame, saved["question"], saved["dataset"], saved["model"], client)
    if not proposal.plan.answerable:
        return proposal, None
    approve(proposal)
    return proposal, run(frame, proposal, saved["model"], client)
