"""Ask the model to explain a finished result. It sees computed facts only, never the raw data."""

from __future__ import annotations

import json
from typing import Any

from src.checks.claims import Claim
from src.llm.ollama import ModelError, Ollama
from src.tools.base import ToolResult

MAX_FACTS = 40
PREDICTION_RULE = "- Say whether the model clearly beats the baseline, and how large its typical error or balanced accuracy is."
TEST_RULE = "- If the p-value is 0.05 or more, say there is no clear evidence of a difference or link."
SUMMARY_RULE = "- This is a description only. Do not mention significance."

SYSTEM = """You are Stu, a friendly, careful data scientist. Explain a finished analysis to someone who has never studied statistics.

Rules:
- Write 2 to 4 short sentences. The first one answers the question directly.
- Use only numbers from the results list, copied exactly as shown. Never work out a new number.
- For each sentence, list in "facts" the key of every result whose number you used.
- Never say one thing causes, affects or improves another. Say they are related, or that groups differ.
{extra}
- Be honest about uncertainty. Do not repeat the warnings; they are shown separately.
Reply in JSON."""


def explain_schema(keys: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"sentences": {"type": "array", "minItems": 2, "maxItems": 4, "items": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "facts": {"type": "array", "items": {"type": "string", "enum": keys}}},
            "required": ["text", "facts"]}}},
        "required": ["sentences"],
    }


def explain_with_model(client: Ollama, model: str, question: str, result: ToolResult) -> tuple[list[Claim], float]:
    facts = result.facts[:MAX_FACTS]
    listing = "\n".join(f"- {json.dumps(f.key, ensure_ascii=False)}: {f.label} = {f.display}" for f in facts)
    prompt = (f"Question: {json.dumps(question, ensure_ascii=False)}\nMethod: {result.method}\n"
              f"Main finding (computed): {result.headline}\nResults:\n{listing}")
    extra = PREDICTION_RULE if result.beats_baseline is not None else SUMMARY_RULE if result.significant is None else TEST_RULE
    reply = client.ask(model, SYSTEM.replace("{extra}", extra), prompt, explain_schema([f.key for f in facts]))
    claims = [Claim(str(s["text"]).strip()[:600], tuple(str(k) for k in s.get("facts") or []))
              for s in reply.data.get("sentences") or [] if isinstance(s, dict) and str(s.get("text") or "").strip()]
    if not claims:
        raise ModelError("The model did not write an explanation.")
    return list({c.text: c for c in claims}.values()), reply.seconds  # small models sometimes repeat a sentence
