"""Compare language models on Stu's question set. Needs Ollama running.

Usage: python scripts/evaluate.py                         all questions, all models, saved to docs/benchmark
       python scripts/evaluate.py --practice --out var/x  the practice questions
       python scripts/evaluate.py --offline --out var/x   demo rules only, no model

Each question is scored in two separate parts, so a weak planner does not hide a good explainer:
1. Planning: the model picks a tool and columns, or declines.
2. Explaining: every model explains the same correct result, and every number is checked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

from src import config
from src.benchmark import render_report, write_csv
from src.checks.claims import check_explanation
from src.checks.guards import find_leaks
from src.data.samples import SAMPLES, load_sample
from src.llm.explainer import explain_with_model
from src.llm.offline import AUTHOR, explain_offline, plan_offline
from src.llm.ollama import ModelError, Ollama
from src.llm.planner import plan_with_model
from src.pipeline import context_names
from src.scoring import plan_is_right, states_number
from src.tools.base import ToolResult
from src.tools.registry import run_tool, usable_predictors


def correct_result(question: dict) -> ToolResult:
    """The result every model has to explain, from the first accepted plan."""
    frame, plan = load_sample(question["dataset"]), question["plans"][0]
    others = plan["others"]
    if others is None:
        usable = usable_predictors(frame, plan["outcome"])
        others = [c for c in usable if c not in find_leaks(frame, plan["outcome"], usable, SAMPLES[question["dataset"]].leaks.get(plan["outcome"]))]
    return run_tool(frame, plan["tool"], plan["outcome"], others)


def score(question: dict, model: str, client: Ollama | None, result: ToolResult | None) -> dict:
    frame = load_sample(question["dataset"])
    row: dict = {"id": question["id"], "model": model, "answerable": question["answerable"], "question": question["question"],
                 "error": "", "declined": False, "plan": None, "plan_seconds": None, "attempts": None, "right_analysis": None,
                 "right_decline": None}
    try:
        plan = (plan_with_model(client, model, frame, question["question"], SAMPLES[question["dataset"]].about) if client
                else plan_offline(frame, question["question"]))
        row |= {"declined": not plan.answerable, "plan_seconds": round(plan.seconds, 2), "attempts": plan.attempts, "why": plan.why,
                "plan": {"tool": plan.tool, "outcome": plan.outcome, "others": list(plan.others)} if plan.answerable else {"decline": plan.decline}}
    except ModelError as exc:
        row["error"] = str(exc)
    if not question["answerable"]:
        row["right_decline"] = row["declined"]
        return row
    row["right_analysis"] = bool(row["plan"] and not row["declined"] and plan_is_right(row["plan"], question["plans"]))

    row |= {"explanation": [], "explain_seconds": None, "numbers_right": False, "states_key_number": None, "explain_error": ""}
    try:
        claims, seconds = explain_with_model(client, model, question["question"], result) if client else (explain_offline(result), 0.0)
    except ModelError as exc:
        row["explain_error"] = str(exc)
        return row
    checked = check_explanation(claims, result, context_names(frame))
    text = " ".join(c.text for c in claims)
    quoted = any(any(ch.isdigit() for ch in c.text) for c in claims)
    row |= {"explain_seconds": round(seconds, 2),
            "explanation": [{"text": c.text, "facts": list(k.facts), "problems": c.problems, "wrong_numbers": c.wrong_numbers,
                             "miscited": c.miscited} for c, k in zip(checked, claims, strict=True)],
            "numbers_right": quoted and not any(c.wrong_numbers for c in checked)}
    if question["numbers"]:
        row["states_key_number"] = any(states_number(text, v) for v in question["numbers"].values())
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=",".join(config.MODELS))
    parser.add_argument("--practice", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", default="docs/benchmark")
    args = parser.parse_args()
    source = config.ROOT / "eval" / ("practice.jsonl" if args.practice else "questions.jsonl")
    questions = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    results = {q["id"]: correct_result(q) for q in questions if q["answerable"]}
    client = None if args.offline else Ollama()
    models = [AUTHOR] if args.offline else args.models.split(",")
    installed = client.installed() if client else {}
    if client and (absent := [m for m in models if m not in installed]):
        raise SystemExit(f"Not installed in Ollama: {', '.join(absent)}")
    run = {
        "started": datetime.now(UTC).isoformat(timespec="seconds"), "question_file": source.name,
        "question_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "computer": platform.machine(), "python": platform.python_version(),
        "ollama": client.version() if client else None, "settings": {"temperature": 0, "seed": config.SEED, "thinking": False},
        "models": {m: {"digest": installed[m].get("digest"), **{k: (installed[m].get("details") or {}).get(k) for k in (
            "parameter_size", "quantization_level")}} if client else {} for m in models}, "rows": [],
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for model in models:
        if client:
            client.ask(model, "Reply in JSON.", "Say hello.", {"type": "object", "properties": {"hello": {"type": "string"}}})  # loads the model
        for question in questions:
            row = score(question, model, client, results.get(question["id"]))
            run["rows"].append(row)
            mark = row["right_analysis"] if question["answerable"] else row["right_decline"]
            print(f"{model:>14} {row['id']} plan={'right' if mark else 'WRONG'} numbers={row.get('numbers_right')} {row['error'][:80]}", flush=True)
        if client:
            client.release(model)
        (out / "results.json").write_text(json.dumps(run, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")  # saved after each model
    write_csv(run, out / "outcomes.csv")
    (out / "report.md").write_text(render_report(run), encoding="utf-8")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
