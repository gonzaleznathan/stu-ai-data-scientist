"""Check the saved explanations again with the current claim checker and the reading notes, without calling a model.

The original scores stay as they were on the day. The new ones are stored beside them, and the report shows both.
Usage: python scripts/rescore.py
"""

import json

from scripts.evaluate import correct_result
from src import config
from src.benchmark import render_report, write_csv
from src.checks.claims import Claim, check_explanation
from src.data.samples import load_sample
from src.pipeline import context_names

FOLDER = config.ROOT / "docs" / "benchmark"


def main() -> None:
    run = json.loads((FOLDER / "results.json").read_text(encoding="utf-8"))
    questions = {q["id"]: q for q in map(json.loads, (config.ROOT / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines())}
    results = {i: correct_result(q) for i, q in questions.items() if q["answerable"]}
    notes = json.loads((config.ROOT / "eval" / "reading_notes.json").read_text(encoding="utf-8"))
    misread = {(n["model"], n["id"]) for n in notes["wrong"]}
    for row in run["rows"]:
        if not row["answerable"]:
            continue
        claims = [Claim(s["text"], tuple(s["facts"])) for s in row["explanation"]]
        checked = check_explanation(claims, results[row["id"]], context_names(load_sample(questions[row["id"]]["dataset"])))
        for sentence, new in zip(row["explanation"], checked, strict=True):
            sentence["problems_rechecked"] = new.problems
        quoted = any(any(ch.isdigit() for ch in c.text) for c in claims)
        row["numbers_right_rechecked"] = (quoted and not any(c.wrong_numbers for c in checked)
                                          and (row["model"], row["id"]) not in misread)
    (FOLDER / "results.json").write_text(json.dumps(run, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(run, FOLDER / "outcomes.csv")
    (FOLDER / "report.md").write_text(render_report(run), encoding="utf-8")


if __name__ == "__main__":
    main()
