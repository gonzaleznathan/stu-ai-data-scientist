"""Record real model answers for the "Real AI answers" screen. Needs Ollama. Usage: python scripts/save_answers.py

Replies are stored exactly as the model gave them. If a model behaves differently from what a title says, change the title, not the reply.
"""

import json
from datetime import date

from src.data.samples import load_sample
from src.llm.ollama import Ollama
from src.llm.replay import PATH, Recorder, replay
from src.pipeline import approve, propose, run

EXAMPLES: list[tuple[str, str, str, str]] = [
    # (title, dataset, question, model)
    ("Caught: two real numbers, attached to the wrong groups", "study_habits",
     "Did tutored and untutored students study for a similar amount of time?", "qwen2.5:7b"),
    ("Caught: the AI contradicts itself about a prediction", "bank_marketing",
     "Before we pick up the phone, can we tell which clients will subscribe?", "qwen2.5:7b"),
    ("Caught: cause-and-effect wording", "study_habits",
     "Can exam scores be estimated from study hours, sleep and study method?", "qwen2.5:1.5b"),
    ("A good answer: penguin body mass", "penguins", "Do the three species differ in body mass?", "qwen3.5:9b"),
    ("An honest refusal: coffee and exam scores", "study_habits",
     "Would drinking more coffee raise a student's exam score?", "qwen3.5:9b"),
]


def main() -> None:
    client = Ollama()
    saved = []
    for title, dataset, question, model in EXAMPLES:
        recorder, frame = Recorder(client), load_sample(dataset)
        proposal = propose(frame, question, dataset, model, recorder)
        if proposal.plan.answerable:
            approve(proposal)
            run(frame, proposal, model, recorder)
        item = {"title": title, "dataset": dataset, "question": question, "model": model, "recorded": date.today().isoformat(),
                "replies": recorder.replies}
        saved.append(item)
        _, analysis = replay(item)
        print(f"\n{title} [{model}]")
        for c in analysis.explanation if analysis else []:
            print("  ", "ok  " if c.ok else "FLAG", c.text, " ".join(c.problems))
    PATH.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
