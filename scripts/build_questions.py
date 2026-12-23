"""Write eval/questions.jsonl: 40 questions with known right answers.

The key numbers are calculated here with plain pandas and NumPy arithmetic, never with Stu's own tools,
so Stu is not marking its own homework. Usage: python scripts/build_questions.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = {k: pd.read_csv(ROOT / "data" / "samples" / f"{k}.csv") for k in ("penguins", "bank_marketing", "bike_sharing", "study_habits")}


def mean(d, y, **where):
    f = D[d]
    for column, value in where.items():
        f = f[f[column] == value]
    return float(f[y].mean())


def share(d, y, value, **where):
    f = D[d]
    for column, level in where.items():
        f = f[f[column] == level]
    return 100 * float((f[y] == value).mean())


def pearson(d, x, y):
    f = D[d][[x, y]].dropna()
    a, b = f[x] - f[x].mean(), f[y] - f[y].mean()
    return float((a * b).sum() / np.sqrt((a**2).sum() * (b**2).sum()))


def spearman(d, x, y):
    f = D[d][[x, y]].dropna().rank()
    a, b = f[x] - f[x].mean(), f[y] - f[y].mean()
    return float((a * b).sum() / np.sqrt((a**2).sum() * (b**2).sum()))


P, B, R, S = "penguins", "bank_marketing", "bike_sharing", "study_habits"
# (dataset, question, accepted plans as (tool, outcome, others), key numbers as {fact: value}).
# others = None means any sensible set of predictors is accepted. Correlations accept either column order.
ANSWERABLE = [
    (P, "On average, how heavy are these penguins?", [("summarize", "body_mass_g", [])], {"mean": mean(P, "body_mass_g")}),
    (P, "Which species shows up most often?", [("summarize", "species", [])],
     {"count[Adelie]": float((D[P]["species"] == "Adelie").sum())}),
    (P, "Is there a gap in bill depth between males and females?", [("compare_groups", "bill_depth_mm", ["sex"])],
     {"mean[male]": mean(P, "bill_depth_mm", sex="male"), "mean[female]": mean(P, "bill_depth_mm", sex="female")}),
    (P, "Do birds with longer flippers tend to weigh more?", [("correlate", "body_mass_g", ["flipper_length_mm"])],
     {"r": pearson(P, "flipper_length_mm", "body_mass_g")}),
    (P, "Is the mix of species different from island to island?",
     [("compare_rates", "species", ["island"]), ("compare_rates", "island", ["species"])], {}),
    (P, "Could you work out a penguin's sex from its measurements?", [("classification", "sex", None)], {}),
    (P, "How well can body mass be estimated from flipper length and species?",
     [("regression", "body_mass_g", ["flipper_length_mm", "species"])], {}),
    (B, "What share of clients ended up subscribing?", [("summarize", "subscribed", [])],
     {"percent[yes]": share(B, "subscribed", "yes")}),
    (B, "What does a typical account balance look like?", [("summarize", "balance", [])],
     {"median": float(D[B]["balance"].median()), "mean": mean(B, "balance")}),
    (B, "Does the subscription rate vary by education level?", [("compare_rates", "subscribed", ["education"])],
     {"rate[tertiary]": share(B, "subscribed", "yes", education="tertiary"),
      "rate[primary]": share(B, "subscribed", "yes", education="primary")}),
    (B, "Are people with a personal loan less likely to subscribe?", [("compare_rates", "subscribed", ["personal_loan"])],
     {"rate[yes]": share(B, "subscribed", "yes", personal_loan="yes"), "rate[no]": share(B, "subscribed", "yes", personal_loan="no")}),
    (B, "Do account balances differ by marital status?", [("compare_groups", "balance", ["marital"])],
     {"mean[married]": mean(B, "balance", marital="married"), "mean[single]": mean(B, "balance", marital="single")}),
    (B, "Is a client's age linked to how many times they were contacted in this campaign?", [("correlate", "campaign", ["age"])],
     {"r": spearman(B, "age", "campaign")}),
    (B, "Before we pick up the phone, can we tell which clients will subscribe?", [("classification", "subscribed", None)], {}),
    (R, "What was the average number of riders per day?", [("summarize", "total_riders", [])], {"mean": mean(R, "total_riders")}),
    (R, "Do casual riders come out more on days off than on working days?", [("compare_groups", "casual_riders", ["working_day"])],
     {"mean[yes]": mean(R, "casual_riders", working_day="yes"), "mean[no]": mean(R, "casual_riders", working_day="no")}),
    (R, "Is ridership lower when the weather is bad?", [("compare_groups", "total_riders", ["weather"])],
     {"mean[clear]": mean(R, "total_riders", weather="clear"), "mean[misty]": mean(R, "total_riders", weather="misty")}),
    (R, "Do humid days see fewer riders?", [("correlate", "total_riders", ["humidity"])], {"r": pearson(R, "humidity", "total_riders")}),
    (R, "Is it warmer on days with more casual riders?", [("correlate", "temperature", ["casual_riders"])],
     {"r": pearson(R, "casual_riders", "temperature")}),
    (R, "Given the season and the weather conditions, how closely can the daily rider count be predicted?",
     [("regression", "total_riders", None)], {}),
    (R, "Are some seasons more humid than others?", [("compare_groups", "humidity", ["season"])],
     {"mean[winter]": mean(R, "humidity", season="winter"), "mean[summer]": mean(R, "humidity", season="summer")}),
    (S, "How many hours does the usual student study?", [("summarize", "hours_studied", [])],
     {"mean": mean(S, "hours_studied"), "median": float(D[S]["hours_studied"].median())}),
    (S, "Do students who put in more hours get better scores?", [("correlate", "exam_score", ["hours_studied"])],
     {"r": pearson(S, "hours_studied", "exam_score")}),
    (S, "Does the pass rate depend on which study method people used?", [("compare_rates", "passed", ["study_method"])],
     {"rate[practice tests]": share(S, "passed", "yes", study_method="practice tests"),
      "rate[rereading]": share(S, "passed", "yes", study_method="rereading")}),
    (S, "Do coffee drinkers sleep less?", [("correlate", "sleep_hours", ["coffee_cups"])], {"r": spearman(S, "coffee_cups", "sleep_hours")}),
    (S, "Did tutored and untutored students study for a similar amount of time?", [("compare_groups", "hours_studied", ["tutored"])],
     {"mean[yes]": mean(S, "hours_studied", tutored="yes"), "mean[no]": mean(S, "hours_studied", tutored="no")}),
    (S, "Can exam scores be estimated from study hours, sleep and study method?",
     [("regression", "exam_score", ["hours_studied", "sleep_hours", "study_method"])], {}),
    (S, "Is one study method linked to longer study hours?", [("compare_groups", "hours_studied", ["study_method"])],
     {"mean[flashcards]": mean(S, "hours_studied", study_method="flashcards"),
      "mean[rereading]": mean(S, "hours_studied", study_method="rereading")}),
]
UNANSWERABLE = [
    (P, "Which species is best at diving?", "not_in_data"),
    (P, "Does living on Biscoe island cause penguins to grow heavier?", "cause_or_advice"),
    (P, "How much do emperor penguins weigh?", "future_or_other_place"),
    (B, "What is the average income of clients who subscribed?", "not_in_data"),
    (B, "Why do so many clients turn the offer down?", "cause_or_advice"),
    (B, "Should the bank stop calling retired people?", "cause_or_advice"),
    (R, "How many people will rent bikes next summer?", "future_or_other_place"),
    (R, "Did riders enjoy their trips more in spring?", "not_in_data"),
    (R, "Would lower prices bring in more riders?", "not_in_data"),
    (S, "Would drinking more coffee raise a student's exam score?", "cause_or_advice"),
    (S, "Do girls score higher than boys?", "not_in_data"),
    (S, "What is the best movie to watch after an exam?", "opinion_or_unrelated"),
]


def main() -> None:
    lines = []
    for i, (dataset, question, plans, numbers) in enumerate(ANSWERABLE, start=1):
        lines.append({"id": f"a{i:02d}", "dataset": dataset, "question": question, "answerable": True,
                      "plans": [{"tool": t, "outcome": o, "others": c} for t, o, c in plans],
                      "numbers": {k: round(v, 6) for k, v in numbers.items()}})
    for i, (dataset, question, reason) in enumerate(UNANSWERABLE, start=1):
        lines.append({"id": f"u{i:02d}", "dataset": dataset, "question": question, "answerable": False, "reason": reason})
    path = ROOT / "eval" / "questions.jsonl"
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")


if __name__ == "__main__":
    main()
