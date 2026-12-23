"""Rebuild data/samples from the original public files, plus one synthetic dataset.

Usage: python scripts/build_datasets.py [folder with penguins.csv, bank.csv and day.csv]
Without a folder, only the synthetic dataset is rebuilt.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "samples"


def study_habits() -> pd.DataFrame:
    """Invented students. The effects are planted, so the right conclusions are known in advance:
    each study hour adds 2 points, practice tests add 8, coffee adds nothing."""
    rng = np.random.default_rng(1908)
    n = 120
    method = rng.permutation(np.repeat(["flashcards", "practice tests", "rereading"], n // 3))
    hours = rng.gamma(6, 1.5, n).round(1)
    sleep = rng.normal(7, 1, n).round(1)
    coffee = rng.poisson(1.5, n)
    tutored = np.full(n, "no", dtype=object)
    tutored[rng.choice(n, 7, replace=False)] = "yes"
    score = 48 + 2 * hours + 8 * (method == "practice tests") + 1.5 * (sleep - 7) + rng.normal(0, 7, n)
    score = score.clip(0, 100).round(1)
    frame = pd.DataFrame({
        "student_id": [f"S{i:03d}" for i in range(1, n + 1)], "study_method": method, "hours_studied": hours,
        "sleep_hours": sleep, "coffee_cups": coffee, "tutored": tutored, "exam_score": score,
        "passed": np.where(score >= 65, "yes", "no"),
    })
    frame.loc[rng.choice(n, 14, replace=False), "sleep_hours"] = np.nan
    return frame


def bank(source: Path) -> pd.DataFrame:
    return pd.read_csv(source, sep=";").rename(columns={
        "y": "subscribed", "duration": "call_seconds", "housing": "housing_loan", "loan": "personal_loan", "default": "in_default"})


def bikes(source: Path) -> pd.DataFrame:
    raw = pd.read_csv(source)
    yes_no = {0: "no", 1: "yes"}
    return pd.DataFrame({
        "date": raw["dteday"],
        # Labelled from the dates themselves: code 1 runs from 21 December to 20 March.
        "season": raw["season"].map({1: "winter", 2: "spring", 3: "summer", 4: "fall"}),
        "holiday": raw["holiday"].map(yes_no),
        "working_day": raw["workingday"].map(yes_no),
        "weather": raw["weathersit"].map({1: "clear", 2: "misty", 3: "light rain or snow", 4: "heavy rain or snow"}),
        "temperature": raw["temp"].round(4), "humidity": raw["hum"].round(4), "windspeed": raw["windspeed"].round(4),
        "casual_riders": raw["casual"], "registered_riders": raw["registered"], "total_riders": raw["cnt"],
    })


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    study_habits().to_csv(OUT / "study_habits.csv", index=False)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        pd.read_csv(folder / "penguins.csv").to_csv(OUT / "penguins.csv", index=False)
        bank(folder / "bank.csv").to_csv(OUT / "bank_marketing.csv", index=False)
        bikes(folder / "day.csv").to_csv(OUT / "bike_sharing.csv", index=False)


if __name__ == "__main__":
    main()
