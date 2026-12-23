"""Prediction: simple models, always compared with a baseline on rows they have not seen."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.data.loading import column_kind, column_kinds, level_text
from src.tools.base import Caution, Fact, ToolError, ToolResult, rows_note
from src.tools.groups import positive_level

FOLDS = 5
HOLDOUT_MIN_ROWS = 200
MIN_MODEL_ROWS = 40


def _prepare(frame: pd.DataFrame, outcome: str, predictors: list[str]) -> tuple[pd.DataFrame, pd.Series, list[Caution]]:
    if not predictors:
        raise ToolError("Choose at least one column to predict from.")
    data = frame.dropna(subset=[outcome])
    if len(data) < MIN_MODEL_ROWS:
        raise ToolError(f"Only {len(data)} rows have a value for “{outcome}”. A fair check of a prediction needs at least {MIN_MODEL_ROWS}.")
    cautions = rows_note(len(frame), len(data))
    x = data[predictors].copy()
    gaps = int(x.isna().any(axis=1).sum())
    if gaps:
        cautions.append(Caution("missing_data", f"{gaps:,} rows had gaps in the predictor columns. Gaps were filled with typical values, "
                                "learned from the training rows only."))
    for name in predictors:
        if not pd.api.types.is_numeric_dtype(x[name]) or pd.api.types.is_bool_dtype(x[name]):
            x[name] = x[name].map(level_text, na_action="ignore").astype(object).where(x[name].notna(), np.nan)
    return x, data[outcome], cautions


def _pipeline(x: pd.DataFrame, model: object) -> Pipeline:
    numeric = [c for c in x if pd.api.types.is_numeric_dtype(x[c])]
    words = [c for c in x if c not in numeric]
    # Everything here is fitted inside each training fold, so test rows never influence it.
    return make_pipeline(ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("words", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), words),
    ]), model)


def _score(x, y, models: dict[str, object], folds, scoring: str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.DataFrame({name: cross_val_score(_pipeline(x, m), x, y, cv=folds, scoring=scoring, error_score="raise")
                             for name, m in models.items()})


def _clearly_better(gains: np.ndarray) -> bool:
    """A plain rule: better in every fold. Folds share rows, so a p-value here would be overconfident."""
    return bool((gains > 0).all())


def _importance(model, x_test, y_test, scoring: str) -> pd.DataFrame:
    result = permutation_importance(model, x_test, y_test, scoring=scoring, n_repeats=5, random_state=config.SEED)
    table = pd.DataFrame({"Column": x_test.columns, "Score lost when shuffled": result.importances_mean})
    return table.sort_values("Score lost when shuffled", ascending=False).round(4).reset_index(drop=True)


def regression(frame: pd.DataFrame, outcome: str, predictors: list[str]) -> ToolResult:
    dates = [c for c, kind in column_kinds(frame).items() if kind == "date"]
    if dates:
        when = pd.to_datetime(frame[dates[0]], errors="coerce", format="mixed")
        frame = frame.loc[when.sort_values(kind="stable").index]
    x, y, cautions = _prepare(frame, outcome, predictors)
    y = y.astype(float)
    if y.nunique() < 3:
        raise ToolError(f"“{outcome}” has too few different values to predict as a number.")
    holdout = len(x) >= HOLDOUT_MIN_ROWS
    if dates:
        folds = TimeSeriesSplit(FOLDS)
        split = "earlier dates to predict later dates"
        cautions.append(Caution("time_order", f"Rows are ordered by {dates[0]}, so models were trained on the past and tested on the future. "
                                "This is harder, and fairer, than mixing the dates."))
    else:
        folds = KFold(FOLDS, shuffle=True, random_state=config.SEED)
        split = "random groups of rows"
    if holdout:
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=not dates,
                                                            random_state=None if dates else config.SEED)
    else:
        x_train, y_train = x, y
    models = {"Baseline (always the average)": DummyRegressor(), "Linear model": Ridge(alpha=1.0),
              "Random forest": RandomForestRegressor(200, min_samples_leaf=3, random_state=config.SEED, n_jobs=config.JOBS)}
    errors = -_score(x_train, y_train, models, folds, "neg_mean_absolute_error")
    base, *others = models
    best = errors[others].mean().idxmin()
    better = _clearly_better((errors[base] - errors[best]).to_numpy())
    table = pd.DataFrame({"Model": errors.columns, f"Typical error, {FOLDS}-fold check": errors.mean().to_numpy()})
    facts = [Fact("n", "Rows used", len(x), "count"),
             Fact("cv_error_model", f"{best}: typical error in cross-validation", errors[best].mean()),
             Fact("cv_error_baseline", "Baseline: typical error in cross-validation", errors[base].mean())]
    tables = {}
    if holdout:
        fitted = {name: _pipeline(x, m).fit(x_train, y_train) for name, m in models.items()}
        guesses = {name: m.predict(x_test) for name, m in fitted.items()}
        table["Typical error, held-out rows"] = [mean_absolute_error(y_test, guesses[m]) for m in models]
        model_error, base_error = mean_absolute_error(y_test, guesses[best]), mean_absolute_error(y_test, guesses[base])
        better = better and model_error < base_error
        facts += [Fact("n_test", "Held-out rows", len(x_test), "count"),
                  Fact("test_error_model", f"{best}: typical error on held-out rows", model_error),
                  Fact("test_error_baseline", "Baseline: typical error on held-out rows", base_error),
                  Fact("test_r2", f"{best}: R squared on held-out rows", r2_score(y_test, guesses[best]))]
        tables["What the model relied on"] = _importance(fitted[best], x_test, y_test, "neg_mean_absolute_error")
        chart = {"type": "predicted", "data": pd.DataFrame({"Actual": y_test.to_numpy(), "Predicted": guesses[best]})}
        error, base_shown, where = facts[-3].display, facts[-2].display, f"on {len(x_test):,} held-out rows"
    else:
        cautions.append(Caution("small_sample", f"With only {len(x)} rows there was no separate held-out set, so the score of the best model "
                                "may be slightly flattering."))
        chart = {"type": "bar", "data": table.rename(columns={table.columns[1]: "Typical error"}), "x": "Model", "y": "Typical error"}
        error, base_shown, where = facts[1].display, facts[2].display, "in cross-validation"
    coefficients, notes = _coefficients(x, y)
    if coefficients is not None:
        tables["Linear model: change in the outcome for each column, others held equal"] = coefficients
        for row in coefficients.head(12).itertuples(index=False):
            facts.append(Fact(f"coef[{row[0]}]", f"Linear model: change in {outcome} for {row[0]}", row[1]))
    cautions += notes
    verdict = "predicts better than" if better else "does not clearly beat"
    headline = (f"The {best.lower()} {verdict} always guessing the average. Its typical error {where} is {error}, "
                f"compared with {base_shown} for the baseline.")
    return ToolResult("regression", f"{best}, chosen by {FOLDS}-fold cross-validation",
                      f"The outcome is a number. Models were trained on {split} and scored on rows they had not seen.",
                      headline, facts, cautions, {"Models compared": table.round(3), **tables}, chart, beats_baseline=better)


def _coefficients(x: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame | None, list[Caution]]:
    """Ordinary least squares on complete rows, with intervals that allow uneven spread (HC3)."""
    keep = x.notna().all(axis=1)
    design = pd.get_dummies(x[keep], drop_first=True, dtype=float)
    design = design.loc[:, design.nunique() > 1]
    if design.empty or len(design) < 5 * (design.shape[1] + 1):
        return None, []
    notes = []
    full = sm.add_constant(design)
    if np.linalg.matrix_rank(full.to_numpy()) < full.shape[1]:
        return None, [Caution("assumptions", "Some predictor columns repeat each other exactly, so separate effects cannot be worked out.")]
    scaled = (design - design.mean()) / design.std()
    inflation = np.diag(np.linalg.pinv(np.corrcoef(scaled.to_numpy(), rowvar=False).reshape(design.shape[1], -1)))
    if inflation.max() > 10:
        notes.append(Caution("assumptions", "Some predictors overlap heavily, so their separate effects in the linear model are unreliable."))
    fit = sm.OLS(y[keep].astype(float), full).fit(cov_type="HC3")
    ends = fit.conf_int()
    table = pd.DataFrame({"Column": design.columns, "Change": fit.params[design.columns].to_numpy(),
                          "95% low": ends.loc[design.columns, 0].to_numpy(), "95% high": ends.loc[design.columns, 1].to_numpy()})
    return table.round(4), notes


def classification(frame: pd.DataFrame, outcome: str, predictors: list[str]) -> ToolResult:
    x, y, cautions = _prepare(frame, outcome, predictors)
    y = y.map(level_text)
    counts = y.value_counts()
    if not 2 <= len(counts) <= 10:
        raise ToolError(f"“{outcome}” has {len(counts)} different values. Classification needs 2 to 10.")
    if counts.min() < 2 * FOLDS:
        raise ToolError(f"“{counts.idxmin()}” appears only {counts.min()} times. Each class needs at least {2 * FOLDS} rows for a fair check.")
    if any(column_kind(frame[c]) == "date" for c in frame):
        cautions.append(Caution("time_order", "Rows have dates, but classes were checked with random groups of rows. Results on future "
                                "dates may be worse."))
    if counts.max() >= 3 * counts.min():
        cautions.append(Caution("imbalanced", f"“{counts.idxmin()}” is only {counts.min() / len(y):.0%} of rows. Always guessing "
                                f"“{counts.idxmax()}” would already be right {counts.max() / len(y):.0%} of the time, so plain accuracy "
                                "is misleading. Stu uses balanced accuracy, which counts every class equally."))
    holdout = len(x) >= HOLDOUT_MIN_ROWS
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=config.SEED)
    if holdout:
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=config.SEED)
    else:
        x_train, y_train = x, y
    models = {"Baseline (always the most common)": DummyClassifier(strategy="most_frequent"),
              "Logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
              "Random forest": RandomForestClassifier(200, min_samples_leaf=3, class_weight="balanced",
                                                      random_state=config.SEED, n_jobs=config.JOBS)}
    scores = 100 * _score(x_train, y_train, models, folds, "balanced_accuracy")
    base, *others = models
    best = scores[others].mean().idxmax()
    better = _clearly_better((scores[best] - scores[base]).to_numpy())
    table = pd.DataFrame({"Model": scores.columns, f"Balanced accuracy %, {FOLDS}-fold check": scores.mean().to_numpy()})
    facts = [Fact("n", "Rows used", len(x), "count"), Fact("classes", "Classes", len(counts), "count"),
             Fact("cv_balanced_model", f"{best}: balanced accuracy in cross-validation", scores[best].mean(), "percent"),
             Fact("cv_balanced_baseline", "Baseline: balanced accuracy in cross-validation", scores[base].mean(), "percent")]
    tables = {}
    if holdout:
        fitted = {name: _pipeline(x, m).fit(x_train, y_train) for name, m in models.items()}
        guesses = {name: m.predict(x_test) for name, m in fitted.items()}
        balanced = {name: 100 * balanced_accuracy_score(y_test, g) for name, g in guesses.items()}
        plain = {name: 100 * accuracy_score(y_test, g) for name, g in guesses.items()}
        table["Balanced accuracy %, held-out rows"] = [balanced[m] for m in models]
        table["Plain accuracy %, held-out rows"] = [plain[m] for m in models]
        better = better and balanced[best] > balanced[base]
        facts += [Fact("n_test", "Held-out rows", len(x_test), "count"),
                  Fact("test_balanced_model", f"{best}: balanced accuracy on held-out rows", balanced[best], "percent"),
                  Fact("test_balanced_baseline", "Baseline: balanced accuracy on held-out rows", balanced[base], "percent"),
                  Fact("test_accuracy_model", f"{best}: plain accuracy on held-out rows", plain[best], "percent"),
                  Fact("test_accuracy_baseline", "Baseline: plain accuracy on held-out rows", plain[base], "percent")]
        if len(counts) == 2:
            level = positive_level(list(counts.index)) or counts.idxmin()
            chance = fitted[best].predict_proba(x_test)[:, list(fitted[best].classes_).index(level)]
            facts += [Fact("test_auc", f"{best}: ranking quality, 0.5 is guessing and 1 is perfect (ROC AUC)",
                           roc_auc_score(y_test == level, chance)),
                      Fact("test_recall", f"Share of real “{level}” rows the model found",
                           100 * recall_score(y_test == level, guesses[best] == level, zero_division=0), "percent"),
                      Fact("test_precision", f"Share of its “{level}” guesses that were right",
                           100 * precision_score(y_test == level, guesses[best] == level, zero_division=0), "percent")]
        tables["What the model relied on"] = _importance(fitted[best], x_test, y_test, "balanced_accuracy")
        tables["Held-out rows: real class against guess"] = pd.crosstab(y_test.to_numpy(), guesses[best], rownames=["Real class"],
                                                                        colnames=[None]).add_prefix("Guessed ").reset_index()
    else:
        cautions.append(Caution("small_sample", f"With only {len(x)} rows there was no separate held-out set, so the score of the best model "
                                "may be slightly flattering."))
    shown = {f.key: f.display for f in facts}
    where = f"on {len(x_test):,} held-out rows" if holdout else "in cross-validation"
    score, base_shown = ((shown["test_balanced_model"], shown["test_balanced_baseline"]) if holdout
                         else (shown["cv_balanced_model"], shown["cv_balanced_baseline"]))
    verdict = "predicts better than" if better else "does not clearly beat"
    headline = (f"The {best.lower()} {verdict} always guessing the most common answer. Its balanced accuracy {where} is {score}, "
                f"compared with {base_shown} for the baseline.")
    column = "Balanced accuracy %"
    chart = {"type": "bar", "data": table.rename(columns={table.columns[2 if holdout else 1]: column}), "x": "Model", "y": column}
    return ToolResult("classification", f"{best}, chosen by {FOLDS}-fold cross-validation",
                      "The outcome is a category. Models were scored on rows they had not seen.",
                      headline, facts, cautions, {"Models compared": table.round(1), **tables}, chart, beats_baseline=better)
