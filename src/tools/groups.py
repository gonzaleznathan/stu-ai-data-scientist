"""Group comparisons: averages (t-tests and relatives) and rates (chi-square and Fisher)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.proportion import confint_proportions_2indep

from src import config
from src.data.loading import level_text
from src.data.quality import outlier_count
from src.tools.base import Caution, Fact, ToolError, ToolResult, p_text, rows_note
from src.tools.describe import MAX_GROUPS

SMALL_GROUP = 30
MIN_GROUP = 3


def _clean(frame: pd.DataFrame, outcome: str, group: str) -> tuple[pd.DataFrame, list[Caution]]:
    data = frame[[outcome, group]].dropna()
    cautions = rows_note(len(frame), len(data))
    data = data.assign(**{group: data[group].map(level_text)})
    sizes = data[group].value_counts()
    tiny = sizes[sizes < MIN_GROUP]
    if len(tiny):
        cautions.append(Caution("small_sample", f"Left out groups with fewer than {MIN_GROUP} rows: {', '.join(tiny.index)}."))
        data = data[~data[group].isin(tiny.index)]
    count = data[group].nunique()
    if count < 2:
        raise ToolError(f"“{group}” needs at least two groups with {MIN_GROUP} or more rows each.")
    if count > MAX_GROUPS:
        raise ToolError(f"“{group}” has {count} groups. The limit is {MAX_GROUPS}.")
    smallest = data[group].value_counts()
    if smallest.min() < SMALL_GROUP:
        cautions.append(Caution("small_sample", f"The smallest group ({smallest.idxmin()}) has only {smallest.min()} rows, so a real "
                                "difference could be missed and the size of any difference is uncertain."))
    return data, cautions


def compare_groups(frame: pd.DataFrame, outcome: str, group: str) -> ToolResult:
    data, cautions = _clean(frame, outcome, group)
    samples = {level: part[outcome].to_numpy(float) for level, part in data.groupby(group)}
    if all(np.ptp(v) == 0 for v in samples.values()):
        raise ToolError(f"“{outcome}” does not vary inside any group, so a test is not possible.")
    small = min(map(len, samples.values())) < SMALL_GROUP
    rough = any(np.ptp(v) > 0 and (abs(stats.skew(v)) > 1 or outlier_count(pd.Series(v))) for v in samples.values())
    use_ranks = small and rough
    if rough and not small:
        cautions.append(Caution("assumptions", "Some groups are lopsided or have far-out values. The groups are large enough for this "
                                "test to cope, but averages may not describe a typical row."))
    if use_ranks:
        cautions.append(Caution("assumptions", "Groups are small and lopsided, which breaks the t-test's assumptions, so Stu used a "
                                "rank-based test. It compares whole distributions, not averages."))
    facts = [Fact("n", "Rows used", len(data), "count"), Fact("groups", "Groups compared", len(samples), "count")]
    for level, values in samples.items():
        facts += [Fact(f"mean[{level}]", f"Average {outcome} for {group} = {level}", values.mean()),
                  Fact(f"median[{level}]", f"Median {outcome} for {group} = {level}", np.median(values)),
                  Fact(f"n[{level}]", f"Rows with {group} = {level}", len(values), "count")]
    build = _two if len(samples) == 2 else _many
    method, why, extra, p, tables = build(samples, outcome, use_ranks)
    facts += [*extra, Fact("p", "p-value", p, "p")]
    significant = bool(p < config.ALPHA)
    show = {f.key: f.display for f in facts}
    stat = "median" if use_ranks else "mean"
    word = "median" if use_ranks else "average"
    order = sorted(samples, key=lambda k: -(np.median if use_ranks else np.mean)(samples[k]))
    listing = ", ".join(f"{k} {show[f'{stat}[{k}]']}" for k in order)
    verdict = ("The groups differ by more than chance alone would easily explain" if significant
               else "The data does not show a clear difference between the groups")
    return ToolResult("compare_groups", method, why, f"{verdict} ({p_text(p)}). By {group}, {word} {outcome}: {listing}.",
                      facts, cautions, tables, {"type": "box", "data": data, "x": group, "y": outcome}, significant)


def _two(samples: dict[str, np.ndarray], outcome: str, use_ranks: bool):
    (name_a, a), (name_b, b) = sorted(samples.items(), key=lambda kv: -kv[1].mean())
    test = stats.ttest_ind(a, b, equal_var=False)
    ci = test.confidence_interval(0.95)
    dof = len(a) + len(b) - 2
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / dof)
    gap = f"Difference in average {outcome} ({name_a} minus {name_b})"
    extra = [Fact("difference", gap, a.mean() - b.mean()),
             Fact("ci_low", "Difference, low end of the 95% interval", ci.low),
             Fact("ci_high", "Difference, high end of the 95% interval", ci.high),
             Fact("effect_size", "Effect size (Hedges' g)", (a.mean() - b.mean()) / pooled * (1 - 3 / (4 * dof - 1)))]
    if use_ranks:
        p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        # The interval belongs to the t-test, so it is not reported next to a rank test.
        return "Mann-Whitney U test", "Two groups, a number to compare, and small lopsided samples.", [], p, {}
    return ("Welch's t-test", "Two groups and a number to compare. This version does not assume equal spread.",
            [*extra, Fact("t", "t statistic", test.statistic)], test.pvalue, {})


def _many(samples: dict[str, np.ndarray], outcome: str, use_ranks: bool):
    values = list(samples.values())
    pooled = np.concatenate(values)
    between = sum(len(v) * (v.mean() - pooled.mean()) ** 2 for v in values)
    eta = between / ((pooled - pooled.mean()) ** 2).sum()
    if use_ranks:
        test = stats.kruskal(*values)
        method, why, p = "Kruskal-Wallis test", "Three or more groups, and small lopsided samples.", test.pvalue
        extra = [Fact("statistic", "H statistic", test.statistic)]
    else:
        if any(np.ptp(v) == 0 for v in values):
            raise ToolError(f"“{outcome}” does not vary inside at least one group, so this test is not possible.")
        test = anova_oneway(values, use_var="unequal")
        method, why, p = "Welch's ANOVA", "Three or more groups and a number to compare, without assuming equal spread.", test.pvalue
        extra = [Fact("statistic", "F statistic", test.statistic),
                 Fact("effect_size", "Share of variation explained by the groups (eta squared)", 100 * eta, "percent")]
    pairs = []
    for a, b in combinations(samples, 2):
        raw = (stats.mannwhitneyu(samples[a], samples[b]) if use_ranks
               else stats.ttest_ind(samples[a], samples[b], equal_var=False)).pvalue
        pairs.append({"Pair": f"{a} vs {b}", "Difference in averages": samples[a].mean() - samples[b].mean(), "p": raw})
    table = pd.DataFrame(pairs)
    table["p"] = multipletests(table["p"], method="holm")[1]
    for row in table.itertuples(index=False):
        extra += [Fact(f"difference[{row[0]}]", f"Difference in average {outcome}, {row[0]}", row[1]),
                  Fact(f"p[{row[0]}]", f"p-value for {row[0]}, adjusted for several comparisons", row[2], "p")]
    table = table.rename(columns={"p": "Adjusted p (Holm)"})
    table["Adjusted p (Holm)"] = table["Adjusted p (Holm)"].map(lambda v: "< 0.001" if v < 0.001 else f"{v:.3f}")
    return method, why, extra, p, {"Every pair of groups": table.round(3)}


def positive_level(levels: list[str]) -> str | None:
    return next((x for x in levels if x.lower() in {"yes", "true", "1", "y"}), None)


def compare_rates(frame: pd.DataFrame, outcome: str, group: str) -> ToolResult:
    data, cautions = _clean(frame, outcome, group)
    data = data.assign(**{outcome: data[outcome].map(level_text)})
    counts = pd.crosstab(data[group], data[outcome])
    if counts.shape[1] < 2:
        raise ToolError(f"“{outcome}” has only one value here, so there is nothing to compare.")
    if counts.shape[1] > MAX_GROUPS:
        raise ToolError(f"“{outcome}” has {counts.shape[1]} different values. The limit is {MAX_GROUPS}.")
    chi = stats.chi2_contingency(counts, correction=False)
    expected_low = chi.expected_freq.min() < 5
    n = int(counts.to_numpy().sum())
    if counts.shape == (2, 2) and expected_low:
        method, p = "Fisher's exact test", stats.fisher_exact(counts).pvalue
        why = "Two yes/no style columns with too few rows for a chi-square test."
        extra: list[Fact] = []
    else:
        method, p, why = "Chi-square test", chi.pvalue, "Both columns are categories, so Stu compares rates."
        extra = [Fact("statistic", "Chi-square statistic", chi.statistic)]
        if expected_low:
            cautions.append(Caution("assumptions", "Some combinations are rare (fewer than 5 expected rows), so the chi-square p-value "
                                    "is only approximate."))
    level = positive_level(list(counts.columns)) or counts.sum().idxmin() if counts.shape[1] == 2 else counts.sum().idxmax()
    rates = 100 * counts[level] / counts.sum(axis=1)
    facts = [Fact("n", "Rows used", n, "count"), Fact("groups", "Groups compared", len(rates), "count")]
    for name, rate in rates.items():
        facts += [Fact(f"rate[{name}]", f"Share with {outcome} = {level} when {group} = {name}", rate, "percent"),
                  Fact(f"n[{name}]", f"Rows with {group} = {name}", counts.loc[name].sum(), "count")]
    if len(rates) == 2:
        top, low = rates.idxmax(), rates.idxmin()
        if top == low:
            top, low = rates.index
        ends = confint_proportions_2indep(counts.loc[top, level], counts.loc[top].sum(), counts.loc[low, level],
                                          counts.loc[low].sum(), method="newcomb")
        facts += [Fact("difference", f"Difference in rates ({top} minus {low})", rates[top] - rates[low], "points"),
                  Fact("ci_low", "Difference, low end of the 95% interval", 100 * ends[0], "points"),
                  Fact("ci_high", "Difference, high end of the 95% interval", 100 * ends[1], "points")]
    strength = np.sqrt(chi.statistic / (n * (min(counts.shape) - 1)))
    facts += [*extra, Fact("effect_size", "Strength of the link, 0 to 1 (Cramér's V)", strength), Fact("p", "p-value", p, "p")]
    significant = bool(p < config.ALPHA)
    show = {f.key: f.display for f in facts}
    verdict = ("The rates differ by more than chance alone would easily explain" if significant
               else "The data does not show a clear difference in rates")
    listing = ", ".join(f"{k} {show[f'rate[{k}]']}" for k in rates.sort_values(ascending=False).index)
    chart = rates.rename("Percent").rename_axis(group).reset_index()
    return ToolResult("compare_rates", method, why, f"{verdict} ({p_text(p)}). Share with {outcome} = {level}, by {group}: {listing}.",
                      facts, cautions, {"Counts": counts.reset_index()},
                      {"type": "bar", "data": chart, "x": group, "y": "Percent"}, significant)
