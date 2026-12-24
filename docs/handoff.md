# Requirements: 23 December 2026

## Core promises

| Requirement | Status | Evidence |
|---|---|---|
| Python does every calculation | **Passing** | `src/tools/`; the model returns only names and sentences |
| The model can choose only approved tools, and its code is never run | **Passing** | `test_an_unapproved_tool_is_rejected_even_if_the_schema_is_ignored` |
| Every number in an explanation matches a result or is flagged | **Passing, with limits** | `tests/test_checks.py`. Finds numbers that match nothing. Can miss a real number that is described wrongly; see the [case study](case_study.md) |
| Warns about leakage, small samples, missing data, imbalance, broken assumptions and causal claims | **Passing** | `tests/test_checks.py`, `tests/test_tools.py`, `tests/test_models.py`, `tests/test_classification.py` |

## MVP

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Data loading, limits and clear errors | **Passing** | 13 kinds of bad file tested; a good and a bad upload tried in a browser |
| 2 | Automatic data quality report | **Passing** | Planted problems found, clean data stays quiet |
| 3 | Summaries, group comparisons, correlation, regression, classification | **Passing** | Checked against published, hand-worked and planted answers |
| 4 | Models compared with a baseline using proper validation | **Passing** | Cross-validation, held-out rows, and time order for dated regression. Pure noise does not beat the baseline |
| 5 | Visible step-by-step record | **Passing** | In the app and the report |
| 6 | A person approves the plan first | **Passing** | `test_nothing_runs_without_approval` |
| 7 | Downloadable report | **Passing** | Contents tested, a report opened in a browser, and the download checked on the live app |
| 8 | Offline demo mode, clearly labeled | **Passing** | App tests run in this mode; checked in a browser |

## Evaluation

| Requirement | Status | Evidence |
|---|---|---|
| 30+ questions with known answers, some unanswerable | **Passing** | 40 questions, 12 unanswerable |
| Compare qwen2.5:1.5b and qwen2.5:7b on three measures | **Passing** | [Report](benchmark/report.md); `qwen3.5:9b` added as a third model |
| Report real results, even if poor | **Passing** | Original and corrected scores both shown, with every planning mistake listed |

## Rules

| Requirement | Status | Evidence |
|---|---|---|
| Name, tagline, "Ask Stu" button, repository name | **Passing** | App tests |
| Ollama only, no paid APIs | **Passing** | One provider, limited to this computer |
| Reusable or synthetic data, nothing from an employer | **Passing** | [Data sources](../data/README.md) |
| Commits by the owner, with no AI co-author lines | **Passing** | `git log` |
| Nothing published without approval | **Passing** | The code and the hosted app each went online only after the owner approved it |
| Automated checks on Linux | **Passing** | [GitHub Actions](https://github.com/gonzaleznathan/stu-ai-data-scientist/actions) |
| Public hosting | **Passing** | [Live app](https://stu-ai-data-scientist.streamlit.app): a question, saved AI answers, a prediction, an upload and a report download were tried |

## Unverified

| Item | Next step |
|---|---|
| The improved checker on new sentences | Write new questions and measure it |
| Windows, and computers other than this Mac | Not tested |

Tested on macOS 26.6.2, Apple M1 Pro, Python 3.12.15 (Intel build), Ollama 0.33.3. All 186 tests pass. An earlier version with 180 tests
also passed after a clean install from `requirements.txt`.
