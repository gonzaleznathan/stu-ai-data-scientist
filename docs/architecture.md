# Architecture

```mermaid
flowchart TD
  Q[Question and data] --> P{Planner}
  P -->|Ollama model| V[Python checks tool and columns]
  P -->|Demo rules| V
  V --> G[Guards: leaks, cause and effect, gaps, dates]
  G --> H[A person approves or edits]
  H --> T[Approved tool calculates]
  T --> E{Explainer}
  E -->|Ollama model| C[Claim checker]
  E -->|Demo templates| C
  C --> A[Answer, warnings, record, report]
```

| Part | Responsibility |
|---|---|
| `src/data/` | File limits, clear errors, column types, quality report, sample datasets |
| `src/tools/` | The six approved tools, and `registry.py`, the only way to run them |
| `src/llm/` | Ollama client, planner, explainer, and the rules used in demo mode |
| `src/checks/guards.py` | Warnings raised before a plan runs, including leak detection |
| `src/checks/claims.py` | Checks numbers and wording in the explanation |
| `src/pipeline.py` | The order of events, and the rule that nothing runs without approval |
| `src/report.py`, `src/ui/` | The downloadable report and the screens |
| `src/scoring.py`, `src/benchmark.py`, `scripts/evaluate.py` | The model evaluation |

## Who does what

| Job | Language model | Python | Person |
|---|---|---|---|
| Choose a tool and columns | Proposes | Accepts or rejects | Approves or edits |
| Calculate | Never | Always | |
| Warn | Never relied on | Always | |
| Explain | Writes sentences | Checks every number and some wording | Reads the flags |

## Trust boundaries

- The model can only return names from a fixed list. It never supplies code, and nothing it returns is executed.
- When planning, the model sees column names, ranges and common category values. When explaining, it sees computed results. It is never sent whole rows.
- The Ollama address must be on this computer.
- Uploaded text and model text are escaped before display, so they cannot add links, images or scripts.
- If a model fails or replies badly, Stu says so and uses its built-in wording.

## How a claim is checked

1. Digits inside column and group names are ignored, such as the year 2011.
2. Each number must equal a computed result at the precision shown. “About 5,100” passes for 5,076, but plain “5,100” does not.
3. The number must be one of the results the sentence cites, and must belong to the group named next to it.
4. A negative result written as positive is flagged unless the sentence says “lower”, “negative” or similar.
5. Words such as “twice”, “causes” and “significant” are checked against what was computed.

Flagged sentences stay visible with the reason. Stu does not quietly rewrite them.

## Choices worth knowing

- **Welch's tests by default.** They do not assume the groups have equal spread. Stu switches to rank tests when a group has under 30 rows
  and the values are lopsided.
- **Balanced accuracy** is used to judge classifiers, because plain accuracy rewards ignoring a rare class.
- **Dated rows** are split by time for regression: train on the past, test on the future.
- **“Beats the baseline”** means better in all five folds, and on the held-out rows when there are at least 200 rows. This is a plain rule,
  not a significance test.
