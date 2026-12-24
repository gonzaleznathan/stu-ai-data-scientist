# Stu

**An AI data scientist that checks its own work.**

**[Open the live app](https://stu-ai-data-scientist.streamlit.app)** (no install or sign-in; it may take a moment to wake up). It runs in demo mode, without a live AI model. Choose **Real AI answers** to see what real models wrote.

Ask a question about a dataset in plain English. A language model picks the analysis and explains the result. Tested Python code does all the math, then checks every number the model wrote.

![Stu flagging a sentence in which the AI swapped two groups](docs/images/caught-mistake.jpg)

**What you're looking at:** a real model, `qwen2.5:7b`, wrote that tutored students studied more. Both numbers are real, but it swapped the groups. Stu caught it and showed the right value. (The students are synthetic. The AI's sentence is not.)

## Results

Three models answered the same 40 questions: 28 the data can answer and 12 it can't. Run locally on an Apple M1 Pro, 23 December 2026.

| | `qwen2.5:1.5b` | `qwen2.5:7b` | `qwen3.5:9b` |
|---|---|---|---|
| Chose the right analysis | 10 / 28 | 24 / 28 | **28 / 28** |
| Reported correct numbers | 19 / 28 | 22 / 28 | **26 / 28** |
| Declined when it should | 8 / 12 | 11 / 12 | **12 / 12** |
| Median time to plan, then explain | 1.3 s + 3.6 s | 3.1 s + 7.7 s | 6.3 s + 8.6 s |

These are the scores under rules fixed before the run. Forty questions is a small test: the smallest model is clearly worse at planning, but the gap between the two larger ones could be chance (p = 0.125). Every sentence was then read against the results, which showed that **the first version of the checker missed some real mistakes**. The [case study](docs/case_study.md) covers what it missed and what changed.

## What makes it different

- **The model never calculates.** It can only choose from six approved tools. Code it writes is never run.
- **Every number is checked** against the computed results, including which group it belongs to. Problems stay visible, with the reason.
- **You approve the plan** before anything runs, and you can change it.
- **It says no.** If the data can't answer the question, Stu says so.
- **It looks for traps:** columns that give the answer away, small samples, missing data, lopsided classes, broken test assumptions, and claims about cause and effect.
- **Predictions must beat a simple baseline** on rows the model has not seen.

## Quick start

Needs Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py --server.address localhost
```

Without a language model, Stu runs in **demo mode**: simple written rules replace the AI, and the app says so. The calculations, warnings and checks are the same. **Real AI answers** in the sidebar replays 11 saved answers from real models: seven good ones, three caught mistakes and one refusal. They were picked as examples; the table above has the full scores.

The `localhost` part keeps the app private to your computer and turns on real models. Without it, the app starts in public demo mode.

## Use a real model (free, on your own computer)

Install [Ollama](https://ollama.com), then download a model:

```bash
ollama pull qwen3.5:9b
```

That one is about 6.6 GB and did best. `qwen2.5:7b` (4.7 GB) is lighter and faster. No paid service or API key is used.

## Checks

```bash
scripts/check.sh
```

This runs the linter and 186 tests without calling a model. The statistics are tested against published results, hand-worked examples and planted effects. One test uses the 1908 sleep data from the paper that introduced the t-test.

To repeat the evaluation, run `PYTHONPATH=. python scripts/evaluate.py --out var/benchmark`. It took about 18 minutes here.

## More

- [Case study](docs/case_study.md): method, results, mistakes and limits
- [Architecture](docs/architecture.md): how the parts fit, and how checking works
- [Evaluation report](docs/benchmark/report.md): every planning mistake and flagged sentence
- [Requirements](docs/handoff.md): what passes and what is unverified
- [Data sources and licenses](data/README.md)

## Why "Stu"?

Short for "Student", the pen name William Sealy Gosset used when he published the t-test in 1908.

This is an independent portfolio project, not a production service. Released under the [MIT License](LICENSE).
