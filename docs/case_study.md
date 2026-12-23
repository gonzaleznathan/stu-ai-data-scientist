# Case study: can you trust an AI with statistics?

## The problem

Language models write confident explanations, and sometimes the numbers are wrong. Stu tests one answer to that: let the model plan and explain,
let tested code calculate, and check what the model says.

## The test

- 40 questions on four datasets. 28 can be answered from the data, and 12 cannot.
- The key numbers come from separate, simple code, not from Stu's own tools. A test confirms that the two agree.
- The questions, answer key and scoring were committed to Git before any model saw them. Prompts were tried on 12 other questions.
- Every model explained the same correct result, so a weak planner could not hide a good explainer.
- Temperature 0, fixed seed, and "thinking" turned off for the model that has it.

## The results

| | `qwen2.5:1.5b` | `qwen2.5:7b` | `qwen3.5:9b` |
|---|---|---|---|
| Chose the right analysis | 36% (21 to 54) | 86% (69 to 94) | 100% (88 to 100) |
| Reported correct numbers, as first scored | 68% (49 to 82) | 79% (60 to 90) | 93% (77 to 98) |
| Reported correct numbers, after reading every sentence | 75% (57 to 87) | 93% (77 to 98) | 96% (82 to 99) |
| Declined when it should | 67% (39 to 86) | 92% (65 to 99) | 100% (76 to 100) |

Brackets show 95% intervals. On planning, both larger models clearly beat the smallest (exact paired test, p < 0.001). The gap between the two
larger models could be chance (p = 0.125).

For comparison, demo mode's keyword rules chose the right analysis for 11 of 28 questions and declined 4 of 12. The smallest model chose analyses no better than that.

## What reading every sentence showed

Scores alone would have hidden the most useful lesson. All 220 sentences were read against the results, with an AI coding assistant.

**The checker raised false alarms.** It flagged "half of students study less than the median", which is what a median means, and "95% CI", which it
did not recognize.

**It also missed real mistakes:**

- `qwen2.5:7b` said tutored students studied more, 9.76 hours against 7.89. Both numbers are real, but the groups are swapped.
- `qwen2.5:1.5b` made the same kind of swap with working days and days off.
- `qwen2.5:1.5b` called a link of 0.058 "moderate". On that scale it is very weak.
- `qwen3.5:9b` said the shares were "among those who passed". They are pass rates within each study method.

The first two happened because the groups are labeled only "yes" and "no", and the checker skipped those labels.

**What changed.** The checker now catches the tutoring swap, overstated strength and contradictions about the baseline. When it can't tell which
yes/no group a sentence means, it says so and shows the computed value. It still does not catch the last mistake in the list.

The original scores are kept, and the corrected ones sit beside them. The models were not run again. Because the checker was improved using these
same sentences, its performance on new sentences has not been measured.

## A lesson in the data itself

The tutoring result has p = 0.042, which most people would call significant. The students are synthetic, and tutoring was assigned at random with no
link to study hours. So this "significant" result is a fluke. With only 7 tutored students, Stu warns about the small group, but no test can
rule out bad luck.

## Limits

- 40 questions, four datasets, one author, one computer and one run per model. Small differences prove little.
- The questions were written by the project, so they may suit its tools.
- "Correct numbers" allows any wording that is not numerically wrong. It does not measure how clear or complete an explanation is.
- The checker finds wrong numbers far better than misleading sentences. That is why Stu's own computed headline always appears first.
- Rows from the same person, place or time are not independent. Stu warns about dates but cannot detect every such link.
- Stu's choice between tests follows simple rules. A statistician might choose differently.

## What I would do next

1. Write new questions and measure the improved checker on sentences it has not seen.
2. Label yes/no groups in words ("tutored", "not tutored") before the model sees them, to prevent the swap in the first place.
3. Ask people new to statistics whether the explanations actually help.
