# The rules of these runs, as fixed before each run

This file is the public copy of the rules we wrote before each run. The method, the measures,
the verdict rules and the predictions are as written then. Internal references (ticket names,
budget notes, file paths in our private record) are removed. Times are IST.

## 1. Twenty training runs on one rented GPU (fixed 23 Nov 2026, 16:05, before any rental)

**Question.** The public result of 4 Nov is one training run: Banking77 93.6 and CLINC150 95.6,
with the head and the 5% limit. Is it a lucky run? Does it hold on a second base model? How long
does the same recipe take on one RTX 5090 against a MacBook?

**Runs.**

| | Banking77 (all 10,003 training rows) | CLINC150 (4,500 training rows) |
|---|---|---|
| Qwen3.5-4B (the base of the public result) | seeds 1 to 5 | seeds 1 to 5 |
| Gemma 4 E4B | seeds 1 to 5 | seeds 1 to 5 |

Recipe as the public result: LoRA rank 8, scale 20, 2 epochs, the head on the prompt-last state
at the same depth, the checkpoint chosen on validation rows only, never on test rows. Head:
logistic regression, its strength by 5-fold cross-validation on training rows. Test rows: the
public test splits (3,080 and 4,500).

**What went to the rented machine.** Only `train/intent_cuda.py` and its pinned requirements.
The machine downloaded the data sets and base models from their public sources at pinned
revisions, with no account token.

**Measures.** For each run: head accuracy and generated-answer accuracy on the test rows; the 5%
limit with the public rule on the public three-way split for seeds 42, 7 and 2026 (kept share
and error); training minutes and peak GPU memory. For each cell: mean, lowest and highest over
the 5 seeds.

**Verdict rules.**

- Holds across seeds, for a cell: the lowest of the 5 head accuracies is within 1.5 points of
  the public number.
- Holds on Gemma: the Gemma mean is within 2 points of the Qwen mean.
- These are CUDA runs with PyTorch and PEFT, not the Mac's MLX trainer. A difference between
  Qwen seed 1 here and the public number is reported as a trainer difference.

**Limits written before the run.** Two data sets, both English intent classification. A second
base model, not a third. The CUDA trainer is a port of the recipe, not the product's trainer.

## 2. The audit of the 5% limit on the 20 models (fixed 26 Nov 2026, 22:29, before the audit ran)

**Why.** An earlier audit covered three models from single training runs. A reader can say that
three models are few and that all are one base. The 20 runs saved each head's confidence and
right-or-wrong for every test row, so the same audit on all 20 costs no GPU.

**Method.** `audit/audit.py`. For each model and each of 1,000 seeds (0 to 999): split the test
rows in three at random, set the threshold on the second part, measure the error among the kept
rows of the third part. Target 5%, delta 5%. Two rules: the public bound (`../routing/sgr.py`)
and a plain threshold with no guarantee (the largest top-confidence set whose error on the
second part is at most 5%).

**Gate.** For each model, seeds 42, 7 and 2026 with the public bound must give the kept and
error counts that the GPU machine saved in `limit.json`. A model that fails the gate is reported
as failed and not audited.

**What the promise allows.** The bound promises that at most about 5% of splits go above 5%
error. So up to about 50 breaks in 1,000 for a model is inside the promise. More than 50 is a
failure of the promise for that model.

**What we knew before the audit (it was not blind).** The three saved splits of each model gave
at most 4.1% error (60 checks). The earlier audit gave 0, 0 and 6 breaks of 1,000 for the public
bound and 487, 472 and 50 with no guarantee.

**Predictions.** Public bound: 0 to 20 breaks on every Banking77 model, 0 to 50 on CLINC150
models. No guarantee: 300 to 500 on Banking77 models. Gemma keeps about 10 points fewer rows
than Qwen.

**Limit written before the audit.** Random re-splits of one test pool for each data set. A
change in the mix of requests is a harder test and is not repeated on these 20 models.

## 3. Our own frontier runs on Banking77 (fixed 26 Nov 2026, 22:55, before any paid call)

**Why.** Our public comparison quoted 84.4 for Claude Opus 5 as run by OpenRouter on the same
3,080 rows. A reader can say that the number is not ours.

**Use of the answers.** Scoring only. The frontier answers never train anything.

**Arms.** All: the 3,080 public test rows, the 77 label names in the system prompt, no
examples, one request a row, structured output with the 77 labels as an enum so that every
answer is a valid label, no sampling parameters, through the vendor's batch API.

| Arm | Model | Effort |
|---|---|---|
| O5 | `claude-opus-5` | high |
| O55 | `claude-opus-5-5` | high |
| H55 | `claude-haiku-5-5` | medium |
| O55S (only if the money cap allows) | `claude-opus-5-5`, with one training example for each label in the prompt | high |

**Measures.** Accuracy with a Wilson 95% interval for each arm. Paired with the head of each of
the five Qwen seeds, row by row.

**What counts as the result.** O5's accuracy, beside the published 84.4. If the two differ by
more than 3 points, the write-up names the likely cause.

**Predictions.** O5 82 to 88. O55 84 to 90. H55 76 to 84. O55S 88 to 93, still under the head's
93.7 mean.
