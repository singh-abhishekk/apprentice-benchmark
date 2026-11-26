# Five seeds, a second base model, and an audit of the 5% limit

Supported by a [CloudRift](https://cloudrift.ai/) AI Builder Grant. The 20 training runs
below ran on one CloudRift RTX 5090.

The result in the parent folder is one training run. This folder asks three fair questions
about it and shows every file behind the answers.

1. Was 93.6 on Banking77 a lucky run?
2. Does the 5% error limit hold when it is checked many times, not three?
3. Is the frontier number in our table still right, and is it ours?

The rules of each run were written before the run. They are in [RULES.md](RULES.md), with the
predictions we made.

## 1. Twenty training runs (23 and 24 Nov 2026)

Two data sets, two base models, seeds 1 to 5. One RTX 5090 (32 GB), PyTorch 2.13.0 and PEFT,
21 hours, $21.21. Each cell shows the mean and the lowest to highest of 5 seeds.

| Cell | Head accuracy | Generated answer | Minutes a run | Peak GPU memory |
|---|---|---|---|---|
| Banking77, Qwen3.5-4B | **93.7** (92.9 to 94.2) | 90.6 (89.2 to 91.5) | 123.3 | 8.8 GB |
| Banking77, Gemma 4 E4B | 90.6 (89.3 to 91.7) | 90.1 (89.6 to 90.5) | 44.6 | 15.2 GB |
| CLINC150, Qwen3.5-4B | **96.3** (96.2 to 96.4) | 94.2 (93.5 to 94.8) | 55.3 | 8.8 GB |
| CLINC150, Gemma 4 E4B | 90.8 (89.7 to 91.8) | 94.4 (93.6 to 95.6) | 20.2 | 15.2 GB |

By the rules fixed before the run:

- **Holds across seeds on Qwen: yes.** The lowest Banking77 seed is 92.9 against the public
  93.6 (the rule allows 1.5 below). Every CLINC150 seed is above the public 95.6.
- **Holds on Gemma: no.** The Gemma head is 3.1 points under Qwen on Banking77 and 5.5 under on
  CLINC150 (the rule allows 2). Gemma's generated answers are level with Qwen's, so on Gemma the
  head at this layer is the weak part.
- **Trainer difference: none to report.** Qwen seed 1 on CUDA gives 93.7 against 93.6 from the
  Mac's MLX trainer.

Files: `train/intent_cuda.py` (the whole run in one script), `train/intent_requirements.txt`
(pinned), `train/run_on_gpu.sh` (the commands as run on the machine), `results/<case>/` (for
each of the 20 runs: `result.json`, `train.json`, `head.json`, `answer.json`, `limit.json` and
`confidence.jsonl`, the head's confidence and right-or-wrong for every test row) and
`results/summary.json`. The trained weights were not kept.

## 2. The 5% limit, audited 20,000 times (26 Nov 2026)

The limit says: among the requests the small model keeps, at most 5% are wrong, and this fails
on at most about 5% of random splits. For each of the 20 models we set the threshold on one
random part of the test rows and measured the error on another part, 1,000 times.

| Cell (5 models, 5,000 audits) | With the bound: splits above 5% error (highest for one model) | With no guarantee, for each model | Kept share with the bound |
|---|---|---|---|
| Banking77, Gemma 4 E4B | 12 (5) | 455 to 479 of 1,000 | 77 to 81% |
| Banking77, Qwen3.5-4B | 0 (0) | 446 to 467 of 1,000 | 89 to 90% |
| CLINC150, Gemma 4 E4B | 14 (9) | 469 to 490 of 1,000 | 80 to 88% |
| CLINC150, Qwen3.5-4B | 5 (3) | 0 to 4 of 1,000 | 92 to 95% |
| **All 20 models, 20,000 audits** | **31** | | |

The promise allows about 50 breaks in 1,000 for a model. The highest for any model is 9. The
control shows that the audit can fail: a plain threshold with no guarantee went above 5% in 446
to 490 of 1,000 splits on the 15 models whose total error is above 5%.

Reproduce it on a laptop CPU in a few seconds:

```
pip install numpy scipy
python audit/audit.py audit/result.json
```

The script first checks that the three splits saved on the GPU machine reproduce, for every
model. `audit/result.json` is our output.

## 3. Our own frontier runs on Banking77 (26 Nov 2026)

The same 3,080 test rows, the 77 label names in the prompt, one request a row, a structured
answer so that every answer is a valid label.

| Model | Accuracy (95% interval) | Cost for the 3,080 rows |
|---|---|---|
| Our head on Qwen3.5-4B, five seeds | 92.9 to 94.2, mean 93.7 | runs on the user's machine |
| Claude Opus 5.5, with one example for each label | 89.9 (88.8 to 90.9) | $3.23 |
| Claude Opus 5.5 | 89.1 (87.9 to 90.1) | $2.63 |
| Claude Opus 5, our run | 84.5 (83.2 to 85.7) | $3.45 |
| Claude Opus 5, as published by OpenRouter | 84.4 | not ours |
| Claude Haiku 5.5 | 80.9 (79.5 to 82.3) | $0.08 |

Our run of Claude Opus 5 confirms the published number. The newer Claude Opus 5.5 is 4.6
points better, so the head's lead is about 4 points over Opus 5.5 (4.6 over 89.1, and 3.8 over
89.9 with examples), not 9. The frontier answers were used for scoring only.

Files: `frontier/frontier.py`, `frontier/out/answers_<arm>.jsonl` (the label and token counts
for every row) and `frontier/out/result_<arm>.json`. The script needs `labels.json` and
`test.jsonl` from `../prepare_banking77.py`. The arm with examples also needs
`train_full.jsonl`, all training rows in the same format. The `usd` field in the result files
over-states the two Opus 5.5 arms, because the script priced cache reads too high. The costs in
the table use the listed prices.

## The same recipe on a MacBook and on the RTX 5090

Banking77, Qwen3.5-4B, 14,004 training steps.

| Machine | Minutes to train | Peak memory | Head accuracy |
|---|---|---|---|
| MacBook, M3 Pro 36 GB (the product's MLX trainer, 4-bit base), 4 Nov | about 210 | 3.9 GB | 93.6 |
| One RTX 5090 32 GB (PyTorch and PEFT, bf16), 23 Nov | 123 | 8.8 GB | 93.7 (mean of 5 seeds) |

The Mac row is the recorded public run (seed 42), not a new timed run with seed 1. The two rows
use different trainers and precisions.

## What we say against ourselves

- Gemma 4 E4B missed our own bar. Its head is 3 to 5 points under Qwen's, and it keeps about 10
  points fewer requests under the limit.
- The five CLINC150 Qwen models are weak evidence for the audit. Their total error is already
  under 5%, so a threshold with no guarantee also rarely breaks (0 to 4 of 1,000).
- The audit uses random splits of one test pool for each data set. A change in the mix of
  requests is a harder test, and it is not repeated on these 20 models.
- Two data sets, both English intent classification.
- The trainer on the rented GPU is a port of the recipe, not the product's Mac trainer.
- Qwen trained slowly on this stack (0.5 s a step), so the grid took 21 hours, not the 12 we
  estimated.
- The audit was not blind. Before it ran, we knew the three saved splits of each model.
