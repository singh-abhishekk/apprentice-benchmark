# STATUS

Updated after every step. Newest first.

## Step 3 done (10:45 UTC): RULES.md committed before any model run

- Machine: 4 cores, 15,353 MB available, no swap, CPU has avx512_bf16 and amx_bf16.
- Gavel in fp32 needs about 19 GB: does not fit. BF16 (8.6 GiB) fits. Stock code forces fp32 on CPU
  (`model.py` line 342), so the run wraps the loader to use BF16 (deviation written in RULES.md).
- No model has been loaded yet.

## Steps 1 and 2 done (10:35 UTC)

- Read the five-seeds README, `prepare_banking77.py`, `prepare_clinc150.py`, `audit/result.json`,
  the frontier answers and `routing/judge_decisions.py`.
- Saved frontier answers hold the model's label and a `correct` flag per test row `k`. I checked all
  4 files against the gold labels: every flag matches. Rows wrong in H55 or O55: 633.
- Gavel and d1-2B weights are downloaded at the pinned revisions. Not loaded.
