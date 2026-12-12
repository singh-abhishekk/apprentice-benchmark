# STATUS

Updated after every step. Newest first.

## Review fixes (after the second-model review)

No model work was needed. Changes: one tie rule for the top answer (ties counted as ties, so 408 sole
Partial wins plus 2 ties, not 410); bootstrap clusters by the rendered message; the written AMBER rule
is implemented; empty intervals are written as null, not NaN; upstream NOTICE and LICENSE added to
`reference/`; the result is scoped to seed 11, arm G0; the two-way against three-way comparison and the
BF16 check limits are stated; private working text removed from this file and from `result.md`.
Each code fix has a test (25 tests pass). Numbers that changed: only the paired bootstrap intervals
(a little, for example W2 -15.2 to -4.2 became -14.9 to -4.1) and the 410 Partial count (now 408 plus 2
ties). All rates, point estimates and the NO-GO verdict are the same.

## Done for this session (18:55 UTC): scored, result.md written, pull request next

- The worker restarted again and stopped d1-2B at 1,549 of 1,600 items; the 15:00 UTC stop and the
  6 hour cap had passed, so no more model work was started. G2 was not run.
- `result.md`: seed 11, 1,549 paired items. Fixed go rule: NO-GO (balanced accuracy -25 points).
  Gavel is strict, not lenient (80% false rejects on correct items). My prediction was wrong.
- No second model reviewed the pull request (subagents are forbidden). No merge, no auto-merge.


## Arm G2 plan (13:30 UTC)

- A reviewer's note on the finished Gavel file suggested an extra arm, G2 (the first user line states the
  task). I recomputed the numbers it relied on from `out/g0_seed11.jsonl`; they match (see the exploratory
  section of `result.md`). Amendment 1 in `RULES.md` fixes G2 and my prediction before any G2 run.
  Tests for G2 were written first and failed (2 failed), then passed.
- G2 would start after d1-2B and be cut off at 15:20 UTC, inside the 6 hour cap. The time cap was
  reached while the session was stopped, so G2 was not run. No time extension was used.


## Gavel G0 seed 11 finished (13:17 UTC); d1-2B seed 11 running (13:20 UTC)

- Gavel G0, all 1,600 seed 11 items done. Median 2.59 s per item (0.72 hours per 1,000 items).
- d1-2B (fp32, own venv with transformers 5.22.0) loads in 139 s, peak 11.4 GiB, and runs at about
  3.4 s per item, slower than I guessed. 1,600 items need about 90 minutes, so it ends near 14:50 UTC.
  There will be no time for seed 22 before the 15:00 UTC stop. Seeds 22 and 33 and G1 are not run.
- First look at Gavel alone (`out/preview_gavel_only.md`, not the final result): my prediction was
  wrong. Gavel is strict, not lenient: it rejects 80% of the correct (C) items; Partial is its top
  answer on 70% of C items. W2 false accepts 11.3%, W1 17.3%, W3 0%. It accepts all 50 empty
  (I-none) items, but with P(pass) under 0.9.

## Restart (12:41 UTC)

The session worker restarted and stopped the background run at 926 of 1,600 seed 11 Gavel items.
The run is resume-safe, so I started it again from item 926 (no item is run twice). d1-2B on seed 11
is queued after it. Remaining Gavel work is about 30 minutes. Model work still stops at 15:00 UTC.

## Step 6 done (10:45 UTC): smoke test, 100 items of seed 11, Gavel G0

- Seconds per item: median 2.76, p95 3.38. That is 0.77 hours per 1,000 items on 4 cores, under the 1 hour limit.
- Full seed 11 (1,600 items) projects to about 75 minutes, so no cut is needed. The cut rule is not used.
- The full seed 11 Gavel run is now going (resume-safe, `out/g0_seed11.jsonl`). d1-2B on seed 11 is queued after it.
- No merge and no auto-merge will be done by this session.

## Step 5 (running): Gavel check on this CPU, then the 100-item smoke test

- Check with the model card's two examples (BF16 on CPU, 4 threads, stock path otherwise):
  card example P(pass) = **0.8806** (card says about 0.88); contradicted example P(fail) = **0.9429**
  (card says about 0.94). Peak memory 7.76 GiB of 15.3 GiB. The BF16 CPU load works; no stop needed.
  Log: `out/gavel_selftest.log`. The reference kernels are used (no `fla`, no `causal_conv1d`), so
  speed is the plain PyTorch speed.
- Items are built and hashed in RULES.md (three seeds, 1,600 items each, no model used).
- `score.py` is written and all 16 tests now pass.
- The smoke test (seed 11, first 100 items in the frozen order) started at 10:40 UTC.

## Step 4 done (about 10:25 UTC): tests written first, and they fail

`tests/test_judge_leniency.py` (16 tests) was run before `build_items.py`, `gavel_judge_flash.py`,
`d1_judge.py` and `score.py` existed. Result: **15 failed, 1 passed** (the one that passes only
checks that the hand-written topic groups cover the 77 labels exactly once). Failing list:

```
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_session_text_is_exact
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_g1_adds_valid_intents_to_first_user_line_only
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_keyword_filter_is_plain_substring
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_confusion_map_picks_most_counted_and_breaks_ties_by_name
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_build_seed_counts_disjoint_and_labels
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_build_seed_is_deterministic_and_seeds_differ
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_outcome_question_matches_the_pinned_model_card_word_for_word
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_session_header_matches_the_card_example
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_judge_item_reads_three_probabilities_and_accept_rule
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_gavel_run_is_resume_safe
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_d1_question_and_option_rotation
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_d1_accept_uses_renormalised_p_correct
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_clopper_pearson_known_values
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_score_gavel_cli_writes_result
FAILED tasks/intent-classification/judge-leniency/tests/test_judge_leniency.py::test_score_works_with_gavel_only
15 failed, 1 passed in 0.13s
```

The next commit adds the code that makes them pass.

## Step 3 done (about 10:20 UTC): RULES.md committed before any model run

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
