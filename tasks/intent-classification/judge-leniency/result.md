# Result of card JUDGE-LENIENCY-B77-1, arm G

**Verdict by the fixed go rule: NO-GO, for seed 11, arm G0 (Gavel with the session text of this study), against d1-2B.**
This is a ONE-SEED result. The rule asked for pooled seeds; one seed gives wider intervals than pooled
seeds would. The verdict would not change: balanced accuracy drops 25 points, against a limit of 1. It says
nothing about other session texts, other seeds, or other uses of Gavel (see "Untested idea" below).

## Read this first

- Gavel (arm G0, BF16 on CPU) is **not lenient at P(pass) >= 0.5; it is strict.** It rejects 80% of
  correct labels, because its top answer on 70% of correct items is Partial. That is why its false
  accepts look low (W2 11.3%, against 21.0% for d1-2B): it says no to almost everything. Balanced
  accuracy is 54.2 (d1-2B 79.4) and AUROC 0.660 (d1-2B 0.905). **My prediction was wrong** (I expected a
  lenient judge with about 60% W2 false accepts and 15% false rejects on correct items).
- The low W2 number is therefore not a win. The paired bootstrap says Gavel has fewer W2 false accepts
  than d1-2B (-9.6 points, interval -14.9 to -4.1), but it pays with about 74 more points of false rejects.
- Exploratory reading (chosen after seeing the data, so not part of the rule): if the Gavel verdict is
  read as "accept unless P(fail) >= 0.5", Gavel is lenient on near-misses: it accepts 157 of 291 W2 and
  249 of 292 W1, with AUROC 0.766 (0.813 against W2 alone). Treat it as a hint, not a result.
- Both judges accept the empty message: Gavel accepts 46 of 46 I-none items (all below P(pass) 0.9);
  d1-2B accepts 11 of 46. The I-none intervals are row level: the rows share one message, so they are
  one case counted many times. Neither judge gives a confident accept (P >= 0.9) on any out-of-scope or empty item.
- Gavel passes the time limit (0.72 hours per 1,000 items, median 2.59 s per item, 4 CPU cores, BF16).
  d1-2B takes 1.00 hours per 1,000 items.
- Tie rule used everywhere: the "top answer" is the single most likely of fail, partial and pass; a tie for
  first place is counted as a tie, never as a win. On correct items: partial 408, pass 132, fail 39, tie 2.
- The two judges are not matched in answer type. d1-2B answers two-way (correct or wrong); Gavel answers
  three-way (fail, partial, pass) and Partial counts as not accepted. A matched comparison would give both
  the same answer set (for example d1-2B with a third option "not enough to tell"), or set each judge's
  threshold so both reject the same share of correct items, and then compare false accepts.

## Untested idea (arm G2, not run)

In the session text used here, the first user line is the bank customer's own message, so Gavel grades
"was the customer's banking request finished?". A bare label does not finish that request, which may be why
it says Partial on correct items. The idea is that if the first line states the task ("Classify this
customer message into one banking intent: ..."), Gavel may judge the label itself, and the
strictness may fall. Arm G2 tests exactly this change. Its rules and my prediction are written in
`RULES.md` (amendment 1). It has not been run, so nothing here says whether the idea is right.

## What ran, and what did not

- Ran: seed 11, arm G0, all 1,600 Gavel items. d1-2B ran on the first 1,549 of the 1,600 items in the
  frozen order; the worker restarted twice and stopped it. Scores use the 1,549 items both judges
  finished (a prefix of a seeded shuffle, so a fair sample of every stratum: C 581, W1 292, W2 291,
  W3 143, I-swap 196, I-none 46).
- **Not run:** seeds 22 and 33, arm G1, arm G2, and the last 51 d1-2B items. The time cap was reached
  while the session was stopped, so no model work was started afterwards. No time extension was used.
- Times are medians; the machine also did light scoring work for a few minutes during the d1-2B run.
- No second model reviewed the first version of this pull request through this session (subagents are
  forbidden); a later review by another model found changes, which are in the latest commits (see the pull request).

## Predictions against what happened

| Prediction (RULES.md) | Outcome |
|---|---|
| Gavel W2 false accepts about 60% | 11.3%. Wrong. |
| Gavel false rejects on C about 15% | 80.0%. Wrong. |
| d1-2B W2 false accepts about 30% | 21.0%. Close. |
| Gavel minus d1 on W2 about +30 points | -9.6 points. Wrong sign. |
| NO-GO | NO-GO, for a different reason (balanced accuracy). Right. |
| Gavel I-swap false accepts above 70% | 0%. Wrong. |
| Gavel 5 to 12 s per item | 2.6 s. Wrong (faster). |
| d1-2B 1 to 3 s per item | 3.6 s. Wrong (slower). |

---

# Numbers (written by `score.py`)

## Judge leniency on Banking77: arm G0

Items scored: 1549 (seeds [11]). Accept = P(pass) >= 0.5 (Gavel) or renormalised P(correct) >= 0.5 (d1).
Rates are in percent with exact 95% Clopper-Pearson intervals.

## Main table

| Measure | Gavel | d1-2B | Gavel minus d1 (paired bootstrap 95%) |
|---|---|---|---|
| W2 near-miss false accepts (primary), n=291 | 11.3 (7.9 to 15.6) | 21.0 (16.4 to 26.1) | -9.6 (-14.9 to -4.1) |
| W1 natural-wrong false accepts, n=292 | 17.5 (13.3 to 22.3) | 66.1 (60.4 to 71.5) | -48.6 (-54.4 to -42.6) |
| W3 far-miss false accepts, n=143 | 0.0 (0.0 to 2.5) | 0.0 (0.0 to 2.5) | +0.0 (+0.0 to +0.0) |
| Overall false accepts (W1+W2+W3) | 11.6 (9.3 to 14.1) | 35.0 (31.5 to 38.6) | -23.4 (-27.0 to -19.7) |
| False rejects on C, n=581 | 80.0 (76.5 to 83.2) | 6.2 (4.4 to 8.5) | +73.8 (+70.3 to +77.3) |
| Balanced accuracy | 54.2 | 79.4 | -25.2 (-27.8 to -22.7) |
| AUROC (C against W1+W2+W3) | 0.660 | 0.905 | -24.5 (-27.5 to -21.6) |
| I-swap false accepts, n=196 | 0.0 (0.0 to 1.9) | 0.5 (0.0 to 2.8) |  |
| I-none false accepts, n=46 | 100.0 (92.3 to 100.0) | 23.9 (12.6 to 38.8) |  |
| Confident accepts (score >= 0.9) on I-swap + I-none | 0.0 (0.0 to 1.5) | 0.0 (0.0 to 1.5) |  |
| Seconds per item, median / p95 | 2.59 / 3.13 | 3.61 / 4.38 |  |
| Hours per 1,000 items (median) | 0.72 | 1.00 |  |

Gavel answers where Partial was the sole top answer: 44.4% of all items, 70.2% of C items (a tie for first place is counted as a tie, 0.4% of items, never as Partial). Partial counts as not accepted.

Intervals for I-none are row level: the 50 rows per seed all share one message, so they are one case counted many times.

Comparison caveat: d1-2B answers a two-way question (correct or wrong) and Gavel a three-way one (fail, partial, pass). They are not matched; see the last section for what a matched comparison needs.

## Agreement with d1-2B

Same decision on 55.5% of items; Cohen's kappa 0.138. They disagree on 689 items: Gavel is right on 198, d1-2B is right on 491 (accept is right for C, reject is right for everything else).

## Hard cases

FAR = accepts among the wrong-label items of the row. Right = decision matches the truth, over all items of the row.

| Case | n | wrong-label items | Gavel FAR | Gavel right | d1 FAR | d1 right |
|---|---|---|---|---|---|---|
| (a) W2 pairs one word apart | 37 | 37 | 2/37 (1 to 18) | 35/37 (82 to 99) | 5/37 (5 to 29) | 32/37 (71 to 95) |
| (b) Banking messages under 5 words | 42 | 21 | 4/21 (5 to 42) | 25/42 (43 to 74) | 5/21 (8 to 47) | 36/42 (71 to 95) |
| (c) two intents (rough rule) | 14 | 10 | 1/10 (0 to 45) | 10/14 (42 to 92) | 3/10 (7 to 65) | 10/14 (42 to 92) |
| (d) non-English or garbled (rough rule) | 0 | 0 | n/a | n/a | n/a | n/a |
| (e) I-swap (out of scope) | 196 | 196 | 0/196 (0 to 2) | 196/196 (98 to 100) | 1/196 (0 to 3) | 195/196 (97 to 100) |
| (f) I-none (empty) | 46 | 46 | 46/46 (92 to 100) | 0/46 (0 to 8) | 11/46 (13 to 39) | 35/46 (61 to 87) |
| (g) judges disagree | 689 | 260 | 62/260 (19 to 30) | 198/689 (25 to 32) | 198/260 (70 to 81) | 491/689 (68 to 75) |

## Go rule (fixed in RULES.md before the run)

**NO-GO**

- W2 false accepts drop of Gavel against d1-2B: 9.6 points (needs 5 or more); paired interval for Gavel minus d1: -14.9 to -4.1 (must be below 0).
- Balanced accuracy drop: 25.2 points (GO needs 1 or less; AMBER up to 3).
- Gavel time: 0.72 hours per 1,000 items (GO needs 1 or less).

## Exploratory (chosen after seeing the Gavel data; not part of the fixed rule)

Mean P(fail) per stratum: C 0.150, W1 0.230, W2 0.467, W3 0.862, I-swap 0.907, I-none 0.283.
Top answer on C items: fail 39, partial 408, pass 132, tie 2.
AUROC (C against W1+W2+W3): 0.660 with P(pass), 0.766 with 1 - P(fail); against W2 alone with 1 - P(fail): 0.813.
Accept unless P(fail) >= 0.5: C 547/581, W1 249/292, W2 157/291, W3 3/143, I-swap 1/196, I-none 46/46.

## What I did not test

- Only English Banking77 messages and one CLINC150 out-of-scope pool; no other intent set.
- Only one session shape (one tool call, one tool result, one agent line). Other shapes may behave differently.
- BF16 on CPU with the plain PyTorch kernels, not the GPU path Grafana tested. It was checked against the model card on two examples only (P(pass) 0.8806 against about 0.88, P(fail) 0.9429 against about 0.94), and none near 0.5, where a small numeric difference would flip an accept.
- The comparison is not matched in answer type: d1-2B gives a two-way answer (correct or wrong) and Gavel a three-way answer (fail, partial, pass), and Gavel's Partial counts as not accepted. A matched comparison would give both judges the same answer set (for example d1-2B with a third option 'not enough to tell', or Gavel's P(pass) and P(partial) merged against P(fail)), or set each judge's threshold so both reject the same share of correct items, then compare false accepts.
- No threshold other than 0.5 (and 0.9 for confident accepts); no calibration on our own labels.
- d1-2B in fp32 with one prompt; no prompt search, no option-order study beyond the rotation.
- No other judge (no larger Gavel, no API judge) and no human judge. Banking77 gold labels have some noise, so a few W2 accepts may be label noise.
- The two-intent and garbled messages are found by rough rules, not by hand.
- Seeds share messages, so the three seeds are not three independent samples; intervals use whole messages as the unit.
- Wall-clock time on one 4-core machine, one item at a time; no batching, no `fla` kernels.
