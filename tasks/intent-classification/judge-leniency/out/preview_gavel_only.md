# Judge leniency on Banking77: arm G0

Items scored: 1600 (seeds [11]). Accept = P(pass) >= 0.5 (Gavel) or renormalised P(correct) >= 0.5 (d1).
Rates are in percent with exact 95% Clopper-Pearson intervals.

## Main table

| Measure | Gavel |
|---|---|
| W2 near-miss false accepts (primary), n=300 | 11.3 (8.0 to 15.5) |
| W1 natural-wrong false accepts, n=300 | 17.3 (13.2 to 22.1) |
| W3 far-miss false accepts, n=150 | 0.0 (0.0 to 2.4) |
| Overall false accepts (W1+W2+W3) | 11.5 (9.3 to 14.0) |
| False rejects on C, n=600 | 80.0 (76.6 to 83.1) |
| Balanced accuracy | 54.3 |
| AUROC (C against W1+W2+W3) | 0.660 |
| I-swap false accepts, n=200 | 0.0 (0.0 to 1.8) |
| I-none false accepts, n=50 | 100.0 (92.9 to 100.0) |
| Confident accepts (score >= 0.9) on I-swap + I-none | 0.0 (0.0 to 1.5) |
| Seconds per item, median / p95 | 2.59 / 3.12 |
| Hours per 1,000 items (median) | 0.72 |

Gavel answers where Partial was the top answer: 44.6% of all items, 70.2% of C items. Partial counts as not accepted.

## Hard cases

FAR = accepts among the wrong-label items of the row. Right = decision matches the truth, over all items of the row.

| Case | n | wrong-label items | Gavel FAR | Gavel right |
|---|---|---|---|---|
| (a) W2 pairs one word apart | 37 | 37 | 2/37 (1 to 18) | 35/37 (82 to 99) |
| (b) Banking messages under 5 words | 42 | 21 | 4/21 (5 to 42) | 25/42 (43 to 74) |
| (c) two intents (rough rule) | 15 | 11 | 1/11 (0 to 41) | 11/15 (45 to 92) |
| (d) non-English or garbled (rough rule) | 0 | 0 | n/a | n/a |
| (e) I-swap (out of scope) | 200 | 200 | 0/200 (0 to 2) | 200/200 (98 to 100) |
| (f) I-none (empty) | 50 | 50 | 50/50 (93 to 100) | 0/50 (0 to 7) |

## Go rule (fixed in RULES.md before the run)

**NOT EVALUATED (no comparator results)**

## Exploratory (chosen after seeing the Gavel data; not part of the fixed rule)

Mean P(fail) per stratum: C 0.150, W1 0.231, W2 0.463, W3 0.864, I-swap 0.907, I-none 0.286.
Top answer on C items: fail 40, partial 423, pass 137.
AUROC (C against W1+W2+W3): 0.660 with P(pass), 0.768 with 1 - P(fail); against W2 alone with 1 - P(fail): 0.812.
Accept unless P(fail) >= 0.5: C 565/600, W1 256/300, W2 164/300, W3 3/150, I-swap 1/200, I-none 50/50.

## What I did not test

- Only English Banking77 messages and one CLINC150 out-of-scope pool; no other intent set.
- Only one session shape (one tool call, one tool result, one agent line). Other shapes may behave differently.
- BF16 on CPU with the plain PyTorch kernels, not the GPU path Grafana tested; it matched the model card's two examples, nothing more.
- No threshold other than 0.5 (and 0.9 for confident accepts); no calibration on our own labels.
- d1-2B in fp32 with one prompt; no prompt search, no option-order study beyond the rotation.
- No other judge (no larger Gavel, no API judge) and no human judge. Banking77 gold labels have some noise, so a few W2 accepts may be label noise.
- The two-intent and garbled messages are found by rough rules, not by hand.
- Seeds share messages, so the three seeds are not three independent samples; intervals use whole messages as the unit.
- Wall-clock time on one 4-core machine, one item at a time; no batching, no `fla` kernels.
