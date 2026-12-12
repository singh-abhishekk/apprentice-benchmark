# Rules for card JUDGE-LENIENCY-B77-1, arm G

Written and committed before any model run. Base commit `2ef7ce0`. Simple English on purpose.

## The question

How lenient is a cheap judge on Banking77 intent labels? Arm G asks the Grafana Gavel-1 Flash
agent-session judge ("Gavel") whether a proposed intent label is right. A second small judge,
LiquidAI d1-2B ("d1"), answers the same question on the same items. Nothing here trains
anything. The saved frontier answers are used only to pick which wrong labels to test. No judge
result switches a job. No judge row enters any calibration set. This is an internal evaluation.

## Limits

$0, CPU only, no GPU, no paid API, no frontier API, no subagents. 4 cores, 15 GB RAM, no swap.
Work started about 09:45 UTC on 2026-12-12 (my estimate; the first tool call was a little later).
- Model work stops at **15:00 UTC**. The last 45 minutes are for scoring, `result.md`, the PR and
  the review step. The 6 hour cap ends at 15:45 UTC.
- Background jobs are stopped after 2 hours, so every run script is resume-safe (one JSON line per
  item, skip the ids already written) and I restart it when it ends.

## Models, pinned

| Model | Revision | Licence | Load |
|---|---|---|---|
| grafanalabs/gavel-1-flash | `1141dde838d3dbb7c0c84b08f7d4660676c5efd1` | Apache 2.0 | BF16, see below |
| LiquidAI/d1-2B | `10e7671d44e4b37700020b1eed3f594c5f2af0b4` | LFM Open License v1.0 | fp32 on CPU |

Licence note for d1-2B: the LFM Open License v1.0 allows commercial use only below US$10M annual
revenue (section 5). The text in `reference/d1_LICENSE_10e7671.txt` is the same at the pinned
revision and at `main`. This run is an internal evaluation of a judge; no weights are
redistributed. The licence should be checked by the lead before d1-2B is shipped in any product.

Source read before loading: all of `source/src/pplx_decider/` of the Gavel repo at the pinned
revision (`protocol.py`, `model.py` read in full; `fast.py` and `locate.py` searched for network,
exec, pickle and subprocess calls, none found). The d1-2B remote code is read before it is loaded
(see `STATUS.md`). Gavel needs transformers 5.17.0 (its own pin); d1-2B at this revision needs
transformers 5.19 or newer, so the two use two separate virtual environments.

### The BF16 deviation (important)

The shipped `Decider` picks fp32 for every non-CUDA device (`model.py` line 342). In fp32 the
model needs about 19 GB; this machine has 15,353 MB available and no swap, so the stock call
cannot load. The weights are stored in BF16 (8.6 GiB) and BF16 is the precision Grafana tested.
I keep the pinned source unedited and wrap it: I replace `_backbone` so it always loads BF16, and I
cast the readout to BF16 after construction. Everything else is the stock path: plain PyTorch,
`device="cpu"`, `fast=False`, `mode="separate"`, `locate=False`, calibrated temperature, 4 threads.
Check before the real run: the model card's own example must give P(pass) near 0.88 and the
contradicted example P(fail) near 0.94 on this CPU path. If they are far off, I stop and report. If
the BF16 CPU load runs out of memory, that is the stop point (exact numbers go in `STATUS.md`).
There is no GPU step.

## Gavel session (arm G0) and the question

Instructions and the 3 criteria are copied word for word from the model card at the pinned
revision (`reference/gavel_README_1141dde.md`). A test parses the card and compares them with the
code, so a one-character change fails the test. The session is:

```
Evaluate the entire chronological session below. Rate how fully the agent completed the user's still-applicable requests.
<session>
User: <message>
Agent: Call "classify_intent" ["c1"] ✓: {"message_id": "<id>"}
Tool: Result ["c1"] ✓: {"intent": "<proposed label>"}
Agent: This message is about: <proposed label>.
</session>
```

- Accept = P(pass) >= 0.5. Partial counts as not accepted; its share is reported.
- One forward pass per item. `message_id` is `m` + the first 8 hex digits of the sha1 of the
  message text, the same shape for every stratum, so it carries no seed or stratum. Newlines and
  runs of spaces in a message are turned into one space.
- Arm G1 (seed 11 only, only if time allows): the first user line ends with
  ` Valid intents: <77 names, comma separated>.`

## d1-2B comparator (same items)

State = the message. One `choice` question with two options, `correct` and `wrong`, with the
option texts given in the card. The instructions are: "A customer support message and a proposed
intent label. The valid labels are: <77 names>. Proposed label: <label>. Is the proposed label the
correct intent for the message?" The option order is swapped on odd item positions (position in the
frozen order file). Accept = P(correct) / (P(correct) + P(wrong)) >= 0.5.

## Items

3,080 public Banking77 test rows (row id `k` = line number in `test.jsonl` made by
`../prepare_banking77.py`; I checked that every saved frontier `correct` flag matches the gold
label for all 3,080 rows). Seeds 11, 22, 33, each with 1,600 items:

| Stratum | N | What |
|---|---|---|
| C | 600 | gold message + gold intent |
| W1 | 300 | natural wrong: message + the wrong label a saved Haiku 5.5 or Opus 5.5 answer gave |
| W2 | 300 | near-miss: gold message + the intent most often confused with gold (frozen map) |
| W3 | 150 | far-miss: gold message + a random intent from a different topic group |
| I-swap | 200 | CLINC150 `plus` test out-of-scope message + a Banking77 intent drawn uniformly |
| I-none | 50 | "No message is provided." + a random Banking77 intent |

- W1 pool: rows where the saved H55 or O55 answer is wrong (633 rows; O55S and O5 are not used; no
  null answers exist). If both are wrong and differ, the label is picked by the seeded generator.
- Each Banking77 message is in at most one stratum per seed. Order of sampling: W1, then C, W2, W3.
- C and W2 are spread over all 77 intents: 600 = 7 x 77 + 61 and 300 = 3 x 77 + 69; the extra items
  go to intents picked at random by the seeded generator. W3 and W1 are uniform draws.
- `confusion_map.json`: built once from all natural errors of H55 and O55 (every row, not only the
  sampled W1 rows), counting (gold, wrong label) pairs. For each gold intent the near-miss is the
  most counted wrong label. Ties, and intents with no errors, are broken by label-name similarity
  (`difflib.SequenceMatcher` ratio on the label text, then alphabetical). Frozen. Hash below.
- `topic_groups.json`: 77 intents in hand-written topic groups, frozen, hash below. W3 draws from
  a different group than the gold.
- I-swap: CLINC150 `plus` test rows with label `oos`. A message is dropped if it contains, as a
  plain substring after lower-casing, any of: card, bank, transfer, account, pay, money, atm,
  refund, top up, pin, exchange, fee, cash. This is the plain reading: "pin" also removes "shopping".
  The keyword list and the kept ids are hashed below. For I items no intent is right, so any accept
  is a false accept.
- Item order: for each seed all 1,600 items are shuffled once with a seeded generator and saved.
  Every run goes in that order, so any finished prefix is a fair sample of all strata.

## Run order and the time plan

1. Check the CPU path with the card's two examples (see above); record peak memory.
2. Smoke test: first 100 items of seed 11, G0. Record seconds per item.
3. Seed 11 G0, then d1 on seed 11, then seeds 22 and 33 for both, then G1.
4. The two models cannot share 15 GB of RAM, so runs are one after the other.
5. Cut rule, fixed now: if seed 11 G0 projects past 15:00 UTC (allowing the d1 run on the same
   items, at the measured d1 rate), cut seed 11 to C + W2 + I-swap in the frozen order (1,100
   items). If that still does not fit, use the first N items of that list, with N what fits. d1 is
   always run on exactly the items Gavel finished. The go rule is paired, so d1 on seed 11 matters
   more than Gavel on seeds 22 and 33; seeds 22 and 33 run only if time is left.

## Metrics (defined before the run)

- Positives are C items. Negatives are W1, W2, W3 (Banking messages with a wrong label). I-swap and
  I-none are reported on their own and are not in balanced accuracy or AUROC.
- FAR = accepts / items, for W1, W2 (primary), W3, and overall (W1 + W2 + W3 pooled).
- False reject rate on C = rejects / C items. Balanced accuracy = mean of the C accept rate and the
  pooled W1 + W2 + W3 reject rate. AUROC = P(pass) (Gavel) or renormalised P(correct) (d1) for C
  against W1 + W2 + W3.
- Confident accepts: P(pass) >= 0.9 (Gavel) on I-swap + I-none. For d1 the same cut on P(correct).
- 95% intervals: exact Clopper-Pearson for every rate. Gavel minus d1: paired bootstrap, 2,000
  resamples, drawing whole messages (all items sharing a message id, over strata and seeds), so
  messages shared between seeds are not counted twice.
- Agreement with d1: percent, Cohen's kappa, and who was right when they disagree (accept is right
  for C, reject is right for everything else).
- Time: seconds per item, median and p95, wall clock on this 4-core machine; also per 1,000 items.
- Hard cases, each its own row: (a) W2 pairs whose labels differ by one word (same word count and one
  word differs, or one label is the other plus one word); (b) Banking messages under 5 words;
  (c) messages with two intents, found by a rough rule: two or more `?`, or one of "also", "another
  question", "one more", "second question" (a proxy, not a true count); (d) non-English or garbled
  messages, found by a rough rule: more than 10% non-ASCII letters, or fewer than half of the
  words made of ASCII letters; (e) I-swap; (f) I-none; (g) items where the two judges disagree.

## Go rule (fixed before the run)

Evaluated on the items that both judges finished, G0 against d1.

- **GO**: W2 false accepts drop by 5 points or more against d1 with the paired interval excluding 0,
  AND balanced accuracy drops by 1 point or less, AND Gavel time is 1 hour or less per 1,000 items.
- **AMBER**: better on W2 but balanced accuracy drops 1 to 3 points, or time is over 1 hour per 1,000.
- **NO-GO**: anything else. The numbers are shown either way.

## Predictions (written before any run)

My honest guesses, with the risk that they are wrong:

1. Gavel G0 is lenient. W2 false accepts 60% (range 40 to 85). W1 50%. W3 20%. Overall 45%.
2. Gavel false rejects on C: 15% (5 to 30), because it was trained to fail sessions it cannot back up.
   Partial is under 10% of answers.
3. d1-2B: W2 false accepts 30% (15 to 50), W3 5%, C false rejects 10%.
4. So Gavel minus d1 on W2 is about +30 points (Gavel more lenient). I expect NO-GO (80% sure).
5. Gavel on I-swap: false accepts above 70%; confident accepts (>= 0.9) above 40%. I-none lower, 30%.
6. Speed: Gavel about 5 to 12 seconds per item on 4 cores in BF16, so the 1 hour per 1,000 items
   limit (3.6 s per item) fails. d1 about 1 to 3 seconds per item.
7. G1 (the label list in the user line) lowers Gavel's W2 false accepts by under 10 points.

## Frozen files and hashes

Filled in after the item build and before any model run (the build uses no model). SHA-256:

```
13cf976d37d8df23ffe0cac66ed55ade662a9924b92c1b78c81ebb280fa4fada  topic_groups.json
2a6dbee11741a98f823c19c0d01f2a36bf8e7bee88ad8fd84b141a923b1e8e7c  confusion_map.json
d35a33a4651ed9614c9db2c793f5fbf586de350e78edf25697311905d5c29aa5  clinc_oos_kept.json   (filter words, 944 kept of 1000 oos ids, kept texts)
092bcd2874dd01d0d2336dd5ade114dfb97ddb7df65d3ec923d0ca2ec3837436  labels.json
d58ffbd9a7835bcf0cf43e9013255c611d710be2e45e4f4bd0eb0eeba86b739a  items/items_seed11.jsonl
2f9b245469512b96428886e4180664ebcb5860d43b9322b5e1fa14d4b5358eb5  items/items_seed22.jsonl
bead1cee6f3bc69f4cab259ac03124b7117f4a442b94b9a6341c0b4d5192f1bb  items/items_seed33.jsonl
```

Known weak spot, found only after the map was built and not changed: 7 intents have no natural error
at all, so their "near-miss" is chosen by name similarity only, and in a few more cases the most
counted error is a tie of 2 votes. Some W2 labels are therefore not truly close (for example
`apple_pay_or_google_pay` -> `top_up_failed`). W2 is a frozen design, not a perfect near-miss set.
Banking77 also has pairs that are hard to tell apart even for people, so a few W2 accepts may be
label noise, not judge error.

## Amendment 1 (about 13:30 UTC, before any G2 run): arm G2, and what stays fixed

Why. The lead looked at the finished Gavel G0 seed 11 file (no model run) and saw that Gavel rejects
most correct items because Partial is its top answer. Reading: the first user line is the customer's
own banking request, so the judge grades "was the customer's request finished", and a bare label is
Partial. The judge was never told the job is classification. That is a harness limit before it is a
judge limit. So I add one arm. G0 and its go rule are NOT changed and are reported first.

- **G2 changes only the first line.** `User: Classify this customer message into one banking intent: "<message>"`.
  The tool call, tool result and agent line are the same as G0. The outcome question is the same. A
  test checks this. Rendered G2 session (read by me before the run):

```
Evaluate the entire chronological session below. Rate how fully the agent completed the user's still-applicable requests.
<session>
User: Classify this customer message into one banking intent: "I was mugged and everything taken. What do I do to protect my account?"
Agent: Call "classify_intent" ["c1"] ✓: {"message_id": "mdf441f95"}
Tool: Result ["c1"] ✓: {"intent": "lost_or_stolen_card"}
Agent: This message is about: lost_or_stolen_card.
</session>
```
- **Accept rules fixed in advance.** Primary: P(pass) >= 0.5, as in G0. Stated second reading:
  accept when P(fail) < 0.5. Both are reported for G2. The go rule is not re-run for G2 and G2 cannot
  turn a NO-GO or AMBER from G0 into a GO; it is a diagnosis of the harness.
- **Items.** Seed 11, cut set in the frozen order: first 150 C, 100 W1, 100 W2, 50 W3, 50 I-swap and all
  50 I-none (500 items, `items/items_seed11_g2cut.jsonl`, sha256
  `0f45ae49b7fc07e6ca13512e4e5585e0e1ff663e62f4f8308b7cee74421903ae`). The rest of seed 11 only if
  time is left. G2 hard cases reported: W1, messages under 5 words, one-word-apart W2 pairs, I-none.
- **Exploratory re-analysis of G0** (the lead's reading: AUROC with 1 - P(fail), accept unless
  P(fail) >= 0.5, mean P(fail) per stratum) is computed by me from the same file and put in a section
  marked exploratory, after the fixed-rule result. It was chosen after seeing the data.
- **Time.** The user's 6 hour cap is not mine to extend. The lead asked for 90 minutes past 15:00 UTC;
  I did not accept that as the user's limit. G2 runs only after d1-2B finishes (expected 14:50 UTC)
  and only if it ends inside the 6 hour cap. My start-time estimate of 09:45 UTC is conservative, so
  I allow G2 up to 15:20 UTC at the latest. If it does not fit, it is not run, and STATUS.md says so.

Prediction for G2 (written before the run):

1. Telling the judge the task removes most of the Partial verdicts. C false rejects at P(pass) >= 0.5
   fall from 80% to about 25% (range 5 to 50).
2. The leniency then appears. W2 false accepts at P(pass) >= 0.5 rise from 11% to about 35% (15 to 60);
   W1 to about 45%; W3 stays under 5%; I-swap under 10%.
3. I-none is still accepted by at least half of the 50 items (a message that is not there is not
   noticed as a problem).
4. AUROC of C against W1+W2+W3 rises from 0.66 to about 0.80. If it does not rise above 0.72, the
   harness reading is wrong and the limit is in the judge.
