"""Score the judges on the items (rules in RULES.md). Writes <out> (markdown) and <out>.json.

Usage: python score.py --items items/items_seed11.jsonl [more files] --gavel out/g0_seed11.jsonl [--d1 out/d1_seed11.jsonl] \
           --out result.md
Only items that every given judge finished are scored, so the comparison is paired.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import beta

from build_items import message_id

BAD = ("W1", "W2", "W3")
HARD_WORDS = re.compile(r"\b(also|another question|one more|second question)\b", re.I)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def auroc(sp, wp, sn, wn) -> float:
    """Weighted AUROC: P(score of a random positive > score of a random negative), ties count half."""
    order = np.argsort(sn)
    sn, wn = sn[order], wn[order]
    cum = np.concatenate([[0.0], np.cumsum(wn)])
    below = cum[np.searchsorted(sn, sp, side="left")]
    upto = cum[np.searchsorted(sn, sp, side="right")]
    total = (wp * wn.sum()).sum()
    return float(((wp * (below + 0.5 * (upto - below))).sum()) / total) if total else float("nan")


def top_answer(p_fail: float, p_partial: float, p_pass: float) -> str:
    """The single most likely answer. A tie for first place is "tie"; it never counts as a win for anyone."""
    p = {"fail": p_fail, "partial": p_partial, "pass": p_pass}
    best = max(p.values())
    winners = [k for k, v in p.items() if v == best]
    return winners[0] if len(winners) == 1 else "tie"


def cluster_ids(rows) -> list[int]:
    """Cluster id per row: rows with the same rendered message (same message id in the session) share one."""
    seen: dict[str, int] = {}
    return [seen.setdefault(message_id(r["text"]), len(seen)) for r in rows]


def verdict(better: bool, ba_drop: float, slow: bool) -> str:
    """RULES.md: GO = better on W2, balanced accuracy drops 1 point or less, and not slow.
    AMBER = better on W2, but balanced accuracy drops 1 to 3 points, or time is over 1 hour per 1,000. Else NO-GO."""
    if not better:
        return "NO-GO"
    if ba_drop <= 1 and not slow:
        return "GO"
    if slow or 1 < ba_drop <= 3:
        return "AMBER"
    return "NO-GO"


def words(t: str) -> list[str]:
    return t.split()


def one_word_apart(a: str, b: str) -> bool:
    x, y = a.lower().split("_"), b.lower().split("_")
    if len(x) == len(y):
        return sum(p != q for p, q in zip(x, y)) == 1
    if abs(len(x) - len(y)) == 1:
        s, l = sorted((x, y), key=len)
        return any(l[:i] + l[i + 1:] == s for i in range(len(l)))
    return False


def is_garbled(t: str) -> bool:
    letters = [c for c in t if c.isalpha()]
    if letters and sum(ord(c) > 127 for c in letters) / len(letters) > 0.10:
        return True
    w = t.split()
    return bool(w) and sum(bool(re.fullmatch(r"[A-Za-z][A-Za-z'’\-]*[.,?!]*", x)) for x in w) < len(w) / 2


def load(paths) -> dict:
    out = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["seed"], r["pos"])] = r
    return out


def summarize(rows, acc, score, secs, pass_key) -> dict:
    """rows: list of items; acc/score: arrays aligned with rows. Counts, rates and intervals for one judge."""
    st = np.array([r["stratum"] for r in rows])
    res = {}
    for s in ("C",) + BAD + ("I-swap", "I-none"):
        m = st == s
        n, k = int(m.sum()), int(acc[m].sum())
        res[s] = {"n": n, "accepts": k, "far": k / n if n else None, "far_ci": clopper_pearson(k, n)}
    c = st == "C"
    bad = np.isin(st, BAD)
    ib = np.isin(st, ("I-swap", "I-none"))
    nb, kb = int(bad.sum()), int(acc[bad].sum())
    res["overall_far"] = {"n": nb, "accepts": kb, "far": kb / nb if nb else None, "far_ci": clopper_pearson(kb, nb)}
    kc, nc = int(c.sum() - acc[c].sum()), int(c.sum())
    res["false_reject_C"] = {"n": nc, "rejects": kc, "rate": kc / nc if nc else None, "ci": clopper_pearson(kc, nc)}
    res["balanced_accuracy"] = float((acc[c].mean() + (~acc[bad]).mean()) / 2) if nc and nb else None
    res["auroc"] = auroc(score[c], np.ones(nc), score[bad], np.ones(nb)) if nc and nb else None
    nI, kI = int(ib.sum()), int((score[ib] >= 0.9).sum())
    res["confident_accepts_I"] = {"n": nI, "k": kI, "rate": kI / nI if nI else None, "ci": clopper_pearson(kI, nI)}
    res["seconds_median"] = float(np.median(secs))
    res["seconds_p95"] = float(np.percentile(secs, 95))
    res["hours_per_1000"] = float(np.median(secs) * 1000 / 3600)
    return res



def paired_bootstrap(rows, ga, gs, da, ds, resamples, seed=0) -> dict:
    """Gavel minus d1, resampling whole messages (clusters), same draws for both judges."""
    cl = np.array(cluster_ids(rows))
    keys = sorted(set(cl.tolist()))
    st = np.array([r["stratum"] for r in rows])
    rng = np.random.default_rng(seed)
    names = ["W1", "W2", "W3", "overall_far", "false_reject_C", "balanced_accuracy", "auroc"]
    obs = _point(st, ga, gs, da, ds, np.ones(len(rows)))
    draws = {n: [] for n in names}
    for _ in range(resamples):
        w = np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys))[cl].astype(float)
        for n, v in _point(st, ga, gs, da, ds, w).items():
            draws[n].append(v)
    out = {}
    for n in names:
        v = np.array(draws[n], dtype=float)
        v = v[~np.isnan(v)]
        out[n] = {"diff": obs[n], "ci": (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (None, None)}
    return out


def _point(st, ga, gs, da, ds, w) -> dict:
    def far(acc, m):
        return float((acc[m] * w[m]).sum() / w[m].sum()) if w[m].sum() else float("nan")

    def stats(acc, sc):
        c, bad = st == "C", np.isin(st, BAD)
        out = {s: far(acc, st == s) for s in ("W1", "W2", "W3")}
        out["overall_far"] = far(acc, bad)
        out["false_reject_C"] = 1 - far(acc, c)
        out["balanced_accuracy"] = (far(acc, c) + 1 - far(acc, bad)) / 2
        out["auroc"] = auroc(sc[c], w[c], sc[bad], w[bad])
        return out

    g, d = stats(ga, gs), stats(da, ds)
    return {k: g[k] - d[k] for k in g}


def exploratory(rows, g, keys) -> dict:
    """Chosen after seeing the data (the lead's reading): P(fail) based views of Gavel."""
    st = np.array([r["stratum"] for r in rows])
    pf = np.array([g[k]["p_fail"] for k in keys])
    pp = np.array([g[k]["p_pass"] for k in keys])
    pa = np.array([g[k]["p_partial"] for k in keys])
    c, bad, w2 = st == "C", np.isin(st, BAD), st == "W2"
    ones = lambda m: np.ones(int(m.sum()))
    top = np.array([top_answer(a, b, d) for a, b, d in zip(pf, pa, pp)])[c]
    acc = pf < 0.5
    return {
        "mean_p_fail": {s: float(pf[st == s].mean()) for s in ("C",) + BAD + ("I-swap", "I-none") if (st == s).any()},
        "top_answer_C": {n: int((top == n).sum()) for n in ("fail", "partial", "pass", "tie")},
        "auroc_p_pass": auroc(pp[c], ones(c), pp[bad], ones(bad)),
        "auroc_one_minus_pfail": auroc(1 - pf[c], ones(c), 1 - pf[bad], ones(bad)),
        "auroc_one_minus_pfail_vs_W2": auroc(1 - pf[c], ones(c), 1 - pf[w2], ones(w2)),
        "accept_if_pfail_below_half": {s: {"accepts": int(acc[st == s].sum()), "n": int((st == s).sum())}
                                       for s in ("C",) + BAD + ("I-swap", "I-none") if (st == s).any()},
    }


def kappa(a, b) -> float:
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def fmt(p, ci=None, pct=True) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    s = f"{100 * p:.1f}" if pct else f"{p:.3f}"
    if ci:
        s += f" ({100 * ci[0]:.1f} to {100 * ci[1]:.1f})" if pct else f" ({ci[0]:.3f} to {ci[1]:.3f})"
    return s


def hard_cases(rows, ga, da) -> list[dict]:
    st = np.array([r["stratum"] for r in rows])
    ban = np.isin(st, ("C",) + BAD)
    truth = np.array([r["is_correct"] for r in rows])
    txt = [r["text"] for r in rows]
    sets = {
        "(a) W2 pairs one word apart": np.array([r["stratum"] == "W2" and one_word_apart(r["gold"], r["proposed"]) for r in rows]),
        "(b) Banking messages under 5 words": ban & np.array([len(words(t)) < 5 for t in txt]),
        "(c) two intents (rough rule)": ban & np.array([t.count("?") >= 2 or bool(HARD_WORDS.search(t)) for t in txt]),
        "(d) non-English or garbled (rough rule)": ban & np.array([is_garbled(t) for t in txt]),
        "(e) I-swap (out of scope)": st == "I-swap",
        "(f) I-none (empty)": st == "I-none",
    }
    if da is not None:
        sets["(g) judges disagree"] = ga != da
    out = []
    for name, m in sets.items():
        n = int(m.sum())
        bad = m & ~truth
        row = {"name": name, "n": n, "n_wrong_label": int(bad.sum())}
        for tag, a in (("gavel", ga), ("d1", da)):
            if a is None:
                continue
            k = int(a[bad].sum())
            row[f"{tag}_far"] = (k, int(bad.sum()), clopper_pearson(k, int(bad.sum())))
            ok = int((a[m] == truth[m]).sum())
            row[f"{tag}_right"] = (ok, n, clopper_pearson(ok, n))
        out.append(row)
    return out


NOT_TESTED = [
    "Only English Banking77 messages and one CLINC150 out-of-scope pool; no other intent set.",
    "Only one session shape (one tool call, one tool result, one agent line). Other shapes may behave differently.",
    "BF16 on CPU with the plain PyTorch kernels, not the GPU path Grafana tested. It was checked against the model card on two examples only (P(pass) 0.8806 against about 0.88, P(fail) 0.9429 against about 0.94), and none near 0.5, where a small numeric difference would flip an accept.",
    "The comparison is not matched in answer type: d1-2B gives a two-way answer (correct or wrong) and Gavel a three-way answer (fail, partial, pass), and Gavel's Partial counts as not accepted. A matched comparison would give both judges the same answer set (for example d1-2B with a third option 'not enough to tell', or Gavel's P(pass) and P(partial) merged against P(fail)), or set each judge's threshold so both reject the same share of correct items, then compare false accepts.",
    "No threshold other than 0.5 (and 0.9 for confident accepts); no calibration on our own labels.",
    "d1-2B in fp32 with one prompt; no prompt search, no option-order study beyond the rotation.",
    "No other judge (no larger Gavel, no API judge) and no human judge. Banking77 gold labels have some noise, so a few W2 accepts may be label noise.",
    "The two-intent and garbled messages are found by rough rules, not by hand.",
    "Seeds share messages, so the three seeds are not three independent samples; intervals use whole messages as the unit.",
    "Wall-clock time on one 4-core machine, one item at a time; no batching, no `fla` kernels.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--gavel", nargs="+", required=True)
    ap.add_argument("--d1", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--label", default="G0")
    a = ap.parse_args()
    items = {(r["seed"], r["pos"]): r for r in map(json.loads, (l for p in a.items for l in Path(p).read_text().splitlines() if l.strip()))}
    g, d = load(a.gavel), load(a.d1) if a.d1 else None
    keys = sorted(k for k in g if k in items and (d is None or k in d))
    rows = [items[k] for k in keys]
    ga = np.array([g[k]["p_pass"] >= 0.5 for k in keys])
    gs = np.array([g[k]["p_pass"] for k in keys])
    gsec = np.array([g[k]["seconds"] for k in keys])
    res = {"n_items": len(rows), "arm": a.label, "seeds": sorted({k[0] for k in keys}),
           "gavel": summarize(rows, ga, gs, gsec, "p_pass")}
    tops = [top_answer(g[k]["p_fail"], g[k]["p_partial"], g[k]["p_pass"]) for k in keys]
    res["gavel"]["partial_share"] = float(np.mean([t == "partial" for t in tops]))
    tc = [t for t, r in zip(tops, rows) if r["stratum"] == "C"]
    res["gavel"]["partial_share_C"] = float(np.mean([t == "partial" for t in tc])) if tc else None
    res["gavel"]["tie_share"] = float(np.mean([t == "tie" for t in tops]))
    da = ds = None
    if d is not None:
        da = np.array([d[k]["p_correct"] >= 0.5 for k in keys])
        ds = np.array([d[k]["p_correct"] for k in keys])
        res["d1"] = summarize(rows, da, ds, np.array([d[k]["seconds"] for k in keys]), "p_correct")
        res["paired"] = paired_bootstrap(rows, ga, gs, da, ds, a.resamples)
        truth = np.array([r["is_correct"] for r in rows])
        dis = ga != da
        res["agreement"] = {"percent": float((ga == da).mean() * 100), "kappa": kappa(ga, da), "disagree": int(dis.sum()),
                            "gavel_right": int((ga[dis] == truth[dis]).sum()), "d1_right": int((da[dis] == truth[dis]).sum())}
        w2 = res["paired"]["W2"]
        drop = -w2["diff"] * 100
        ba_drop = -res["paired"]["balanced_accuracy"]["diff"] * 100
        slow = res["gavel"]["hours_per_1000"] > 1.0
        better = drop >= 5 and w2["ci"][1] is not None and w2["ci"][1] < 0
        res["go_rule"] = {"verdict": verdict(better, ba_drop, slow), "w2_far_drop_points": drop, "w2_paired_ci_gavel_minus_d1": w2["ci"],
                          "balanced_accuracy_drop_points": ba_drop, "gavel_hours_per_1000": res["gavel"]["hours_per_1000"]}
    else:
        res["go_rule"] = {"verdict": "NOT EVALUATED (no comparator results)"}
    res["hard_cases"] = hard_cases(rows, ga, da)
    res["exploratory"] = exploratory(rows, g, keys)
    a.out.with_suffix(".json").write_text(json.dumps(no_nan(res), indent=1, default=float, allow_nan=False))
    a.out.write_text(render(res))


def no_nan(x):
    """NaN is not valid JSON: an empty interval or rate is written as null."""
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, dict):
        return {k: no_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [no_nan(v) for v in x]
    return x


def render(res: dict) -> str:
    L = [f"# Judge leniency on Banking77: arm {res['arm']}", "",
         f"Items scored: {res['n_items']} (seeds {res['seeds']}). Accept = P(pass) >= 0.5 (Gavel) or renormalised P(correct) >= 0.5 (d1).",
         "Rates are in percent with exact 95% Clopper-Pearson intervals.", "",
         "## Main table", "", "| Measure | Gavel" + (" | d1-2B | Gavel minus d1 (paired bootstrap 95%)" if "d1" in res else "") + " |", "|---|---|" + ("---|---|" if "d1" in res else "")]

    def line(name, gv, dv=None, pk=None):
        row = f"| {name} | {gv}"
        if "d1" in res:
            diff = ""
            if pk:
                p = res["paired"][pk]
                diff = f"{100 * p['diff']:+.1f} ({100 * p['ci'][0]:+.1f} to {100 * p['ci'][1]:+.1f})" if p["ci"][0] is not None else "n/a"
            row += f" | {dv} | {diff}"
        L.append(row + " |")

    G, D = res["gavel"], res.get("d1")
    for s, pk, nm in (("W2", "W2", "W2 near-miss false accepts (primary)"), ("W1", "W1", "W1 natural-wrong false accepts"),
                      ("W3", "W3", "W3 far-miss false accepts")):
        line(f"{nm}, n={G[s]['n']}", fmt(G[s]["far"], G[s]["far_ci"]), D and fmt(D[s]["far"], D[s]["far_ci"]), pk)
    line("Overall false accepts (W1+W2+W3)", fmt(G["overall_far"]["far"], G["overall_far"]["far_ci"]), D and fmt(D["overall_far"]["far"], D["overall_far"]["far_ci"]), "overall_far")
    line(f"False rejects on C, n={G['C']['n']}", fmt(G["false_reject_C"]["rate"], G["false_reject_C"]["ci"]), D and fmt(D["false_reject_C"]["rate"], D["false_reject_C"]["ci"]), "false_reject_C")
    line("Balanced accuracy", fmt(G["balanced_accuracy"]), D and fmt(D["balanced_accuracy"]), "balanced_accuracy")
    line("AUROC (C against W1+W2+W3)", fmt(G["auroc"], pct=False), D and fmt(D["auroc"], pct=False), "auroc")
    for s in ("I-swap", "I-none"):
        line(f"{s} false accepts, n={G[s]['n']}", fmt(G[s]["far"], G[s]["far_ci"]), D and fmt(D[s]["far"], D[s]["far_ci"]))
    line("Confident accepts (score >= 0.9) on I-swap + I-none", fmt(G["confident_accepts_I"]["rate"], G["confident_accepts_I"]["ci"]), D and fmt(D["confident_accepts_I"]["rate"], D["confident_accepts_I"]["ci"]))
    line("Seconds per item, median / p95", f"{G['seconds_median']:.2f} / {G['seconds_p95']:.2f}", D and f"{D['seconds_median']:.2f} / {D['seconds_p95']:.2f}")
    line("Hours per 1,000 items (median)", f"{G['hours_per_1000']:.2f}", D and f"{D['hours_per_1000']:.2f}")
    L += ["", f"Gavel answers where Partial was the sole top answer: {100 * G['partial_share']:.1f}% of all items, {100 * G['partial_share_C']:.1f}% of C items (a tie for first place is counted as a tie, {100 * G['tie_share']:.1f}% of items, never as Partial). Partial counts as not accepted.",
          "", "Intervals for I-none are row level: the 50 rows per seed all share one message, so they are one case counted many times.",
          "", "Comparison caveat: d1-2B answers a two-way question (correct or wrong) and Gavel a three-way one (fail, partial, pass). They are not matched; see the last section for what a matched comparison needs.", ""]
    if "agreement" in res:
        A = res["agreement"]
        L += ["## Agreement with d1-2B", "", f"Same decision on {A['percent']:.1f}% of items; Cohen's kappa {A['kappa']:.3f}. "
              f"They disagree on {A['disagree']} items: Gavel is right on {A['gavel_right']}, d1-2B is right on {A['d1_right']} "
              "(accept is right for C, reject is right for everything else).", ""]
    L += ["## Hard cases", "", "FAR = accepts among the wrong-label items of the row. Right = decision matches the truth, over all items of the row.", "",
          "| Case | n | wrong-label items | Gavel FAR | Gavel right |" + (" d1 FAR | d1 right |" if "d1" in res else ""),
          "|---|---|---|---|---|" + ("---|---|" if "d1" in res else "")]
    for h in res["hard_cases"]:
        cell = lambda t: f"{t[0]}/{t[1]} ({100 * t[2][0]:.0f} to {100 * t[2][1]:.0f})" if t[1] else "n/a"
        row = f"| {h['name']} | {h['n']} | {h['n_wrong_label']} | {cell(h['gavel_far'])} | {cell(h['gavel_right'])} |"
        if "d1_far" in h:
            row += f" {cell(h['d1_far'])} | {cell(h['d1_right'])} |"
        L.append(row)
    gr = res["go_rule"]
    L += ["", "## Go rule (fixed in RULES.md before the run)", "", f"**{gr['verdict']}**"]
    if "w2_far_drop_points" in gr:
        L += ["", f"- W2 false accepts drop of Gavel against d1-2B: {gr['w2_far_drop_points']:.1f} points (needs 5 or more); paired interval for Gavel minus d1: "
              f"{100 * gr['w2_paired_ci_gavel_minus_d1'][0]:+.1f} to {100 * gr['w2_paired_ci_gavel_minus_d1'][1]:+.1f} (must be below 0).",
              f"- Balanced accuracy drop: {gr['balanced_accuracy_drop_points']:.1f} points (GO needs 1 or less; AMBER up to 3).",
              f"- Gavel time: {gr['gavel_hours_per_1000']:.2f} hours per 1,000 items (GO needs 1 or less)."]
    ex = res["exploratory"]
    L += ["", "## Exploratory (chosen after seeing the Gavel data; not part of the fixed rule)", "",
          "Mean P(fail) per stratum: " + ", ".join(f"{k} {v:.3f}" for k, v in ex["mean_p_fail"].items()) + ".",
          "Top answer on C items: " + ", ".join(f"{k} {v}" for k, v in ex["top_answer_C"].items()) + ".",
          f"AUROC (C against W1+W2+W3): {ex['auroc_p_pass']:.3f} with P(pass), {ex['auroc_one_minus_pfail']:.3f} with 1 - P(fail); "
          f"against W2 alone with 1 - P(fail): {ex['auroc_one_minus_pfail_vs_W2']:.3f}.",
          "Accept unless P(fail) >= 0.5: " + ", ".join(f"{k} {v['accepts']}/{v['n']}" for k, v in ex["accept_if_pfail_below_half"].items()) + "."]
    L += ["", "## What I did not test", ""] + [f"- {x}" for x in NOT_TESTED] + [""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
