"""Audit of the 5% error limit on the 20 models in ../results. Rules: ../RULES.md. CPU only.

For each model: set the threshold on one random third of the test rows, measure the error on
another third, 1,000 times (seeds 0 to 999). Count the splits where the real error on the kept
rows is above 5%. Two rules: the public bound (../../routing/sgr.py) and a plain threshold with
no guarantee, which is the control.

    python audit.py result.json
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "routing"))
import sgr as public  # noqa: E402

# The bound is a pure function of (errors, rows, delta). A cache changes the run time only.
public.binomial_upper_bound = lru_cache(maxsize=None)(public.binomial_upper_bound)

TARGET, DELTA, SPLITS = 0.05, 0.05, 1000


def naive(confidence: np.ndarray, correct: np.ndarray) -> dict:
    """Largest top-confidence set whose calibrate error rate is at most TARGET. No bound."""
    order = np.argsort(-confidence, kind="stable")
    conf, wrong = confidence[order], 1 - correct[order]
    rate = np.cumsum(wrong) / np.arange(1, len(conf) + 1)
    ok = np.flatnonzero(rate <= TARGET)
    return {"theta": float(conf[ok[-1]]) if len(ok) else float("inf"), "risk_bound": None}


ARMS = {"bound": lambda c, y: public.sgr(c, y, TARGET, DELTA), "no_guarantee": naive}


def one_split(confidence, correct, seed, rule) -> dict:
    _, calibrate, test = np.array_split(np.random.default_rng(seed).permutation(len(correct)), 3)
    cal = rule(confidence[calibrate], correct[calibrate])
    keep = confidence[test] >= cal["theta"]
    return {"test_rows": len(test), "kept": int(keep.sum()), "errors": int((1 - correct[test][keep]).sum())}


def summary(rows: list[dict]) -> dict:
    full = [r for r in rows if r["kept"]]
    rate = np.array([r["errors"] / r["kept"] for r in full])
    share = np.array([r["kept"] / r["test_rows"] for r in rows])
    return {"splits": len(rows), "limit_breaks": int((rate > TARGET).sum()), "empty_splits": len(rows) - len(full),
            "kept_share_mean": float(share.mean()), "error_rate_mean": float(rate.mean()),
            "error_rate_max": float(rate.max())}


def main() -> None:
    result: dict = {"target": TARGET, "delta": DELTA, "splits": SPLITS, "models": {}}
    for case in sorted(p for p in (HERE.parent / "results").iterdir() if p.is_dir()):
        rows = [json.loads(line) for line in open(case / "confidence.jsonl")]
        confidence = np.array([r["confidence"] for r in rows])
        correct = np.array([r["correct"] for r in rows])
        # Gate: the three splits saved on the GPU machine must reproduce here.
        saved = {s["seed"]: (s["evaluate"]["accepted"], s["evaluate"]["errors_accepted"])
                 for s in json.load(open(case / "limit.json"))["splits"]}
        got = {seed: one_split(confidence, correct, seed, ARMS["bound"]) for seed in saved}
        gate = all((got[s]["kept"], got[s]["errors"]) == saved[s] for s in saved)
        model: dict = {"rows": len(rows), "head_accuracy": float(correct.mean()), "gate": gate, "arms": {}}
        if gate:
            for arm, rule in ARMS.items():
                model["arms"][arm] = summary([one_split(confidence, correct, seed, rule) for seed in range(SPLITS)])
        result["models"][case.name] = model
        print(case.name, "gate", gate, {a: v["limit_breaks"] for a, v in model["arms"].items()}, flush=True)
    result["total_bound_breaks"] = sum(m["arms"]["bound"]["limit_breaks"] for m in result["models"].values() if m["gate"])
    json.dump(result, open(sys.argv[1], "w"), indent=1)
    print("bound breaks in", SPLITS * len(result["models"]), "audits:", result["total_bound_breaks"])


if __name__ == "__main__":
    main()
