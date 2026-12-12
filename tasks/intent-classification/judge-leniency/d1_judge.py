"""Comparator: LiquidAI d1-2B answers the same question on the same items (rules in RULES.md).

Resume-safe like gavel_judge_flash.py. Needs its own environment (transformers >= 5.19).
Usage: python d1_judge.py --ckpt <dir of the pinned revision> --items items/items_seed11.jsonl \
           --labels labels.json --out out/d1_seed11.jsonl [--limit N]
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

# Note: this is a two-way answer (correct or wrong). Gavel gives a three-way answer (fail, partial, pass).
# They are not matched; score.py and result.md say so. A matched comparison needs the same answer set for both.
CORRECT = "The proposed label is the correct intent."
WRONG = "The proposed label is not the correct intent."


def build_question(item: dict, labels: list[str], index: int) -> dict:
    options = [("correct", CORRECT), ("wrong", WRONG)]
    if index % 2:  # rotate the option order by item index
        options.reverse()
    return {
        "type": "choice",
        "instructions": (
            "A customer support message and a proposed intent label. The valid labels are: " + ", ".join(labels)
            + f". Proposed label: {item['proposed']}. Is the proposed label the correct intent for the message?"
        ),
        "criteria": dict(options),
    }


def p_correct(answer: dict) -> float:
    p = answer["probabilities"]
    return p["correct"] / (p["correct"] + p["wrong"])


def run(items, labels, out: Path, model, limit=None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists() and out.read_text().strip():
        done = {(r["seed"], r["pos"]) for r in map(json.loads, out.read_text().splitlines())}
    with out.open("a", encoding="utf-8") as f:
        for it in items[:limit]:
            if (it["seed"], it["pos"]) in done:
                continue
            t0, c0 = time.perf_counter(), time.process_time()
            res = model.system_one(" ".join(it["text"].split()), {"q": build_question(it, labels, it["pos"])})
            p = p_correct(res["answers"]["q"])
            f.write(json.dumps({"seed": it["seed"], "pos": it["pos"], "item_id": it.get("item_id"), "stratum": it.get("stratum"),
                                "p_correct": p, "accept": p >= 0.5, "seconds": round(time.perf_counter() - t0, 3),
                                "cpu_seconds": round(time.process_time() - c0, 3), "arm": "d1"}) + "\n")
            f.flush()


def main() -> None:
    import torch
    from transformers import AutoModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    model = AutoModel.from_pretrained(str(a.ckpt), trust_remote_code=True, dtype=torch.float32).to("cpu").eval()
    print(f"loaded in {time.time() - t0:.0f}s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.2f} GiB", flush=True)
    items = [json.loads(l) for l in a.items.read_text().splitlines() if l.strip()]
    run(items, json.loads(a.labels.read_text()), a.out, model, a.limit)
    print("done", flush=True)


if __name__ == "__main__":
    main()
