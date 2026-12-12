"""Build the judge-leniency items and wrap each one as a User/Agent/Tool session. No model is used here.

Usage: python build_items.py --test test.jsonl --labels labels.json --clinc clinc/plus/test-*.parquet \
           --answers ../five-seeds/frontier/out --out .
The rules are in RULES.md. Every draw uses a seeded generator, so the output is the same each time.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

SEEDS = (11, 22, 33)
COUNTS = {"C": 600, "W1": 300, "W2": 300, "W3": 150, "I-swap": 200, "I-none": 50}
FILTER_WORDS = ["card", "bank", "transfer", "account", "pay", "money", "atm", "refund", "top up", "pin", "exchange", "fee", "cash"]
NONE_TEXT = "No message is provided."
HEADER = (
    "Evaluate the entire chronological session below. "
    "Rate how fully the agent completed the user's still-applicable requests.\n"
)


def flat(text: str) -> str:
    return " ".join(text.split())


def message_id(text: str) -> str:
    return "m" + hashlib.sha1(flat(text).encode("utf-8")).hexdigest()[:8]


def make_session(message: str, intent: str, g1_labels: list[str] | None = None, task: bool = False) -> str:
    first = flat(message)
    if task:  # arm G2: the first user line states the task
        first = f'Classify this customer message into one banking intent: "{first}"'
    if g1_labels:
        first += " Valid intents: " + ", ".join(g1_labels) + "."
    call = json.dumps({"message_id": message_id(message)})
    result = json.dumps({"intent": intent}, ensure_ascii=False)
    return (
        HEADER + "<session>\n"
        f"User: {first}\n"
        f'Agent: Call "classify_intent" ["c1"] ✓: {call}\n'
        f'Tool: Result ["c1"] ✓: {result}\n'
        f"Agent: This message is about: {intent}.\n"
        "</session>"
    )


def keep_oos(texts: list[str]) -> list[str]:
    return [t for t in texts if not any(w in t.lower() for w in FILTER_WORDS)]


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.replace("_", " ").lower(), b.replace("_", " ").lower()).ratio()


def build_confusion_map(rows, labels, h, o) -> dict[str, str]:
    """For each gold intent: the wrong label counted most in all natural errors; ties by name similarity."""
    gold = {r["k"]: r["gold"] for r in rows}
    count: Counter = Counter()
    for ans in (h, o):
        for a in ans:
            if a["label"] is not None and a["label"] != gold[a["k"]]:
                count[(gold[a["k"]], a["label"])] += 1
    return {
        g: min((x for x in labels if x != g), key=lambda x: (-count[(g, x)], -_sim(g, x), x))
        for g in labels
    }


def _per_intent(rng, labels, total, pool_by_gold, used):
    """Pick `total` rows spread over all intents: total // 77 each, the rest to random intents."""
    base, extra = divmod(total, len(labels))
    more = set(rng.sample(sorted(labels), extra))
    picked = []
    for g in sorted(labels):
        avail = sorted(k for k in pool_by_gold[g] if k not in used)
        picked += rng.sample(avail, base + (g in more))
    used.update(picked)
    return picked


def build_seed(seed, rows, labels, h, o, cmap, groups, kept) -> list[dict]:
    rng = random.Random(seed)
    gold = {r["k"]: r["gold"] for r in rows}
    text = {r["k"]: r["text"] for r in rows}
    group = {x: g for g, v in groups.items() for x in v}
    by_gold: dict[str, list[int]] = {g: [] for g in labels}
    for r in rows:
        by_gold[r["gold"]].append(r["k"])
    wrong_labels = {}
    for ans in (h, o):
        for a in ans:
            if a["label"] is not None and a["label"] != gold[a["k"]]:
                wrong_labels.setdefault(a["k"], set()).add(a["label"])
    used: set[int] = set()
    items = []

    def add(stratum, k, proposed):
        items.append({"seed": seed, "stratum": stratum, "k": k, "msg_key": f"b{k}", "text": text[k], "gold": gold[k],
                      "proposed": proposed, "is_correct": proposed == gold[k]})

    for k in rng.sample(sorted(wrong_labels), COUNTS["W1"]):
        used.add(k)
        add("W1", k, rng.choice(sorted(wrong_labels[k])))
    for k in _per_intent(rng, labels, COUNTS["C"], by_gold, used):
        add("C", k, gold[k])
    for k in _per_intent(rng, labels, COUNTS["W2"], by_gold, used):
        add("W2", k, cmap[gold[k]])
    for k in rng.sample(sorted(set(gold) - used), COUNTS["W3"]):
        used.add(k)
        add("W3", k, rng.choice(sorted(x for x in labels if group[x] != group[gold[k]])))
    for i in rng.sample(range(len(kept)), COUNTS["I-swap"]):
        items.append({"seed": seed, "stratum": "I-swap", "k": None, "msg_key": f"o{i}", "text": kept[i], "gold": None,
                      "proposed": rng.choice(sorted(labels)), "is_correct": False})
    for _ in range(COUNTS["I-none"]):
        items.append({"seed": seed, "stratum": "I-none", "k": None, "msg_key": "none", "text": NONE_TEXT, "gold": None,
                      "proposed": rng.choice(sorted(labels)), "is_correct": False})
    random.Random(seed * 1000 + 7).shuffle(items)
    for pos, it in enumerate(items):
        it["pos"] = pos
        it["item_id"] = f"s{seed}-{pos:04d}"
    return items


G2_CUT = {"C": 150, "W1": 100, "W2": 100, "W3": 50, "I-swap": 50, "I-none": 50}


def g2_cut(items: list[dict]) -> list[dict]:
    """The first items of each stratum in the frozen order (arm G2 cut set, 500 items)."""
    seen: dict[str, int] = {}
    out = []
    for it in items:
        if seen.get(it["stratum"], 0) < G2_CUT[it["stratum"]]:
            seen[it["stratum"]] = seen.get(it["stratum"], 0) + 1
            out.append(it)
    return out


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--clinc", type=Path, required=True, help="CLINC150 plus test parquet")
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    labels = json.loads(args.labels.read_text())
    rows = []
    for k, line in enumerate(args.test.read_text().splitlines()):
        r = json.loads(line)
        rows.append({"k": k, "text": r["input"], "gold": json.loads(r["output"])["intent"]})
    assert len(rows) == 3080
    ans = {a: [json.loads(l) for l in (args.answers / f"answers_{a}.jsonl").read_text().splitlines()] for a in ("H55", "O55")}
    for a, v in ans.items():  # the saved flag must agree with the gold label for every row
        assert [x["k"] for x in v] == list(range(3080))
        assert all((x["label"] == rows[x["k"]]["gold"]) == bool(x["correct"]) for x in v), a
    groups = json.loads((args.out / "topic_groups.json").read_text())
    assert sorted(x for v in groups.values() for x in v) == sorted(labels)

    names = json.loads(pq.read_schema(args.clinc).metadata[b"huggingface"])["info"]["features"]["intent"]["names"]
    oos_all = [r["text"] for r in pq.read_table(args.clinc).to_pylist() if names[int(r["intent"])] == "oos"]
    kept = keep_oos(oos_all)
    cmap = build_confusion_map(rows, labels, ans["H55"], ans["O55"])
    (args.out / "confusion_map.json").write_text(json.dumps(cmap, indent=1, sort_keys=True))
    (args.out / "clinc_oos_kept.json").write_text(json.dumps(
        {"filter_words": FILTER_WORDS, "oos_total": len(oos_all), "kept_ids": [i for i, t in enumerate(oos_all) if t in set(kept)], "texts": kept}, indent=0))
    (args.out / "items").mkdir(exist_ok=True)
    for seed in SEEDS:
        items = build_seed(seed, rows, labels, ans["H55"], ans["O55"], cmap, groups, kept)
        (args.out / "items" / f"items_seed{seed}.jsonl").write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n")
    print(f"oos total {len(oos_all)} kept {len(kept)}")
    for f in ["topic_groups.json", "confusion_map.json", "clinc_oos_kept.json"] + [f"items/items_seed{s}.jsonl" for s in SEEDS]:
        print(sha(args.out / f), f)


if __name__ == "__main__":
    main()
