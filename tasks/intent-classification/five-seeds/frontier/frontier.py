"""Frontier models on the Banking77 test split, as fixed in ../RULES.md. Evaluation only; answers never train anything."""
import json, sys, time
from pathlib import Path
import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

HERE = Path(__file__).resolve().parent
DATA = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE.parents[1] / "data/banking77"  # from prepare_banking77.py --all-train
LABELS = json.load(open(DATA / "labels.json"))
ROWS = [json.loads(line) for line in open(DATA / "test.jsonl")]
GOLD = [json.loads(r["output"])["intent"] for r in ROWS]
ARMS = {"O5": ("claude-opus-5", "high"), "O55": ("claude-opus-5-5", "high"), "H55": ("claude-haiku-5-5", "medium"),
        "O55S": ("claude-opus-5-5", "high")}
PRICE = {"claude-opus-5": (5.0, 25.0), "claude-opus-5-5": (4.0, 20.0), "claude-haiku-5-5": (0.10, 0.50)}
SYSTEM = ("You classify one customer message to a bank into exactly one intent.\n"
          "The intents are:\n" + "\n".join(LABELS) + "\n"
          "Reply with the one intent that fits the message best.")
FORMAT = {"type": "json_schema", "schema": {"type": "object", "properties": {"intent": {"type": "string", "enum": LABELS}},
                                               "required": ["intent"], "additionalProperties": False}}


def shots() -> str:
    seen: dict[str, str] = {}
    for line in open(DATA / "train_full.jsonl"):
        r = json.loads(line); label = json.loads(r["output"])["intent"]
        seen.setdefault(label, r["input"])
    assert len(seen) == 77
    return "\nOne example for each intent:\n" + "\n".join(f"{json.dumps(seen[l])} -> {l}" for l in LABELS)


def params(arm: str, text: str) -> dict:
    model, effort = ARMS[arm]
    system = SYSTEM + (shots() if arm == "O55S" else "")
    return dict(model=model, max_tokens=4000, output_config={"effort": effort, "format": FORMAT},
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
                messages=[{"role": "user", "content": text}])


def read(message) -> tuple[str | None, dict]:
    text = next((b.text for b in message.content if b.type == "text"), None)
    try:
        label = json.loads(text)["intent"] if text else None
    except (ValueError, KeyError, TypeError):
        label = None
    u = message.usage
    return label, {"input": u.input_tokens, "output": u.output_tokens, "cache_write": u.cache_creation_input_tokens or 0,
                   "cache_read": u.cache_read_input_tokens or 0, "stop": message.stop_reason}


def dollars(model: str, usage: list[dict], batch: bool) -> float:
    i, o = PRICE[model]
    # Cache writes at 1.25x and reads at 0.1x of input: an upper estimate for reads on Opus 5.5.
    total = sum(u["input"] * i + u["cache_write"] * i * 1.25 + u["cache_read"] * i * 0.1 + u["output"] * o for u in usage) / 1e6
    return total / 2 if batch else total


def main() -> None:
    client = anthropic.Anthropic()
    step, arm = sys.argv[1], sys.argv[2]
    model = ARMS[arm][0]
    out = HERE / "out"; out.mkdir(exist_ok=True)
    if step == "pilot":
        usage, right = [], 0
        for k in range(0, 3080, 154):  # 20 rows spread over the labels
            label, u = read(client.messages.create(**params(arm, ROWS[k]["input"])))
            usage.append(u); right += label == GOLD[k]
        mean = {key: sum(u[key] for u in usage) / len(usage) for key in ("input", "output", "cache_write", "cache_read")}
        cost = dollars(model, usage, False)
        report = {"arm": arm, "model": model, "rows": len(usage), "right": right, "mean_tokens": mean,
                  "pilot_usd": round(cost, 4), "projected_batch_usd_3080": round(cost / len(usage) * 3080 / 2, 2)}
        (out / f"pilot_{arm}.json").write_text(json.dumps(report, indent=1)); print(json.dumps(report))
    elif step == "submit":
        batch = client.messages.batches.create(requests=[
            Request(custom_id=f"r{k}", params=MessageCreateParamsNonStreaming(**params(arm, row["input"])))
            for k, row in enumerate(ROWS)])
        (out / f"batch_{arm}.json").write_text(json.dumps({"id": batch.id, "arm": arm, "model": model}))
        print(batch.id, batch.processing_status)
    elif step == "collect":
        batch_id = json.loads((out / f"batch_{arm}.json").read_text())["id"]
        while client.messages.batches.retrieve(batch_id).processing_status != "ended":
            time.sleep(60)
        answers: dict[int, dict] = {}
        for result in client.messages.batches.results(batch_id):
            k = int(result.custom_id[1:])
            if result.result.type == "succeeded":
                label, u = read(result.result.message)
                answers[k] = {"k": k, "label": label, **u}
            else:
                answers[k] = {"k": k, "label": None, "input": 0, "output": 0, "cache_write": 0, "cache_read": 0, "stop": result.result.type}
        rows = [answers[k] for k in range(len(ROWS))]
        with open(out / f"answers_{arm}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({**r, "correct": int(r["label"] == GOLD[r["k"]])}) + "\n")
        right = sum(r["label"] == GOLD[r["k"]] for r in rows)
        report = {"arm": arm, "model": model, "rows": len(rows), "right": right, "accuracy": round(100 * right / len(rows), 2),
                  "no_answer": sum(r["label"] is None for r in rows), "usd": round(dollars(model, rows, True), 2)}
        (out / f"result_{arm}.json").write_text(json.dumps(report, indent=1)); print(json.dumps(report))


if __name__ == "__main__":
    main()
