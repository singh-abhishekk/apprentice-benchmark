"""Phase 0 spike: golden dataset (CSV) -> DSPy GEPA prompt optimization -> eval report.

Success criterion (plan_fable.md, Phase 0): optimized prompt beats the baseline
prompt on a held-out split of the gold set.

Usage:
    python gepa_optimize.py --data golden.csv

The CSV needs two columns: one input, one expected output (JSON extraction task
recommended first — deterministic metric, per plan).
"""

from __future__ import annotations

import argparse
import json
import re
import random

import dspy


def load_dataset(path: str, input_col: str, output_col: str) -> list[dspy.Example]:
    import csv

    examples = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            examples.append(
                dspy.Example(text=row[input_col], expected=row[output_col]).with_inputs("text")
            )
    return examples


_MARKER = re.compile(r"\s*\[\[\s*##\s*completed\s*##\s*\]\]\s*$")


def answer_text(prediction) -> str:
    """The answer field without a trailing DSPy completion marker.

    Some models close the marker without its last space, so the library's parser leaves it inside the
    field. It is the library's own framing, not part of the answer, for every model alike.
    """
    return _MARKER.sub("", str(getattr(prediction, "extracted", "")))


def json_field_metric(
    example: dspy.Example, prediction, trace=None, pred_name=None, pred_trace=None
):
    """Tier-1 deterministic metric for JSON extraction: schema-valid + field-level F1.

    GEPA-compatible: accepts the 5-arg signature and returns score + text feedback
    (feedback is Actionable Side Information GEPA's reflection uses to evolve prompts).
    """
    try:
        expected = json.loads(example.expected)
    except json.JSONDecodeError:
        return dspy.Prediction(
            score=0.0, feedback="gold output is not valid JSON; row should be cleaned"
        )
    try:
        actual = json.loads(answer_text(prediction))
    except (json.JSONDecodeError, AttributeError):
        return dspy.Prediction(
            score=0.0, feedback="output is not valid JSON; emit a single JSON object only"
        )
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        return dspy.Prediction(
            score=0.0, feedback="output must be a JSON object, not a list or scalar"
        )

    true_positives = sum(1 for k, v in expected.items() if actual.get(k) == v)
    precision = true_positives / len(actual) if actual else 0.0
    recall = true_positives / len(expected) if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    missing = [k for k in expected if k not in actual]
    wrong = [k for k in expected if k in actual and actual[k] != expected[k]]
    extra = [k for k in actual if k not in expected]
    parts = []
    if missing:
        parts.append(f"missing fields: {missing}")
    if wrong:
        parts.append(f"wrong values for: {wrong}")
    if extra:
        parts.append(f"unexpected extra fields: {extra}")
    feedback = "; ".join(parts) if parts else "all fields correct"
    return dspy.Prediction(score=f1, feedback=feedback)


def exact_match_metric(
    example: dspy.Example, prediction, trace=None, pred_name=None, pred_trace=None
):
    expected = str(example.expected).strip().casefold()
    actual = answer_text(prediction).strip().casefold()
    if actual == expected:
        return dspy.Prediction(score=1.0, feedback="exact match")
    return dspy.Prediction(
        score=0.0,
        feedback=f"expected exactly {example.expected!r}; got {getattr(prediction, 'extracted', '')!r}",
    )


class Extract(dspy.Signature):
    """Extract the structured fields from the text as a JSON object."""

    text: str = dspy.InputField()
    extracted: str = dspy.OutputField(desc="valid JSON object with the extracted fields")


class ExtractExact(dspy.Signature):
    """Return the exact answer text."""

    text: str = dspy.InputField()
    extracted: str = dspy.OutputField(desc="answer text only")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="CSV with golden input/output pairs")
    parser.add_argument("--input-col", default="input")
    parser.add_argument("--output-col", default="output")
    parser.add_argument("--model", default="openai/gpt-4o-mini", help="student LM")
    parser.add_argument("--reflection-model", default="openai/gpt-4o", help="GEPA reflection LM")
    parser.add_argument("--metric", choices=["json", "exact"], default="json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--api-base",
        default=None,
        help="override API base for --model/--reflection-model (e.g. an OpenAI-compatible gateway)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key for --api-base (defaults to whatever the LM provider reads from its own env var)",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=4,
        help="Evaluate() parallelism. Lower reduces burst load on rate-limited gateways (default 4).",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=30,
        help="Evaluate() error budget before the whole run is cancelled (default 30, well above dspy's default of a few).",
    )
    parser.add_argument("--gepa-seed", type=int, default=0, help="GEPA's own seed (the split seed is --seed)")
    parser.add_argument("--limit", type=int, default=None, help="smoke test: score only the first N held-out rows and skip GEPA")
    parser.add_argument("--cost-cap", type=float, default=None, help="stop before GEPA, or before the final scoring, once known spend in US dollars passes this")
    parser.add_argument("--out", default=None, help="write scores, per-row results, models, versions and known cost to this JSON file")
    args = parser.parse_args()

    lm_kwargs: dict[str, str] = {}
    if args.api_base:
        lm_kwargs["api_base"] = args.api_base
    if args.api_key:
        lm_kwargs["api_key"] = args.api_key

    student = dspy.LM(args.model, **lm_kwargs)
    reflection = dspy.LM(args.reflection_model, **lm_kwargs)
    dspy.configure(lm=student)

    def spent() -> float:
        # Known cost only: a call whose price the library does not know adds nothing.
        return sum(h["cost"] for lm in (student, reflection) for h in lm.history if h.get("cost"))

    def rows(result) -> list[float]:
        return [float(getattr(score, "score", score) or 0.0) for _, _, score in result.results]

    examples = load_dataset(args.data, args.input_col, args.output_col)
    random.Random(args.seed).shuffle(examples)
    split = int(len(examples) * 0.7)
    trainset, devset = examples[:split], examples[split:]
    if args.limit:
        devset = devset[: args.limit]
    print(f"dataset: {len(examples)} rows -> train {len(trainset)}, held-out {len(devset)}")

    metric = exact_match_metric if args.metric == "exact" else json_field_metric
    program = dspy.Predict(ExtractExact if args.metric == "exact" else Extract)
    evaluate = dspy.Evaluate(
        devset=devset,
        metric=metric,
        display_progress=True,
        num_threads=args.num_threads,
        max_errors=args.max_errors,
    )

    baseline_score = evaluate(program)
    print(f"\nbaseline score: {baseline_score}")
    report = {"data": args.data, "metric": args.metric, "model": args.model, "reflection_model": args.reflection_model,
              "split_seed": args.seed, "gepa_seed": args.gepa_seed, "train_rows": len(trainset), "held_out_rows": len(devset),
              "dspy": dspy.__version__, "baseline": float(baseline_score.score), "baseline_rows": rows(baseline_score),
              "baseline_cost_usd": round(spent(), 4), "optimized": None, "stopped": None}

    def finish(stopped: str | None) -> None:
        report.update(stopped=stopped, cost_usd=round(spent(), 4), student_calls=len(student.history),
                      reflection_calls=len(reflection.history))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=1)
        print(f"known cost: ${report['cost_usd']} ({report['student_calls']} student calls, {report['reflection_calls']} reflection calls)")

    if args.limit:
        return finish("smoke: baseline only")
    if args.cost_cap is not None and spent() > args.cost_cap:
        return finish("cost cap reached after the baseline")

    optimizer = dspy.GEPA(
        metric=metric,
        auto="light",
        reflection_lm=reflection,
        seed=args.gepa_seed,
    )
    optimized = optimizer.compile(program, trainset=trainset)

    optimized.save("optimized_program.json")
    if args.cost_cap is not None and spent() > args.cost_cap:
        return finish("cost cap reached after GEPA; the optimized prompt is saved and not scored")
    optimized_score = evaluate(optimized)
    report.update(optimized=float(optimized_score.score), optimized_rows=rows(optimized_score))
    finish(None)
    print(f"\nbaseline:  {baseline_score}")
    print(f"optimized: {optimized_score}")

    print("saved optimized program -> optimized_program.json")


if __name__ == "__main__":
    main()
