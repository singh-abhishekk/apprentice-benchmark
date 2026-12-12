#!/bin/bash
# Runs the December 2026 re-run (rules: RERUN-2026-12-RULES.md). Keys come from the environment, by name.
#   bash rerun_driver.sh            # all tasks, both models, GEPA seeds 0 1 2
set -uo pipefail
cd "$(dirname "$0")"
root=$(pwd)
run_one() {  # task metric model seed
    local task=$1 metric=$2 model=$3 seed=$4 name
    name="${task}__$(echo "$model" | tr '/' '_')__s${seed}"
    mkdir -p "rerun-results/$name"
    if [ -f "rerun-results/$name/result.json" ]; then echo "skip $name (done)"; return; fi
    (cd "rerun-results/$name" && uv run --quiet --project "$root" python "$root/gepa_optimize.py" \
        --data "$root/tasks/$task/golden.csv" --metric "$metric" --model "$model" --reflection-model "$model" \
        --gepa-seed "$seed" --cost-cap 0.80 --out result.json > run.log 2>&1)
    echo "ended $name exit=$? $(grep -E '^(baseline|optimized):' "rerun-results/$name/run.log" | tr '\n' ' ') $(grep '^known cost' "rerun-results/$name/run.log")"
}
for seed in 0 1 2; do
    for spec in "json-extraction json" "receipt-extraction json" "contract-clause-extraction json" "document-type-classification exact"; do
        set -- $spec
        run_one "$1" "$2" openai/gpt-6-luna "$seed" &
        run_one "$1" "$2" anthropic/claude-haiku-5-5 "$seed" &
        wait
    done
done
echo "re-run driver ended"
