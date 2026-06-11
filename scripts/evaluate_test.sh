#!/bin/bash
# Held-out test-slice evaluation entry point. This mirrors scripts/evaluate.sh
# but writes scoring/scores_test.json and invokes eval/test/.

set -e

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate_fixed_charge_slice \
  --data data/fixed_charge_instances.jsonl \
  --fmip outputs/fmip_predictions.jsonl \
  --integer-only outputs/integer_only_predictions.jsonl \
  --no-guidance outputs/no_guidance_predictions.jsonl \
  --greedy outputs/greedy_predictions.jsonl \
  --train-scores scoring/scores_train.json \
  --output scoring/scores_test.json \
  "$@"
