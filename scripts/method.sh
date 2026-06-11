#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

mkdir -p checkpoints outputs

python -m method.fmip_repro.train_and_sample \
  --data data/fixed_charge_instances.jsonl \
  --checkpoint checkpoints/fmip_fixed_charge.pt \
  --output outputs/fmip_predictions.jsonl \
  --variant full \
  --epochs "${FMIP_EPOCHS:-80}" \
  --batch-size 64 \
  --psi 0.1 \
  --discrete-samples 32

python -m method.fmip_repro.train_and_sample \
  --data data/fixed_charge_instances.jsonl \
  --checkpoint checkpoints/fmip_no_guidance.pt \
  --output outputs/no_guidance_predictions.jsonl \
  --variant no_guidance \
  --epochs "${FMIP_EPOCHS:-80}" \
  --batch-size 64

python -m method.fmip_repro.train_and_sample \
  --data data/fixed_charge_instances.jsonl \
  --checkpoint checkpoints/integer_only_flow.pt \
  --output outputs/integer_only_predictions.jsonl \
  --variant integer_only \
  --epochs "${FMIP_EPOCHS:-80}" \
  --batch-size 64

bash scripts/evaluate.sh --allow-partial
