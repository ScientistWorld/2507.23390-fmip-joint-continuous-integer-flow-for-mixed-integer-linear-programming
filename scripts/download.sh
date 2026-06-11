#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after generation: <1 MB
#
# This reproduction uses a deterministic synthetic benchmark generator, so
# there are no external files to fetch.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

mkdir -p data data/downloads

OUTPUT="data/fixed_charge_instances.jsonl"
N_TRAIN="${FMIP_N_TRAIN:-360}"
N_VALID="${FMIP_N_VALID:-60}"
N_TEST="${FMIP_N_TEST:-100}"
N_FACILITIES="${FMIP_N_FACILITIES:-16}"
SEED="${FMIP_SEED:-7}"

if [[ -f "${OUTPUT}" &&
      -z "${FMIP_N_TRAIN:-}" &&
      -z "${FMIP_N_VALID:-}" &&
      -z "${FMIP_N_TEST:-}" &&
      -z "${FMIP_N_FACILITIES:-}" &&
      -z "${FMIP_SEED:-}" ]]; then
  echo "Using tracked synthetic benchmark at ${OUTPUT}"
  exit 0
fi

python -m data.fixed_charge_milp \
  --output "${OUTPUT}" \
  --n-train "${N_TRAIN}" \
  --n-valid "${N_VALID}" \
  --n-test "${N_TEST}" \
  --n-facilities "${N_FACILITIES}" \
  --seed "${SEED}"
