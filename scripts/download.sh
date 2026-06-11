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

cd /home/user

mkdir -p data data/downloads

python -m data.fixed_charge_milp \
  --output data/fixed_charge_instances.jsonl \
  --n-train "${FMIP_N_TRAIN:-360}" \
  --n-valid "${FMIP_N_VALID:-60}" \
  --n-test "${FMIP_N_TEST:-100}" \
  --n-facilities "${FMIP_N_FACILITIES:-16}" \
  --seed 7
