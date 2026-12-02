#!/bin/bash
# Fetch / build everything the environment needs.  Idempotent.
#
# Estimated total download size: 0 GB (no external files)
# Estimated disk usage after generation: ~6 MB
#
# The benchmark is synthetic.  data/fixed_charge_instances.jsonl (public train
# and validation splits, with HiGHS labels) is tracked in git; when it is
# missing this script regenerates it from the public generator and seed with
# HiGHS (scipy.optimize.milp).  Regeneration solves every instance and takes
# roughly an hour of CPU.  Held-out test instances are not produced here.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p data/downloads
OUTPUT="data/fixed_charge_instances.jsonl"
if [[ -s "${OUTPUT}" ]] && head -c 200 "${OUTPUT}" | grep -q '"params"'; then
  echo "[download] ${OUTPUT} exists; skipping regeneration"
else
  python -m data.fixed_charge_milp --output "${OUTPUT}" \
    --n-train "${FC_N_TRAIN:-800}" --n-valid "${FC_N_VALID:-200}" --workers "${FC_WORKERS:-4}"
fi
