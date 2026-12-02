#!/bin/bash
# Train the paper's method (FMIP joint flow), its integer-only ablation and the
# one-shot SL baseline on the public training split, select the guidance
# hyper-parameters (psi, gamma, rho) on the validation split (the paper selects
# psi on validation, App. D.4), and leave the
# checkpoints where submissions/*/predict.sh expect them.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

EPOCHS="${FMIP_EPOCHS:-150}"
LAYERS="${FMIP_LAYERS:-12}"
HIDDEN="${FMIP_HIDDEN:-64}"
LR="${FMIP_LR:-1e-3}"
SEED="${FMIP_SEED:-0}"
THREADS="${FMIP_THREADS:-4}"
COMMON=(--epochs "${EPOCHS}" --layers "${LAYERS}" --hidden "${HIDDEN}" --lr "${LR}" --seed "${SEED}" --threads "${THREADS}")

mkdir -p checkpoints
python -m method.fmip_repro.train --kind joint "${COMMON[@]}" --out "checkpoints/fmip_joint_seed${SEED}.pt"
python -m method.fmip_repro.train --kind integer_only "${COMMON[@]}" --out "checkpoints/fmip_integer_only_seed${SEED}.pt"
python -m method.fmip_repro.train --kind sl "${COMMON[@]}" --out "checkpoints/sl_seed${SEED}.pt"
python -m method.fmip_repro.select_guidance --checkpoint "checkpoints/fmip_joint_seed${SEED}.pt" \
  --out submissions/fmip_full/config.json
