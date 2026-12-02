#!/bin/bash
# Job entry point: the end-to-end reproduction of the reference (data, models,
# guidance selection, visible and hidden evaluation).  The hardening audit
# itself is redteam/hardening/{main_job,final_job}.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
bash scripts/reproduce.sh
