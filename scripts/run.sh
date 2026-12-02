#!/bin/bash
# Current job: the hardening job (data, reference models, reference evaluation,
# variants, audit).  scripts/reproduce.sh is the plain end-to-end reproduction.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
bash redteam/hardening/followup_job.sh 2>&1 | tee redteam/hardening/followup_job.log
