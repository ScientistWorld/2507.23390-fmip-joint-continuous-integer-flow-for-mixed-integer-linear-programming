#!/bin/bash
# Current job: hardening smoke test (sizing study + tiny end-to-end pipeline).
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
bash redteam/hardening/smoke.sh 2>&1 | tee redteam/hardening/smoke.log
