#!/usr/bin/env bash
# Wrapper for profile_live_sglang.py
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/local.env"
[[ -f "${ENV_FILE}" ]] && source "${ENV_FILE}"

URL="${LIVE_SGLANG_URL:-http://127.0.0.1:8000}"
OUT="${SCRIPT_DIR}/reports/live_profile"
source "${SGLANG_VENV:-/root/.cuda/sglang/.venv}/bin/activate"

exec python "${SCRIPT_DIR}/profile_live_sglang.py" \
  --url "${URL}" \
  --output-dir "${OUT}" \
  --analyze \
  "$@"
