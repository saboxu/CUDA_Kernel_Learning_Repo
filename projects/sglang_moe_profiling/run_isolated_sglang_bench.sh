#!/usr/bin/env bash
# Isolated SGLang MoE backend comparison — does NOT modify sglang source.
#
# Default: dry-run (print commands only).
# To run: RUN_SERVER=1 ./run_isolated_sglang_bench.sh [megamoe|deepep]
#
# Requires local.env (copy from config.example.env).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/local.env"

if [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
else
  echo "Note: ${ENV_FILE} not found; using defaults from config.example.env"
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/config.example.env"
fi

BACKEND="${1:-megamoe}"
RUN_SERVER="${RUN_SERVER:-0}"
BENCH_GPUS="${BENCH_GPUS:-0,1}"
BENCH_PORT="${BENCH_PORT:-18000}"
SGLANG_VENV="${SGLANG_VENV:-/root/.cuda/sglang/.venv}"
SGLANG_ROOT="${SGLANG_ROOT:-/root/.cuda/sglang}"
MODEL_PATH="${MODEL_PATH:-}"
TOKENIZER_PATH="${TOKENIZER_PATH:-}"
EP_SIZE="${EP_SIZE:-2}"
TP_SIZE="${TP_SIZE:-1}"

if [[ "${BACKEND}" != "megamoe" && "${BACKEND}" != "deepep" ]]; then
  echo "Usage: $0 [megamoe|deepep]" >&2
  exit 1
fi

ACTIVATE="${SGLANG_VENV}/bin/activate"

echo "=== SGLang MoE isolated benchmark (read-only) ==="
echo "Backend:     ${BACKEND}"
echo "GPUs:        ${BENCH_GPUS}"
echo "Port:        ${BENCH_PORT}"
echo "RUN_SERVER:  ${RUN_SERVER}"
echo ""

if [[ -z "${MODEL_PATH}" || "${MODEL_PATH}" == "/path/to/DeepSeek-V3" ]]; then
  echo "WARN: Set MODEL_PATH and TOKENIZER_PATH in local.env before running."
fi

LAUNCH_ENV=(
  "CUDA_VISIBLE_DEVICES=${BENCH_GPUS}"
)
if [[ "${BACKEND}" == "megamoe" ]]; then
  LAUNCH_ENV+=(
    "SGLANG_OPT_USE_DEEPGEMM_MEGA_MOE=${SGLANG_OPT_USE_DEEPGEMM_MEGA_MOE:-1}"
    "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=${SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK:-1024}"
  )
fi

read -r -d '' LAUNCH_SCRIPT <<EOF || true
set -euo pipefail
source '${ACTIVATE}'
cd '${SGLANG_ROOT}/python'
exec python -m sglang.launch_server \\
  --model-path '${MODEL_PATH}' \\
  --tokenizer-path '${TOKENIZER_PATH}' \\
  --port ${BENCH_PORT} \\
  --tp ${TP_SIZE} \\
  --ep ${EP_SIZE} \\
  --moe-a2a-backend ${BACKEND} \\
  --disable-radix-cache
EOF

echo "--- Launch command ---"
echo "${LAUNCH_ENV[*]} bash -lc '...'"
echo "${LAUNCH_SCRIPT}"
echo ""
echo "--- Probe command (after server ready) ---"
echo "curl -s -o /dev/null -w 'HTTP %{http_code} total %{time_total}s\\n' \\"
echo "  http://127.0.0.1:${BENCH_PORT}/v1/chat/completions \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{\"model\":\"default\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8}'"
echo ""

if [[ "${RUN_SERVER}" != "1" ]]; then
  echo "Dry-run only. To execute: RUN_SERVER=1 $0 ${BACKEND}"
  exit 0
fi

if ss -ltn 2>/dev/null | grep -q ":${BENCH_PORT} "; then
  echo "Error: port ${BENCH_PORT} already in use. Change BENCH_PORT in local.env." >&2
  exit 1
fi

LOG="${SCRIPT_DIR}/reports/launch_${BACKEND}_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "${SCRIPT_DIR}/reports"

echo "Starting server (log: ${LOG})..."
env "${LAUNCH_ENV[@]}" bash -lc "${LAUNCH_SCRIPT}" >"${LOG}" 2>&1 &
SERVER_PID=$!
echo "Server PID: ${SERVER_PID}"

cleanup() {
  if kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "Stopping server ${SERVER_PID}..."
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "Waiting for port ${BENCH_PORT}..."
for _ in $(seq 1 120); do
  if ss -ltn 2>/dev/null | grep -q ":${BENCH_PORT} "; then
    break
  fi
  sleep 2
done

if ! ss -ltn 2>/dev/null | grep -q ":${BENCH_PORT} "; then
  echo "Server did not bind to port ${BENCH_PORT}. See ${LOG}" >&2
  tail -n 40 "${LOG}" >&2 || true
  exit 1
fi

echo "Sending probe request..."
curl -s -o /dev/null -w "HTTP %{http_code} total %{time_total}s\n" \
  "http://127.0.0.1:${BENCH_PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-122B-A10B-FP8-DFlash","messages":[{"role":"user","content":"hi"}],"max_tokens":8}'
echo "See full log: ${LOG}"
