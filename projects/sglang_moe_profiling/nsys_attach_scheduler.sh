#!/usr/bin/env bash
# Attempt to capture GPU timeline while SGLang scheduler is running.
#
# Note: some nsys builds do NOT support attach (-p). This script falls back to
# documenting manual steps and optional load generation.
#
# Usage: ./nsys_attach_scheduler.sh [pid] [duration_sec]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${SCRIPT_DIR}/reports/nsys_attach"
DURATION="${2:-20}"
PID="${1:-$(pgrep -f 'sglang::scheduler_TP0' | head -1 || true)}"

mkdir -p "${OUT}"

echo "=== GPU timeline capture (read-only) ==="
echo "Scheduler PID: ${PID:-unknown}"
echo ""

if [[ -z "${PID}" ]]; then
  echo "No scheduler PID. Usage: $0 <pid> [duration]" >&2
  exit 1
fi

echo "Sending load to :8000 during capture window..."
(
  for i in $(seq 1 15); do
    curl -sf http://127.0.0.1:8000/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"Qwen3.5-122B-A10B-FP8-DFlash\",\"messages\":[{\"role\":\"user\",\"content\":\"MoE test ${i}\"}],\"max_tokens\":16}" \
      >/dev/null 2>&1 || true
    sleep 0.3
  done
) &
LOAD_PID=$!

if command -v nsys >/dev/null 2>&1; then
  STAMP=$(date +%Y%m%d_%H%M%S)
  REPORT="${OUT}/scheduler_${PID}_${STAMP}"
  # Older nsys: no -p attach. Try anyway; user may have newer build.
  if nsys profile --help 2>&1 | grep -q '\--pid='; then
    nsys profile -t cuda,nvtx,osrt,cublas -d "${DURATION}" \
      --pid="${PID}" -o "${REPORT}" 2>&1 || true
    echo "Report: ${REPORT}.nsys-rep"
  else
    echo "This nsys build lacks --pid attach."
    echo ""
    echo "Manual options:"
    echo "  1. profile_live_sglang.py during peak traffic (lower --num-steps to 3)"
    echo "  2. Upgrade Nsight Systems and re-run this script"
    echo "  3. Open existing chrome trace if start_profile succeeded on another run"
    echo ""
    echo "Coarse GPU util during load (next ${DURATION}s):"
    nvidia-smi dmon -s u -d 1 -c "${DURATION}" 2>/dev/null || nvidia-smi --query-gpu=utilization.gpu --format=csv -l 1
  fi
else
  echo "nsys not installed."
fi

wait "${LOAD_PID}" 2>/dev/null || true
