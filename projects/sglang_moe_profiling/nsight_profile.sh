#!/usr/bin/env bash
# Nsight Systems wrapper for bench_dispatch_pipeline.py
#
# Usage:
#   ./nsight_profile.sh
#   ./nsight_profile.sh --num-tokens 512 --gpus 6,7 --nproc 2

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/local.env"

if [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

BENCH_GPUS="${BENCH_GPUS:-0,1}"
NSYS_OUTPUT_DIR="${NSYS_OUTPUT_DIR:-${SCRIPT_DIR}/reports}"
NUM_TOKENS="${DISPATCH_NUM_TOKENS:-256}"
NPROC="${NPROC:-2}"
WARMUP="${DISPATCH_WARMUP:-5}"
ITERS="${DISPATCH_ITERS:-20}"
SGLANG_VENV="${SGLANG_VENV:-/root/.cuda/sglang/.venv}"
DEEPEP_VENV="${DEEPEP_VENV:-/root/.cuda/DeepEP/.venv}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) BENCH_GPUS="$2"; shift 2 ;;
    --num-tokens) NUM_TOKENS="$2"; shift 2 ;;
    --nproc) NPROC="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "${NSYS_OUTPUT_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${NSYS_OUTPUT_DIR}/sglang_moe_dispatch_${STAMP}"

if ! command -v nsys >/dev/null 2>&1; then
  echo "nsys not found. Install Nsight Systems or run bench_dispatch_pipeline.py directly." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "${DEEPEP_VENV}/bin/activate"

echo "Profiling dispatch: GPUs=${BENCH_GPUS} nproc=${NPROC} tokens=${NUM_TOKENS}"
echo "Output: ${OUT}.nsys-rep"

CUDA_VISIBLE_DEVICES="${BENCH_GPUS}" nsys profile \
  -t cuda,nvtx,osrt,cublas \
  -o "${OUT}" \
  torchrun --nproc_per_node="${NPROC}" \
    "${SCRIPT_DIR}/bench_dispatch_pipeline.py" \
    --num-tokens ${NUM_TOKENS} \
    --warmup "${WARMUP}" \
    --iters "${ITERS}"

echo "Open: nsys-ui ${OUT}.nsys-rep"
