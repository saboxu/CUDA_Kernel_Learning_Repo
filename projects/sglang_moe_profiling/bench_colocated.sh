#!/usr/bin/env bash
# Colocated MoE dispatch micro-benchmark — shares GPUs with running SGLang.
# Does NOT start a second model; uses ~hundreds of MiB only.
#
# Usage:
#   ./check_gpu_headroom.sh
#   ./bench_colocated.sh --gpus 6,7 --num-tokens 128 --iters 50

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/local.env"
if [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

DEEPEP_VENV="${DEEPEP_VENV:-/root/.cuda/DeepEP/.venv}"
GPUS="${BENCH_GPUS:-6,7}"
NUM_TOKENS="128"
HIDDEN=7168
NUM_EXPERTS=8
NUM_TOPK=2
WARMUP=5
ITERS=30
MIN_FREE_MIB=2048
NPROC=2

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2 ;;
    --num-tokens) NUM_TOKENS="$2"; shift 2 ;;
    --hidden) HIDDEN="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --min-free-mib) MIN_FREE_MIB="$2"; shift 2 ;;
    --nproc) NPROC="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

IFS=',' read -ra GPU_ARR <<< "${GPUS}"
if ((${#GPU_ARR[@]} != NPROC)); then
  echo "Error: --gpus count (${#GPU_ARR[@]}) must match --nproc ${NPROC}" >&2
  exit 1
fi

echo "=== Colocated dispatch benchmark ==="
echo "Sharing GPUs: ${GPUS} (SGLang / other jobs stay running)"
echo "Memory budget check: >= ${MIN_FREE_MIB} MiB free per GPU"
echo ""

for g in "${GPU_ARR[@]}"; do
  free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if (( free < MIN_FREE_MIB )); then
    echo "Error: GPU ${g} only ${free} MiB free (< ${MIN_FREE_MIB}). Abort." >&2
    echo "Run ./check_gpu_headroom.sh or reduce --hidden / --num-tokens." >&2
    exit 1
  fi
  echo "GPU ${g}: ${free} MiB free — OK"
done

echo ""
echo "NOTE: Numbers include GPU contention noise. Run 3x, report median."
echo "      For MoE layer breakdown on the live server, use profile_live_sglang.sh"
echo ""

# shellcheck disable=SC1091
source "${DEEPEP_VENV}/bin/activate"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec torchrun --nproc_per_node="${NPROC}" \
  "${SCRIPT_DIR}/bench_dispatch_pipeline.py" \
  --num-tokens ${NUM_TOKENS} \
  --hidden "${HIDDEN}" \
  --num-experts "${NUM_EXPERTS}" \
  --num-topk "${NUM_TOPK}" \
  --warmup "${WARMUP}" \
  --iters "${ITERS}" \
  --min-free-mib "${MIN_FREE_MIB}"
