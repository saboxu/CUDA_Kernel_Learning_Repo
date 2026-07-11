#!/bin/bash
# 8-GPU NVSHMEM vs NCCL: Standalone vs Fused benchmark
set -euo pipefail

NVSHMEM_ROOT="/root/.cuda/DeepEP/.venv/lib64/python3.12/site-packages/nvidia/nvshmem"
NCCL_ROOT="/root/.cuda/DeepEP/.venv/lib64/python3.12/site-packages/nvidia/nccl"
BINARY="$(dirname "$0")/nvshmem_vs_nccl_8gpu"

rm -f /tmp/nvshmem_vs_nccl_8g_uid.bin /tmp/nvshmem_vs_nccl_8g_nccl_uid.bin

N_RANKS=8
PIDS=()

export LD_LIBRARY_PATH=$NVSHMEM_ROOT/lib:$NCCL_ROOT/lib
export NVSHMEM_DISABLE_P2P=0
export NVSHMEM_DISABLE_NVLS=1

for rank in $(seq 0 $((N_RANKS - 1))); do
    "$BINARY" --rank $rank --nranks $N_RANKS &
    PIDS+=($!)
    sleep 0.5
done

for pid in "${PIDS[@]}"; do
    wait $pid || echo "PE $pid failed with $?"
done

echo "All 8 ranks done."
