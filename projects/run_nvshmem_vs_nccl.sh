#!/bin/bash
# Run NVSHMEM vs NCCL allreduce benchmark (2 GPUs)
set -euo pipefail

NVSHMEM_ROOT="/root/.cuda/DeepEP/.venv/lib64/python3.12/site-packages/nvidia/nvshmem"
NCCL_ROOT="/root/.cuda/DeepEP/.venv/lib64/python3.12/site-packages/nvidia/nccl"
BINARY="$(dirname "$0")/nvshmem_vs_nccl"

rm -f /tmp/nvshmem_vs_nccl_uid.bin /tmp/nvshmem_vs_nccl_nccl_uid.bin

# PE 0
LD_LIBRARY_PATH=$NVSHMEM_ROOT/lib:$NCCL_ROOT/lib \
NVSHMEM_DISABLE_P2P=0 NVSHMEM_DISABLE_NVLS=1 \
"$BINARY" --rank 0 &
PID0=$!
sleep 3

# PE 1
LD_LIBRARY_PATH=$NVSHMEM_ROOT/lib:$NCCL_ROOT/lib \
NVSHMEM_DISABLE_P2P=0 NVSHMEM_DISABLE_NVLS=1 \
"$BINARY" --rank 1 &
PID1=$!

wait $PID0 2>/dev/null || echo "PE 0 failed: $?"
wait $PID1 2>/dev/null || echo "PE 1 failed: $?"
