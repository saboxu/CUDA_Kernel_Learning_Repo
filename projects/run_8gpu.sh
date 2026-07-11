#!/bin/bash
# 8-GPU launch script for nvshmem_tp_mlp v5
set -e

NVSHMEM_ROOT=/root/.cuda/DeepEP/.venv/lib64/python3.12/site-packages/nvidia/nvshmem
NCCL_ROOT=/root/.cuda/DeepEP/.venv/lib64/python3.12/site-packages/nvidia/nccl
cd /root/.cuda/projects

rm -f /tmp/nvshmem_tp_mlp_uid.bin /tmp/nvshmem_tp_mlp_nccl_uid.bin

N_RANKS=8
PIDS=()

export LD_LIBRARY_PATH=$NVSHMEM_ROOT/lib:$NCCL_ROOT/lib:/usr/local/cuda/lib64
export NVSHMEM_DISABLE_P2P=0
export NVSHMEM_DISABLE_NVLS=1

for rank in $(seq 0 $((N_RANKS - 1))); do
    ./nvshmem_tp_mlp --rank $rank --nranks $N_RANKS &
    PIDS+=($!)
    sleep 0.5
done

for pid in "${PIDS[@]}"; do
    wait $pid || echo "PE $pid failed with $?"
done

echo "All 8 ranks done."
