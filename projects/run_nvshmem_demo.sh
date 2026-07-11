#!/bin/bash
# Helper script to launch NVSHMEM demo with 2 PEs on the same node.
# Usage: ./run_nvshmem_demo.sh [num_elements]
#
# The demo exchanges the NVSHMEM uniqueid through /tmp/nvshmem_demo_uid.bin.

set -euo pipefail

NUM_ELEMENTS="${1:-262144}"
NVSHMEM_ROOT="/root/.cuda/DeepEP/.venv/lib64/python3.12/site-packages/nvidia/nvshmem"
BINARY="$(dirname "$0")/nvshmem_demo"

if [ ! -f "$BINARY" ]; then
    echo "Error: $BINARY not found. Run the compilation steps first."
    echo ""
    echo "Compilation:"
    echo "  NVSHMEM_ROOT=$NVSHMEM_ROOT"
    echo "  cd $(dirname "$0")"
    echo "  nvcc --std=c++17 -I\$NVSHMEM_ROOT/include -c nvshmem_demo.cu -o nvshmem_demo.o"
    echo "  nvcc -dlink nvshmem_demo.o -o nvshmem_demo_dlink.o -L\$NVSHMEM_ROOT/lib -lnvshmem_device"
    echo "  nvcc nvshmem_demo.o nvshmem_demo_dlink.o -o nvshmem_demo \\"
    echo "       -L\$NVSHMEM_ROOT/lib -l:libnvshmem_host.so.3 -l:libnvshmem_device.a \\"
    echo "       -Xlinker -rpath -Xlinker \$NVSHMEM_ROOT/lib -lrt"
    exit 1
fi

# Clean up any leftover uid file
rm -f /tmp/nvshmem_demo_uid.bin

echo "=== NVSHMEM Demo: 2 PEs, $(echo $NUM_ELEMENTS | numfmt --to=si) elements ==="
echo ""

# Launch PE 0 (background)
LD_LIBRARY_PATH=$NVSHMEM_ROOT/lib \
NVSHMEM_DISABLE_P2P=0 NVSHMEM_DISABLE_NVLS=1 \
"$BINARY" --rank 0 --nranks 2 --num-elements "$NUM_ELEMENTS" &
PID0=$!

sleep 3

# Launch PE 1
LD_LIBRARY_PATH=$NVSHMEM_ROOT/lib \
NVSHMEM_DISABLE_P2P=0 NVSHMEM_DISABLE_NVLS=1 \
"$BINARY" --rank 1 --nranks 2 --num-elements "$NUM_ELEMENTS" &
PID1=$!

EXIT_CODE=0
wait $PID0 2>/dev/null || { echo "PE 0 failed (exit code: $?)"; EXIT_CODE=1; }
wait $PID1 2>/dev/null || { echo "PE 1 failed (exit code: $?)"; EXIT_CODE=1; }

echo ""
if [ "$EXIT_CODE" -eq 0 ]; then
    echo "=== Both PEs completed successfully ==="
else
    echo "=== Some PEs reported errors ==="
fi

exit $EXIT_CODE
