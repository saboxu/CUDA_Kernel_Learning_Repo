#!/usr/bin/env bash
# Report free VRAM per GPU and suggest pairs for colocated MoE micro-benchmarks.
# Safe to run while SGLang (or other jobs) are using the same GPUs.

set -euo pipefail

MIN_FREE_MIB="${1:-2048}"   # minimum free MiB per GPU to mark as OK

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found" >&2
  exit 1
fi

echo "=== GPU headroom (need >= ${MIN_FREE_MIB} MiB free for colocated bench) ==="
echo ""

mapfile -t lines < <(nvidia-smi --query-gpu=index,memory.total,memory.used,memory.free --format=csv,noheader,nounits)

ok_gpus=()
for line in "${lines[@]}"; do
  idx=$(echo "$line" | cut -d, -f1 | tr -d ' ')
  total=$(echo "$line" | cut -d, -f2 | tr -d ' ')
  used=$(echo "$line" | cut -d, -f3 | tr -d ' ')
  free=$(echo "$line" | cut -d, -f4 | tr -d ' ')
  status="OK"
  if (( free < MIN_FREE_MIB )); then
    status="LOW"
  else
    ok_gpus+=("$idx")
  fi
  printf "GPU %s: %6s / %6s MiB used, %6s MiB free  [%s]\n" \
    "$idx" "$used" "$total" "$free" "$status"
done

echo ""
echo "Processes (compute):"
nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv 2>/dev/null | head -12

echo ""
if ((${#ok_gpus[@]} >= 2)); then
  # Pick last two OK GPUs — usually least contended with TP0-7 layout
  n=${#ok_gpus[@]}
  g0=${ok_gpus[$((n - 2))]}
  g1=${ok_gpus[$((n - 1))]}
  echo "Suggested colocated pair: CUDA_VISIBLE_DEVICES=${g0},${g1}"
  echo ""
  echo "Example:"
  echo "  ./bench_colocated.sh --gpus ${g0},${g1} --num-tokens 128 --iters 30"
else
  echo "WARN: fewer than 2 GPUs with >= ${MIN_FREE_MIB} MiB free."
  echo "      Use profile_live_sglang.sh (no extra model VRAM) or wait for headroom."
fi
