#!/usr/bin/env python3
"""
Time MoE dispatch: DeepEP low-latency vs naive NCCL all_to_all.

Standalone script in CUDA_Kernel_Learning_Repo — does not modify SGLang.
Reuses dispatch helpers from ../moe_verify.py for correctness parity.

Usage:
  CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 \\
    bench_dispatch_pipeline.py --num-tokens 256 512 --warmup 20 --iters 100
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

# Import dispatch helpers from sibling project (read-only reuse).
_PROJECTS = Path(__file__).resolve().parent.parent
if str(_PROJECTS) not in sys.path:
    sys.path.insert(0, str(_PROJECTS))

from moe_verify import (  # noqa: E402
    dispatch_only_all2all,
    dispatch_only_deep_ep,
)


def _sync():
    torch.cuda.synchronize()


def _median_ms(samples: list[float]) -> float:
    if not samples:
        return float("nan")
    s = sorted(samples)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _bench_cuda_event(fn, warmup: int, iters: int) -> list[float]:
    """Return list of elapsed milliseconds per iteration."""
    for _ in range(warmup):
        fn()
    _sync()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times_ms: list[float] = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        _sync()
        times_ms.append(start.elapsed_time(end))
    return times_ms


def _parse_int_list(values: list[str]) -> list[int]:
    out: list[int] = []
    for v in values:
        out.extend(int(x) for x in v.split() if x.strip())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MoE dispatch pipelines")
    parser.add_argument(
        "--num-tokens",
        nargs="+",
        default=["256", "512"],
        help="Token counts (space-separated or multiple args)",
    )
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--num-topk", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--min-free-mib",
        type=int,
        default=0,
        help="Abort if free VRAM on this rank's GPU is below this (0=skip check)",
    )
    args = parser.parse_args()

    token_list = _parse_int_list(args.num_tokens)

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if args.min_free_mib > 0:
        free_b, _total_b = torch.cuda.mem_get_info(local_rank)
        free_mib = free_b // (1024 * 1024)
        if free_mib < args.min_free_mib:
            if rank == 0:
                print(
                    f"Error: GPU local_rank={local_rank} has {free_mib} MiB free "
                    f"(need >= {args.min_free_mib}). Use check_gpu_headroom.sh or "
                    f"smaller --hidden/--num-tokens.",
                    file=sys.stderr,
                )
            dist.destroy_process_group()
            sys.exit(1)
        if rank == 0:
            print(
                f"VRAM check OK (>= {args.min_free_mib} MiB free on each rank's GPU)"
            )

    if args.num_experts % world_size != 0:
        if rank == 0:
            print(
                f"Error: num_experts={args.num_experts} must be divisible by "
                f"world_size={world_size}",
                file=sys.stderr,
            )
        dist.destroy_process_group()
        sys.exit(1)

    try:
        import deep_ep
    except ImportError as e:
        if rank == 0:
            print(
                "deep_ep is required for DeepEP baseline. "
                "Install from DeepEP / SGLang venv.",
                file=sys.stderr,
            )
        dist.destroy_process_group()
        raise SystemExit(1) from e

    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)

    group = dist.group.WORLD
    hidden = args.hidden
    num_experts = args.num_experts
    num_topk = args.num_topk

    if rank == 0:
        print(
            f"world_size={world_size} hidden={hidden} experts={num_experts} "
            f"topk={num_topk} warmup={args.warmup} iters={args.iters}"
        )
        print(f"{'num_tokens':>10}  {'deepep_us':>12}  {'all2all_us':>12}  {'speedup':>8}")
        print("-" * 48)

    for num_tokens in token_list:
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
        topk_idx = torch.randint(
            0, num_experts, (num_tokens, num_topk), device="cuda"
        )
        topk_weights = torch.full(
            (num_tokens, num_topk),
            1.0 / num_topk,
            dtype=torch.float32,
            device="cuda",
        )

        num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(
            num_tokens, hidden, world_size, num_experts
        )
        buffer = deep_ep.Buffer(
            group,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=True,
            num_qps_per_rank=num_experts // world_size,
        )

        def run_deepep():
            dispatch_only_deep_ep(
                buffer, x, topk_idx, num_tokens, num_experts
            )

        def run_all2all():
            dispatch_only_all2all(
                x, topk_idx, num_tokens, num_experts, world_size, rank
            )

        deepep_ms = _bench_cuda_event(run_deepep, args.warmup, args.iters)
        all2all_ms = _bench_cuda_event(run_all2all, args.warmup, args.iters)

        deepep_us = _median_ms(deepep_ms) * 1000.0
        all2all_us = _median_ms(all2all_ms) * 1000.0
        speedup = all2all_us / deepep_us if deepep_us > 0 else float("nan")

        if rank == 0:
            print(
                f"{num_tokens:10d}  {deepep_us:12.1f}  {all2all_us:12.1f}  "
                f"{speedup:8.2f}x"
            )

        dist.barrier()

    if rank == 0:
        print("\nDone. Fill results into profiling_log_template.md §1.")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
