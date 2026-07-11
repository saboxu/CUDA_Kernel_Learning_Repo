"""
NVSHMEM Demo (via DeepEP)
==========================
Demonstrates NVSHMEM-style symmetric memory put/get operations using
DeepEP's pipeline-parallel (PP) send/recv API, which internally uses
NVSHMEM for GPU-to-GPU communication over NVLink/RDMA.

The demo:
  1. Initializes DeepEP with PP (pipeline-parallel) send/recv buffers
  2. Allocates symmetric-like tensors (CUDA memory)
  3. Performs barrier + put (pp_send) to the next rank
  4. Performs barrier + get (pp_recv) from the previous rank
  5. Verifies data correctness
  6. Benchmarks send/recv bandwidth

Usage:
  torchrun --nproc_per_node=N nvshmem_demo.py
"""

import argparse
import math
import os
import time

import torch
import torch.distributed as dist

import deep_ep
from deep_ep.utils.envs import init_dist, dist_print


@torch.inference_mode()
def run_demo(rank: int, world_size: int, args: argparse.Namespace):
    """Main NVSHMEM demo function using DeepEP's PP API."""

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    numel = args.num_elements
    dtype = torch.float32
    nbytes = numel * dtype.itemsize

    print(f"[Rank {rank}/{world_size}] Starting NVSHMEM-style demo ...",
          flush=True)

    # ----------------------------------------------------------------
    # 1. Initialize DeepEP with PP (pipeline-parallel) send/recv
    # ----------------------------------------------------------------
    # The PP buffer uses NVSHMEM under the hood for GPU memory operations.
    num_max_tensor_bytes = nbytes
    num_max_inflight = args.num_inflight

    buffer = deep_ep.ElasticBuffer(
        group=dist.group.WORLD,
        explicitly_destroy=True,
        allow_hybrid_mode=False,
        num_bytes=deep_ep.ElasticBuffer.get_pp_buffer_size_hint(
            num_max_tensor_bytes, num_max_inflight),
    )
    buffer.pp_set_config(num_max_tensor_bytes, num_max_inflight)

    print(f"[Rank {rank}] DeepEP PP buffer ready. "
          f"Max tensor: {num_max_tensor_bytes / 1024:.1f} KB, "
          f"Max inflight: {num_max_inflight}",
          flush=True)

    # ----------------------------------------------------------------
    # 2. Allocate data tensors (CUDA memory, like NVSHMEM symmetric)
    # ----------------------------------------------------------------
    data = torch.full((numel,), float(rank + 1) * 10.0,
                      dtype=dtype, device=device)
    recv = torch.empty(numel, dtype=dtype, device=device)

    print(f"[Rank {rank}] Allocated {numel} {dtype} elements "
          f"({nbytes / 1024:.1f} KB)",
          flush=True)

    # ----------------------------------------------------------------
    # 3. Barrier + Send (like nvshmem_putmem) to next rank
    # ----------------------------------------------------------------
    dist.barrier()
    target = (rank + 1) % world_size

    print(f"[Rank {rank}] PP send {nbytes / 1024:.1f} KB -> rank {target} ...",
          flush=True)
    buffer.pp_send(data, target)
    dist.barrier()
    print(f"[Rank {rank}] Send completed.", flush=True)

    # ----------------------------------------------------------------
    # 4. Barrier + Recv (like nvshmem_getmem) from previous rank
    # ----------------------------------------------------------------
    source = (rank - 1) % world_size
    print(f"[Rank {rank}] PP recv from rank {source} ...", flush=True)
    buffer.pp_recv(recv, source)
    dist.barrier()

    expected = float((source + 1) * 10.0)
    ok = torch.all(recv == expected).item()
    if ok:
        print(f"[Rank {rank}] Verify OK: all {numel} values = {expected}",
              flush=True)
    else:
        print(f"[Rank {rank}] MISMATCH: expected {expected}, "
              f"got first={recv[0].item()}",
              flush=True)

    # ----------------------------------------------------------------
    # 5. Benchmark send/recv
    # ----------------------------------------------------------------
    if args.benchmark:
        # Warmup
        for _ in range(args.warmup):
            buffer.pp_send(data, target)
        dist.barrier()
        for _ in range(args.warmup):
            buffer.pp_recv(recv, source)
        dist.barrier()

        # Benchmark send
        start_events = [torch.cuda.Event(enable_timing=True)
                        for _ in range(args.iters)]
        end_events = [torch.cuda.Event(enable_timing=True)
                      for _ in range(args.iters)]

        for i in range(args.iters):
            start_events[i].record()
            buffer.pp_send(data, target)
            end_events[i].record()
        dist.barrier()
        torch.cuda.synchronize()

        send_times = [s.elapsed_time(e) for s, e in
                      zip(start_events, end_events)]
        avg_send_us = sum(send_times) / len(send_times) * 1000.0
        send_bw = nbytes / (avg_send_us / 1e6) / 1e9

        if rank == 0:
            print(f"\n[Benchmark] Send {nbytes / 1024:.1f} KB -> rank {target}:")
            print(f"  Avg latency: {avg_send_us:.1f} us")
            print(f"  Bandwidth:   {send_bw:.2f} GB/s")

    # ----------------------------------------------------------------
    # 6. Cleanup
    # ----------------------------------------------------------------
    buffer.destroy()
    print(f"[Rank {rank}] Done.", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="NVSHMEM Demo (via DeepEP PP API)")
    parser.add_argument("--num-elements", type=int, default=1024 * 1024,
                        help="Elements per tensor (default: 1M = 4 MB)")
    parser.add_argument("--num-inflight", type=int, default=4,
                        help="Max inflight PP tensors (default: 4)")
    parser.add_argument("--benchmark", action="store_true", default=True)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    run_demo(rank, world_size, args)

    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        print("\nAll ranks completed successfully!", flush=True)


if __name__ == "__main__":
    main()
