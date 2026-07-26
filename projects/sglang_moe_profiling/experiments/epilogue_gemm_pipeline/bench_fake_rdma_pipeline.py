#!/usr/bin/env python3
"""
Fake RDMA / async copy ‖ grouped GEMM — demonstrates when double-buffer overlap wins.

Triton scatter uses SMs (same resource as GEMM → no overlap). Fake dispatch uses
async D2D or pinned H2D (copy engine), modeling DeepEP NVLink / RDMA landing.

Usage:
  CUDA_VISIBLE_DEVICES=0 python bench_fake_rdma_pipeline.py
  CUDA_VISIBLE_DEVICES=0 python bench_fake_rdma_pipeline.py --preset demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_EXP = Path(__file__).resolve().parent
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))

from fake_rdma_scatter import build_fake_rdma_workload  # noqa: E402
from pipeline import (  # noqa: E402
    MoEFFNShapes,
    _prepare_weights,
    check_fake_rdma_equivalence,
    run_baseline_steps,
    run_baseline_steps_fake_rdma,
    run_pipeline_double_buffer,
    run_pipeline_double_buffer_fake_rdma,
)
from scatter_epilogue import build_expand_workload, scatter_expand_triton  # noqa: E402


def _sync() -> None:
    torch.cuda.synchronize()


def _median_us(samples: list[float]) -> float:
    s = sorted(samples)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _bench(fn, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    _sync()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times: list[float] = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        _sync()
        times.append(start.elapsed_time(end) * 1000.0)
    return times


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--max-m", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--intermediate", type=int, default=1024)
    parser.add_argument("--num-flat", type=int, default=256)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--steady-steps", type=int, default=8)
    parser.add_argument("--copy-repeat", type=int, default=1, help="Repeat async copy per step (heavier dispatch)")
    parser.add_argument("--mode", choices=("d2d", "h2d"), default="d2d", help="d2d=NVLink peer buf; h2d=pinned host RDMA")
    parser.add_argument("--preset", choices=("default", "demo"), default="default", help="demo=balanced copy‖GEMM (~1.2x)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.preset == "demo":
        args.mode = "h2d"
        args.hidden = 4096
        args.intermediate = 4096
        args.max_m = 512
        args.num_flat = 512
        args.steady_steps = 8
        args.copy_repeat = 1

    if not torch.cuda.is_available():
        print("CUDA required")
        sys.exit(1)

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    shapes = MoEFFNShapes(
        num_experts=args.num_experts,
        max_m=args.max_m,
        hidden=args.hidden,
        intermediate=args.intermediate,
    )
    w13 = _prepare_weights(shapes, device)

    expanded, expert_ids, _, slot_ids = build_expand_workload(
        args.num_flat, args.num_experts, args.hidden, args.topk, device, gen
    )

    recv_x = torch.zeros(
        shapes.num_experts, shapes.max_m, shapes.hidden, dtype=torch.bfloat16, device=device
    )
    expert_count = torch.zeros(shapes.num_experts, dtype=torch.int32, device=device)
    gate_up = torch.zeros(
        shapes.num_experts, shapes.max_m, shapes.intermediate * 2, dtype=torch.bfloat16, device=device
    )

    workload = build_fake_rdma_workload(
        expanded, expert_ids, slot_ids, recv_x, expert_count, mode=args.mode
    )

    print(f"Device: {torch.cuda.get_device_name()}")
    print(
        f"mode={args.mode} flat={args.num_flat} expanded={expanded.shape[0]} "
        f"payload={workload.num_bytes / 1024 / 1024:.2f} MiB/step copy_repeat={args.copy_repeat}"
    )

    print("\n=== Correctness ===")
    check_fake_rdma_equivalence(workload, recv_x, expert_count, w13, shapes, device)
    print("  fake copy recv_x + gate_up matches triton scatter reference")

    copy_stream = torch.cuda.Stream()
    gemm_stream = torch.cuda.Stream()
    recv_x_b = recv_x.clone()
    expert_count_b = expert_count.clone()
    gate_up_b = gate_up.clone()

    # --- component breakdown ---
    from grouped_gemm import grouped_gemm_masked_bf16
    from fake_rdma_scatter import fake_rdma_copy

    def copy_only():
        fake_rdma_copy(recv_x, expert_count, workload, copy_stream, copy_repeat=args.copy_repeat)
        _sync()

    def gemm_only():
        grouped_gemm_masked_bf16(recv_x, w13, gate_up, expert_count, shapes.max_m)

    scatter_stream = torch.cuda.Stream()

    def triton_scatter_only():
        expert_count.zero_()
        recv_x.zero_()
        scatter_expand_triton(expanded, expert_ids, recv_x, expert_count, slot_ids)

    c_us = _median_us(_bench(copy_only, args.warmup, args.iters))
    g_us = _median_us(_bench(gemm_only, args.warmup, args.iters))
    t_us = _median_us(_bench(triton_scatter_only, args.warmup, args.iters))

    print("\n=== Breakdown ===")
    print(f"  triton scatter (compute):  {t_us:,.1f} µs")
    print(f"  fake {args.mode} copy:       {c_us:,.1f} µs")
    print(f"  grouped GEMM:              {g_us:,.1f} µs")
    print(f"  serial sum (copy+gemm):    {c_us + g_us:,.1f} µs")
    print(f"  overlap ceiling:           {max(c_us, g_us):,.1f} µs/step  (~{(c_us + g_us) / max(c_us, g_us):.2f}x)")

    # --- triton double buffer (expect slower) ---
    def triton_base_steady():
        run_baseline_steps(
            expanded, expert_ids, slot_ids, shapes, w13,
            recv_x, expert_count, gate_up, args.steady_steps,
        )

    def triton_pipe_steady():
        run_pipeline_double_buffer(
            expanded, expert_ids, slot_ids, shapes, w13,
            recv_x, recv_x_b, expert_count, expert_count_b, gate_up, gate_up_b,
            scatter_stream, gemm_stream, steps=args.steady_steps,
        )

    tb = _median_us(_bench(triton_base_steady, args.warmup, args.iters))
    tp = _median_us(_bench(triton_pipe_steady, args.warmup, args.iters))

    print(f"\n=== Triton scatter double buffer ({args.steady_steps} steps) — compute‖compute ===")
    print(f"  baseline: {tb:,.1f} µs  ({tb / args.steady_steps:,.1f} µs/step)")
    print(f"  pipeline: {tp:,.1f} µs  ({tp / args.steady_steps:,.1f} µs/step)")
    print(f"  speedup:  {tb / tp:.2f}x")

    # --- fake RDMA double buffer (expect faster) ---
    def fake_base_steady():
        run_baseline_steps_fake_rdma(
            workload, w13, recv_x, expert_count, gate_up, shapes,
            args.steady_steps, copy_repeat=args.copy_repeat,
        )

    def fake_pipe_steady():
        run_pipeline_double_buffer_fake_rdma(
            workload, w13, recv_x, recv_x_b, expert_count, expert_count_b, gate_up, gate_up_b,
            shapes, copy_stream, gemm_stream, steps=args.steady_steps, copy_repeat=args.copy_repeat,
        )

    fb = _median_us(_bench(fake_base_steady, args.warmup, args.iters))
    fp = _median_us(_bench(fake_pipe_steady, args.warmup, args.iters))

    print(f"\n=== Fake {args.mode} copy double buffer ({args.steady_steps} steps) — comm‖compute ===")
    print(f"  baseline: {fb:,.1f} µs  ({fb / args.steady_steps:,.1f} µs/step)")
    print(f"  pipeline: {fp:,.1f} µs  ({fp / args.steady_steps:,.1f} µs/step)")
    print(f"  speedup:  {fb / fp:.2f}x")

    # isolated overlap sanity check
    def copy_then_gemm_serial():
        fake_rdma_copy(recv_x, expert_count, workload, copy_stream, copy_repeat=args.copy_repeat)
        _sync()
        grouped_gemm_masked_bf16(recv_x, w13, gate_up, expert_count, shapes.max_m)

    def copy_gemm_overlap():
        evt = torch.cuda.Event()
        fake_rdma_copy(recv_x, expert_count, workload, copy_stream, copy_repeat=args.copy_repeat)
        copy_stream.record_event(evt)
        with torch.cuda.stream(gemm_stream):
            gemm_stream.wait_event(evt)
            grouped_gemm_masked_bf16(recv_x, w13, gate_up, expert_count, shapes.max_m)
        _sync()

    ser = _median_us(_bench(copy_then_gemm_serial, args.warmup, args.iters))
    ovl = _median_us(_bench(copy_gemm_overlap, args.warmup, args.iters))
    print(f"\n=== Single-step copy‖GEMM sanity ===")
    print(f"  serial copy→gemm: {ser:,.1f} µs")
    print(f"  overlap (same buf): {ovl:,.1f} µs  (dependency limits this; steady-state uses double buf)")


if __name__ == "__main__":
    main()
