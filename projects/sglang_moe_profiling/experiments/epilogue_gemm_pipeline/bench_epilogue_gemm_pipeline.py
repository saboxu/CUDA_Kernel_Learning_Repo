#!/usr/bin/env python3
"""
Benchmark epilogue expand scatter + grouped GEMM (gate_up) vs pipelined overlap.

Simulates DeepEP dispatch_copy_epilogue → DeepGEMM masked grouped GEMM path.
Learning repo only — does not modify SGLang / DeepEP.

Usage:
  CUDA_VISIBLE_DEVICES=0 python bench_epilogue_gemm_pipeline.py
  CUDA_VISIBLE_DEVICES=0 python bench_epilogue_gemm_pipeline.py --hidden 2048 --num-flat 512
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_EXP = Path(__file__).resolve().parent
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))

from pipeline import (  # noqa: E402
    MoEFFNShapes,
    _build_chunk_gemm_waves,
    _prepare_weights,
    check_equivalence,
    run_baseline,
    run_baseline_steps,
    run_pipeline_double_buffer,
    run_pipeline_streaming,
)
from scatter_epilogue import build_expand_workload  # noqa: E402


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
    parser.add_argument("--chunk-rows", type=int, default=64)
    parser.add_argument("--steady-steps", type=int, default=8)
    parser.add_argument("--scatter-repeat", type=int, default=1, help="Repeat scatter to simulate heavier epilogue")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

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

    expanded, expert_ids, _row_indices, slot_ids = build_expand_workload(
        args.num_flat, args.num_experts, args.hidden, args.topk, device, gen
    )
    print(f"Device: {torch.cuda.get_device_name()}")
    print(
        f"flat={args.num_flat} expanded={expanded.shape[0]} "
        f"experts={args.num_experts} hidden={args.hidden} N={args.intermediate*2}"
    )

    print("\n=== Correctness ===")
    check_equivalence(expanded, expert_ids, slot_ids, shapes, w13, device)
    print("  baseline vs pipeline: recv_x + gate_up OK")

    recv_x = torch.zeros(
        shapes.num_experts, shapes.max_m, shapes.hidden, dtype=torch.bfloat16, device=device
    )
    expert_count = torch.zeros(shapes.num_experts, dtype=torch.int32, device=device)
    gate_up = torch.zeros(
        shapes.num_experts, shapes.max_m, shapes.intermediate * 2, dtype=torch.bfloat16, device=device
    )

    scatter_stream = torch.cuda.Stream()
    gemm_stream = torch.cuda.Stream()
    gemm_waves = _build_chunk_gemm_waves(expert_ids, shapes.num_experts, args.chunk_rows)

    def baseline():
        run_baseline(
            expanded, expert_ids, slot_ids, shapes, w13, recv_x, expert_count, gate_up,
            scatter_repeat=args.scatter_repeat,
        )

    def pipelined():
        run_pipeline_streaming(
            expanded,
            expert_ids,
            slot_ids,
            shapes,
            w13,
            recv_x,
            expert_count,
            gate_up,
            scatter_stream,
            gemm_stream,
            chunk_rows=args.chunk_rows,
            gemm_waves=gemm_waves,
        )

    t_base = _bench(baseline, args.warmup, args.iters)
    t_pipe = _bench(pipelined, args.warmup, args.iters)

    base_us = _median_us(t_base)
    pipe_us = _median_us(t_pipe)
    speedup = base_us / pipe_us if pipe_us > 0 else float("nan")

    print("\n=== Epilogue scatter + gate_up grouped GEMM ===")
    print(f"  baseline (scatter all → grouped GEMM): {base_us:,.1f} µs")
    print(f"  pipeline  (stream epilogue chunks ‖ GEMM):  {pipe_us:,.1f} µs")
    print(f"  speedup: {speedup:.2f}x")

    # Scatter-only vs GEMM-only breakdown
    recv_tmp = recv_x.clone()
    cnt_tmp = expert_count.clone()

    def scatter_only():
        cnt_tmp.zero_()
        recv_tmp.zero_()
        from scatter_epilogue import scatter_expand_triton

        scatter_expand_triton(expanded, expert_ids, recv_tmp, cnt_tmp, slot_ids)

    def gemm_only():
        from grouped_gemm import grouped_gemm_masked_bf16

        grouped_gemm_masked_bf16(recv_x, w13, gate_up, expert_count, shapes.max_m)

    # prep for gemm_only
    run_baseline(expanded, expert_ids, slot_ids, shapes, w13, recv_x, expert_count, gate_up)
    s_us = _median_us(_bench(scatter_only, args.warmup, args.iters))
    g_us = _median_us(_bench(gemm_only, args.warmup, args.iters))

    print("\n=== Breakdown (baseline components) ===")
    print(f"  scatter (epilogue sim):     {s_us:,.1f} µs")
    print(f"  grouped GEMM gate_up only:  {g_us:,.1f} µs")
    print(f"  sum:                      {s_us + g_us:,.1f} µs  (ideal pipeline ceiling ~max)")
    print(f"  GEMM waves (chunk={args.chunk_rows}): {len(gemm_waves)}")

    recv_x_b = recv_x.clone()
    expert_count_b = expert_count.clone()
    gate_up_b = gate_up.clone()

    def baseline_steady():
        run_baseline_steps(
            expanded,
            expert_ids,
            slot_ids,
            shapes,
            w13,
            recv_x,
            expert_count,
            gate_up,
            args.steady_steps,
            scatter_repeat=args.scatter_repeat,
        )

    def pipeline_steady():
        run_pipeline_double_buffer(
            expanded,
            expert_ids,
            slot_ids,
            shapes,
            w13,
            recv_x,
            recv_x_b,
            expert_count,
            expert_count_b,
            gate_up,
            gate_up_b,
            scatter_stream,
            gemm_stream,
            steps=args.steady_steps,
            scatter_repeat=args.scatter_repeat,
        )

    t_base_steady = _bench(baseline_steady, args.warmup, args.iters)
    t_pipe_steady = _bench(pipeline_steady, args.warmup, args.iters)

    base_steady_us = _median_us(t_base_steady)
    pipe_steady_us = _median_us(t_pipe_steady)
    per_step_base = base_steady_us / args.steady_steps
    per_step_pipe = pipe_steady_us / args.steady_steps
    steady_speedup = base_steady_us / pipe_steady_us if pipe_steady_us > 0 else float("nan")

    print(f"\n=== Steady-state double buffer ({args.steady_steps} steps, scatter[i] ‖ GEMM[i-1]) ===")
    print(f"  baseline total: {base_steady_us:,.1f} µs  ({per_step_base:,.1f} µs/step)")
    print(f"  pipeline total: {pipe_steady_us:,.1f} µs  ({per_step_pipe:,.1f} µs/step)")
    print(f"  speedup: {steady_speedup:.2f}x  (theoretical ceiling ~{(s_us + g_us) / max(s_us, g_us):.2f}x/step)")


if __name__ == "__main__":
    main()
