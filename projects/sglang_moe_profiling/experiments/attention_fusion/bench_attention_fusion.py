#!/usr/bin/env python3
"""
Benchmark attention fusion prototypes (learning repo only — no SGLang changes).

Exp D1: metadata baseline (cumsum + kv_indices) vs fused single-launch
Exp D2: KV store + decode stage1 vs fused store+stage1

Usage:
  CUDA_VISIBLE_DEVICES=0 python bench_attention_fusion.py
  CUDA_VISIBLE_DEVICES=0 python bench_attention_fusion.py --batch-sizes 32 64 128 --iters 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_EXP = Path(__file__).resolve().parent
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))

from decode_stage1 import decode_stage1_baseline, decode_stage1_fused  # noqa: E402
from kv_metadata import (  # noqa: E402
    build_kv_metadata_baseline,
    build_kv_metadata_fused_one_launch,
)


def _sync() -> None:
    torch.cuda.synchronize()


def _median_us(samples: list[float]) -> float:
    s = sorted(samples)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _bench_cuda_event(fn, warmup: int, iters: int) -> list[float]:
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
        times.append(start.elapsed_time(end) * 1000.0)  # ms → µs
    return times


def _make_metadata_tensors(
    batch: int,
    max_context: int,
    device: torch.device,
):
    max_batch_pool = max(batch * 2, 256)
    req_to_token = torch.randint(
        0, max_context * 4, (max_batch_pool, max_context), dtype=torch.int32, device=device
    )
    req_pool_indices = torch.arange(batch, dtype=torch.int32, device=device)
    seq_lens = torch.randint(
        max_context // 4, max_context, (batch,), dtype=torch.int32, device=device
    )
    total = int(seq_lens.sum().item())
    kv_indptr = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    kv_indptr_b = kv_indptr.clone()
    kv_indices = torch.empty(total, dtype=torch.int32, device=device)
    kv_indices_b = torch.empty(total, dtype=torch.int32, device=device)
    return (
        req_to_token,
        req_pool_indices,
        seq_lens,
        kv_indptr,
        kv_indptr_b,
        kv_indices,
        kv_indices_b,
    )


def check_metadata(batch: int, max_context: int, device: torch.device) -> None:
    (
        req_to_token,
        req_pool_indices,
        seq_lens,
        kv_indptr,
        kv_indptr_b,
        kv_indices,
        kv_indices_b,
    ) = _make_metadata_tensors(batch, max_context, device)

    build_kv_metadata_baseline(
        req_to_token, req_pool_indices, seq_lens, kv_indptr, kv_indices
    )
    build_kv_metadata_fused_one_launch(
        req_to_token, req_pool_indices, seq_lens, kv_indptr_b, kv_indices_b, batch
    )
    _sync()
    assert torch.equal(kv_indptr, kv_indptr_b), "kv_indptr mismatch"
    assert torch.equal(kv_indices, kv_indices_b), "kv_indices mismatch"


def bench_metadata(
    batch: int,
    max_context: int,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict[str, float]:
    (
        req_to_token,
        req_pool_indices,
        seq_lens,
        kv_indptr,
        kv_indptr_b,
        kv_indices,
        kv_indices_b,
    ) = _make_metadata_tensors(batch, max_context, device)

    def baseline():
        build_kv_metadata_baseline(
            req_to_token, req_pool_indices, seq_lens, kv_indptr, kv_indices
        )

    def fused():
        build_kv_metadata_fused_one_launch(
            req_to_token, req_pool_indices, seq_lens, kv_indptr_b, kv_indices_b, batch
        )

    t_base = _bench_cuda_event(baseline, warmup, iters)
    t_fused = _bench_cuda_event(fused, warmup, iters)
    return {
        "baseline_us": _median_us(t_base),
        "fused_us": _median_us(t_fused),
        "speedup": _median_us(t_base) / _median_us(t_fused),
    }


def _make_decode_tensors(
    batch: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_context: int,
    max_kv_splits: int,
    device: torch.device,
):
    cache_size = batch * max_context * 2
    q = torch.randn(batch, num_q_heads, head_dim, dtype=torch.float16, device=device)
    k_new = torch.randn(batch, num_kv_heads, head_dim, dtype=torch.float16, device=device)
    v_new = torch.randn(batch, num_kv_heads, head_dim, dtype=torch.float16, device=device)
    k_buf = torch.randn(cache_size, num_kv_heads, head_dim, dtype=torch.float16, device=device)
    v_buf = torch.randn(cache_size, num_kv_heads, head_dim, dtype=torch.float16, device=device)

    seq_lens = torch.randint(max_context // 2, max_context, (batch,), dtype=torch.int32, device=device)
    kv_indptr = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    kv_indptr[1:] = torch.cumsum(seq_lens, dim=0)
    total = int(seq_lens.sum().item())
    kv_indices = torch.randint(0, cache_size, (total,), dtype=torch.int32, device=device)

    # Last index per batch = slot for new token (page_size=1 decode convention)
    offset = 0
    cache_loc = torch.empty(batch, dtype=torch.int32, device=device)
    for i in range(batch):
        sl = int(seq_lens[i].item())
        slot = torch.randint(0, cache_size, (1,), device=device, dtype=torch.int32)
        kv_indices[offset + sl - 1] = slot
        cache_loc[i] = slot
        offset += sl

    num_kv_splits = torch.full((batch,), max_kv_splits, dtype=torch.int32, device=device)
    att_out = torch.empty(batch, num_q_heads, max_kv_splits, head_dim, dtype=torch.float32, device=device)
    att_lse = torch.empty(batch, num_q_heads, max_kv_splits, dtype=torch.float32, device=device)
    att_out_f = att_out.clone()
    att_lse_f = att_lse.clone()
    sm_scale = head_dim**-0.5
    return (
        q,
        k_buf,
        v_buf,
        k_new,
        v_new,
        cache_loc,
        att_out,
        att_lse,
        att_out_f,
        att_lse_f,
        kv_indptr,
        kv_indices,
        num_kv_splits,
        sm_scale,
    )


def check_decode(
    batch: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_context: int,
    max_kv_splits: int,
    device: torch.device,
) -> None:
    t = _make_decode_tensors(
        batch, num_q_heads, num_kv_heads, head_dim, max_context, max_kv_splits, device
    )
    (
        q,
        k_buf,
        v_buf,
        k_new,
        v_new,
        cache_loc,
        att_out,
        att_lse,
        att_out_f,
        att_lse_f,
        kv_indptr,
        kv_indices,
        num_kv_splits,
        sm_scale,
    ) = t

    k_ref = k_buf.clone()
    v_ref = v_buf.clone()
    decode_stage1_baseline(
        q,
        k_ref,
        v_ref,
        k_new,
        v_new,
        cache_loc,
        att_out,
        att_lse,
        kv_indptr,
        kv_indices,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
    )
    decode_stage1_fused(
        q,
        k_buf,
        v_buf,
        k_new,
        v_new,
        cache_loc,
        att_out_f,
        att_lse_f,
        kv_indptr,
        kv_indices,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
    )
    _sync()
    torch.testing.assert_close(att_out, att_out_f, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(att_lse, att_lse_f, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k_ref[cache_loc], k_new, rtol=0, atol=0)
    torch.testing.assert_close(v_ref[cache_loc], v_new, rtol=0, atol=0)
    torch.testing.assert_close(k_buf[cache_loc], k_new, rtol=0, atol=0)
    torch.testing.assert_close(v_buf[cache_loc], v_new, rtol=0, atol=0)


def bench_decode(
    batch: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_context: int,
    max_kv_splits: int,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict[str, float]:
    t = _make_decode_tensors(
        batch, num_q_heads, num_kv_heads, head_dim, max_context, max_kv_splits, device
    )
    (
        q,
        k_buf,
        v_buf,
        k_new,
        v_new,
        cache_loc,
        att_out,
        att_lse,
        att_out_f,
        att_lse_f,
        kv_indptr,
        kv_indices,
        num_kv_splits,
        sm_scale,
    ) = t

    def baseline():
        decode_stage1_baseline(
            q,
            k_buf,
            v_buf,
            k_new,
            v_new,
            cache_loc,
            att_out,
            att_lse,
            kv_indptr,
            kv_indices,
            num_kv_splits,
            max_kv_splits,
            sm_scale,
        )

    def fused():
        decode_stage1_fused(
            q,
            k_buf,
            v_buf,
            k_new,
            v_new,
            cache_loc,
            att_out_f,
            att_lse_f,
            kv_indptr,
            kv_indices,
            num_kv_splits,
            max_kv_splits,
            sm_scale,
        )

    t_base = _bench_cuda_event(baseline, warmup, iters)
    t_fused = _bench_cuda_event(fused, warmup, iters)
    return {
        "baseline_us": _median_us(t_base),
        "fused_us": _median_us(t_fused),
        "speedup": _median_us(t_base) / _median_us(t_fused),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--num-q-heads", type=int, default=16)
    parser.add_argument("--num-kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--max-kv-splits", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA required")
        sys.exit(1)

    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"Config: head_dim={args.head_dim}, q_heads={args.num_q_heads}, kv_heads={args.num_kv_heads}")
    print()

    print("=== Correctness ===")
    for bs in [8, args.batch_sizes[0]]:
        check_metadata(bs, args.max_context, device)
        check_decode(
            bs,
            args.num_q_heads,
            args.num_kv_heads,
            args.head_dim,
            args.max_context,
            args.max_kv_splits,
            device,
        )
        print(f"  batch={bs}: metadata + decode stage1 OK")
    print()

    print("=== D1: Metadata (cumsum + kv_indices) vs fused Triton prefix+scatter ===")
    print(f"{'batch':>6} {'baseline_us':>14} {'fused_us':>12} {'speedup':>8}")
    for bs in args.batch_sizes:
        r = bench_metadata(bs, args.max_context, args.warmup, args.iters, device)
        print(
            f"{bs:>6} {r['baseline_us']:>14.1f} {r['fused_us']:>12.1f} {r['speedup']:>8.2f}x"
        )
    print()

    print("=== D2: KV store + decode stage1 vs fused ===")
    print(f"{'batch':>6} {'baseline_us':>14} {'fused_us':>12} {'speedup':>8}")
    for bs in args.batch_sizes:
        r = bench_decode(
            bs,
            args.num_q_heads,
            args.num_kv_heads,
            args.head_dim,
            args.max_context,
            args.max_kv_splits,
            args.warmup,
            args.iters,
            device,
        )
        print(
            f"{bs:>6} {r['baseline_us']:>14.1f} {r['fused_us']:>12.1f} {r['speedup']:>8.2f}x"
        )


if __name__ == "__main__":
    main()
