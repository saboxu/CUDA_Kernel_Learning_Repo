"""
DeepEP ElasticBuffer 完整使用示例
==================================
演示 dispatch / combine 的完整 MoE 推理流程 + 性能基准测试

运行方式：
    EP_REUSE_NCCL_COMM=0 torchrun --nproc_per_node=8 deepep_example.py
"""

import argparse
import os

import torch
import torch.distributed as dist
import deep_ep


# ============================================================
# 1. 辅助函数
# ============================================================

def per_token_cast_to_fp8(x: torch.Tensor):
    """将 BF16 tensor 转为 FP8 + scale factors"""
    assert x.dim() == 2 and x.size(1) % 128 == 0
    m, n = x.shape
    x_view = x.view(m, -1, 128)
    x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
    return (
        (x_view * (448.0 / x_amax.unsqueeze(2))).to(torch.float8_e4m3fn).view(m, n),
        (x_amax / 448.0).view(m, -1),
    )


def per_token_cast_back(x_fp8: torch.Tensor, x_scales: torch.Tensor):
    """将 FP8 + scale factors 转回 BF16"""
    x_fp32 = x_fp8.to(torch.float32).view(x_fp8.size(0), -1, 128)
    x_scales = x_scales.view(x_fp8.size(0), -1, 1)
    return (x_fp32 * x_scales).view(x_fp8.shape).to(torch.bfloat16)


def bench(fn, num_warmups=20, num_tests=50):
    """用 CUDA event 做简单 benchmark"""
    torch.cuda.synchronize()
    for _ in range(num_warmups):
        fn()
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    for _ in range(num_tests):
        fn()
    end_event.record()
    torch.cuda.synchronize()
    return start_event.elapsed_time(end_event) / num_tests / 1000  # seconds


# ============================================================
# 2. 主测试函数
# ============================================================

@torch.inference_mode()
def run_example(args):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)

    num_tokens = args.num_tokens
    hidden = args.hidden
    num_experts = args.num_experts
    num_topk = args.num_topk
    num_local_experts = num_experts // world_size

    # ---------- 创建 ElasticBuffer ----------
    if rank == 0:
        print(f"\n{'='*60}")
        print(f"DeepEP ElasticBuffer 示例")
        print(f"{'='*60}")
        print(f"配置:")
        print(f"  Ranks:          {world_size}")
        print(f"  Tokens/rank:    {num_tokens}")
        print(f"  Hidden:         {hidden}")
        print(f"  Experts:        {num_topk}/{num_experts}")
        print(f"  Local experts:  {num_local_experts}")
        print(f"  FP8 dispatch:   {args.fp8}")
        print(f"  Hybrid mode:    {args.hybrid}")
        print(f"  Async overlap:  {args.async_overlap}")
        print(f"{'='*60}\n")

    buffer = deep_ep.ElasticBuffer(
        group=dist.group.WORLD,
        num_max_tokens_per_rank=num_tokens,
        hidden=hidden,
        num_topk=num_topk,
        use_fp8_dispatch=args.fp8,
        allow_hybrid_mode=bool(args.hybrid),
        allow_multiple_reduction=True,
        prefer_overlap_with_compute=bool(args.async_overlap),
        explicitly_destroy=True,
    )

    # ---------- 生成随机数据 ----------
    torch.manual_seed(42 + rank)
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device="cuda")
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1)
    topk_idx = topk_idx.to(deep_ep.topk_idx_t)
    topk_weights = topk_weights.contiguous()

    if args.fp8:
        x_fp8 = per_token_cast_to_fp8(x)
    else:
        x_fp8 = None

    # ---------- 3. Dispatch ----------
    if rank == 0:
        print(">>> Dispatch ...")

    dispatch_x = x_fp8 if args.fp8 else x
    recv_x, recv_topk_idx, recv_topk_weights, handle, event = buffer.dispatch(
        x=dispatch_x,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_experts=num_experts,
        num_max_tokens_per_rank=num_tokens,
        do_cpu_sync=True,
    )

    # 打印 dispatch 结果
    num_recv_tokens = handle.num_recv_tokens
    if rank == 0:
        if args.fp8:
            recv_x_bf16 = per_token_cast_back(recv_x[0], recv_x[1])
        else:
            recv_x_bf16 = recv_x
        print(f"  recv_x shape:      {recv_x_bf16.shape}")
        print(f"  recv_topk_idx:     {recv_topk_idx.shape if recv_topk_idx is not None else 'None'}")
        print(f"  num_recv_tokens:   {num_recv_tokens}")
        print(f"  num_local_experts: {num_local_experts}")
        print(f"  per-expert counts: {handle.num_recv_tokens_per_expert_list}")

    # ---------- 4. 模拟 Expert 前向计算 ----------
    if rank == 0:
        print(">>> Expert forward (dummy: x -> x + 1) ...")

    if args.fp8:
        recv_x_bf16 = per_token_cast_back(recv_x[0], recv_x[1])
    else:
        recv_x_bf16 = recv_x

    local_output = recv_x_bf16 + 1.0

    # ---------- 5. Combine ----------
    if rank == 0:
        print(">>> Combine ...")

    combined_x, combined_topk_weights, combine_event = buffer.combine(
        x=local_output,
        handle=handle,
        topk_weights=recv_topk_weights,
    )

    if rank == 0:
        print(f"  combined_x shape: {combined_x.shape}")
        print(f"  combined_topk_weights: {combined_topk_weights.shape if combined_topk_weights is not None else 'None'}")

    # ---------- 6. 正确性验证 ----------
    if rank == 0:
        print(">>> 正确性验证 ...")

    # 用同一个 handle 做 cached dispatch
    recv_x2, _, _, handle2, event2 = buffer.dispatch(
        x=dispatch_x,
        handle=handle,
        num_experts=num_experts,
        num_sms=0,
    )

    if args.fp8:
        recv_x2_bf16 = per_token_cast_back(recv_x2[0], recv_x2[1])
    else:
        recv_x2_bf16 = recv_x2

    diff = (recv_x_bf16 - recv_x2_bf16).abs().max().item()
    if rank == 0:
        print(f"  cached dispatch vs first dispatch max diff: {diff:.2e}")
        print(f"  {'✓ PASS' if diff < 1e-5 else '✗ FAIL'}")

    # ---------- 7. 性能基准测试 ----------
    if rank == 0:
        print("\n>>> 性能基准测试 ...")

    # Dispatch 性能
    def test_dispatch():
        r, _, _, h, e = buffer.dispatch(
            x=dispatch_x,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_tokens,
            do_cpu_sync=True,
        )

    t_dispatch = bench(test_dispatch, num_warmups=10, num_tests=30)

    # Cached dispatch 性能
    def test_cached_dispatch():
        r, _, _, h, e = buffer.dispatch(x=dispatch_x, handle=handle, num_experts=num_experts)

    t_cached = bench(test_cached_dispatch, num_warmups=10, num_tests=30)

    # Combine 性能
    def test_combine():
        c, cw, e = buffer.combine(x=local_output, handle=handle, topk_weights=recv_topk_weights)

    t_combine = bench(test_combine, num_warmups=10, num_tests=30)

    # 端到端性能 (dispatch + expert + combine)
    def test_end2end():
        r, _, _, h, e = buffer.dispatch(
            x=dispatch_x,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_tokens,
            do_cpu_sync=True,
        )
        if args.fp8:
            lo = per_token_cast_back(r[0], r[1]) + 1.0
        else:
            lo = r + 1.0
        c, cw, ce = buffer.combine(x=lo, handle=h, topk_weights=recv_topk_weights)

    t_end2end = bench(test_end2end, num_warmups=10, num_tests=30)

    # ---------- 8. 打印结果 ----------
    if rank == 0:
        dispatch_gbs = (num_tokens * hidden * 2 * num_topk) / t_dispatch / 1e9
        combine_gbs = (num_tokens * hidden * 2 * num_topk) / t_combine / 1e9
        print(f"\n{'='*60}")
        print(f"性能结果 (rank {rank})")
        print(f"{'='*60}")
        print(f"  Dispatch:         {t_dispatch*1e6:8.1f} us  ({dispatch_gbs:.1f} GB/s)")
        print(f"  Cached Dispatch:  {t_cached*1e6:8.1f} us")
        print(f"  Combine:          {t_combine*1e6:8.1f} us  ({combine_gbs:.1f} GB/s)")
        print(f"  End-to-end:       {t_end2end*1e6:8.1f} us")
        print(f"{'='*60}\n")

    # ---------- 9. 收集所有 rank 的结果 ----------
    all_t_dispatch = [torch.zeros(1, device="cuda") for _ in range(world_size)]
    t_dispatch_t = torch.tensor([t_dispatch], device="cuda")
    dist.all_gather(all_t_dispatch, t_dispatch_t)

    all_t_combine = [torch.zeros(1, device="cuda") for _ in range(world_size)]
    t_combine_t = torch.tensor([t_combine], device="cuda")
    dist.all_gather(all_t_combine, t_combine_t)

    if rank == 0:
        td = [t.item() * 1e6 for t in all_t_dispatch]
        tc = [t.item() * 1e6 for t in all_t_combine]
        print(f"所有 rank dispatch 时间 (us): min={min(td):.1f} max={max(td):.1f} avg={sum(td)/len(td):.1f}")
        print(f"所有 rank combine 时间 (us):  min={min(tc):.1f} max={max(tc):.1f} avg={sum(tc)/len(tc):.1f}")

    # ---------- 10. 清理 ----------
    buffer.destroy()
    dist.destroy_process_group()


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepEP ElasticBuffer 示例")
    parser.add_argument("--num-tokens", type=int, default=4096, help="每个 rank 的 token 数")
    parser.add_argument("--hidden", type=int, default=7168, help="隐藏层维度")
    parser.add_argument("--num-experts", type=int, default=64, help="总 expert 数")
    parser.add_argument("--num-topk", type=int, default=8, help="每个 token 选的 expert 数")
    parser.add_argument("--fp8", action="store_true", help="启用 FP8 dispatch")
    parser.add_argument("--hybrid", type=int, default=0, help="启用 hybrid mode")
    parser.add_argument("--async-overlap", type=int, default=0, help="启用 async overlap")
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    run_example(args)
