"""Fake async dispatch copy — mimics comm (DMA) vs compute (GEMM) resource split."""

from __future__ import annotations

from dataclasses import dataclass

from contextlib import nullcontext

import torch

from scatter_epilogue import scatter_expand_triton


@dataclass
class FakeRdmaWorkload:
    """Pre-built recv_x payload ready to 'arrive' via async copy (not Triton scatter)."""

    expert_count: torch.Tensor
    num_bytes: int
    # Exactly one of these is set:
    pinned_recv_x: torch.Tensor | None = None
    staging_recv_x: torch.Tensor | None = None


def build_fake_rdma_workload(
    expanded_hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    slot_ids: torch.Tensor,
    recv_x: torch.Tensor,
    expert_count: torch.Tensor,
    *,
    mode: str = "d2d",
) -> FakeRdmaWorkload:
    """Fill recv_x once via epilogue scatter, then snapshot for repeated async copies."""
    recv_x.zero_()
    scatter_expand_triton(expanded_hidden, expert_ids, recv_x, expert_count, slot_ids)

    if mode == "h2d":
        pinned = recv_x.detach().to("cpu").pin_memory()
        pinned_cnt = expert_count.detach().to("cpu").pin_memory()
        return FakeRdmaWorkload(
            expert_count=pinned_cnt,
            num_bytes=pinned.nbytes + pinned_cnt.nbytes,
            pinned_recv_x=pinned,
            staging_recv_x=None,
        )

    if mode == "d2d":
        staging = recv_x.clone()
        cnt = expert_count.clone()
        return FakeRdmaWorkload(
            expert_count=cnt,
            num_bytes=staging.nbytes + cnt.nbytes,
            pinned_recv_x=None,
            staging_recv_x=staging,
        )

    raise ValueError(f"mode must be 'd2d' or 'h2d', got {mode!r}")


def fake_rdma_copy(
    recv_x: torch.Tensor,
    expert_count: torch.Tensor,
    workload: FakeRdmaWorkload,
    stream: torch.cuda.Stream | None = None,
    *,
    copy_repeat: int = 1,
) -> None:
    """Async copy payload into recv_x (copy engine), overlapping with GEMM on another stream."""
    ctx = torch.cuda.stream(stream) if stream is not None else nullcontext()
    with ctx:
        recv_x.zero_()
        for _ in range(copy_repeat):
            if workload.staging_recv_x is not None:
                recv_x.copy_(workload.staging_recv_x, non_blocking=True)
            else:
                assert workload.pinned_recv_x is not None
                recv_x.copy_(workload.pinned_recv_x, non_blocking=True)
        expert_count.copy_(workload.expert_count, non_blocking=True)
