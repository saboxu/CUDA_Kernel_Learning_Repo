"""Simulate DeepEP dispatch_copy_epilogue expand scatter into recv_x layout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_with_slots_kernel(
    flat_hidden_ptr,
    expert_ids_ptr,
    slot_ids_ptr,
    recv_x_ptr,
    stride_flat_row,
    stride_exp,
    stride_m,
    hidden_dim: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    expert = tl.load(expert_ids_ptr + pid).to(tl.int32)
    slot = tl.load(slot_ids_ptr + pid).to(tl.int32)

    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_dim
    src = flat_hidden_ptr + pid * stride_flat_row + cols
    dst = recv_x_ptr + expert * stride_exp + slot * stride_m + cols
    tl.store(dst, tl.load(src, mask=mask, other=0.0), mask=mask)


def compute_expand_slots(expert_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Deterministic exclusive slot per row (matches sequential epilogue scan)."""
    slots = torch.empty_like(expert_ids)
    counts = torch.zeros(num_experts, dtype=torch.int32, device=expert_ids.device)
    for i in range(expert_ids.shape[0]):
        e = int(expert_ids[i].item())
        slots[i] = counts[e]
        counts[e] += 1
    return slots


def compute_expand_slots_gpu(expert_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """GPU prefix per expert via sort-stable grouping (fast, deterministic)."""
    # Stable order: row index order within each expert
    n = expert_ids.shape[0]
    order = torch.arange(n, device=expert_ids.device, dtype=torch.int64)
    # sort by (expert, original_index) — equivalent to flat scan slot assignment
    sort_key = expert_ids.to(torch.int64) * (n + 1) + order
    perm = torch.argsort(sort_key)
    sorted_experts = expert_ids[perm]
    slots = torch.empty(n, dtype=torch.int32, device=expert_ids.device)
    if n == 0:
        return slots
    # consecutive same expert → rank within group
    group_change = torch.cat(
        [
            torch.ones(1, dtype=torch.bool, device=expert_ids.device),
            sorted_experts[1:] != sorted_experts[:-1],
        ]
    )
    group_id = group_change.cumsum(dim=0) - 1
    ranks = torch.zeros(n, dtype=torch.int32, device=expert_ids.device)
    # rank within group: for moderate n use scatter approach
    counts = torch.zeros(num_experts, dtype=torch.int32, device=expert_ids.device)
    sorted_slots = torch.empty(n, dtype=torch.int32, device=expert_ids.device)
    for i in range(n):
        e = int(sorted_experts[i].item())
        sorted_slots[i] = counts[e]
        counts[e] += 1
    slots[perm] = sorted_slots
    return slots


def scatter_expand_triton(
    flat_hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    recv_x: torch.Tensor,
    expert_count: torch.Tensor,
    slot_ids: torch.Tensor | None = None,
    *,
    update_expert_count: bool = True,
) -> None:
    num_experts = recv_x.shape[0]
    if slot_ids is None:
        slot_ids = compute_expand_slots_gpu(expert_ids, num_experts)
    if update_expert_count:
        expert_count.copy_(
            torch.bincount(expert_ids.to(torch.int64), minlength=num_experts).to(torch.int32)
        )
    num_rows = flat_hidden.shape[0]
    BLOCK = triton.next_power_of_2(flat_hidden.shape[1])
    _scatter_with_slots_kernel[(num_rows,)](
        flat_hidden,
        expert_ids,
        slot_ids,
        recv_x,
        flat_hidden.stride(0),
        recv_x.stride(0),
        recv_x.stride(1),
        hidden_dim=flat_hidden.shape[1],
        BLOCK=BLOCK,
    )


def scatter_expand_torch(
    flat_hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    recv_x: torch.Tensor,
    expert_count: torch.Tensor,
    slot_ids: torch.Tensor | None = None,
) -> None:
    recv_x.zero_()
    expert_count.zero_()
    if slot_ids is None:
        slot_ids = compute_expand_slots(expert_ids, recv_x.shape[0])
    for i in range(flat_hidden.shape[0]):
        e = int(expert_ids[i].item())
        slot = int(slot_ids[i].item())
        recv_x[e, slot] = flat_hidden[i]
        expert_count[e] = max(expert_count[e].item(), slot + 1)


def scatter_expert_rows(
    flat_hidden: torch.Tensor,
    slot_ids: torch.Tensor,
    recv_x: torch.Tensor,
    expert_id: int,
    expert_count: torch.Tensor,
) -> None:
    """Scatter rows that all belong to expert_id (pipeline wave)."""
    m = flat_hidden.shape[0]
    if m == 0:
        return
    expert_ids = torch.full((m,), expert_id, dtype=torch.int32, device=flat_hidden.device)
    BLOCK = triton.next_power_of_2(flat_hidden.shape[1])
    _scatter_with_slots_kernel[(m,)](
        flat_hidden,
        expert_ids,
        slot_ids,
        recv_x,
        flat_hidden.stride(0),
        recv_x.stride(0),
        recv_x.stride(1),
        hidden_dim=flat_hidden.shape[1],
        BLOCK=BLOCK,
    )
    expert_count[expert_id] = m


def build_expand_workload(
    num_flat: int,
    num_experts: int,
    hidden: int,
    topk: int,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build expanded rows + deterministic slot_ids."""
    topk_idx = torch.randint(
        0, num_experts, (num_flat, topk), device=device, generator=generator
    )
    flat_hidden = torch.randn(num_flat, hidden, dtype=torch.bfloat16, device=device, generator=generator)

    rows_h: list[torch.Tensor] = []
    rows_e: list[int] = []
    for t in range(num_flat):
        seen: set[int] = set()
        for k in range(topk):
            e = int(topk_idx[t, k].item())
            if e in seen:
                continue
            seen.add(e)
            rows_h.append(flat_hidden[t])
            rows_e.append(e)

    expanded_hidden = torch.stack(rows_h, dim=0)
    expert_ids = torch.tensor(rows_e, dtype=torch.int32, device=device)
    row_indices = torch.arange(expanded_hidden.shape[0], device=device, dtype=torch.int32)
    slot_ids = compute_expand_slots_gpu(expert_ids, num_experts)
    return expanded_hidden, expert_ids, row_indices, slot_ids
