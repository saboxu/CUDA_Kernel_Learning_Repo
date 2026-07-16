"""KV metadata: baseline (cumsum + indices) vs fused Triton prefix + scatter."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def create_kv_indices_triton(
    req_to_token_ptr,
    req_pool_indices_ptr,
    page_kernel_lens_ptr,
    kv_indptr,
    kv_start_idx,
    kv_indices_ptr,
    req_to_token_ptr_stride: tl.constexpr,
):
    BLOCK_SIZE: tl.constexpr = 512
    pid = tl.program_id(axis=0)

    req_pool_index = tl.load(req_pool_indices_ptr + pid)
    kv_indices_offset = tl.load(kv_indptr + pid)

    kv_start = 0
    kv_end = 0
    if kv_start_idx:
        kv_start = tl.load(kv_start_idx + pid).to(tl.int32)
        kv_end = kv_start
    kv_end += tl.load(page_kernel_lens_ptr + pid).to(tl.int32)

    num_loop = tl.cdiv(kv_end - kv_start, BLOCK_SIZE)
    for i in range(num_loop):
        offset = tl.arange(0, BLOCK_SIZE).to(tl.int64) + i * BLOCK_SIZE
        mask = offset < kv_end - kv_start
        data = tl.load(
            req_to_token_ptr
            + req_pool_index * req_to_token_ptr_stride
            + kv_start
            + offset,
            mask=mask,
        )
        tl.store(kv_indices_ptr + kv_indices_offset + offset, data, mask=mask)


@triton.jit
def _kv_indptr_prefix_kernel(
    seq_lens_ptr,
    kv_indptr_ptr,
    batch_size: tl.constexpr,
):
    running = 0
    for i in range(batch_size):
        tl.store(kv_indptr_ptr + i, running)
        running += tl.load(seq_lens_ptr + i).to(tl.int32)
    tl.store(kv_indptr_ptr + batch_size, running)


@triton.jit
def _kv_indices_scatter_kernel(
    req_to_token_ptr,
    req_pool_indices_ptr,
    seq_lens_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    req_to_token_ptr_stride: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    seq_len = tl.load(seq_lens_ptr + row).to(tl.int32)
    if seq_len == 0:
        return

    req_pool_index = tl.load(req_pool_indices_ptr + row)
    kv_offset = tl.load(kv_indptr_ptr + row)

    num_loop = tl.cdiv(seq_len, BLOCK)
    for i in range(num_loop):
        offset = tl.arange(0, BLOCK).to(tl.int64) + i * BLOCK
        mask = offset < seq_len
        data = tl.load(
            req_to_token_ptr
            + req_pool_index * req_to_token_ptr_stride
            + offset,
            mask=mask,
        )
        tl.store(kv_indices_ptr + kv_offset + offset, data, mask=mask)


def build_kv_metadata_baseline(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_start_idx: torch.Tensor | None = None,
) -> None:
    bs = seq_lens.shape[0]
    kv_indptr[0] = 0
    kv_indptr[1 : bs + 1] = torch.cumsum(seq_lens, dim=0)
    create_kv_indices_triton[(bs,)](
        req_to_token,
        req_pool_indices,
        seq_lens,
        kv_indptr,
        kv_start_idx,
        kv_indices,
        req_to_token.shape[1],
    )


def build_kv_metadata_fused_one_launch(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    batch_size: int,
    block: int = 512,
) -> None:
    """Fused path: Triton prefix + scatter (replaces torch.cumsum + scatter)."""
    _kv_indptr_prefix_kernel[(1,)](seq_lens, kv_indptr, batch_size=batch_size)
    _kv_indices_scatter_kernel[(batch_size,)](
        req_to_token,
        req_pool_indices,
        seq_lens,
        kv_indptr,
        kv_indices,
        req_to_token.shape[1],
        BLOCK=block,
    )
