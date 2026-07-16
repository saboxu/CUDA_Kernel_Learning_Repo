"""Grouped GEMM wrappers (DeepGEMM masked = post-epilogue recv_x layout)."""

from __future__ import annotations

import torch


def grouped_gemm_masked_bf16(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
) -> None:
    """DeepGEMM m-grouped masked NT GEMM: gate_up or down projection."""
    import deep_gemm

    deep_gemm.m_grouped_bf16_gemm_nt_masked(a, b, d, masked_m, expected_m)


def grouped_gemm_single_expert_bf16(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    m: int,
) -> None:
    """Single-expert GEMM: a[m, k] @ b[n, k].T → d[m, n]."""
    if m == 0:
        return
    torch.matmul(a[:m], b.T, out=d[:m])
