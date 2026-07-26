"""Decode attention stage1: baseline vs fused KV store + stage1."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MIN_BLOCK_KV = 32


@triton.jit
def _fwd_kernel_stage1(
    Q,
    K_Buffer,
    V_Buffer,
    sm_scale_withk,
    kv_indptr,
    kv_indices,
    Att_Out,
    Att_Lse,
    num_kv_splits,
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    kv_group_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_BLOCK_KV: tl.constexpr,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    split_kv_id = tl.program_id(2)

    cur_kv_head = cur_head // kv_group_num
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lk
    mask_dv = offs_dv < Lv

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)
    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start_idx
    kv_splits = tl.load(num_kv_splits + cur_batch)

    off_q = cur_batch * stride_qbs + cur_head * stride_qh + offs_d
    kv_len_per_split = (
        tl.cdiv(tl.cdiv(cur_batch_seq_len, kv_splits), MIN_BLOCK_KV) * MIN_BLOCK_KV
    )
    split_kv_start = kv_len_per_split * split_kv_id
    split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

    e_max = -float("inf")
    e_sum = 0.0
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    if split_kv_end > split_kv_start:
        q = tl.load(Q + off_q, mask=mask_d, other=0.0)
        for start_n in range(split_kv_start, split_kv_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            kv_loc = tl.load(
                kv_indices + cur_batch_kv_start_idx + offs_n,
                mask=offs_n < split_kv_end,
                other=0,
            )
            offs_buf_k = (
                kv_loc[:, None] * stride_buf_kbs
                + cur_kv_head * stride_buf_kh
                + offs_d[None, :]
            )
            k = tl.load(
                K_Buffer + offs_buf_k,
                mask=(offs_n[:, None] < split_kv_end) & (mask_d[None, :]),
                other=0.0,
            )
            qk = tl.sum(q[None, :] * k, 1)
            qk *= sm_scale_withk
            qk = tl.where(offs_n < split_kv_end, qk, float("-inf"))

            offs_buf_v = (
                kv_loc[:, None] * stride_buf_vbs
                + cur_kv_head * stride_buf_vh
                + offs_dv[None, :]
            )
            v = tl.load(
                V_Buffer + offs_buf_v,
                mask=(offs_n[:, None] < split_kv_end) & (mask_dv[None, :]),
                other=0.0,
            )

            n_e_max = tl.maximum(tl.max(qk, 0), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max)
            acc *= re_scale
            acc += tl.sum(p[:, None] * v, 0)
            e_sum = e_sum * re_scale + tl.sum(p, 0)
            e_max = n_e_max

        offs_mid_o = (
            cur_batch * stride_mid_ob
            + cur_head * stride_mid_oh
            + split_kv_id * stride_mid_os
            + offs_dv
        )
        tl.store(Att_Out + offs_mid_o, acc / e_sum, mask=mask_dv)
        offs_mid_o_1 = (
            cur_batch * stride_mid_ob + cur_head * stride_mid_oh + split_kv_id * stride_mid_os
        ) // Lv
        tl.store(Att_Lse + offs_mid_o_1, e_max + tl.log(e_sum))


@triton.jit
def _fwd_kernel_stage1_fused_store(
    Q,
    K_Buffer,
    V_Buffer,
    K_New,
    V_New,
    Cache_Loc,
    sm_scale_withk,
    kv_indptr,
    kv_indices,
    Att_Out,
    Att_Lse,
    num_kv_splits,
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_kn_bs,
    stride_kn_h,
    stride_vn_bs,
    stride_vn_h,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    kv_group_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_BLOCK_KV: tl.constexpr,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
):
    """Fuse indexed KV store for the new decode token with stage1 attention."""
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    split_kv_id = tl.program_id(2)

    cur_kv_head = cur_head // kv_group_num
    cache_slot = tl.load(Cache_Loc + cur_batch)

    # Store new K/V once per (batch, kv_head) — only head 0 of each kv_group writes
    if cur_head % kv_group_num == 0 and split_kv_id == 0:
        offs_d_store = tl.arange(0, BLOCK_DMODEL)
        mask_d_store = offs_d_store < Lk
        offs_dv_store = tl.arange(0, BLOCK_DV)
        mask_dv_store = offs_dv_store < Lv

        k_new_off = cur_batch * stride_kn_bs + cur_kv_head * stride_kn_h + offs_d_store
        v_new_off = cur_batch * stride_vn_bs + cur_kv_head * stride_vn_h + offs_dv_store
        k_new = tl.load(K_New + k_new_off, mask=mask_d_store)
        v_new = tl.load(V_New + v_new_off, mask=mask_dv_store)

        k_buf_off = cache_slot * stride_buf_kbs + cur_kv_head * stride_buf_kh + offs_d_store
        v_buf_off = cache_slot * stride_buf_vbs + cur_kv_head * stride_buf_vh + offs_dv_store
        tl.store(K_Buffer + k_buf_off, k_new, mask=mask_d_store)
        tl.store(V_Buffer + v_buf_off, v_new, mask=mask_dv_store)

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lk
    mask_dv = offs_dv < Lv

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)
    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start_idx
    kv_splits = tl.load(num_kv_splits + cur_batch)
    last_pos = cur_batch_seq_len - 1

    off_q = cur_batch * stride_qbs + cur_head * stride_qh + offs_d
    kv_len_per_split = (
        tl.cdiv(tl.cdiv(cur_batch_seq_len, kv_splits), MIN_BLOCK_KV) * MIN_BLOCK_KV
    )
    split_kv_start = kv_len_per_split * split_kv_id
    split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

    e_max = -float("inf")
    e_sum = 0.0
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    if split_kv_end > split_kv_start:
        q = tl.load(Q + off_q, mask=mask_d, other=0.0)
        k_new_vec = tl.load(
            K_New + cur_batch * stride_kn_bs + cur_kv_head * stride_kn_h + offs_d,
            mask=mask_d,
            other=0.0,
        )
        v_new_vec = tl.load(
            V_New + cur_batch * stride_vn_bs + cur_kv_head * stride_vn_h + offs_dv,
            mask=mask_dv,
            other=0.0,
        )

        for start_n in range(split_kv_start, split_kv_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            kv_loc = tl.load(
                kv_indices + cur_batch_kv_start_idx + offs_n,
                mask=offs_n < split_kv_end,
                other=0,
            )
            is_last = offs_n == last_pos

            offs_buf_k = (
                kv_loc[:, None] * stride_buf_kbs
                + cur_kv_head * stride_buf_kh
                + offs_d[None, :]
            )
            k = tl.load(
                K_Buffer + offs_buf_k,
                mask=(offs_n[:, None] < split_kv_end) & (mask_d[None, :]) & (~is_last[:, None]),
                other=0.0,
            )
            k = tl.where(is_last[:, None] & mask_d[None, :], k_new_vec[None, :], k)

            qk = tl.sum(q[None, :] * k, 1)
            qk *= sm_scale_withk
            qk = tl.where(offs_n < split_kv_end, qk, float("-inf"))

            offs_buf_v = (
                kv_loc[:, None] * stride_buf_vbs
                + cur_kv_head * stride_buf_vh
                + offs_dv[None, :]
            )
            v = tl.load(
                V_Buffer + offs_buf_v,
                mask=(offs_n[:, None] < split_kv_end) & (mask_dv[None, :]) & (~is_last[:, None]),
                other=0.0,
            )
            v = tl.where(is_last[:, None] & mask_dv[None, :], v_new_vec[None, :], v)

            n_e_max = tl.maximum(tl.max(qk, 0), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max)
            acc *= re_scale
            acc += tl.sum(p[:, None] * v, 0)
            e_sum = e_sum * re_scale + tl.sum(p, 0)
            e_max = n_e_max

        offs_mid_o = (
            cur_batch * stride_mid_ob
            + cur_head * stride_mid_oh
            + split_kv_id * stride_mid_os
            + offs_dv
        )
        tl.store(Att_Out + offs_mid_o, acc / e_sum, mask=mask_dv)
        offs_mid_o_1 = (
            cur_batch * stride_mid_ob + cur_head * stride_mid_oh + split_kv_id * stride_mid_os
        ) // Lv
        tl.store(Att_Lse + offs_mid_o_1, e_max + tl.log(e_sum))


def _launch_stage1(
    q,
    k_buffer,
    v_buffer,
    att_out,
    att_lse,
    kv_indptr,
    kv_indices,
    num_kv_splits,
    max_kv_splits,
    sm_scale,
    fused_store=False,
    k_new=None,
    v_new=None,
    cache_loc=None,
):
    Lk = k_buffer.shape[-1]
    Lv = v_buffer.shape[-1]
    batch, head_num = q.shape[0], q.shape[1]
    kv_group_num = q.shape[1] // k_buffer.shape[1]
    BLOCK_DMODEL = triton.next_power_of_2(Lk)
    BLOCK_DV = triton.next_power_of_2(Lv)
    grid = (batch, head_num, max_kv_splits)

    kwargs = dict(
        sm_scale_withk=sm_scale,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
        Att_Out=att_out,
        Att_Lse=att_lse,
        num_kv_splits=num_kv_splits,
        stride_qbs=q.stride(0),
        stride_qh=q.stride(1),
        stride_buf_kbs=k_buffer.stride(0),
        stride_buf_kh=k_buffer.stride(1),
        stride_buf_vbs=v_buffer.stride(0),
        stride_buf_vh=v_buffer.stride(1),
        stride_mid_ob=att_out.stride(0),
        stride_mid_oh=att_out.stride(1),
        stride_mid_os=att_out.stride(2),
        kv_group_num=kv_group_num,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DV=BLOCK_DV,
        BLOCK_N=64,
        MIN_BLOCK_KV=_MIN_BLOCK_KV,
        Lk=Lk,
        Lv=Lv,
        num_warps=4 if kv_group_num == 1 else 2,
        num_stages=2,
    )

    if fused_store:
        assert k_new is not None and v_new is not None and cache_loc is not None
        _fwd_kernel_stage1_fused_store[grid](
            q,
            k_buffer,
            v_buffer,
            k_new,
            v_new,
            cache_loc,
            **kwargs,
            stride_kn_bs=k_new.stride(0),
            stride_kn_h=k_new.stride(1),
            stride_vn_bs=v_new.stride(0),
            stride_vn_h=v_new.stride(1),
        )
    else:
        _fwd_kernel_stage1[grid](q, k_buffer, v_buffer, **kwargs)


def store_kv_baseline(
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    cache_loc: torch.Tensor,
) -> None:
    k_buffer[cache_loc] = k_new
    v_buffer[cache_loc] = v_new


def decode_stage1_baseline(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    cache_loc: torch.Tensor,
    att_out: torch.Tensor,
    att_lse: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    num_kv_splits: torch.Tensor,
    max_kv_splits: int,
    sm_scale: float,
) -> None:
    store_kv_baseline(k_buffer, v_buffer, k_new, v_new, cache_loc)
    _launch_stage1(
        q,
        k_buffer,
        v_buffer,
        att_out,
        att_lse,
        kv_indptr,
        kv_indices,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        fused_store=False,
    )


def decode_stage1_fused(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    cache_loc: torch.Tensor,
    att_out: torch.Tensor,
    att_lse: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    num_kv_splits: torch.Tensor,
    max_kv_splits: int,
    sm_scale: float,
) -> None:
    _launch_stage1(
        q,
        k_buffer,
        v_buffer,
        att_out,
        att_lse,
        kv_indptr,
        kv_indices,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        fused_store=True,
        k_new=k_new,
        v_new=v_new,
        cache_loc=cache_loc,
    )
