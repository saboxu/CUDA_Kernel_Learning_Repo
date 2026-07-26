"""Baseline vs pipelined epilogue scatter + grouped GEMM (gate_up stage)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from fake_rdma_scatter import FakeRdmaWorkload, fake_rdma_copy
from grouped_gemm import grouped_gemm_masked_bf16
from scatter_epilogue import scatter_expand_triton


@dataclass
class MoEFFNShapes:
    num_experts: int
    max_m: int
    hidden: int
    intermediate: int


def _prepare_weights(shapes: MoEFFNShapes, device: torch.device) -> torch.Tensor:
    return torch.randn(
        shapes.num_experts,
        shapes.intermediate * 2,
        shapes.hidden,
        dtype=torch.bfloat16,
        device=device,
    )


def _expert_expected_counts(expert_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    return torch.bincount(expert_ids.to(torch.int64), minlength=num_experts).to(torch.int32)


def run_baseline(
    expanded_hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    slot_ids: torch.Tensor,
    shapes: MoEFFNShapes,
    w13: torch.Tensor,
    recv_x: torch.Tensor,
    expert_count: torch.Tensor,
    gate_up_out: torch.Tensor,
    *,
    scatter_repeat: int = 1,
) -> None:
    recv_x.zero_()
    for _ in range(scatter_repeat):
        scatter_expand_triton(expanded_hidden, expert_ids, recv_x, expert_count, slot_ids)
    masked_m = expert_count.clone()
    grouped_gemm_masked_bf16(recv_x, w13, gate_up_out, masked_m, shapes.max_m)


def _build_chunk_gemm_waves(
    expert_ids: torch.Tensor,
    num_experts: int,
    chunk_rows: int,
) -> list[tuple[int, list[int]]]:
    """Map chunk index -> experts that become complete after that chunk (CPU, no GPU sync)."""
    n = int(expert_ids.shape[0])
    expected = torch.bincount(expert_ids.to("cpu", dtype=torch.int64), minlength=num_experts)
    received = torch.zeros(num_experts, dtype=torch.int32)
    gemm_done = torch.zeros(num_experts, dtype=torch.bool)
    waves: list[tuple[int, list[int]]] = []

    num_chunks = (n + chunk_rows - 1) // chunk_rows
    for c in range(num_chunks):
        start = c * chunk_rows
        end = min(start + chunk_rows, n)
        if end > start:
            chunk_counts = torch.bincount(
                expert_ids[start:end].to("cpu", dtype=torch.int64), minlength=num_experts
            )
            received += chunk_counts.to(torch.int32)
        ready = (received >= expected.to(torch.int32)) & (~gemm_done) & (expected > 0)
        ready_experts = ready.nonzero(as_tuple=True)[0].tolist()
        if ready_experts:
            gemm_done[ready] = True
            waves.append((c, ready_experts))
    return waves


def run_pipeline_streaming(
    expanded_hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    slot_ids: torch.Tensor,
    shapes: MoEFFNShapes,
    w13: torch.Tensor,
    recv_x: torch.Tensor,
    expert_count: torch.Tensor,
    gate_up_out: torch.Tensor,
    scatter_stream: torch.cuda.Stream,
    gemm_stream: torch.cuda.Stream,
    chunk_rows: int = 64,
    *,
    gemm_waves: list[tuple[int, list[int]]] | None = None,
) -> None:
    """Stream flat epilogue in chunks; launch masked grouped GEMM when experts complete."""
    recv_x.zero_()
    expert_count.zero_()
    gate_up_out.zero_()
    expected = _expert_expected_counts(expert_ids, shapes.num_experts)
    if gemm_waves is None:
        gemm_waves = _build_chunk_gemm_waves(expert_ids, shapes.num_experts, chunk_rows)

    n = expanded_hidden.shape[0]
    num_chunks = (n + chunk_rows - 1) // chunk_rows
    wave_by_chunk = {c: experts for c, experts in gemm_waves}

    for c in range(num_chunks):
        start = c * chunk_rows
        end = min(start + chunk_rows, n)
        with torch.cuda.stream(scatter_stream):
            if end > start:
                scatter_expand_triton(
                    expanded_hidden[start:end],
                    expert_ids[start:end],
                    recv_x,
                    expert_count,
                    slot_ids[start:end],
                    update_expert_count=False,
                )
            if c in wave_by_chunk:
                ready_experts = wave_by_chunk[c]
                masked_m = torch.zeros(shapes.num_experts, dtype=torch.int32, device=expert_ids.device)
                for e in ready_experts:
                    masked_m[e] = expected[e]
                    expert_count[e] = expected[e]
                evt = torch.cuda.Event()
                scatter_stream.record_event(evt)
                gemm_stream.wait_event(evt)
                with torch.cuda.stream(gemm_stream):
                    grouped_gemm_masked_bf16(recv_x, w13, gate_up_out, masked_m, shapes.max_m)

    expert_count.copy_(expected)
    torch.cuda.current_stream().wait_stream(gemm_stream)


def _run_one_step(
    expanded_hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    slot_ids: torch.Tensor,
    shapes: MoEFFNShapes,
    w13: torch.Tensor,
    recv_x: torch.Tensor,
    expert_count: torch.Tensor,
    gate_up_out: torch.Tensor,
    *,
    scatter_repeat: int = 1,
) -> None:
    run_baseline(
        expanded_hidden,
        expert_ids,
        slot_ids,
        shapes,
        w13,
        recv_x,
        expert_count,
        gate_up_out,
        scatter_repeat=scatter_repeat,
    )


def run_pipeline_double_buffer(
    expanded_hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    slot_ids: torch.Tensor,
    shapes: MoEFFNShapes,
    w13: torch.Tensor,
    recv_x_a: torch.Tensor,
    recv_x_b: torch.Tensor,
    expert_count_a: torch.Tensor,
    expert_count_b: torch.Tensor,
    gate_up_a: torch.Tensor,
    gate_up_b: torch.Tensor,
    scatter_stream: torch.cuda.Stream,
    gemm_stream: torch.cuda.Stream,
    steps: int = 2,
    *,
    scatter_repeat: int = 1,
) -> None:
    """Steady-state overlap: scatter step i ‖ grouped GEMM step i-1 (DeepEP EventOverlap pattern)."""
    bufs = [
        (recv_x_a, expert_count_a, gate_up_a),
        (recv_x_b, expert_count_b, gate_up_b),
    ]
    scatter_done: torch.cuda.Event | None = None

    for i in range(steps):
        recv_x, expert_count, gate_up_out = bufs[i % 2]
        evt = torch.cuda.Event()
        with torch.cuda.stream(scatter_stream):
            recv_x.zero_()
            for _ in range(scatter_repeat):
                scatter_expand_triton(expanded_hidden, expert_ids, recv_x, expert_count, slot_ids)
            scatter_stream.record_event(evt)

        if scatter_done is not None:
            prev_recv, prev_cnt, prev_out = bufs[(i - 1) % 2]
            with torch.cuda.stream(gemm_stream):
                gemm_stream.wait_event(scatter_done)
                masked_m = prev_cnt.clone()
                grouped_gemm_masked_bf16(prev_recv, w13, prev_out, masked_m, shapes.max_m)

        scatter_done = evt

    last_recv, last_cnt, last_out = bufs[(steps - 1) % 2]
    with torch.cuda.stream(gemm_stream):
        gemm_stream.wait_event(scatter_done)
        masked_m = last_cnt.clone()
        grouped_gemm_masked_bf16(last_recv, w13, last_out, masked_m, shapes.max_m)

    torch.cuda.current_stream().wait_stream(scatter_stream)
    torch.cuda.current_stream().wait_stream(gemm_stream)


def run_baseline_steps(
    expanded_hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    slot_ids: torch.Tensor,
    shapes: MoEFFNShapes,
    w13: torch.Tensor,
    recv_x: torch.Tensor,
    expert_count: torch.Tensor,
    gate_up_out: torch.Tensor,
    steps: int,
    *,
    scatter_repeat: int = 1,
) -> None:
    for _ in range(steps):
        _run_one_step(
            expanded_hidden,
            expert_ids,
            slot_ids,
            shapes,
            w13,
            recv_x,
            expert_count,
            gate_up_out,
            scatter_repeat=scatter_repeat,
        )


def check_equivalence(
    expanded_hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    slot_ids: torch.Tensor,
    shapes: MoEFFNShapes,
    w13: torch.Tensor,
    device: torch.device,
) -> None:
    recv_a = torch.zeros(shapes.num_experts, shapes.max_m, shapes.hidden, dtype=torch.bfloat16, device=device)
    recv_b = recv_a.clone()
    cnt_a = torch.zeros(shapes.num_experts, dtype=torch.int32, device=device)
    cnt_b = cnt_a.clone()
    out_a = torch.zeros(shapes.num_experts, shapes.max_m, shapes.intermediate * 2, dtype=torch.bfloat16, device=device)
    out_b = out_a.clone()

    run_baseline(expanded_hidden, expert_ids, slot_ids, shapes, w13, recv_a, cnt_a, out_a)

    scatter_stream = torch.cuda.Stream()
    gemm_stream = torch.cuda.Stream()
    run_pipeline_streaming(
        expanded_hidden,
        expert_ids,
        slot_ids,
        shapes,
        w13,
        recv_b,
        cnt_b,
        out_b,
        scatter_stream,
        gemm_stream,
    )
    torch.cuda.synchronize()

    assert torch.equal(cnt_a, cnt_b)
    for e in range(shapes.num_experts):
        m = int(cnt_a[e].item())
        if m == 0:
            continue
        torch.testing.assert_close(recv_a[e, :m], recv_b[e, :m], rtol=0, atol=0)
        torch.testing.assert_close(out_a[e, :m], out_b[e, :m], rtol=1e-2, atol=1e-2)


def run_baseline_fake_rdma(
    workload: FakeRdmaWorkload,
    w13: torch.Tensor,
    recv_x: torch.Tensor,
    expert_count: torch.Tensor,
    gate_up_out: torch.Tensor,
    shapes: MoEFFNShapes,
    *,
    copy_repeat: int = 1,
) -> None:
    fake_rdma_copy(recv_x, expert_count, workload, stream=None, copy_repeat=copy_repeat)
    masked_m = expert_count.clone()
    grouped_gemm_masked_bf16(recv_x, w13, gate_up_out, masked_m, shapes.max_m)


def run_baseline_steps_fake_rdma(
    workload: FakeRdmaWorkload,
    w13: torch.Tensor,
    recv_x: torch.Tensor,
    expert_count: torch.Tensor,
    gate_up_out: torch.Tensor,
    shapes: MoEFFNShapes,
    steps: int,
    *,
    copy_repeat: int = 1,
) -> None:
    for _ in range(steps):
        run_baseline_fake_rdma(
            workload, w13, recv_x, expert_count, gate_up_out, shapes, copy_repeat=copy_repeat
        )


def run_pipeline_double_buffer_fake_rdma(
    workload: FakeRdmaWorkload,
    w13: torch.Tensor,
    recv_x_a: torch.Tensor,
    recv_x_b: torch.Tensor,
    expert_count_a: torch.Tensor,
    expert_count_b: torch.Tensor,
    gate_up_a: torch.Tensor,
    gate_up_b: torch.Tensor,
    shapes: MoEFFNShapes,
    copy_stream: torch.cuda.Stream,
    gemm_stream: torch.cuda.Stream,
    steps: int = 8,
    *,
    copy_repeat: int = 1,
) -> None:
    """Steady-state: fake RDMA copy[i] on copy_stream ‖ grouped GEMM[i-1] on gemm_stream."""
    bufs = [
        (recv_x_a, expert_count_a, gate_up_a),
        (recv_x_b, expert_count_b, gate_up_b),
    ]
    copy_done: torch.cuda.Event | None = None

    for i in range(steps):
        recv_x, expert_count, gate_up_out = bufs[i % 2]
        evt = torch.cuda.Event()
        fake_rdma_copy(recv_x, expert_count, workload, copy_stream, copy_repeat=copy_repeat)
        copy_stream.record_event(evt)

        if copy_done is not None:
            prev_recv, prev_cnt, prev_out = bufs[(i - 1) % 2]
            with torch.cuda.stream(gemm_stream):
                gemm_stream.wait_event(copy_done)
                masked_m = prev_cnt.clone()
                grouped_gemm_masked_bf16(prev_recv, w13, prev_out, masked_m, shapes.max_m)

        copy_done = evt

    last_recv, last_cnt, last_out = bufs[(steps - 1) % 2]
    with torch.cuda.stream(gemm_stream):
        gemm_stream.wait_event(copy_done)
        masked_m = last_cnt.clone()
        grouped_gemm_masked_bf16(last_recv, w13, last_out, masked_m, shapes.max_m)

    torch.cuda.current_stream().wait_stream(copy_stream)
    torch.cuda.current_stream().wait_stream(gemm_stream)


def check_fake_rdma_equivalence(
    workload: FakeRdmaWorkload,
    reference_recv_x: torch.Tensor,
    reference_expert_count: torch.Tensor,
    w13: torch.Tensor,
    shapes: MoEFFNShapes,
    device: torch.device,
) -> None:
    recv_a = reference_recv_x.clone()
    recv_b = torch.zeros_like(recv_a)
    cnt_b = torch.zeros_like(reference_expert_count)
    out_a = torch.zeros(
        shapes.num_experts, shapes.max_m, shapes.intermediate * 2, dtype=torch.bfloat16, device=device
    )
    out_b = out_a.clone()

    masked_m = reference_expert_count.clone()
    grouped_gemm_masked_bf16(recv_a, w13, out_a, masked_m, shapes.max_m)

    run_baseline_fake_rdma(workload, w13, recv_b, cnt_b, out_b, shapes)
    torch.cuda.synchronize()

    assert torch.equal(reference_expert_count, cnt_b)
    torch.testing.assert_close(recv_a, recv_b, rtol=0, atol=0)
    torch.testing.assert_close(out_a, out_b, rtol=1e-2, atol=1e-2)
