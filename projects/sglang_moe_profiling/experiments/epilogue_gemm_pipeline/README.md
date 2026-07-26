# Exp E — Epilogue ↔ Grouped GEMM Pipeline

> Simulates **DeepEP `dispatch_copy_epilogue` expand scatter** → **DeepGEMM masked grouped GEMM** (gate_up), with two overlap strategies.

## What it models

```text
Baseline (SGLang DeepEP + DeepGEMM today):
  epilogue: flat i → slot → recv_x[expert, slot]   (all expanded rows)
  grouped_gemm_nt_masked: recv_x → gate_up_out       (one launch)

Variant A — streaming epilogue (within one forward):
  chunk flat rows → scatter recv_x
  when expert e is complete → masked grouped GEMM wave for ready experts
  (overlap scatter tail ‖ GEMM head on two CUDA streams)

Variant B — steady-state double buffer (DeepEP EventOverlap pattern):
  step i:   scatter[i] on stream_scatter
  step i-1: grouped GEMM[i-1] on stream_gemm   (after scatter[i-1] event)
```

This is **commute-compute overlap**, not a fused kernel. True fusion lives in **Mega-MoE** (`sm90_fp8_mega_moe.cuh`).

## Files

| File | Role |
|------|------|
| `scatter_epilogue.py` | Triton expand scatter + deterministic `slot_ids` |
| `grouped_gemm.py` | DeepGEMM `m_grouped_bf16_gemm_nt_masked` |
| `pipeline.py` | Baseline, streaming pipeline, double-buffer pipeline, correctness |
| `bench_epilogue_gemm_pipeline.py` | Triton scatter timing + breakdown |
| `fake_rdma_scatter.py` | Async D2D / pinned H2D copy (fake dispatch landing) |
| `bench_fake_rdma_pipeline.py` | **comm‖compute** double buffer vs Triton scatter |

## Run

```bash
cd experiments/epilogue_gemm_pipeline
CUDA_VISIBLE_DEVICES=0 /root/.cuda/sglang/.venv/bin/python bench_epilogue_gemm_pipeline.py

# heavier epilogue (shows when overlap can help)
CUDA_VISIBLE_DEVICES=0 /root/.cuda/sglang/.venv/bin/python bench_epilogue_gemm_pipeline.py --scatter-repeat 4

# fake RDMA dispatch — comm‖compute double buffer (recommended demo)
CUDA_VISIBLE_DEVICES=0 /root/.cuda/sglang/.venv/bin/python bench_fake_rdma_pipeline.py --preset demo

# larger FFN shapes
CUDA_VISIBLE_DEVICES=0 /root/.cuda/sglang/.venv/bin/python bench_epilogue_gemm_pipeline.py \
  --hidden 4096 --num-flat 512 --chunk-rows 32
```

## L20Z results (BF16, hidden=2048, flat=256 → 488 expanded rows)

| Config | Baseline | Pipeline / steady | Notes |
|--------|----------|-------------------|-------|
| Single step | ~175 µs | streaming ~670 µs (0.26×) | chunk scatter = many Triton launches |
| Steady 8-step | ~1260 µs | ~1470 µs (0.85×) | event + SM contention |
| `--scatter-repeat 4` | see bench | steady can approach ~1.2× | scatter dominates → overlap headroom |

Breakdown (default): scatter ~120 µs, grouped GEMM ~50 µs → serial sum ~170 µs, **ideal single-GPU ceiling ~1.4×** (`(s+g)/max(s,g)`).

### Fake RDMA (`bench_fake_rdma_pipeline.py --preset demo`)

| Mode | Baseline 8-step | Pipeline 8-step | Speedup |
|------|-----------------|-----------------|---------|
| Triton scatter (compute‖compute) | ~2770 µs | ~2740 µs | **~1.0×** |
| Fake H2D copy (comm‖compute) | ~6800 µs | ~5500 µs | **~1.24×** |

Copy ~660 µs (32 MiB pinned H2D) + GEMM ~224 µs (hidden=4096, N=8192). Overlap hides GEMM behind dispatch copy — models DeepEP **NVLink/RDMA landing ‖ FFN GEMM**.

D2D on same GPU is too fast (~44 µs) to overlap meaningfully with gate_up GEMM (~50 µs).

## Why pipeline is slower at real sizes

1. **GEMM is too fast** — one masked grouped GEMM (~50 µs) is smaller than epilogue scatter (~120 µs); overlap saves at most ~50 µs/step.
2. **Chunked scatter regresses** — splitting epilogue into chunks adds kernel launch tax; experts often complete only on the last chunk (1 GEMM wave).
3. **Same-GPU SM contention** — scatter (Triton) and grouped GEMM both use compute; unlike **NVLink/RDMA dispatch ‖ GEMM**, two compute kernels do not hide each other well on one device.
4. **Production win is elsewhere** — DeepEP `EventOverlap` overlaps **inter-node dispatch** with FFN; Mega-MoE fuses dispatch+GEMM in one kernel.

Use **`bench_fake_rdma_pipeline.py --preset demo`** to see positive double-buffer speedup when dispatch is modeled as async copy (comm) rather than Triton scatter (compute).

## Correctness

`check_equivalence()` verifies baseline vs streaming pipeline: `recv_x` exact match, `gate_up` rtol=1e-2 (BF16 GEMM).

## Related

- [../attention_fusion/](../attention_fusion/README.md) — metadata fusion (µs scope)
- [../../../../mega-moe/part3_deepep_full_pipeline.md](../../../../mega-moe/part3_deepep_full_pipeline.md) — epilogue → FFN in full DeepEP path
