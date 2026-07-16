# Attention fusion prototypes (Exp D)

> Learning repo only — does not modify SGLang.

## D1 — Fuse metadata + kv_indices

**Baseline (SGLang FlashInfer path):**

```text
kv_indptr[1:] = torch.cumsum(seq_lens)
create_kv_indices_triton[(bs,)](req_to_token → kv_indices)
```

**Fused:** Triton prefix kernel + scatter (replaces `torch.cumsum` + scatter; one Python call, two Triton launches on same stream)

## D2 — Fuse KV store + decode stage1

**Baseline:**

```text
k_buffer[cache_loc] = k_new; v_buffer[cache_loc] = v_new
_fwd_kernel_stage1(...)   # SGLang triton decode stage1
```

**Fused:** one stage1 kernel that

1. Writes `k_new`/`v_new` to `cache_loc` (once per kv head)
2. Uses `k_new`/`v_new` directly for the last KV position in the split

Adapted from `sglang/.../triton_ops/decode_attention.py` and `kv_indices.py`.

## Run

```bash
cd CUDA_Kernel_Learning_Repo/projects/sglang_moe_profiling/experiments/attention_fusion
CUDA_VISIBLE_DEVICES=0 python bench_attention_fusion.py
CUDA_VISIBLE_DEVICES=0 python bench_attention_fusion.py --batch-sizes 32 128 256 --iters 200
```

Default shapes: GQA 16q/4kv, head_dim=128, max_context=4096 (Qwen-like per-TP slice).

### Results (L20Z, 2026-07-12)

| Exp | batch | baseline (µs) | fused (µs) | speedup |
|-----|-------|---------------|------------|---------|
| D1 metadata | 128 | 57.7 | 29.9 | **1.93×** |
| D2 store+stage1 | 128 | 1000.5 | 918.8 | **1.09×** |

D1: eliminating `torch.cumsum` + merging Triton prefix wins ~2× on metadata micro-bench.  
D2: fuse indexed KV write into stage1 wins ~10–30% (stage1 dominates at long context).

## Notes

- Speedup is on **micro-kernel** scope only, not end-to-end FA3 decode.
- Fused metadata saves one `torch.cumsum` + merges prefix with scatter under one launch.
- Fused decode saves indexed KV write launch; stage1 dominates at long context.
