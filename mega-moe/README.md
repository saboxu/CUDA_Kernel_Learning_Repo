# Mega-MoE 代码导读

基于 DeepGEMM `sm90_fp8_mega_moe.cuh`（Hopper SM90）与 SGLang Mega-MoE 路径整理。

| 文档 | 内容 |
|------|------|
| [part1_overview_and_dispatch.md](./part1_overview_and_dispatch.md) | 整体架构、warp 分工、Dispatch、与 naive All-to-All 对照、L1/L2、同步原语 |
| [part2_pull_symm_memory_and_wgmma.md](./part2_pull_symm_memory_and_wgmma.md) | Pull token、索引表与 round-robin、对称内存 / rendezvous、L1 pool 握手、WGMMA pipeline |
| [part3_deepep_full_pipeline.md](./part3_deepep_full_pipeline.md) | **DeepEP 全流程**：Prologue slot 预算、Dispatch、copy epilogue、FFN、Combine；与 Mega 对照 |

主要源码路径：

**Mega-MoE（venv 内 DeepGEMM）**

- `deep_gemm/include/deep_gemm/impls/sm90_fp8_mega_moe.cuh`
- `deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh`
- `deep_gemm/include/deep_gemm/layout/sym_buffer.cuh`
- `deep_gemm/mega/__init__.py`（对称 buffer 分配）
- `sglang/srt/layers/moe/mega_moe.py`（SGLang 入口）

**DeepEP（`/root/.cuda/DeepEP`）**

- `deep_ep/include/deep_ep/impls/dispatch_deterministic_prologue.cuh`
- `deep_ep/include/deep_ep/impls/dispatch.cuh`
- `deep_ep/include/deep_ep/impls/dispatch_copy_epilogue.cuh`
- `deep_ep/include/deep_ep/impls/combine.cuh`

**Profiling 工程**（不改 SGLang 源码）：[`../projects/sglang_moe_profiling/`](../projects/sglang_moe_profiling/README.md)
