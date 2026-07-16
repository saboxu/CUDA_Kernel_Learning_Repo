# Phase 1 实验：MoE front-end launch/sync 原型

> **范围**：只在 `CUDA_Kernel_Learning_Repo` 内新增代码，不改 `/root/.cuda/sglang`。  
> **验证**：小 tensor / 学习 repo kernel；**不**声称 122B 生产端到端提升。

---

## 实验 A — Top-K 输出 layout（优先）

**动机**：Qwen 路径上 gate → topk → FusedMoE 之间常有 metadata layout / D2D；profile 若显示 topk 占比高，值得做。

**位置**：

- 参考：`kernels/moe_topk_gating.cu`
- 新增：`experiments/topk_layout_bench.py`（待写）

**目标**：

- Baseline：softmax + topk 写 `(weights, indices)` 两个 buffer
- Variant：一次 kernel 写出 FusedMoE 期望的 packed layout（减一次 reorder / launch）

**指标**：kernel time μs、launch 次数（Nsight）

---

## 实验 B — Dispatch 动机（已完成微基准）

**脚本**：`bench_colocated.sh`

**已有数字**（colocated, GPU 6,7, hidden=7168, 128 tokens）：

| 路径 | median |
|------|--------|
| DeepEP dispatch | ~76 μs |
| naive all2all | ~4.3 ms |
| speedup | ~56× |

用于报告 EP 场景下 fused dispatch 的设计动机；**非** Qwen TP8 现网数据。

---

## 实验 C — 被动 profile（生产 Qwen3.5）

**脚本**：

```bash
./profile_live_sglang.py --output-dir reports/live_profile --analyze
# fallback if no torch traces:
./nsys_attach_scheduler.sh
```

**产出**：`profiling_log_template.md` §2

---

## 实验 E — Epilogue ↔ Grouped GEMM pipeline

**动机**：DeepEP epilogue 写 `recv_x` 与 DeepGEMM masked grouped GEMM 串行；可用双 stream 做 scatter‖GEMM overlap（EventOverlap 模式）。

**位置**：`experiments/epilogue_gemm_pipeline/`

```bash
cd experiments/epilogue_gemm_pipeline
CUDA_VISIBLE_DEVICES=0 python bench_epilogue_gemm_pipeline.py
```

**L20Z 结论（BF16 prototype）**：
- 正确性：baseline vs streaming pipeline 对齐 ✓
- 单 step：baseline ~175µs（scatter ~120 + GEMM ~50）；chunk 流水 **更慢**（launch 开销）
- 稳态双缓冲 8 step（Triton scatter）：**~0.85–0.93×**（单卡 compute‖compute 争 SM）
- **Fake RDMA 双缓冲**（`bench_fake_rdma_pipeline.py --preset demo`）：**~1.24×**（H2D copy ‖ GEMM，comm vs compute 资源分离）
- 简历表述：架构验证 + 正确性；latency 收益需 comm‖compute 条件，真实路径是 DeepEP 跨节点 overlap / Mega-MoE

详见 `epilogue_gemm_pipeline/README.md`。

---

## 文件约定

```
experiments/
├── README.md
├── attention_fusion/           # Exp D
├── epilogue_gemm_pipeline/     # Exp E: scatter‖grouped GEMM
├── topk_layout_bench.py        # TODO
└── results/
```

PR 到 SGLang 前：先在 learning repo 证明思路，等有空闲 GPU 再做 DeepSeek EP 验证。
