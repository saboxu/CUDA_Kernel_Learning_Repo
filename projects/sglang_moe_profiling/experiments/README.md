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

## 文件约定

```
experiments/
├── README.md                 # 本文件
├── topk_layout_bench.py      # TODO: Phase 1 实现
└── results/                  # CSV / 截图
```

PR 到 SGLang 前：先在 learning repo 证明思路，等有空闲 GPU 再做 DeepSeek EP 验证。
