# MoE 优化项目路线（GPU 被占满 · 调整版）

**项目标题（简历）**：MoE inference path profiling & launch/sync optimization prototype

**不做**：在本机扩大 Mega 使用、122B 端到端 before/after（需 DeepSeek + EP + 空闲 GPU）

---

## Phase 0 — 本周（可立即完成）

- [x] `check_gpu_headroom.sh` + `bench_colocated.sh` dispatch 微基准
- [x] `qwen35_vs_mega_path.md` 路径对照
- [ ] `profile_live_sglang.py` 或 `nsys_attach_scheduler.sh` → 填 §2
- [ ] `bench_colocated.sh` ×3 → median 填 §1

**交付**：`profiling_log_YYYYMMDD.md` + `qwen35_vs_mega_path.md`

---

## Phase 1 — 第 2–3 周：Profile 驱动选题

根据 §2 选 **一个** front-end 热点：

| Profile 结果 | 选题 |
|--------------|------|
| topk / gate > 20% | 实验 A：topk layout（`experiments/`） |
| fused_moe GEMM 主导 | 文档化 + 调 batch/graph；暂不写 kernel |
| TP allreduce 明显 | 记录为 TP 瓶颈，MoE kernel 非首要 |

---

## Phase 2 — 第 4–5 周：Learning repo 原型

- 在 `experiments/topk_layout_bench.py` 实现 baseline vs variant
- 复用 `kernels/moe_topk_gating.cu` 或 PyTorch reference
- 指标：μs/token、#kernel launches（colocated 单卡即可）

**不改 sglang**；代码全部在本 repo。

---

## Phase 3 — 第 6–7 周：报告整合

- `report_moe_profiling.md`：Qwen 生产 profile + dispatch 动机 + 原型数字
- 链接 `mega-moe/` 笔记：EP 场景下 Mega 如何解决同类 sync
- 表格：§1 dispatch + §2 layer 分解 + 原型 speedup

---

## Phase 4 — 以后有空闲 GPU

- DeepSeek + `--moe-a2a-backend megamoe|deepep`
- `run_isolated_sglang_bench.sh` 端到端
- 可选 SGLang PR

---

## 决策树（当前机器）

```
GPU 全占用 + Qwen TP8 + moe_a2a_backend=none
  ├─ 扩大 mega？ → 否，换部署才能做
  ├─ profile 现网 MoE → 是（profile_live / nsys attach）
  ├─ dispatch 微基准 → 是（colocated，作 EP 动机）
  └─ fusion 原型 → 是（experiments/，不碰 sglang 服务）
```
