# MoE Profiling Log — 2026-07-12

> 本机：8× L20Z，SGLang Qwen3.5-122B TP8 占用全卡，进程不可动。

## 环境

| 项 | 值 |
|----|-----|
| 日期 | 2026-07-12 |
| GPU | 8× NVIDIA L20Z (~81 GB) |
| SGLang | port 8000, tp=8, ep=1, moe_a2a_backend=**none** |
| 模型 | Qwen3.5-122B-A10B-FP8 + DFlash |
| 模式 | colocated benchmark / 被动 profile |

---

## §1 Dispatch 微基准（colocated，`bench_colocated.sh`）

命令：

```bash
./bench_colocated.sh --gpus 6,7 --num-tokens 128 --iters 30
```

| num_tokens | deepep_us (median) | all2all_us (median) | speedup | 备注 |
|------------|-------------------:|--------------------:|--------:|------|
| 128 | ~76 | ~4306 | ~56× | SGLang 运行时共享 GPU 6,7 |
| 256 | ~134 | ~7727 | ~58× | 早期 smoke test |

Notes：EP dispatch 动机数据；**非** Qwen TP8 现网路径。

---

## §2 SGLang MoE layer 分解

Backend: **Qwen FusedMoE**（非 megamoe）

| 阶段 | 时间 (ms) | 占比 % | 备注 |
|------|-----------|--------|------|
| gate | | | profile_live / nsys attach 待填 |
| topk | | | |
| fused_moe | | | |
| TP sync | | | |
| **MoE total** | | | |

Trace 路径：

- `reports/live_profile/<timestamp>/`
- 或 `reports/nsys_attach/*.nsys-rep`

---

## §3 结论 & 选题

- **Mega 是否适用**：否（模型 + ep + backend 均不满足）
- **选题**：Profile Qwen MoE → `experiments/topk_layout` 原型 + Mega 笔记作 EP 对照
- **下一步**：跑 `profile_live_sglang.py --analyze` 或 `nsys_attach_scheduler.sh`
