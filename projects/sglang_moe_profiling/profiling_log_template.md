# MoE Profiling Log

> 复制本文件为 `profiling_log_YYYYMMDD.md` 并填写。机器、模型、commit 写清楚便于复现。

## 环境

| 项 | 值 |
|----|-----|
| 日期 | |
| GPU |  |
| Driver / CUDA | |
| SGLang path（只读） | `/root/.cuda/sglang` |
| Git commit（sglang） | |
| EP / TP | |
| Model | |

---

## §1 Dispatch 微基准（`bench_dispatch_pipeline.py`）

命令：

```
(paste command)
```

| num_tokens | deepep_dispatch_us (median) | all2all_dispatch_us (median) | speedup |
|------------|----------------------------|--------------------------------|---------|
| 256 | | | |
| 512 | | | |
| 1024 | | | |

Notes：

- 

---

## §2 SGLang MoE layer 分解（Nsight / torch profiler）

Backend: `[ ] megamoe  [ ] deepep`

| 阶段 | 时间 (ms) | 占比 % | 备注 |
|------|-----------|--------|------|
| gate | | | |
| topk | | | |
| pre_dispatch | | | |
| dispatch | | | |
| expert FFN | | | |
| combine | | | |
| shared expert | | | |
| **MoE total** | | | 100% |

Nsight 报告路径：

- 

---

## §3 端到端单次请求（`run_isolated_sglang_bench.sh`）

| backend | batch / tokens | latency (ms) | TTFT / decode |
|---------|----------------|--------------|---------------|
| megamoe | | | |
| deepep | | | |

---

## §4 结论 & 下一步选题

- 瓶颈阶段：
- Mega 是否启用：`[ ] 是  [ ] 否` 原因：
- 选题：`[ ] A 扩大覆盖  [ ] B 融合 pre_dispatch  [ ] C 系统报告`
- 预期优化幅度：
