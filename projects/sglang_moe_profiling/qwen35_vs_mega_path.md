# Qwen3.5 生产路径 vs Mega-MoE 路径

> 基于本机 `8000` 服务 `server_info`（2026-07-12）与 SGLang 源码只读对照。  
> **结论**：当前部署不走 Mega；优化方向是 **Qwen FusedMoE 路径的 launch/sync**，Mega 笔记作为 EP 场景的设计参照。

---

## 本机生产配置快照

| 项 | 值 |
|----|-----|
| 模型 | Qwen3.5-122B-A10B-FP8 |
| 并行 | **TP8**, EP=1 |
| MoE backend | **`moe_a2a_backend=none`** |
| 投机解码 | DFlash（draft 同系列 MoE） |
| CUDA graph | decode full graph, prefill tc_piecewise |
| 端口 | 8000（进程不可重启） |

---

## 两条路径对照

| 阶段 | Qwen3.5（当前生产） | DeepSeek Mega-MoE |
|------|---------------------|-------------------|
| 模型类 | `Qwen3_5Moe` / `FusedMoE` | `DeepseekV2MoE` |
| Expert 并行 | 无 EP；专家随 **TP 切分** | **EP ≥ 2**，专家跨 rank |
| Token dispatch | 无 A2A；本地 routed tokens | Dispatch warps + NVLink pull |
| Pre-dispatch | 无 `mega_moe_pre_dispatch` | JIT / DeepGEMM pre_dispatch |
| Expert FFN | Triton / DeepGEMM **FusedMoE** | **WGMMA** L1/L2 in one kernel |
| Combine | TP allreduce / fused sum | Mega kernel epilogue |
| 启用条件 | 默认 | `megamoe` backend + 权重 transform + token cap |

源码锚点（只读）：

- Qwen：`sglang/srt/models/qwen3_5.py` → `FusedMoE`
- Mega：`sglang/srt/layers/moe/mega_moe.py` → `should_use_mega_moe(DeepseekV2MoE)`

---

## 对「减少 launch/sync」的含义（分路径）

### 当前机器 **能做**

1. **Profile 真实 Qwen MoE**（`profile_live_sglang.py`）  
   找 `gate` / `topk` / `fused_moe` / TP sync 占比。

2. **Dispatch 微基准**（`bench_colocated.sh`）  
   证明 EP dispatch 融合有 ~50× 量级空间；**动机**，不是 Qwen 现网数字。

3. **Learning repo 原型**（`experiments/`）  
   例如 topk 输出 layout、减一次 D2D；在 `moe_topk_gating.cu` 或小 PyTorch 脚本验证。

### 当前机器 **不能做**

- 扩大 Mega 使用（模型 + backend + EP 都不满足）
- 122B 路径上 before/after 端到端（不能重启、不能改 sglang 服务代码）

---

## MoE 层典型结构（Qwen3.5 decode）

```mermaid
flowchart LR
  H[hidden] --> G[gate / router]
  G --> T[topk + weights]
  T --> F[FusedMoE grouped GEMM]
  F --> R[TP allreduce / residual]
```

Mega-MoE 把 dispatch + FFN + combine **合成一个 kernel**；Qwen TP8 路径的 sync 热点更可能在：

- **topk** 与 **FusedMoE** 之间的 metadata / layout
- **CUDA graph** 边界上的 small op
- **TP allreduce**（若 MoE 输出需聚合）

Profile 时在 trace 里搜：`fused_moe`, `topk`, `moe`, `allreduce`, `sgl_kernel`.

---

## 项目定位（简历一句话）

> Profiled **production Qwen3.5 MoE (TP8)** under shared-GPU load; identified dominant MoE stages via torch profiler. Prototyped **launch/sync reduction** in isolated benchmarks; documented **Mega-MoE** fused dispatch design for EP deployment (DeepSeek path).

---

## 相关文档

- [GPU_OCCUPIED.md](./GPU_OCCUPIED.md) — 不占第二套模型的 benchmark 方法
- [ROADMAP.md](./ROADMAP.md) — 调整后的 8 周路线
- [mega-moe/](../../mega-moe/README.md) — Mega kernel 阅读笔记
