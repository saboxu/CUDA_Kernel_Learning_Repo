# GPU 被占满时的 Benchmark 方案

当 8 卡都被 SGLang TP8（或其它任务）占用时，**不能**再起第二个完整模型做 megamoe vs deepep 对比。但仍有两条可行路径，且 **不需要停现有进程**。

---

## 现状（本机示例）

| 项 | 值 |
|----|-----|
| GPU | 8× L20Z，每卡 ~81 GB |
| SGLang | TP8，`sglang::scheduler_TP0`–`TP7`，每卡 ~65 GB |
| **剩余显存** | 每卡约 **14–16 GB** |
| 服务端口 | `8000`（Qwen3.5-122B + DFlash） |

剩余 15 GB 足够跑 **dispatch 微基准**（仅数百 MB），不够再起一个 122B 模型。

---

## 方案 1：共享 GPU 微基准（Colocated）⭐ 立即可用

**测什么**：DeepEP dispatch vs naive all2all（与 Mega-MoE 笔记里 dispatch 阶段同类型）

**特点**：

- 与 SGLang **共用** GPU 6,7（或任意有 headroom 的两卡）
- 只分配小 tensor + DeepEP buffer，**不加载模型**
- 数字含争抢噪声 → **跑 3 次取 median**，标注「colocated」

```bash
cd projects/sglang_moe_profiling
chmod +x *.sh

./check_gpu_headroom.sh 2048          # 看谁还有 >=2GB 空闲
./bench_colocated.sh --gpus 6,7 --num-tokens 128 --iters 30
```

已验证（SGLang 运行时）：128 tokens, hidden=7168 → DeepEP ~76 μs，all2all ~4.3 ms，~56×。

**缩小规模**（更保守）：

```bash
./bench_colocated.sh --gpus 6,7 --num-tokens 64 --hidden 4096 --iters 20
```

---

## 方案 2：对正在跑的服务做被动 Profiling ⭐ MoE 层分解

**测什么**：真实 forward 里 gate / topk / MoE / combine 各占多少（填 `profiling_log_template.md` §2）

**特点**：

- 用 SGLang 自带 **`/start_profile`**（`python -m sglang.profiler`）
- **零额外模型显存**，只增加 profiler 开销
- 适合当前 **port 8000** 上的 Qwen MoE；Mega-MoE 需以后在有 DeepSeek + megamoe 的环境补测

```bash
python profile_live_sglang.py \
  --url http://127.0.0.1:8000 \
  --output-dir reports/live_profile \
  --num-steps 3 --workers 8 --profile-timeout 300 --analyze
```

**注意**：

- `start_profile` 会阻塞直到累计 **num_steps 次 forward**；并发请求不足会 **超时**
- Decode 走 **CUDA graph** 时，chrome trace 可能不落盘
- 优先在 **有真实流量** 时段跑，或加大 `--workers`

---

## 方案 3：暂不可做（需空闲 GPU 或另一台机器）

| 目标 | 为何现在不行 |
|------|----------------|
| 再起 SGLang 对比 megamoe vs deepep | 每卡只剩 ~15 GB，放不下 122B |
| 8 卡 Mega-MoE 端到端 | 需要 DeepSeek V4 + EP + 全卡 |
| 无干扰的 NCCL 带宽 baseline | 与 TP8 争抢 NVLink/PCIe |

**以后**：借空闲节点 / 云 GPU，再用 `run_isolated_sglang_bench.sh`。

---

## 简历上怎么写（GPU 受限时）

仍可有说服力，把范围说清楚：

> Under **colocated** 8×GPU production load, benchmarked MoE **dispatch** (DeepEP vs all2all): **~56×** median speedup at 128 tokens. Profiled live SGLang MoE forward via `/start_profile`, identified **[topk / dispatch / FFN]** as dominant stage (**X%**).

---

## 推荐顺序（本周）

1. `./check_gpu_headroom.sh`
2. `./bench_colocated.sh` × 3 → 填 §1
3. `./profile_live_sglang.sh` → 填 §2
4. 根据 §2 瓶颈，在 `ROADMAP.md` 里选 A/B/C
