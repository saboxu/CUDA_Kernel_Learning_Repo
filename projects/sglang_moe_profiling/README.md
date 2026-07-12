# SGLang MoE Profiling & Benchmark（只读 SGLang，不改源码）

本目录是 **独立工程**：所有脚本与文档都在 `CUDA_Kernel_Learning_Repo` 内新增，**不会修改** `/root/.cuda/sglang` 下的任何文件，避免影响正在跑的服务。

目标：用可复现的 profiling 数据，决定 MoE 优化方向（扩大 Mega-MoE 覆盖 / 融合 pre_dispatch / DeepEP 对照），并为简历项目积累 before/after 数字。

---

## GPU 已被占满？（SGLang TP8 在跑）

见 **[GPU_OCCUPIED.md](./GPU_OCCUPIED.md)**。核心两条路，**都不用停现有进程**：

| 方案 | 脚本 | 额外显存 | 测什么 |
|------|------|----------|--------|
| 共享 GPU 微基准 | `bench_colocated.sh` | ~数百 MB | DeepEP vs all2all dispatch |
| 被动 profile 现网服务 | `profile_live_sglang.sh` | 0（无第二模型） | 真实 MoE forward 各阶段占比 |

```bash
./check_gpu_headroom.sh
./bench_colocated.sh --gpus 6,7 --num-tokens 128 --iters 30
./profile_live_sglang.sh --url http://127.0.0.1:8000 --num-steps 8
```

---

## 安全原则

| 做法 | 说明 |
|------|------|
| ✅ 只读 import SGLang / DeepGEMM | 通过 `PYTHONPATH` 或 venv 引用，不改仓库 |
| ✅ 共享 GPU 微基准 | `bench_colocated.sh` 预检空闲显存，不加载模型 |
| ✅ 被动 profile | `profile_live_sglang.sh` 调 `/start_profile`，不启第二服务 |
| ✅ 独立端口 / GPU（有空闲时） | `run_isolated_sglang_bench.sh` 仅 `RUN_SERVER=1` 时启服务 |
| ❌ 改 `sglang/` 源码 | 禁止；优化 patch 以后单独 fork / PR |

---

## 目录

```
sglang_moe_profiling/
├── README.md                    # 本文件
├── GPU_OCCUPIED.md              # GPU 被占满时的 benchmark  playbook
├── ROADMAP.md                   # 8 周项目路线（A/B/C 选题）
├── config.example.env           # 环境变量模板（复制后改）
├── profiling_log_template.md    # 填 profiling 结果的表格模板
├── check_gpu_headroom.sh        # 查看每卡空闲显存，推荐 colocated GPU 对
├── bench_colocated.sh           # 与 SGLang 共享 GPU 的 dispatch 微基准
├── profile_live_sglang.sh       # 对运行中服务 /start_profile（零额外模型）
├── bench_dispatch_pipeline.py   # 多卡 dispatch 微基准（DeepEP vs naive all2all）
├── run_isolated_sglang_bench.sh # 有空闲 GPU 时：隔离 SGLang 端到端对比
└── nsight_profile.sh            # Nsight Systems 采集 dispatch 微基准
```

关联阅读：`mega-moe/part1_overview_and_dispatch.md`、`mega-moe/part2_pull_symm_memory_and_wgmma.md`。

---

## 快速开始

### 1. 复制配置

```bash
cd /root/.cuda/CUDA_Kernel_Learning_Repo/projects/sglang_moe_profiling
cp config.example.env local.env
# 编辑 local.env：BENCH_GPUS、BENCH_PORT、SGLANG_VENV、MODEL_PATH
```

### 2. Dispatch 微基准（不启 SGLang 服务，最安全）

对比 **DeepEP low-latency dispatch** vs **三次 NCCL all_to_all**（naive EP 基线），与 Mega-MoE 笔记里的「count + data all2all」阶段对应。

```bash
source /root/.cuda/DeepEP/.venv/bin/activate   # deep_ep 在此 venv；或 local.env 里 DEEPEP_VENV

# 2 卡示例；world_size 需整除 num_experts
CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 \
  bench_dispatch_pipeline.py \
  --num-tokens 256 512 1024 \
  --hidden 7168 \
  --num-experts 8 \
  --num-topk 2 \
  --warmup 20 --iters 100
```

输出：每个 `num_tokens` 下 `deepep_dispatch_us`、`all2all_dispatch_us`、speedup。

### 3. Nsight Systems（可选）

```bash
./nsight_profile.sh --num-tokens 512 --gpus 6,7
# 生成 reports/sglang_moe_dispatch_<timestamp>.nsys-rep
```

在 Nsight 里重点看：

- `low_latency_dispatch` / `deepep` 相关 kernel
- `nccl` / `all_to_all` 集体通信
- Mega 路径（端到端时）：`mega_moe_pre_dispatch`、`fp8_fp4_mega_moe`

### 4. 被动 Profile 现网服务（零额外模型）

```bash
# 推荐：先打负载，再 arm profiler
python profile_live_sglang.py \
  --url http://127.0.0.1:8000 \
  --output-dir reports/live_profile \
  --num-steps 8 --analyze

# 若 torch trace 未落盘（CUDA graph decode 常见）：
./nsys_attach_scheduler.sh
```

详见 [qwen35_vs_mega_path.md](./qwen35_vs_mega_path.md)、[GPU_OCCUPIED.md](./GPU_OCCUPIED.md)。

---

## Profiling Checklist（MoE layer 分解）

端到端 profiling 时，按阶段记录时间占比（填 `profiling_log_template.md`）：

| 阶段 | SGLang 位置（只读） | Mega 路径 | DeepEP 路径 |
|------|---------------------|-----------|-------------|
| Router / Gate | `moe.gate` | 独立 kernel | 同左 |
| Top-K | `moe.topk` (`topk.py`) | 独立 | 同左 |
| Pre-dispatch | `mega_moe_pre_dispatch` / `deep_gemm.mega_moe_pre_dispatch` | JIT 或 DG | N/A |
| Token dispatch | Mega kernel 内 dispatch warps | **fused** | DeepEP `low_latency_dispatch` |
| Expert FFN | WGMMA L1/L2 | **fused** | `deep_gemm` / triton MoE |
| Combine | Mega kernel epilogue | **fused** | DeepEP `low_latency_combine` |
| Shared expert | `_forward_shared_experts` | 可与 routed 重叠 (SBO) | 同左 |

### 切换 Mega vs DeepEP（仅环境变量 / CLI，不改代码）

| 目标 | 设置 |
|------|------|
| Mega-MoE | `SGLANG_OPT_USE_DEEPGEMM_MEGA_MOE=1` 或 `--moe-a2a-backend megamoe` |
| DeepEP | `--moe-a2a-backend deepep` |
| Mega token 上限 | `SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK`（默认 1024） |
| FP4 activations | `SGLANG_OPT_DEEPGEMM_MEGA_MOE_USE_FP4_ACTS=1` |

Mega 启用条件（`mega_moe.py` `should_use_mega_moe`）：backend 为 megamoe、权重已 `build_mega_moe_experts_weights`、`num_tokens <= cap` 等。Profiling 时若 fallback 到 DeepEP，先查这些条件而非盲目改 kernel。

### Nsight 建议

```bash
# Systems：看 timeline、NCCL、kernel 串行
nsys profile -t cuda,nvtx,osrt,cublas,nccl -o reports/moe_layer \
  python -m torch.distributed.run --nproc_per_node=8 ...

# 若已编译 NVTX：在 chrome trace 里搜 mega_moe / deepep / topk
```

### 建议 batch 点

- Decode：`num_tokens ∈ {1, 8, 32, 64, 128}`（受 `NUM_MAX_TOKENS_PER_RANK` 约束）
- Prefill chunk：512、1024（若 mega cap 允许）
- 每个点至少 **3 次** 重复，报告 median

---

## 选题建议（见 ROADMAP.md）

1. **A（推荐）**：扩大 Mega 覆盖 / 解释 fallback 原因 + 端到端数字  
2. **B**：pre_dispatch + topk 占比高 → 融合或减 launch  
3. **C**：DeepEP vs Mega 系统报告 + dispatch 微基准（本目录已提供脚本）

---

## 依赖

- PyTorch + NCCL 多卡
- `deep_ep`（dispatch 微基准，用 `DeepEP/.venv`，见 `config.example.env` 的 `DEEPEP_VENV`）
- SGLang venv（端到端脚本，可选）
- Nsight Systems（可选）

---

## 与 `projects/moe_verify.py` 的关系

`moe_verify.py` 验证 DeepEP vs all2all **正确性**；本目录的 `bench_dispatch_pipeline.py` 在其基础上加 **计时**，作为 profiling 第一步，不依赖 SGLang 服务。
