# CUDA Kernel Learning Repo

CUDA kernel 学习与练习仓库，包含四类内容：

- **`kernels/`**：面向做题/评测的算子实现，统一暴露 `extern "C" void solve(...)` 接口
- **`projects/`**：GEMM 优化、NVSHMEM 通信等更深入的学习与 benchmark 工程
- **`mega-moe/`**：Mega-MoE / DeepGEMM 内核阅读笔记（Dispatch、Pull、对称内存、WGMMA 等）
- **`tilelang/`**：TileLang DSL 内核学习与实验（对照手写 CUDA / DeepGEMM `tilelang_ops`）

所有 `kernels/` 实现仅依赖 CUDA Runtime，不使用 cuBLAS / CUTLASS 等外部库。

---

## 目录结构

```
CUDA_Kernel_Learning_Repo/
├── kernels/                        # 算子题解（可直接提交 solve 接口）
│   ├── batched_gemm.cu             # Batched FP32 GEMM
│   ├── int8_gemm.cu                # INT8 量化矩阵乘
│   ├── moe_topk_gating.cu          # MoE Top-K Gating + Softmax
│   ├── nearest_neighbor.cu         # 3D 最近邻（排除自身）
│   ├── speculative_decoding_verify.cu  # 投机解码 token 验证
│   └── token_embedding.cu          # Token Embedding + LayerNorm
├── mega-moe/                       # Mega-MoE / DeepEP 阅读笔记
│   ├── README.md
│   ├── part1_overview_and_dispatch.md
│   ├── part2_pull_symm_memory_and_wgmma.md
│   └── part3_deepep_full_pipeline.md   # DeepEP Prologue→Combine 全流程
├── tilelang/                       # TileLang DSL 学习与实验
│   ├── README.md
│   └── experiments/
└── projects/                       # 学习 & benchmark 工程
    ├── thread_tile.cu              # Thread / Warp Tile GEMM（FP32/FP16/WMMA）
    ├── thread_tile_bench.cu
    ├── thread_tile_cutlass.cu
    ├── thread_tile_cublaslt.cu
    ├── nvshmem_*.cu                # NVSHMEM 通信 demo / 对比
    ├── moe_verify.py               # DeepEP vs all2all 正确性验证
    ├── sglang_moe_profiling/       # SGLang MoE profiling（只读 SGLang，不改源码）
    │   ├── README.md
    │   ├── bench_dispatch_pipeline.py
    │   ├── run_isolated_sglang_bench.sh
    │   └── ...
    └── Makefile
```

---

## Kernels 一览

### 按类别

| 类别 | 文件 | 算子 |
|------|------|------|
| 矩阵乘 | `batched_gemm.cu` | Batched FP32 GEMM |
| 矩阵乘 | `int8_gemm.cu` | INT8 量化 GEMM |
| Transformer / MoE | `token_embedding.cu` | Embedding + LayerNorm |
| Transformer / MoE | `moe_topk_gating.cu` | Top-K Gating + Softmax |
| 推理 | `speculative_decoding_verify.cu` | 投机解码验证 |
| 几何 / 搜索 | `nearest_neighbor.cu` | 3D 最近邻 |

### 实现要点

| 文件 | 核心思路 | Launch 配置 |
|------|----------|-------------|
| `batched_gemm.cu` | Thread Tile GEMM + `blockIdx.z` 遍历 batch | `grid(⌈N/128⌉, ⌈M/128⌉, BATCH)`, `block(256)` |
| `int8_gemm.cu` | smem 存 int8，int32 累加 `(A-z_A)(B-z_B)`，写回时 float 缩放 + clamp | 同 Thread Tile |
| `moe_topk_gating.cu` | 每行（token）一线程，插入维护 top-k，对 k 个 logit 做 softmax | `grid(⌈M/256⌉)`, `block(256)` |
| `nearest_neighbor.cu` | 每点一个 block，256 thread 分扫 j + smem tile | `grid(N)`, `block(256)` |
| `speculative_decoding_verify.cu` | 每序列一线程，左到右接受/拒绝，adj 分布 inverse CDF 重采样 | `grid(⌈B/256⌉)`, `block(256)` |
| `token_embedding.cu` | 每 `(b,t)` 一个 block，gather embedding + D 维 LayerNorm reduce | `grid(B*T)`, `block(256)` |

### 接口签名

```cpp
// Batched GEMM: C[b] = A[b] @ B[b]
void solve(const float* A, const float* B, float* C,
           int BATCH, int M, int N, int K);

// INT8 GEMM: C = quantize( (A-z_A) @ (B-z_B) )
void solve(const int8_t* A, const int8_t* B, int8_t* C,
           int M, int N, int K,
           float scale_A, float scale_B, float scale_C,
           int zero_point_A, int zero_point_B, int zero_point_C);

// MoE Top-K Gating: 每行选 top-k logit，softmax 得权重
void solve(const float* logits, float* topk_weights, int* topk_indices,
           int M, int E, int k);

// Nearest Neighbor: indices[i] = argmin_{j≠i} ||points[i] - points[j]||²
void solve(const float* points, int* indices, int N);

// Speculative decoding verification
void solve(const int* draft_tokens, const float* draft_probs,
           const float* target_probs, const float* uniform_samples,
           int* output_tokens, int B, int T, int V);

// Token embedding + LayerNorm
void solve(const int* token_ids, const int* position_ids,
           const float* token_embeddings, const float* position_embeddings,
           const float* gamma, const float* beta, float* output,
           int B, int T, int V, int P, int D, float eps);
```

### 编译示例

单个 kernel 可与测试文件一起编译：

```bash
nvcc kernels/batched_gemm.cu              test.cu -o test_batched_gemm
nvcc kernels/int8_gemm.cu                 test.cu -o test_int8_gemm
nvcc kernels/moe_topk_gating.cu           test.cu -o test_moe_topk
nvcc kernels/nearest_neighbor.cu          test.cu -o test_nearest_neighbor
nvcc kernels/speculative_decoding_verify.cu test.cu -o test_spec_decode
nvcc kernels/token_embedding.cu           test.cu -o test_token_embedding
```

---

## Projects 一览

### Thread Tile GEMM (`projects/thread_tile.cu`)

从零实现的 GEMM 优化路线，覆盖：

- **Thread Tile**：每 thread 负责 C 上一块 `TM×TN`，shared memory 缓存 A/B tile
- **Warp Tile / WMMA**：Tensor Core `mma.sync` + `ldmatrix`
- **cp.async**：异步 global → shared 搬运，双缓冲 / 多 stage pipeline
- **对比基线**：cuBLAS、cuBLASLt、CUTLASS

口诀：

> Grid 切 C 大块，Thread 切 C 小块，K 循环搬货乘货。

典型 launch（单 GEMM）：

```cpp
dim3 block(256);
dim3 grid(CEIL(N, 128), CEIL(M, 128));
sgemm<128, 128, 8, 8, 8><<<grid, block>>>(A, B, C, M, N, K);
```

编译：

```bash
cd projects
make thread_tile
```

### NVSHMEM 相关 (`projects/nvshmem_*.cu`)

多卡通信学习与 NCCL 对比实验，包含 demo、8-GPU benchmark 等脚本。

---

## Mega-MoE 导读 (`mega-moe/`)

阅读 DeepGEMM / SGLang **Mega-MoE** fused kernel 的笔记（以 Hopper `sm90_fp8_mega_moe.cuh` 为主）：

| 文档 | 内容 |
|------|------|
| [mega-moe/part1_overview_and_dispatch.md](./mega-moe/part1_overview_and_dispatch.md) | 架构、warp 分工、Dispatch metadata、与 naive All-to-All 对照、L1/L2、同步原语 |
| [mega-moe/part2_pull_symm_memory_and_wgmma.md](./mega-moe/part2_pull_symm_memory_and_wgmma.md) | Pull token、索引表 / round-robin、对称内存与 rendezvous、L1 pool 握手、WGMMA pipeline |

主要对照源码（SGLang venv 内 DeepGEMM）：

- `deep_gemm/include/deep_gemm/impls/sm90_fp8_mega_moe.cuh`
- `deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh`
- `deep_gemm/mega/__init__.py`（`symm_mem` 对称 buffer）
- `sglang/srt/layers/moe/mega_moe.py`

---

## TileLang 学习 (`tilelang/`)

TileLang DSL 算子学习与实验，可与 `kernels/` 手写 CUDA、`mega-moe/` 阅读笔记对照。

| 路径 | 内容 |
|------|------|
| [tilelang/README.md](./tilelang/README.md) | 目录说明、环境、学习路线 |
| [tilelang/experiments/](./tilelang/experiments/) | TileLang 实验脚本（待补充） |

本机可参考的 TileLang 实现：`/root/.cuda/DeepGEMM/third-party/tilelang_ops/`（如 `swiglu_apply_weight_to_fp8.py`）。

---

## 通用设计模式

### 1. Thread Tile GEMM

```
BM, BN, BK  →  block tile 大小
TM, TN      →  每个 thread 负责的 C 子块大小
block size  →  (BM/TM) × (BN/TN)，通常 256
```

K 循环固定四步：加载 smem → `__syncthreads` → 计算 accum → `__syncthreads`

计算核心一行：

```cpp
accum[r][c] += As[(ty+r)*BK + i] * Bs[i*BN + (tx+c)];
```

### 2. Batched GEMM

在单 GEMM 基础上加第三维 grid：

```cpp
dim3 grid(CEIL(N, BN), CEIL(M, BM), BATCH);
A += batch_idx * M * K;
B += batch_idx * K * N;
C += batch_idx * M * N;
```

### 3. 行独立算子（MoE Gating / 稀疏逻辑）

每行（token / 序列）由一个 thread 或一个 block 独立处理，无跨行依赖：

```cpp
int row = blockIdx.x * blockDim.x + threadIdx.x;
const float* row_logits = logits + row * E;
```

### 4. 点 / token 级 block（Nearest Neighbor / Embedding）

每个查询单元（一个点 i、一个 (b,t) 对）对应一个 block，block 内 thread 协作：

- **Nearest Neighbor**：thread 分扫候选 j，smem tile 缓存点，block reduce 取最小距离
- **LayerNorm**：thread 分扫 D 维，block reduce 求 mean / variance，再写回

### 5. Reduction 广播

block 内 warp / shared memory 归约后，**必须**把结果广播给所有 thread（写入 `__shared__` 再 `__syncthreads`），否则只有 thread 0 持有正确结果。

---

## 常见踩坑

| 场景 | 错误写法 | 正确写法 |
|------|----------|----------|
| Thread Tile 写回 C | `C[row*N + col]` | `C[(ty+row)*N + (tx+col)]` |
| INT8 边界 padding | 填 `0` | 填 `zero_point_A / B` |
| INT8 输出公式 | `round(accum / scale_C)` | `round(accum * sA*sB/sC + zC)` 再 clamp |
| LayerNorm reduce | 直接 return 归约值 | shared memory 广播给全 block |
| MoE softmax | 对整行 E 个 logit 做 | **只对 top-k 个**做 softmax |
| `#define BM 128` + 模板 `BM` | 宏展开冲突 | 删掉宏或改名 `TILE_M` |
| `half*` vs `float*` kernel | 类型不匹配 | 统一类型或 load 时 `__half2float` |

---

## 环境要求

- NVIDIA GPU + CUDA Toolkit（`nvcc`）
- `projects/thread_tile` 额外需要 cuBLAS、cuBLASLt；CUTLASS 路径见 `projects/Makefile`
- NVSHMEM 实验需要安装 NVSHMEM 并配置多卡环境

---

## 学习路线建议

```
1. Thread Tile GEMM（projects/thread_tile.cu）  →  理解 smem / tiling / K 循环
2. batched_gemm.cu                              →  加 batch 维，复用 GEMM
3. int8_gemm.cu                                 →  量化、int32 累加、写回缩放
4. token_embedding.cu / moe_topk_gating.cu      →  Transformer 基础算子
5. speculative_decoding_verify.cu               →  条件分支 + 概率采样
6. nearest_neighbor.cu                          →  O(N²) 并行 + smem tile 优化
7. mega-moe/part1 → part2 → part3              →  Mega-MoE + DeepEP 全流程（EP / DeepGEMM 环境）
8. tilelang/                                    →  TileLang DSL（对照 DeepGEMM tilelang_ops）
9. projects/sglang_moe_profiling                →  MoE dispatch 微基准 + 端到端 profiling 清单（不改 SGLang 源码）
```

### SGLang MoE Profiling（`projects/sglang_moe_profiling/`）

只读引用 `/root/.cuda/sglang`，通过独立 GPU/端口跑 benchmark，不影响生产服务。

| 文件 | 用途 |
|------|------|
| `README.md` | Profiling checklist、Mega vs DeepEP 切换方式 |
| `ROADMAP.md` | 8 周选题路线（扩大 Mega 覆盖 / 融合 pre_dispatch / 系统报告） |
| `GPU_OCCUPIED.md` | GPU 被 SGLang 占满时仍可做的 benchmark 方案 |
| `bench_colocated.sh` | 与生产进程共享 GPU 的 dispatch 微基准 |
| `profile_live_sglang.sh` / `.py` | 对运行中服务 `/start_profile` + 负载（零额外模型） |
| `nsys_attach_scheduler.sh` | torch trace 不可用时的 Nsight attach fallback |
| `analyze_trace.py` | 从 chrome trace 汇总 MoE 相关 op |
| `qwen35_vs_mega_path.md` | 生产 Qwen 路径 vs Mega-MoE 对照 |
| `bench_dispatch_pipeline.py` | DeepEP vs naive all2all dispatch 计时 |
| `run_isolated_sglang_bench.sh` | 有空闲 GPU 时：隔离端口对比 backend |
| `profiling_log_template.md` | 记录 profiling 结果的表格模板 |

```bash
cd projects/sglang_moe_profiling
cp config.example.env local.env   # 编辑 BENCH_GPUS / BENCH_PORT
CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 bench_dispatch_pipeline.py
```

---

## 维护说明

本仓库 **`README.md` 需与目录内容保持同步**：新增/删除 `kernels/`、`projects/`、`mega-moe/`、`tilelang/` 等目录或重要文档时，应一并更新根目录 README 的目录树、表格与学习路线。
