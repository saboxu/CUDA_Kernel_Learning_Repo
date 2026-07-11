# CUDA Kernel Learning Repo

CUDA kernel 学习与练习仓库，包含两类内容：

- **`kernels/`**：面向做题/评测的算子实现，统一暴露 `extern "C" void solve(...)` 接口
- **`projects/`**：GEMM 优化、NVSHMEM 通信等更深入的学习与 benchmark 工程

所有 `kernels/` 实现仅依赖 CUDA Runtime，不使用 cuBLAS / CUTLASS 等外部库。

---

## 目录结构

```
CUDA_Kernel_Learning_Repo/
├── kernels/                  # 算子题解（可直接提交 solve 接口）
│   ├── batched_gemm.cu
│   ├── int8_gemm.cu
│   ├── speculative_decoding_verify.cu
│   └── token_embedding.cu
└── projects/                 # 学习 & benchmark 工程
    ├── thread_tile.cu        # Thread / Warp Tile GEMM（FP32/FP16/WMMA）
    ├── thread_tile_bench.cu
    ├── thread_tile_cutlass.cu
    ├── thread_tile_cublaslt.cu
    ├── nvshmem_*.cu          # NVSHMEM 通信 demo / 对比
    └── Makefile
```

---

## Kernels 一览

| 文件 | 算子 | 核心思路 |
|------|------|----------|
| `batched_gemm.cu` | Batched FP32 GEMM | Thread Tile + `blockIdx.z` 遍历 batch |
| `int8_gemm.cu` | INT8 量化矩阵乘 | int32 累加 `(A-z_A)(B-z_B)`，写回时再 float 缩放 + clamp |
| `speculative_decoding_verify.cu` | 投机解码 token 验证 | 每序列一线程，接受/拒绝 + adj 分布重采样 |
| `token_embedding.cu` | Token Embedding + LayerNorm | 每 `(b,t)` 一个 block，D 维 warp/block reduce |

### 接口签名

```cpp
// Batched GEMM: C[b] = A[b] @ B[b]
void solve(const float* A, const float* B, float* C,
           int BATCH, int M, int N, int K);

// INT8 GEMM with per-tensor quantization
void solve(const int8_t* A, const int8_t* B, int8_t* C,
           int M, int N, int K,
           float scale_A, float scale_B, float scale_C,
           int zero_point_A, int zero_point_B, int zero_point_C);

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
nvcc kernels/batched_gemm.cu test.cu -o test_batched_gemm
nvcc kernels/int8_gemm.cu test.cu -o test_int8_gemm
nvcc kernels/speculative_decoding_verify.cu test.cu -o test_spec_decode
nvcc kernels/token_embedding.cu test.cu -o test_token_embedding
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

## 通用设计模式

### 1. Thread Tile GEMM 模板

```
BM, BN, BK  →  block tile 大小
TM, TN      →  每个 thread 负责的 C 子块大小
block size  →  (BM/TM) × (BN/TN)，通常 256
```

K 循环固定四步：加载 smem → `__syncthreads` → 计算 accum → `__syncthreads`

### 2. Batched GEMM

在单 GEMM 基础上加第三维 grid：

```cpp
dim3 grid(CEIL(N, BN), CEIL(M, BM), BATCH);
A += batch_idx * M * K;
```

### 3. LayerNorm / Reduction

每个归一化单元（如一个 token）一个 block，block 内做 sum / sum-of-squares 归约，结果通过 shared memory 广播给所有 thread。

---

## 环境要求

- NVIDIA GPU + CUDA Toolkit（`nvcc`）
- `projects/thread_tile` 额外需要 cuBLAS、cuBLASLt；CUTLASS 路径见 `projects/Makefile`
- NVSHMEM 实验需要安装 NVSHMEM 并配置多卡环境

---

## 备注

- `kernels/` 中部分题目官方例题与量化公式在极端 scale 下可能数值不完全一致，实现以题面「int32 累加 + float 缩放」描述为准
- INT8 GEMM 边界 padding 需填 `zero_point`，不能填 0，否则 `(0 - z)` 会污染累加
- Thread Tile 写回 C 时注意索引：`(ty + row) * N + (tx + col)`，不是 `row * N + col`
