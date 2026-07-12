# DeepEP MoE Dispatch 全流程：Prologue → Dispatch → FFN → Combine

> 基于 DeepEP 源码阅读笔记，与 Mega-MoE（part1/part2）对照学习。  
> 主要文件：`DeepEP/deep_ep/include/deep_ep/impls/` 下  
> `dispatch_deterministic_prologue.cuh`、`dispatch.cuh`、`dispatch_copy_epilogue.cuh`、`combine.cuh`。

---

## 0. 全景：DeepEP 在 MoE EP 里干什么

Expert Parallel（EP）下，每个 token 要选 top-k 个 expert，expert 分布在不同 GPU rank 上。DeepEP 负责：

```text
① 预算 slot（Prologue，可选）
② 计数 + 同步（Dispatch 内 Notify Warps）
③ 发送 token 包（Dispatch Warps，push）
④ 接收端整理（dispatch_copy_epilogue）
⑤ Expert FFN（常规 grouped GEMM，Python 侧）
⑥ 加权汇回（Combine）
```

与 Mega-MoE 对比：

| | DeepEP | Mega-MoE |
|---|--------|----------|
| Kernel 数 | 多（Prologue + Dispatch + Epilogue + FFN + Combine） | 1 个 mega kernel fuse ①–④ + FFN + combine |
| 搬 hidden | **发送方 push**（TMA store 到远端 symm buffer） | **接收方 pull**（TMA load 远端） |
| slot 预算 | Prologue 或 dispatch 内 atomic | mega dispatch warps 内 atomic |

---

## 1. 核心数据结构

### 1.1 输入

```text
topk_idx[num_tokens, num_topk]   // 每个 token 选的 expert id
hidden[num_tokens, hidden]       // BF16/FP8 激活
topk_weights[num_tokens, num_topk]
```

Expert → Rank：`rank = expert / (num_experts / num_ranks)`。

### 1.2 Prologue 输出：`dst_buffer_slot_idx`

```text
dst_buffer_slot_idx[num_tokens, num_topk]
```

- **第一维**：token 下标  
- **第二维 k**：该 token **第 k 个** topk 选择（与 `topk_idx[t,k]` 同下标）  
- **值**：发到 **目标 rank recv buffer 的 slot**（编码为 `sender_rank * MAX + local_slot`）  
- **-1**：该 `(t,k)` **不触发额外一次发送**（同 token 同 rank 去重）

**发给哪个 rank** 不在此表里，仍由 `topk_idx[t,k] → expert → rank` 在 dispatch 时计算。

### 1.3 一个 token 包（Dispatch 搬运单位）

```text
TokenPacket = {
  hidden,           // 整份 token 向量
  SF,               // FP8 scale（可选）
  topk_idx[topk],   // 完整 topk，不是单个 expert
  topk_weights[topk],
  src_token_global_idx,
}
```

**关键**：hidden 按 **token** 一份；同 token 多个 topk 命中同一 rank 只 **push 一次**，但包内仍带 **全部 topk**。

---

## 2. Prologue：Deterministic 计算 `dst_buffer_slot_idx`

源码：`dispatch_deterministic_prologue.cuh`

目的：在 **dispatch 之前** 按固定顺序预算 slot，避免 dispatch 里 `atomicAdd` 抢位，顺序 **deterministic**（利于 CUDA graph / 调试）。

### 2.1 四阶段

```text
Phase 1  各 warp 本地 count（同 token 同 rank 去重）
Phase 2  SM 内汇总 → rank_count_buffer[sm, rank]；grid sync
Phase 3  跨 SM / warp 前缀和 → 每个 warp 对每个 rank 的起始 offset
Phase 4  再扫 token，递增 offset，写 dst_buffer_slot_idx[t,k]
```

### 2.2 Phase 1：本地 count

Grid：`kNumSMs` 个 block，每 block 多个 warp。Token 按 `global_warp_idx` 切分。

对每个 token 的每个 k：

1. `expert = topk_idx[t,k]` → `rank = expert / experts_per_rank`  
2. **去重**：同一 token 多个 k 映射同一 rank，只计 **1 次**（`is_unique` + `ptx::match`）  
3. `rank_count_warp_sum[rank] += 1`

源码片段（去重逻辑）：

```cpp
const auto is_unique = [&](const int& rank_idx) {
    return ((ptx::match(rank_idx) & token_mask) >> lane_idx) == 1;
};
// 只有 is_unique(rank) 的 lane 才 rank_count_warp_sum[rank] += 1
```

### 2.3 Phase 2：SM 内汇总 + Grid 屏障

```text
rank_count_buffer[sm_idx, rank] = sum_warp rank_count_warp_sum[rank]
cooperative_groups::this_grid().sync()
```

### 2.4 Phase 3：前缀和

- **跨 SM**：当前 SM 之前所有 SM 发给各 rank 的累计 → `rank_count_global_psum`  
- **SM 内跨 warp**：当前 warp 之前各 warp 的累计 → `rank_count_warp_psum[rank]`

得到：每个 **(SM, warp)** 对每个 **dst_rank** 的 **起始 slot**。

### 2.5 Phase 4：写 slot 表

再扫一遍 token：

```cpp
stored_dst_slot_idx = rank_count_warp_psum[rank]
                    + count_ones_before(same_rank_lanes, lane_idx);
value = sender_rank * kNumMaxTokensPerRank + stored_dst_slot_idx;
dst_buffer_slot_idx[t, k] = (deduped) ? value : -1;
// 每处理一批 rank，rank_count_warp_psum[rank] += popc(...)
```

### 2.6 手算例子（Prologue，rank0 → rank1）

设定：2 rank；rank0: exp0,1；rank1: exp2,3；topk=2。rank0 上 3 token：

| token | topk | 去重后发 rank1 |
|-------|------|----------------|
| t0 | exp0, exp2 | 1 次（k=1, exp2） |
| t1 | exp0, exp1 | 0 次 |
| t2 | exp2, exp3 | 1 次（两 expert 都在 r1，只计 1 次） |

**Prologue 写 rank1 的 slot：**

| (t,k) | → rank1 | dst_buffer_slot_idx |
|-------|---------|---------------------|
| t0,k1 | exp2→r1 | **0** |
| t0,k0 | exp0→r0 | （不写 r1 slot） |
| t2,k0 | 代表 r1 | **1** |
| t2,k1 | duplicate | **-1** |

rank1 recv buffer 来自 rank0 段：`slot0=t0 整包`，`slot1=t2 整包`。

---

## 3. Dispatch Kernel：Notify + Dispatch Warps

源码：`dispatch.cuh`  
Block 结构：`(kNumNotifyWarps + kNumDispatchWarps) * 32` 线程。

### 3.1 Notify Warps（计数与全局对齐）

**Stage 1 — 本地 count**

- 扫 token，对每个 expert `atomicAdd(expert_count[e])`  
- 对每个 **去重后** dst_rank `atomicAdd(rank_count[r])`

**Stage 2 — 全 grid 归约**

```text
ptx::red_add(workspace, (num_sms_arrived << 32) | count_value)
// 等 num_sms_arrived == kNumSMs → 得到全局 count
```

**Stage 3 — Prefix sum（SM0）**

| Warp | 方向 | 类型 | 输出 |
|------|------|------|------|
| warp0 | rank | inclusive | `psum_num_recv_tokens_per_scaleup_rank` |
| warp1 | expert | exclusive | `psum_num_recv_tokens_per_expert` |

- **Rank inclusive**：flat recv buffer 里，按 sender rank 切段  
- **Expert exclusive**：expand 布局里每个 local expert 段起始 offset  

可选：写到 **mapped host memory**，CPU poll 计数。

### 3.2 Dispatch Warps（发送 / push）

对每个 token（stride 跨 SM×warp）：

```text
1. TMA load hidden + SF + topk → smem (TokenPacket)
2. dst_rank = topk[k] → expert / experts_per_rank
3. slot:
     kReuseSlotIndices: 读 dst_buffer_slot_idx[t,k]（Prologue 预算）
     else:            atomicAdd(sender_counter[dst_rank])
4. TMA store → gin.get_sym_ptr(recv_buffer[slot], dst_rank)   // NVLink push
   或 RDMA gin.put(...)
5. gpu_barrier — 全员到达
6. cudaTriggerProgrammaticLaunchCompletion() → 触发 copy epilogue
```

**`-1` 的 slot**：该 lane 不发起 store；**不会丢 expert**——同 token 有效 lane 发出的 **整包** 已含全部 topk。

---

## 4. dispatch_copy_epilogue：接收端整理

源码：`dispatch_copy_epilogue.cuh`  
在 `cudaGridDependencySynchronize()` 之后运行，读 **已 push 到本地 buffer** 的数据。

### 4.1 主循环（flat 下标 i）

```text
num_recv_tokens = psum_rank[last]   // 或 CPU 传入

for i in 0 .. num_recv_tokens-1:
  ① 用 rank inclusive psum 定位：i 属于哪个 sender rank、段内 offset
  ② TMA load TokenPacket from buffer[sender][offset]
  ③ 对每个 k：若 expert ∈ local_expert_range → local_expert_id
  ④ expand: dst_tensor_idx = atomicAdd(psum_expert[e], 1)
     非 expand: dst_tensor_idx = i
  ⑤ TMA store hidden → recv_x[dst_tensor_idx]
  ⑥ 写 recv_sf, topk_weights, recv_src_metadata（给 combine 用）
```

### 4.2 完整例子（rank1 接收端）

rank1 local expert：**exp2**（expert0）、**exp3**（expert1）。

Notify 后 flat buffer（4 个包）：

| flat i | sender | offset | 包 | topk |
|--------|--------|--------|-----|------|
| 0 | rank0 | 0 | t0 | [exp0, exp2] |
| 1 | rank0 | 1 | t2 | [exp2, exp3] |
| 2 | rank1 | 0 | A | [exp2, exp3] |
| 3 | rank1 | 1 | B | [exp0, exp2] |

`rank_count = [2,2]` → inclusive psum = **[2, 4]**。

**逐 i 筛 local expert 并写 recv_x（expand）：**

| i | 包 | 写入 exp2 段 | 写入 exp3 段 |
|---|-----|-------------|-------------|
| 0 | t0 | H_t0 (k=1) | — |
| 1 | t2 | H_t2 (k=0) | H_t2 (k=1) |
| 2 | A | H_A (k=0) | H_A (k=1) |
| 3 | B | H_B (k=1) | — |

**统计结果：**

```text
exp2 段: [ H_t0, H_t2, H_A, H_B ]   → 4 个 token
exp3 段: [ H_t2, H_A ]              → 2 个 token
expert_count = [4, 2]
exclusive psum = [0, 4]
```

同一 hidden（如 H_t2）可同时出现在 **两个 expert 段**——FFN 各算一次，combine 再按 weight 加。

### 4.3 recv_src_metadata（combine 寻址）

每条 flat 记录 i 写：

```text
metadata[i][0] = src_token_global_idx
metadata[i][1] = sender_rank * topk + master_k
metadata[i][2+k] = dst_tensor_idx   (expand 模式)
```

---

## 5. Expert FFN（常规）

epilogue 输出 **`recv_x`**（+ `recv_sf`），layout 由 `kDoExpand` 决定：

```text
expand:   [ expert0 段 | expert1 段 | ... ]   // grouped GEMM
非 expand: [ num_recv_tokens, hidden ]       // flat
```

**FFN 做什么：**

```text
out_e = Expert_e( recv_x[expert e 段] )    // 常规 MLP / grouped GEMM
```

- 输入：hidden（+ FP8 时 SF）  
- **topk_weights 通常不在 FFN 内乘**，留到 combine  
- 每个 expert 一套权重，batch = 分到该 expert 的 token 数  

DeepEP 本身不包含 FFN kernel；SGLang 侧用 DeepGEMM / Triton grouped MoE 等。

---

## 6. Combine：加权汇回原 token

源码：`combine.cuh`、`combine_reduce_epilogue.cuh`

```text
对每个原 token（跨 rank）:
  output[token] = Σ_k  topk_weight[k] * ExpertOutput[ metadata 指向的行 ]
```

Dispatch Warps **反向**通信：读 expert 输出 + metadata，TMA/RDMA 写回 **源 token 所在 rank**，做 **weighted reduce**。

要点：

- 用 epilogue 存的 **src_token_global_idx** 找回「哪个 token」  
- 用 **topk_weights** 加权  
- expand 布局下通过 **metadata[2+k]** 找 expert 输出行  

Combine kernel 启动前会 `gpu_barrier` 确保远端 buffer 可用，再按 metadata 把各 rank 的 expert 输出 **push 回** 源 token 所在 rank。

---

## 7. 端到端数据流（一张图）

```text
rank0 tokens + topk
        │
        ▼
┌─ Prologue ──────────────────────────────┐
│ dst_buffer_slot_idx: 预算远端 slot       │
│ 同 token 同 rank → -1                   │
└─────────────────────────────────────────┘
        │
        ▼
┌─ dispatch_impl ─────────────────────────┐
│ Notify: count → red_add → psum          │
│ Dispatch: TMA load 包 → TMA store 远端   │
│ gpu_barrier → trigger epilogue            │
└─────────────────────────────────────────┘
        │
        ▼ (各 rank 本地 buffer 已有数据)
┌─ dispatch_copy_epilogue ────────────────┐
│ flat i 遍历 → load 包 → 筛 local expert  │
│ scatter → recv_x (expand) + metadata    │
└─────────────────────────────────────────┘
        │
        ▼
┌─ Expert FFN ────────────────────────────┐
│ grouped GEMM per local expert           │
└─────────────────────────────────────────┘
        │
        ▼
┌─ combine_impl ──────────────────────────┐
│ 按 metadata + weight 汇回原 token       │
└─────────────────────────────────────────┘
```

---

## 8. 与 Mega-MoE 对照速查

| 阶段 | DeepEP | Mega-MoE |
|------|--------|----------|
| slot 预算 | Prologue `dst_buffer_slot_idx` | dispatch warps atomic + index 表 |
| 计数 sync | Notify `red_add` + psum | `grid_sync` + recv_count broadcast |
| 搬 hidden | Dispatch **push** | Pull **load** 远端 |
| 接收整理 | copy epilogue | pull → L1 pool |
| 量化预处理 | dispatch 内 / 外部 | `pre_dispatch`（BF16→FP8） |
| FFN | 独立 kernel | WGMMA L1/L2 同 kernel |
| combine | combine kernel | mega epilogue |

**注意**：Mega 的 `pre_dispatch` 是 **BF16→FP8 + buf layout**，**不是** DeepEP Prologue 的 slot 预算；Prologue 对应 Mega **kernel 内 dispatch 段**。

---

## 9. 源码索引

| 阶段 | 文件 |
|------|------|
| Prologue | `DeepEP/.../dispatch_deterministic_prologue.cuh` |
| Dispatch Notify/Dispatch | `DeepEP/.../dispatch.cuh` |
| Copy Epilogue | `DeepEP/.../dispatch_copy_epilogue.cuh` |
| Combine | `DeepEP/.../combine.cuh` |
| Python 入口 | `DeepEP/deep_ep/buffers/`（`low_latency_dispatch` 等） |

---

## 10. 相关阅读

- [part1_overview_and_dispatch.md](./part1_overview_and_dispatch.md) — Mega dispatch  
- [part2_pull_symm_memory_and_wgmma.md](./part2_pull_symm_memory_and_wgmma.md) — Mega pull + WGMMA  
- [../projects/sglang_moe_profiling/qwen35_vs_mega_path.md](../projects/sglang_moe_profiling/qwen35_vs_mega_path.md) — 生产路径 vs Mega  
- [../projects/sglang_moe_profiling/](../projects/sglang_moe_profiling/README.md) — dispatch 微基准（colocated）
