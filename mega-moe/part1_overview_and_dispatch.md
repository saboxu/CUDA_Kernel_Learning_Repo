# Mega-MoE 代码导读（上篇）：架构、Dispatch 与 Naive MoE 对照

> 基于 DeepGEMM `sm90_fp8_mega_moe.cuh`（Hopper SM90）与 SGLang Mega-MoE 路径整理。  
> 下篇见 [part2_pull_symm_memory_and_wgmma.md](./part2_pull_symm_memory_and_wgmma.md)。

---

## 一、Mega-MoE 是什么

传统 MoE 推理往往拆成多个 kernel + 多次 `dist.all_to_all`：

1. Router 算 topk  
2. 统计 send_count  
3. All-to-All 交换 count  
4. 分配 recv buffer  
5. All-to-All 交换 token 数据  
6. Expert FFN（gate_up + SwiGLU + down）  
7. All-to-All 把结果发回  
8. topk 加权合并  

**Mega-MoE** 把这些阶段 **熔进一个 kernel**（SM100 上还有 FP4 等扩展），在单卡内用 **NVLink 对称内存 + TMA + WGMMA** 完成跨 rank 通信与计算 overlap。

文件头注释里的五段流水线：

```
Dispatch pull → TMA load → WGMMA → Epilogue → Combine
```

---

## 二、Rank、SM、Expert 是什么关系

| 概念 | 含义 |
|------|------|
| **rank** | 参与 Expert Parallelism 的 **一块 GPU**（一机多卡 = 多 rank） |
| **SM** | GPU 上的一个 Streaming Multiprocessor；Mega kernel 通常 **每 SM 一个 block** |
| **kNumExpertsPerRank** | `总 expert 数 / rank 数`，每个 rank 存一部分 expert 权重 |

全局 expert 编号与 rank 的映射：

```
dst_rank_idx   = expert_idx / kNumExpertsPerRank
local_expert   = expert_idx % kNumExpertsPerRank
```

例：`kNumExpertsPerRank = 4`

```
rank 0: global expert  0..3  →  local 0..3
rank 1: global expert  4..7  →  local 0..3
```

**Token 在哪、Expert 在哪要分开**：token 可在任意 rank；gating 后若 expert 在别的 rank，就 dispatch 过去；目标 rank 用 **本地 expert 编号** 索引权重和 recv 表。

---

## 三、Warp 分工

Kernel 入口：

```cpp
const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
```

设 `N = kNumDispatchWarps`，`kNumNonEpilogueThreads == 128` 时 TMA 占 4 warp（2 干活 + 2 占位）：

| Warp | 角色 | 代码分支（约） |
|------|------|----------------|
| 0 .. N-1 | **Dispatch**：计数、写索引、NVLink pull | `if (warp_idx < kNumDispatchWarps)` → **458** |
| N | **TMA Load A + SFA** | `else if (warp_idx == kNumDispatchWarps)` → **725** |
| N+1 | **TMA Load B**（不搬 weight SF） | `else if (warp_idx == kNumDispatchWarps + 1)` → **827** |
| N+2, N+3 | **空闲**（参与 warpgroup reg dec） | **869** |
| N+4 .. end | **Math Warpgroups**：WGMMA + epilogue + combine | **875** |

Init 阶段（**359–386**）：warp0 清 expert 计数，warp1 init dispatch barrier，warp2 init full/empty/combine barrier。

---

## 四、`read_topk_idx`：并行遍历 token × topk

Dispatch 里的局部 lambda（**463–477**）：

```cpp
const auto read_topk_idx = [&](const auto& process) {
    for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
         i < num_tokens;
         i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
        if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
            expert_idx = __ldg(input_topk_idx_buffer + i * kNumTopk + lane_idx);
            if (expert_idx >= 0)
                process(i * kNumTopk + lane_idx, expert_idx);
        }
        __syncwarp();
    }
};
```

- `kNumTokensPerWarp = 32 / kNumTopk`  
- `lane_idx / kNumTopk`：本轮第几个 token  
- `lane_idx % kNumTopk`：该 token 的第几个 topk 槽  

调用两次：第一次 **计数**（479–482），第二次 **写索引**（494–501）。

---

## 五、Dispatch metadata 流水线（485–532）

### 5.1 Step1：统计 send_count + 抢起始 slot

```cpp
// 计数
atomicAdd_block(smem_expert_count + expert_idx, 1);

// 全局 atomic
send_value = (1ull << 32) | local_count;
smem[i] = atomic_add(expert_send_count_ptr(i), send_value) 的低32位;
```

64 位打包：低 32 位 = token 数；高 32 位每 SM +1。  
**旧值低 32 位** = 本 SM 在该 expert 的 **起始 slot**。

### 5.2 Step2：写索引到远端

```cpp
dst_rank_idx = expert_idx / kNumExpertsPerRank;
dst_slot_idx = atomicAdd_block(smem_expert_count + expert_idx, 1);
dst_ptr = get_src_token_topk_idx_ptr(local_expert, sym_buffer.rank_idx, dst_slot_idx);
*sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
```

目标 rank 由 **`map(..., dst_rank_idx)`** 指定，不在表的三维下标里。表 layout：`[local_expert][source_rank][slot]`。

### 5.3 grid_sync、SM0 广播、NVLink barrier

- **503–506**：本 GPU 所有 SM 写完索引  
- **508–521**：SM0 写 recv_count 到各远端 rank  
- **524–528**：`nvlink_barrier`  

对应 naive MoE 的 **count 统计** 与 **all_to_all(count)**。

---

## 六、与 Naive MoE 流程对照

| Naive 步骤 | Mega-MoE |
|------------|----------|
| Step2 count | **479–492** per-expert send_count |
| Step3 all_to_all(count) | **508–528** |
| Step4 分配 recv | 预分配 L1 pool；`fetch_expert_recv_count` |
| Step5 数据 all_to_all | **533+** NVLink pull（下篇详述） |
| Step6 expert_ffn | **877–1796** L1/L2 WGMMA |
| Step7 结果 all_to_all | **1755** L2 NVLink scatter |
| Step8 weighted_sum | L1 已 × weight；**1852+** COMBINE 累加 |

---

## 七、L1 Linear1 与 L2 Linear2

MoE expert FFN（SwiGLU）：

```
hidden ──[L1: gate_up]──► gate|up ── SwiGLU ──► intermediate
intermediate ──[L2: down]──► hidden
```

| 阶段 | 权重 | 默认形状 | Epilogue |
|------|------|----------|----------|
| **Linear1** | l1_weights | K=hidden, N=2×intermediate | SwiGLU × weight → FP8 |
| **Linear2** | l2_weights | K=intermediate, N=hidden | BF16 → combine scatter |

Scheduler：`BlockPhase::Linear1` / `Linear2`（`mega_moe.cuh`），先 wave 内 L1 blocks，再 L2 blocks。

---

## 八、同步原语速查

### 8.1 `__syncwarp` vs `__syncthreads` vs `bar.sync`

| 原语 | 范围 | 用途 |
|------|------|------|
| `__syncwarp()` | 1 warp | TMA elect_one、pull、topk |
| `__syncthreads()` | 整个 block | init 后一次（**387**） |
| `ptx::sync_aligned` | block 内前 N 个 dispatch thread | Dispatch 阶段协作 |
| mbarrier full/empty | TMA ↔ Math | smem pipeline |
| `warpgroup_arrive` | 4 warp | 发 WGMMA 前 |

### 8.2 `full_barriers` / `empty_barriers`

| 屏障 | wait | arrive | 语义 |
|------|------|--------|------|
| **full** | Math | TMA `arrive_and_expect_tx` | smem 满了，可读 |
| **empty** | TMA | Math | smem 空了，可覆盖 |

`init(2)` on full：A+SFA warp 与 B warp 各 arrive 一次。

---

## 九、端到端数据流

```
[Kernel 外] topk
    ↓
Dispatch: 计数 → slot → 写索引 → grid_sync → 广播 count → nvlink_barrier
    ↓
Dispatch: pull → l1 pool（下篇）
    ↓
TMA: A/B → smem（full/empty）
    ↓
Math: WGMMA L1 → SwiGLU → L2 → scatter
    ↓
COMBINE → y
```

---

## 十、代码索引（上篇）

| 主题 | 约略行号 |
|------|----------|
| Pipeline 注释 | 108–123 |
| Init barriers | 359–386 |
| read_topk_idx | 463–477 |
| send_count + slot | 479–501 |
| grid_sync | 503–506 |
| SM0 广播 | 508–521 |
| Pull 入口 sync | 531 |
| TMA A/B | 725–867 |
| process_math_block | 903–1770 |
| COMBINE | 1798–1925 |

---

## 结语

上篇建立 **「MoE 通信 + GEMM 在 kernel 里哪一段」** 的地图。读代码时带两个问题：**数据在哪个 rank 的哪块 buffer？当前 warp 是生产者还是消费者？**
