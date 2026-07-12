# Mega-MoE 代码导读（下篇）：Pull、对称内存与 WGMMA Pipeline

> 接续 [part1_overview_and_dispatch.md](./part1_overview_and_dispatch.md)。  
> 本篇：索引表与 Pull、对称内存 / rendezvous、L1 pool 握手、round-robin、process_math_block。

---

## 一、索引表写 vs Pull 读

### 1.1 写入（494–501）

```cpp
dst_rank_idx = expert_idx / kNumExpertsPerRank;
dst_slot_idx = atomicAdd_block(smem_expert_count + expert_idx, 1);

dst_ptr = get_src_token_topk_idx_ptr(
    expert_idx % kNumExpertsPerRank,  // local_expert
    sym_buffer.rank_idx,              // source_rank（发送方）
    dst_slot_idx);                    // slot

*sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
```

| 维度 | 写入变量 | Pull 变量 |
|------|----------|-----------|
| `[local_expert]` | `expert % kNumExpertsPerRank` | `current_expert_idx` |
| `[source_rank]` | `sym_buffer.rank_idx` | `current_rank_in_expert_idx` |
| `[slot]` | `dst_slot_idx` | `token_idx_in_rank` |

**目标 rank** 不在表内，由 `sym_buffer.map(ptr, dst_rank_idx)` 指定。

### 1.2 数据流简图

```
rank0 写: map(表[1][0][k], dst_rank=1) → rank1 的 workspace

rank1 pull: 读 表[1][0][k] → map(input_token[...], src_rank=0) → TMA load
```

---

## 二、对称内存与 rendezvous

### 2.1 对称内存

各 rank：**同 layout、不同 base**。

```python
# deep_gemm/mega/__init__.py
buffer = symm_mem.empty(num_bytes, dtype=torch.int8, device='cuda')
handle = symm_mem.rendezvous(buffer, group=group)
# kernel: handle.buffer_ptrs
```

```cpp
// sym_buffer.cuh
offsets[i] = peer_base[i] - local_base;
map(ptr, dst) = ptr + offsets[dst];
```

≈ NVSHMEM 对称堆：`map` ≈ `nvshmem_ptr`。

### 2.2 Rendezvous

**集体握手、交换各 rank buffer 的 GPU 物理地址**，建立 P2P/NVLink 寻址。  
发生在 **启动时 setup**，不是 kernel 里传 token。之后 `group.barrier()` 保证全员就绪。

### 2.3 为何不用 `nvshmem_float_p`

| 操作 | Mega-MoE |
|------|----------|
| 小 metadata | `*map(ptr, dst) = val` |
| 大块 token | TMA load/store 从 mapped 地址 |
| 同步 | `nvlink_barrier`、mbarrier |

rendezvous 后直接 `*` / TMA 合法，不依赖 NVSHMEM 库 API。

---

## 三、Dispatch 与 Math 对齐（531 / 901）

同一 barrier：`kDispatchWithEpilogueBarrierIdx`。

| 侧 | 行号 | 时机 |
|----|------|------|
| Dispatch | 531 | pull **前** |
| Math | 901 | `for_each_block` **前** |

共享 `l1_token_buffer`、`l1_arrival_count` 等。对齐后：

- Dispatch **开始填** L1 pool  
- Math **开始等/读** pool（按 M-block，不必等全部 pull 完）

**676 ↔ 1809**：结束配对，Math 完成后 Dispatch 才可清 workspace。

---

## 四、Pull Token 详解（533–673）

对应 naive **Step5 数据 all_to_all**；实现为 **接收方主动 pull**。

### 4.1 资源

```cpp
pull_buffer = smem_send_buffers[warp_idx];
pull_mbarrier = dispatch_barriers[warp_idx];
scheduler.fetch_expert_recv_count();
```

### 4.2 工作分配

```cpp
for (token_idx = sm_idx * kNumDispatchWarps + warp_idx;
     ;
     token_idx += kNumSMs * kNumDispatchWarps)
```

`token_idx` = 本 rank 全部 received token 的全局序号（跨 expert）。

### 4.3 按 expert 分段（548–567）

例：expert0→100，expert1→10，expert2→30：

```
token_idx  0..99    → expert0
          100..109  → expert1
          110..139  → expert2
```

- `token_idx_in_expert = token_idx - expert_start_idx`  
- `pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert`  
- 换 expert 时加载 `stored_rank_count[j]` = rank j 给当前 expert 发几个  

### 4.4 Round-robin（569–612）

**目的**：pool 内 token 在源 rank 间交替，利于 NVLink/GEMM。

**例**：rank0→3，rank1→5，rank2→2

| pool 序号 | source | slot |
|-----------|--------|------|
| 0–5 | 0,1,2 各 2 | 0,1 |
| 6–7 | rank0, rank1 | 2 |
| 8–9 | rank1 | 3,4 |

**`offset`**：跳过完整轮次后 `offset += length`，表示下一 token 从 slot `offset` 开始。

**`token_idx_in_expert = 7`**：

1. 第 1 轮 6 个 → `slot_idx=1`, `offset=2`  
2. 第 2 轮 → rank1, `token_idx_in_rank=2`  
3. 查 `表[local][1][2]`

### 4.5 搬运与通知 Math

```
① TMA load: 远端 input_token[src_token_idx] → smem
② copy SF → l1_sf_buffer
③ topk_weight → l1_topk_weights_buffer
④ TMA store → l1_token_buffer[pool_token_idx]
⑤ TokenSrcMetadata {rank, token, topk}
⑥ l1_arrival_count++  → Math spin 后 TMA load A
```

---

## 五、process_math_block 与 WGMMA

### 5.1 结构

```
setup（valid_m、warpgroup smem offset）
  ↓
K loop: full.wait → scale → WGMMA → empty.arrive → 融合 scale
  ↓
Epilogue: L1 SwiGLU×weight+FP8 / L2 BF16 scatter
```

### 5.2 WGMMA 五步协议

```cpp
warpgroup_fence_operand(accum[i]);
warpgroup_arrive();              // wgmma.fence.sync.aligned
for (k) WGMMA::wgmma(...);
warpgroup_commit_batch();        // 必须：否则 wait 无批次可等
warpgroup_wait<0>();
empty_barriers[stage]->arrive();
```

| 步骤 | 作用 |
|------|------|
| `fence_operand` | 寄存器对 WGMMA 可见 |
| `arrive` | warpgroup 对齐；smem 读须在此前 |
| `commit_batch` | 划定异步 WGMMA 批次 |
| `wait<0>` | 等该批完成 |

### 5.3 full / empty 与 WGMMA 分工

- **full/empty**：TMA 写 smem ↔ Math 读 smem  
- **commit/wait**：WGMMA 算完 ↔ 读 accum / release stage  

---

## 六、单 token 生命周期

```
[写] rank0 → map 写 rank1 表[local=1][src=0][slot=k]

[Pull] rank1 round-robin → 表[1][0][k] → TMA 从 rank0 拉
       → l1 pool[pool_idx], metadata, arrival_count++

[Math] L1 WGMMA → SwiGLU×weight → L2 → scatter 回源 rank

[Combine] topk 累加 → y
```

---

## 七、易混点速查

| 问题 | 答案 |
|------|------|
| 表里有 dst_rank 吗？ | 无；`map(..., dst_rank)` |
| `offset` in round-robin | 已跳过轮次累加的 slot 起点 |
| rendezvous vs nvlink_barrier | setup vs kernel 内握手 |
| 531 为何对齐 Math | 同时启动 pool 生产/消费 |
| commit 能省吗？ | 不能 |

---

## 八、代码索引（下篇）

| 主题 | 行号 |
|------|------|
| 写索引 + map | 494–501 |
| Pull sync | 531 |
| Pull 循环 | 533–673 |
| expert 分段 | 548–567 |
| round-robin | 569–612 |
| Math sync | 901 |
| process_math_block | 903–1770 |
| L2 scatter | 1755–1765 |
| COMBINE | 1798–1925 |

---

## 结语

下篇回答 **表、对称内存、pool、GEMM pipeline 如何咬合**。读 Pull 带三问：**查哪格表？map 到哪台 rank？pool 第几行？** 读 Math 带两问：**full/empty 哪 stage？WGMMA commit 了吗？**
