"""TileLang GEMM 学习示例：从 naive 到 tiled。

运行方式（需要 tilelang + CUDA）:
    source /root/.cuda/sglang/venv/bin/activate
    python tilelang/gemm.py
"""

import tilelang
import tilelang.language as T
import torch


def matmul_naive(M, N, K, dtype="float16", accum_dtype="float32"):
    """Level 3: 每个 block 计算 C 的一个元素，逻辑最直观但性能最差。"""

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), accum_dtype),
    ):
        # grid(M, N)，每个 block 负责 C[i, j] 一个元素
        for i in T.thread_binding(0, M, thread="blockIdx.x"):
            for j in T.thread_binding(0, N, thread="blockIdx.y"):
                acc = T.alloc_var(accum_dtype)
                acc = 0.0
                for k in T.serial(0, K):
                    acc = acc + T.cast(A[i, k], accum_dtype) * T.cast(B[k, j], accum_dtype)
                C[i, j] = acc

    return main


def matmul_tiled(
    M,
    N,
    K,
    block_M=128,
    block_N=128,
    block_K=32,
    dtype="float16",
    accum_dtype="float32",
    num_stages=3,
    num_threads=128,
):
    """Level 2: block tile + shared memory + T.gemm，TileLang 推荐写法。"""

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(
            T.ceildiv(N, block_N),
            T.ceildiv(M, block_M),
            threads=num_threads,
        ) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)

            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                for k, j in T.Parallel(block_K, block_N):
                    B_shared[k, j] = B[ko * block_K + k, bx * block_N + j]
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def matmul_opt(
    M,
    N,
    K,
    BM=64,
    BN=64,
    BK=32,
    TM=4,
    TN=4,
    dtype="float16",
    accum_dtype="float32",
):
    """Level 3: Thread Tile GEMM，手写加载/同步/乘加。

    加载阶段用线性化线程号 tid 对 As/Bs 做步长协作搬运，
    不再要求 BK == BN//TN（例如 BK=32 时仍可用 16x16=256 线程）。
    """
    assert BM % TM == 0 and BN % TN == 0, "BM/BN must be divisible by TM/TN"

    num_ti = BM // TM
    num_tj = BN // TN
    num_threads = num_ti * num_tj
    a_elems = BM * BK
    b_elems = BK * BN

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), accum_dtype),
    ):
        with T.Kernel(
            T.ceildiv(M, BM),
            T.ceildiv(N, BN),
            threads=(num_ti, num_tj),
        ) as (i, j):
            ti = T.get_thread_binding(0)
            tj = T.get_thread_binding(1)
            tid = ti * num_tj + tj

            As = T.alloc_shared((BM, BK), dtype)
            Bs = T.alloc_shared((BK, BN), dtype)
            acc = T.alloc_fragment((TM, TN), accum_dtype)

            T.clear(acc)

            for k in T.serial(0, T.ceildiv(K, BK)):
                # 协作加载 A tile：tid, tid+num_threads, ...
                for idx in T.serial(tid, a_elems, num_threads):
                    a_row = idx // BK
                    a_col = idx % BK
                    As[a_row, a_col] = A[i * BM + a_row, k * BK + a_col]

                # 协作加载 B tile
                for idx in T.serial(tid, b_elems, num_threads):
                    b_row = idx // BN
                    b_col = idx % BN
                    Bs[b_row, b_col] = B[k * BK + b_row, j * BN + b_col]

               R

                # 每个线程累加自己的 TM x TN 子块
                for kk in T.serial(0, BK):
                    for mi in T.serial(0, TM):
                        for ni in T.serial(0, TN):
                            acc[mi, ni] += (
                                T.cast(As[ti * TM + mi, kk], accum_dtype)
                                * T.cast(Bs[kk, tj * TN + ni], accum_dtype)
                            )

                T.tvm_storage_sync("shared")

            for mi in T.serial(0, TM):
                for ni in T.serial(0, TN):
                    C[i * BM + ti * TM + mi, j * BN + tj * TN + ni] = acc[mi, ni]

    return main


def _verify(name: str, kernel, a: torch.Tensor, b: torch.Tensor, rtol=1e-2, atol=1e-2):
    c = kernel(a, b)
    ref = (a.float() @ b.float()).to(c.dtype)
    torch.testing.assert_close(c, ref, rtol=rtol, atol=atol)
    print(f"[{name}] correctness OK, max diff = {(c.float() - ref.float()).abs().max().item():.4e}")


def _bench(name: str, kernel, a: torch.Tensor, b: torch.Tensor, warmup=10, rep=50):
    for _ in range(warmup):
        kernel(a, b)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(rep):
        kernel(a, b)
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / rep
    print(f"[{name}] latency = {ms:.3f} ms")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run this example.")

    M, N, K = 1024, 1024, 1024
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)

    naive_func = matmul_naive(M, N, K)
    naive_kernel = tilelang.compile(naive_func, out_idx=[2], target="cuda")
    _verify("naive", naive_kernel, a, b)

    tiled_func = matmul_tiled(M, N, K)
    tiled_kernel = tilelang.compile(tiled_func, out_idx=[2], target="cuda")
    _verify("tiled", tiled_kernel, a, b)

    # BK=32，验证通用加载路径（不要求 BK == 线程 grid 宽度 16）
    opt_func = matmul_opt(M, N, K, BK=32)
    opt_kernel = tilelang.compile(opt_func, out_idx=[2], target="cuda")
    _verify("opt (BK=32)", opt_kernel, a, b)

    _bench("naive", naive_kernel, a, b, warmup=3, rep=10)
    _bench("tiled", tiled_kernel, a, b)
    _bench("opt (BK=32)", opt_kernel, a, b)


if __name__ == "__main__":
    main()
