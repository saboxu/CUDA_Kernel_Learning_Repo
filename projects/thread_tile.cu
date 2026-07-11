#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mma.h>

#include "thread_tile_cutlass.h"
#include "thread_tile_cublaslt.h"

#define CEIL(x, y) (((x) + (y) - 1) / (y))
#define WARPSIZE 32
#define CP_ASYNC_BYTES 16

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define CP_ASYNC_ENABLED 1
#else
#define CP_ASYNC_ENABLED 0
#endif

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if CP_ASYNC_ENABLED
    uint32_t smem_int = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_int), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if CP_ASYNC_ENABLED
    asm volatile("cp.async.commit_group;\n");
#endif
}

__device__ __forceinline__ void cp_async_wait_group_0() {
#if CP_ASYNC_ENABLED
    asm volatile("cp.async.wait_group 0;\n");
#endif
}

__device__ __forceinline__ void cp_async_wait_group_1() {
#if CP_ASYNC_ENABLED
    asm volatile("cp.async.wait_group 1;\n");
#endif
}

// XOR swizzle for 128-bit smem accesses (reduces bank conflicts for ldmatrix)
template <int BK_OR_BN>
__device__ __forceinline__ int swizzle_col(int row, int col) {
    constexpr int shift = (BK_OR_BN >= 32) ? 4 : 3;
    return col ^ ((row & 7) << shift);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t regs[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
                 : "r"(smem));
#else
    (void)regs;
    (void)smem_ptr;
#endif
}

template <typename Frag>
__device__ __forceinline__ void load_frag_ldmatrix(Frag& frag, const half* smem_ptr) {
    uint32_t* regs = reinterpret_cast<uint32_t*>(&frag);
    ldmatrix_x4(regs, smem_ptr);
}

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = call;                                                 \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err));                                   \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t err = call;                                              \
        if (err != CUBLAS_STATUS_SUCCESS) {                                     \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__,  \
                    (int)err);                                                  \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

using namespace nvcuda;

// ---------------------------------------------------------------------------
// Thread Tile GEMM (FP32)
// ---------------------------------------------------------------------------
template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void sgemm_thread_tile(float* A, float* B, float* C, int M, int N, int K) {
    constexpr int A_F4_PER_ROW = BK / 4;
    constexpr int B_F4_PER_ROW = BN / 4;

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int block_row_thread = BN / TN;
    int tx = (threadIdx.x % block_row_thread) * TN;
    int ty = (threadIdx.x / block_row_thread) * TM;

    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    A = &A[by * BM * K];
    B = &B[bx * BN];
    C = &C[by * BM * N + bx * BN];

    float4* As4 = reinterpret_cast<float4*>(As);
    float4* Bs4 = reinterpret_cast<float4*>(Bs);

    float accum[TM][TN] = {0.0f};
    for (int k = 0; k < K; k += BK) {
        {
            int a_f4 = threadIdx.x;
            int row = a_f4 / A_F4_PER_ROW;
            int col = (a_f4 % A_F4_PER_ROW) * 4;
            As4[a_f4] = *reinterpret_cast<const float4*>(A + row * K + col);
        }
        {
            int b_f4 = threadIdx.x;
            int row = b_f4 / B_F4_PER_ROW;
            int col = (b_f4 % B_F4_PER_ROW) * 4;
            Bs4[b_f4] = *reinterpret_cast<const float4*>(B + row * N + col);
        }
        __syncthreads();

        A += BK;
        B += BK * N;

        for (int row = 0; row < TM; row++) {
            for (int col = 0; col < TN; col++) {
                for (int i = 0; i < BK; i++) {
                    accum[row][col] += As[(ty + row) * BK + i] * Bs[i * BN + (tx + col)];
                }
            }
        }
        __syncthreads();
    }

    for (int row = 0; row < TM; row++) {
        float4 out0 = {accum[row][0], accum[row][1], accum[row][2], accum[row][3]};
        float4 out1 = {accum[row][4], accum[row][5], accum[row][6], accum[row][7]};
        float* c_row = C + (ty + row) * N + tx;
        reinterpret_cast<float4*>(c_row)[0] = out0;
        reinterpret_cast<float4*>(c_row)[1] = out1;
    }
}

// ---------------------------------------------------------------------------
// Warp Tile GEMM (FP32)
// ---------------------------------------------------------------------------
template <const int BM, const int BN, const int BK, const int row_stride_a, const int row_stride_b>
__device__ void load_from_gmem_fp32(int num_cols_b, int num_cols_a, const float* matrix_a,
                                    const float* matrix_b, float* tile_a, float* tile_b,
                                    int inner_row_a, int inner_col_a, int inner_row_b,
                                    int inner_col_b) {
    for (uint offset = 0; offset + row_stride_a <= BM; offset += row_stride_a) {
        const float4 tmp_a = reinterpret_cast<const float4*>(
            &matrix_a[(inner_row_a + offset) * num_cols_a + inner_col_a * 4])[0];
        tile_a[(inner_col_a * 4 + 0) * BM + inner_row_a + offset] = tmp_a.x;
        tile_a[(inner_col_a * 4 + 1) * BM + inner_row_a + offset] = tmp_a.y;
        tile_a[(inner_col_a * 4 + 2) * BM + inner_row_a + offset] = tmp_a.z;
        tile_a[(inner_col_a * 4 + 3) * BM + inner_row_a + offset] = tmp_a.w;
    }

    for (uint offset = 0; offset + row_stride_b <= BK; offset += row_stride_b) {
        reinterpret_cast<float4*>(&tile_b[(inner_row_b + offset) * BN + inner_col_b * 4])[0] =
            reinterpret_cast<const float4*>(
                &matrix_b[(inner_row_b + offset) * num_cols_b + inner_col_b * 4])[0];
    }
}

template <const int BM, const int BN, const int BK, const int WM, const int WN, const int WMITER,
          const int WNITER, const int WSUBM, const int WSUBN, const int TM, const int TN>
__device__ void process_warp_tile(float* register_m, float* register_n, float* thread_results,
                                  const float* tile_a, const float* tile_b, const uint warp_row,
                                  const uint warp_col, const uint thread_row_in_warp,
                                  const uint thread_col_in_warp) {
    for (uint dot_idx = 0; dot_idx < BK; ++dot_idx) {
        for (uint wsub_row_idx = 0; wsub_row_idx < WMITER; ++wsub_row_idx) {
            for (uint i = 0; i < TM; ++i) {
                register_m[wsub_row_idx * TM + i] =
                    tile_a[(dot_idx * BM) + warp_row * WM + wsub_row_idx * WSUBM +
                           thread_row_in_warp * TM + i];
            }
        }
        for (uint wsub_col_idx = 0; wsub_col_idx < WNITER; ++wsub_col_idx) {
            for (uint i = 0; i < TN; ++i) {
                register_n[wsub_col_idx * TN + i] =
                    tile_b[(dot_idx * BN) + warp_col * WN + wsub_col_idx * WSUBN +
                           thread_col_in_warp * TN + i];
            }
        }
        for (uint wsub_row_idx = 0; wsub_row_idx < WMITER; ++wsub_row_idx) {
            for (uint wsub_col_idx = 0; wsub_col_idx < WNITER; ++wsub_col_idx) {
                for (uint res_idx_m = 0; res_idx_m < TM; ++res_idx_m) {
                    for (uint res_idx_n = 0; res_idx_n < TN; ++res_idx_n) {
                        thread_results[(wsub_row_idx * TM + res_idx_m) * (WNITER * TN) +
                                       (wsub_col_idx * TN) + res_idx_n] +=
                            register_m[wsub_row_idx * TM + res_idx_m] *
                            register_n[wsub_col_idx * TN + res_idx_n];
                    }
                }
            }
        }
    }
}

template <const int BM, const int BN, const int BK, const int WM, const int WN, const int WNITER,
          const int TM, const int TN, const int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS)
    sgemm_warp_tile(float* A, float* B, float* C, int M, int N, int K) {
    const uint block_row = blockIdx.y;
    const uint block_col = blockIdx.x;
    const uint warp_idx = threadIdx.x / WARPSIZE;
    const uint warp_col = warp_idx % (BN / WN);
    const uint warp_row = warp_idx / (BN / WN);

    constexpr uint WMITER = (WM * WN) / (WARPSIZE * TM * TN * WNITER);
    constexpr uint WSUBM = WM / WMITER;
    constexpr uint WSUBN = WN / WNITER;

    const uint thread_idx_in_warp = threadIdx.x % WARPSIZE;
    const uint thread_col_in_warp = thread_idx_in_warp % (WSUBN / TN);
    const uint thread_row_in_warp = thread_idx_in_warp / (WSUBN / TN);

    __shared__ float tile_a[BM * BK];
    __shared__ float tile_b[BK * BN];

    A = &A[block_row * BM * K];
    B = &B[block_col * BN];
    C = &C[(block_row * BM + warp_row * WM) * N + block_col * BN + warp_col * WN];

    const uint inner_row_a = threadIdx.x / (BK / 4);
    const uint inner_col_a = threadIdx.x % (BK / 4);
    constexpr uint row_stride_a = (NUM_THREADS * 4) / BK;
    const uint inner_row_b = threadIdx.x / (BN / 4);
    const uint inner_col_b = threadIdx.x % (BN / 4);
    constexpr uint row_stride_b = NUM_THREADS / (BN / 4);

    float thread_results[WMITER * TM * WNITER * TN] = {0.0f};
    float register_m[WMITER * TM] = {0.0f};
    float register_n[WNITER * TN] = {0.0f};

    for (uint block_k_idx = 0; block_k_idx < (uint)K; block_k_idx += BK) {
        load_from_gmem_fp32<BM, BN, BK, row_stride_a, row_stride_b>(
            N, K, A, B, tile_a, tile_b, inner_row_a, inner_col_a, inner_row_b, inner_col_b);
        __syncthreads();
        process_warp_tile<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM, TN>(
            register_m, register_n, thread_results, tile_a, tile_b, warp_row, warp_col,
            thread_row_in_warp, thread_col_in_warp);
        A += BK;
        B += BK * N;
        __syncthreads();
    }

    for (uint wsub_row_idx = 0; wsub_row_idx < WMITER; ++wsub_row_idx) {
        for (uint wsub_col_idx = 0; wsub_col_idx < WNITER; ++wsub_col_idx) {
            float* matrix_c_interim =
                C + (wsub_row_idx * WSUBM) * N + wsub_col_idx * WSUBN;
            for (uint res_idx_m = 0; res_idx_m < TM; res_idx_m += 1) {
                for (uint res_idx_n = 0; res_idx_n < TN; res_idx_n += 4) {
                    const int res_idx = (int)((wsub_row_idx * TM + res_idx_m) * (WNITER * TN) +
                                              wsub_col_idx * TN + res_idx_n);
                    float4 out = {thread_results[res_idx + 0], thread_results[res_idx + 1],
                                  thread_results[res_idx + 2], thread_results[res_idx + 3]};
                    reinterpret_cast<float4*>(
                        &matrix_c_interim[(thread_row_in_warp * TM + res_idx_m) * N +
                                          thread_col_in_warp * TN + res_idx_n])[0] = out;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// WMMA Tensor Core GEMM (FP16 in, FP32 acc/out)
// Block [256×128] → Warp grid [4×4] → WMMA tiles [4×2] per warp → m16n16k16
// ---------------------------------------------------------------------------
template <const int BLOCK_ROW_WARPS, const int BLOCK_COL_WARPS, const int WARP_ROW_TILES,
          const int WARP_COL_TILES, const int WMMA_M, const int WMMA_N, const int WMMA_K,
          const int NUM_THREADS, const int DOUBLE_BUFFER = 0>
__global__ void __launch_bounds__(NUM_THREADS)
    sgemm_wmma_kernel(const half* matrix_a, const half* matrix_b, float* matrix_c, int num_rows_a,
                      int num_cols_b, int num_cols_a) {
    constexpr int BLOCK_ROW_TILES = WARP_ROW_TILES * BLOCK_ROW_WARPS;
    constexpr int BLOCK_COL_TILES = WARP_COL_TILES * BLOCK_COL_WARPS;
    constexpr int BM = BLOCK_ROW_TILES * WMMA_M;
    constexpr int BN = BLOCK_COL_TILES * WMMA_N;
    constexpr int BK = WMMA_K;
    constexpr int STAGES = DOUBLE_BUFFER ? 2 : 1;

    const uint warp_id = threadIdx.x / WARPSIZE;
    const uint warp_row = warp_id / BLOCK_COL_WARPS;
    const uint warp_col = warp_id % BLOCK_COL_WARPS;

    __shared__ half tile_a[STAGES][BM * BK];
    __shared__ half tile_b[STAGES][BK * BN];

    const half* global_a = matrix_a;
    const half* global_b = matrix_b;
    float* global_c = matrix_c;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag[WARP_ROW_TILES]
                                                                           [WARP_COL_TILES];

#pragma unroll
    for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_COL_TILES; ++j) {
            wmma::fill_fragment(acc_frag[i][j], 0.0f);
        }
    }

    auto load_stage = [&](int stage, int block_k_idx) {
        half* smem_a = tile_a[stage];
        half* smem_b = tile_b[stage];
        for (int idx = threadIdx.x; idx < BM * BK; idx += NUM_THREADS) {
            int row = idx / BK;
            int col = idx % BK;
            int global_row = blockIdx.y * BM + row;
            int global_col = block_k_idx + col;
            smem_a[row * BK + col] = global_a[global_row * num_cols_a + global_col];
        }
        for (int idx = threadIdx.x; idx < BK * BN; idx += NUM_THREADS) {
            int row = idx / BN;
            int col = idx % BN;
            int global_row = block_k_idx + row;
            int global_col = blockIdx.x * BN + col;
            smem_b[col * BK + row] = global_b[global_row * num_cols_b + global_col];
        }
    };

    auto compute_stage = [&](int stage) {
        const half* smem_a = tile_a[stage];
        const half* smem_b = tile_b[stage];
#pragma unroll
        for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
            for (int j = 0; j < WARP_COL_TILES; ++j) {
                int a_tile_row = warp_row * WARP_ROW_TILES + i;
                int b_tile_col = warp_col * WARP_COL_TILES + j;
                const half* a_tile_ptr = smem_a + (a_tile_row * WMMA_M) * BK;
                const half* b_tile_ptr = smem_b + (b_tile_col * WMMA_N) * BK;
                wmma::load_matrix_sync(a_frag, a_tile_ptr, BK);
                wmma::load_matrix_sync(b_frag, b_tile_ptr, BK);
                wmma::mma_sync(acc_frag[i][j], a_frag, b_frag, acc_frag[i][j]);
            }
        }
    };

    if constexpr (DOUBLE_BUFFER) {
        load_stage(0, 0);
        __syncthreads();

        for (int block_k_idx = 0; block_k_idx < num_cols_a; block_k_idx += BK) {
            int cur = (block_k_idx / BK) % 2;
            int nxt = 1 - cur;
            if (block_k_idx + BK < num_cols_a) {
                load_stage(nxt, block_k_idx + BK);
            }
            __syncthreads();
            compute_stage(cur);
            __syncthreads();
        }
    } else {
        for (int block_k_idx = 0; block_k_idx < num_cols_a; block_k_idx += BK) {
            load_stage(0, block_k_idx);
            __syncthreads();
            compute_stage(0);
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_COL_TILES; ++j) {
            int c_tile_row = warp_row * WARP_ROW_TILES + i;
            int c_tile_col = warp_col * WARP_COL_TILES + j;
            int global_row = blockIdx.y * BM + c_tile_row * WMMA_M;
            int global_col = blockIdx.x * BN + c_tile_col * WMMA_N;
            float* c_ptr = global_c + global_row * num_cols_b + global_col;
            wmma::store_matrix_sync(c_ptr, acc_frag[i][j], num_cols_b, wmma::mem_row_major);
        }
    }
}

// ---------------------------------------------------------------------------
// WMMA + cp.async double-buffer pipeline (global -> shared overlap with compute)
// ---------------------------------------------------------------------------
template <const int BLOCK_ROW_WARPS, const int BLOCK_COL_WARPS, const int WARP_ROW_TILES,
          const int WARP_COL_TILES, const int WMMA_M, const int WMMA_N, const int WMMA_K,
          const int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS)
    sgemm_wmma_cpasync_kernel(const half* matrix_a, const half* matrix_b, float* matrix_c,
                              int num_rows_a, int num_cols_b, int num_cols_a) {
    constexpr int BLOCK_ROW_TILES = WARP_ROW_TILES * BLOCK_ROW_WARPS;
    constexpr int BLOCK_COL_TILES = WARP_COL_TILES * BLOCK_COL_WARPS;
    constexpr int BM = BLOCK_ROW_TILES * WMMA_M;
    constexpr int BN = BLOCK_COL_TILES * WMMA_N;
    constexpr int BK = WMMA_K;
    constexpr int ELEMS_PER_COPY = CP_ASYNC_BYTES / (int)sizeof(half);

    const uint warp_id = threadIdx.x / WARPSIZE;
    const uint warp_row = warp_id / BLOCK_COL_WARPS;
    const uint warp_col = warp_id % BLOCK_COL_WARPS;

    __shared__ __align__(16) half tile_a[2][BM * BK];
    __shared__ __align__(16) half tile_b_rm[2][BK * BN];  // row-major staging for cp.async
    __shared__ __align__(16) half tile_b[2][BK * BN];     // col-major for WMMA

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag[WARP_ROW_TILES]
                                                                           [WARP_COL_TILES];

#pragma unroll
    for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_COL_TILES; ++j) {
            wmma::fill_fragment(acc_frag[i][j], 0.0f);
        }
    }

    auto issue_load = [&](int stage, int block_k_idx) {
        half* smem_a = tile_a[stage];
        half* smem_b_rm = tile_b_rm[stage];
        const half* block_a = matrix_a + blockIdx.y * BM * num_cols_a + block_k_idx;
        const half* block_b = matrix_b + block_k_idx * num_cols_b + blockIdx.x * BN;

        for (int idx = threadIdx.x * ELEMS_PER_COPY; idx < BM * BK;
             idx += NUM_THREADS * ELEMS_PER_COPY) {
            int row = idx / BK;
            int col = idx % BK;
            cp_async_cg_16(&smem_a[idx], block_a + row * num_cols_a + col);
        }
        for (int idx = threadIdx.x * ELEMS_PER_COPY; idx < BK * BN;
             idx += NUM_THREADS * ELEMS_PER_COPY) {
            int row = idx / BN;
            int col = idx % BN;
            cp_async_cg_16(&smem_b_rm[idx], block_b + row * num_cols_b + col);
        }
        cp_async_commit_group();
    };

    auto transpose_b = [&](int stage) {
        const half* smem_b_rm = tile_b_rm[stage];
        half* smem_b = tile_b[stage];
        for (int idx = threadIdx.x; idx < BK * BN; idx += NUM_THREADS) {
            int row = idx / BN;
            int col = idx % BN;
            smem_b[col * BK + row] = smem_b_rm[idx];
        }
    };

    auto compute_stage = [&](int stage) {
        const half* smem_a = tile_a[stage];
        const half* smem_b = tile_b[stage];
#pragma unroll
        for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
            for (int j = 0; j < WARP_COL_TILES; ++j) {
                int a_tile_row = warp_row * WARP_ROW_TILES + i;
                int b_tile_col = warp_col * WARP_COL_TILES + j;
                const half* a_tile_ptr = smem_a + (a_tile_row * WMMA_M) * BK;
                const half* b_tile_ptr = smem_b + (b_tile_col * WMMA_N) * BK;
                wmma::load_matrix_sync(a_frag, a_tile_ptr, BK);
                wmma::load_matrix_sync(b_frag, b_tile_ptr, BK);
                wmma::mma_sync(acc_frag[i][j], a_frag, b_frag, acc_frag[i][j]);
            }
        }
    };

    issue_load(0, 0);
    cp_async_wait_group_0();
    __syncthreads();
    transpose_b(0);
    __syncthreads();

    for (int block_k_idx = 0; block_k_idx < num_cols_a; block_k_idx += BK) {
        int cur = (block_k_idx / BK) % 2;
        int nxt = 1 - cur;
        if (block_k_idx + BK < num_cols_a) {
            issue_load(nxt, block_k_idx + BK);
        }
        compute_stage(cur);
        if (block_k_idx + BK < num_cols_a) {
            cp_async_wait_group_0();
        }
        __syncthreads();
        if (block_k_idx + BK < num_cols_a) {
            transpose_b(nxt);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_COL_TILES; ++j) {
            int c_tile_row = warp_row * WARP_ROW_TILES + i;
            int c_tile_col = warp_col * WARP_COL_TILES + j;
            int global_row = blockIdx.y * BM + c_tile_row * WMMA_M;
            int global_col = blockIdx.x * BN + c_tile_col * WMMA_N;
            float* c_ptr = matrix_c + global_row * num_cols_b + global_col;
            wmma::store_matrix_sync(c_ptr, acc_frag[i][j], num_cols_b, wmma::mem_row_major);
        }
    }
}

// ---------------------------------------------------------------------------
// WMMA + cp.async optimized: padded smem, row-major B (no transpose pass)
// ---------------------------------------------------------------------------
template <const int BLOCK_ROW_WARPS, const int BLOCK_COL_WARPS, const int WARP_ROW_TILES,
          const int WARP_COL_TILES, const int WMMA_M, const int WMMA_N, const int WMMA_K,
          const int NUM_THREADS, const int BK_TILE, const int PAD, const int STAGES>
__global__ void __launch_bounds__(NUM_THREADS)
    sgemm_wmma_cpasync_opt_kernel(const half* matrix_a, const half* matrix_b, float* matrix_c,
                                  int num_rows_a, int num_cols_b, int num_cols_a) {
    static_assert(STAGES >= 1 && STAGES <= 2, "STAGES must be 1 or 2");
    constexpr int BLOCK_ROW_TILES = WARP_ROW_TILES * BLOCK_ROW_WARPS;
    constexpr int BLOCK_COL_TILES = WARP_COL_TILES * BLOCK_COL_WARPS;
    constexpr int BM = BLOCK_ROW_TILES * WMMA_M;
    constexpr int BN = BLOCK_COL_TILES * WMMA_N;
    constexpr int BK = BK_TILE;
    constexpr int A_STRIDE = BK + PAD;
    constexpr int B_STRIDE = BN + PAD;
    constexpr int ELEMS_PER_COPY = CP_ASYNC_BYTES / (int)sizeof(half);

    const uint warp_id = threadIdx.x / WARPSIZE;
    const uint warp_row = warp_id / BLOCK_COL_WARPS;
    const uint warp_col = warp_id % BLOCK_COL_WARPS;

    __shared__ __align__(16) half tile_a[STAGES][BM * A_STRIDE];
    __shared__ __align__(16) half tile_b[STAGES][BK * B_STRIDE];

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag[WARP_ROW_TILES]
                                                                           [WARP_COL_TILES];

#pragma unroll
    for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_COL_TILES; ++j) {
            wmma::fill_fragment(acc_frag[i][j], 0.0f);
        }
    }

    auto issue_load = [&](int stage, int block_k_idx) {
        half* smem_a = tile_a[stage];
        half* smem_b = tile_b[stage];
        const half* block_a = matrix_a + blockIdx.y * BM * num_cols_a + block_k_idx;
        const half* block_b = matrix_b + block_k_idx * num_cols_b + blockIdx.x * BN;

        for (int idx = threadIdx.x * ELEMS_PER_COPY; idx < BM * BK;
             idx += NUM_THREADS * ELEMS_PER_COPY) {
            int row = idx / BK;
            int col = idx % BK;
            cp_async_cg_16(&smem_a[row * A_STRIDE + col], block_a + row * num_cols_a + col);
        }
        for (int idx = threadIdx.x * ELEMS_PER_COPY; idx < BK * BN;
             idx += NUM_THREADS * ELEMS_PER_COPY) {
            int row = idx / BN;
            int col = idx % BN;
            cp_async_cg_16(&smem_b[row * B_STRIDE + col], block_b + row * num_cols_b + col);
        }
        cp_async_commit_group();
    };

    auto compute_stage = [&](int stage) {
        const half* smem_a = tile_a[stage];
        const half* smem_b = tile_b[stage];
#pragma unroll
        for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
            for (int j = 0; j < WARP_COL_TILES; ++j) {
                int a_tile_row = warp_row * WARP_ROW_TILES + i;
                int b_tile_col = warp_col * WARP_COL_TILES + j;
#pragma unroll
                for (int k_off = 0; k_off < BK; k_off += WMMA_K) {
                    const half* a_tile_ptr = smem_a + (a_tile_row * WMMA_M) * A_STRIDE + k_off;
                    const half* b_tile_ptr = smem_b + k_off * B_STRIDE + b_tile_col * WMMA_N;
                    wmma::load_matrix_sync(a_frag, a_tile_ptr, A_STRIDE);
                    wmma::load_matrix_sync(b_frag, b_tile_ptr, B_STRIDE);
                    wmma::mma_sync(acc_frag[i][j], a_frag, b_frag, acc_frag[i][j]);
                }
            }
        }
    };

    issue_load(0, 0);
    cp_async_wait_group_0();
    __syncthreads();

    if constexpr (STAGES == 1) {
        for (int block_k_idx = 0; block_k_idx < num_cols_a; block_k_idx += BK) {
            if (block_k_idx > 0) {
                issue_load(0, block_k_idx);
                cp_async_wait_group_0();
                __syncthreads();
            }
            compute_stage(0);
            __syncthreads();
        }
    } else {
        for (int block_k_idx = 0; block_k_idx < num_cols_a; block_k_idx += BK) {
            int cur = (block_k_idx / BK) % STAGES;
            int nxt = 1 - cur;
            if (block_k_idx + BK < num_cols_a) {
                issue_load(nxt, block_k_idx + BK);
            }
            compute_stage(cur);
            if (block_k_idx + BK < num_cols_a) {
                cp_async_wait_group_0();
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_COL_TILES; ++j) {
            int c_tile_row = warp_row * WARP_ROW_TILES + i;
            int c_tile_col = warp_col * WARP_COL_TILES + j;
            int global_row = blockIdx.y * BM + c_tile_row * WMMA_M;
            int global_col = blockIdx.x * BN + c_tile_col * WMMA_N;
            float* c_ptr = matrix_c + global_row * num_cols_b + global_col;
            wmma::store_matrix_sync(c_ptr, acc_frag[i][j], num_cols_b, wmma::mem_row_major);
        }
    }
}

// ---------------------------------------------------------------------------
// WMMA + cp.async + register double-buffer on K (smem -> reg pipeline)
// ---------------------------------------------------------------------------
template <const int BLOCK_ROW_WARPS, const int BLOCK_COL_WARPS, const int WARP_ROW_TILES,
          const int WARP_COL_TILES, const int WMMA_M, const int WMMA_N, const int WMMA_K,
          const int NUM_THREADS, const int BK_TILE, const int PAD, const int STAGES,
          const int MIN_BLOCKS_PER_SM>
__global__ void __launch_bounds__(NUM_THREADS, MIN_BLOCKS_PER_SM)
    sgemm_wmma_cpasync_regbuf_kernel(const half* matrix_a, const half* matrix_b, float* matrix_c,
                                     int num_rows_a, int num_cols_b, int num_cols_a) {
    static_assert(STAGES >= 1 && STAGES <= 2, "STAGES must be 1 or 2");
    constexpr int BLOCK_ROW_TILES = WARP_ROW_TILES * BLOCK_ROW_WARPS;
    constexpr int BLOCK_COL_TILES = WARP_COL_TILES * BLOCK_COL_WARPS;
    constexpr int BM = BLOCK_ROW_TILES * WMMA_M;
    constexpr int BN = BLOCK_COL_TILES * WMMA_N;
    constexpr int BK = BK_TILE;
    constexpr int A_STRIDE = BK + PAD;
    constexpr int B_STRIDE = BN + PAD;
    constexpr int ELEMS_PER_COPY = CP_ASYNC_BYTES / (int)sizeof(half);
    constexpr int K_TILES = BK / WMMA_K;

    const uint warp_id = threadIdx.x / WARPSIZE;
    const uint warp_row = warp_id / BLOCK_COL_WARPS;
    const uint warp_col = warp_id % BLOCK_COL_WARPS;

    extern __shared__ __align__(16) half smem_pool[];
    half* tile_a = smem_pool;
    half* tile_b = tile_a + STAGES * BM * A_STRIDE;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[2];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[2];
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag[WARP_ROW_TILES]
                                                                           [WARP_COL_TILES];

#pragma unroll
    for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_COL_TILES; ++j) {
            wmma::fill_fragment(acc_frag[i][j], 0.0f);
        }
    }

    auto issue_load = [&](int stage, int block_k_idx) {
        half* smem_a = tile_a + stage * BM * A_STRIDE;
        half* smem_b = tile_b + stage * BK * B_STRIDE;
        const half* block_a = matrix_a + blockIdx.y * BM * num_cols_a + block_k_idx;
        const half* block_b = matrix_b + block_k_idx * num_cols_b + blockIdx.x * BN;

        for (int idx = threadIdx.x * ELEMS_PER_COPY; idx < BM * BK;
             idx += NUM_THREADS * ELEMS_PER_COPY) {
            int row = idx / BK;
            int col = idx % BK;
            cp_async_cg_16(&smem_a[row * A_STRIDE + col], block_a + row * num_cols_a + col);
        }
        for (int idx = threadIdx.x * ELEMS_PER_COPY; idx < BK * BN;
             idx += NUM_THREADS * ELEMS_PER_COPY) {
            int row = idx / BN;
            int col = idx % BN;
            cp_async_cg_16(&smem_b[row * B_STRIDE + col], block_b + row * num_cols_b + col);
        }
        cp_async_commit_group();
    };

    auto load_ab_frag = [&](int buf, const half* smem_a, const half* smem_b, int a_tile_row,
                            int b_tile_col, int k_off) {
        const half* a_tile_ptr = smem_a + (a_tile_row * WMMA_M) * A_STRIDE + k_off;
        const half* b_tile_ptr = smem_b + k_off * B_STRIDE + b_tile_col * WMMA_N;
        wmma::load_matrix_sync(a_frag[buf], a_tile_ptr, A_STRIDE);
        wmma::load_matrix_sync(b_frag[buf], b_tile_ptr, B_STRIDE);
    };

    auto compute_stage = [&](int stage) {
        const half* smem_a = tile_a + stage * BM * A_STRIDE;
        const half* smem_b = tile_b + stage * BK * B_STRIDE;
#pragma unroll
        for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
            for (int j = 0; j < WARP_COL_TILES; ++j) {
                int a_tile_row = warp_row * WARP_ROW_TILES + i;
                int b_tile_col = warp_col * WARP_COL_TILES + j;

                load_ab_frag(0, smem_a, smem_b, a_tile_row, b_tile_col, 0);
#pragma unroll
                for (int kt = 0; kt < K_TILES; ++kt) {
                    int cur = kt & 1;
                    int nxt = 1 - cur;
                    if (kt + 1 < K_TILES) {
                        load_ab_frag(nxt, smem_a, smem_b, a_tile_row, b_tile_col,
                                     (kt + 1) * WMMA_K);
                    }
                    wmma::mma_sync(acc_frag[i][j], a_frag[cur], b_frag[cur], acc_frag[i][j]);
                }
            }
        }
    };

    issue_load(0, 0);
    cp_async_wait_group_0();
    __syncthreads();

    if constexpr (STAGES == 1) {
        for (int block_k_idx = 0; block_k_idx < num_cols_a; block_k_idx += BK) {
            if (block_k_idx > 0) {
                issue_load(0, block_k_idx);
                cp_async_wait_group_0();
                __syncthreads();
            }
            compute_stage(0);
            __syncthreads();
        }
    } else {
        for (int block_k_idx = 0; block_k_idx < num_cols_a; block_k_idx += BK) {
            int cur = (block_k_idx / BK) % STAGES;
            int nxt = 1 - cur;
            if (block_k_idx + BK < num_cols_a) {
                issue_load(nxt, block_k_idx + BK);
            }
            compute_stage(cur);
            if (block_k_idx + BK < num_cols_a) {
                cp_async_wait_group_0();
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_COL_TILES; ++j) {
            int c_tile_row = warp_row * WARP_ROW_TILES + i;
            int c_tile_col = warp_col * WARP_COL_TILES + j;
            int global_row = blockIdx.y * BM + c_tile_row * WMMA_M;
            int global_col = blockIdx.x * BN + c_tile_col * WMMA_N;
            float* c_ptr = matrix_c + global_row * num_cols_b + global_col;
            wmma::store_matrix_sync(c_ptr, acc_frag[i][j], num_cols_b, wmma::mem_row_major);
        }
    }
}

// ---------------------------------------------------------------------------
// Advanced: swizzle + ldmatrix + inter-warp A/B load split + 3-stage cp.async
// ---------------------------------------------------------------------------
template <const int BLOCK_ROW_WARPS, const int BLOCK_COL_WARPS, const int WARP_ROW_TILES,
          const int WARP_COL_TILES, const int WMMA_M, const int WMMA_N, const int WMMA_K,
          const int NUM_THREADS, const int BK_TILE, const int PAD, const int STAGES>
__global__ void __launch_bounds__(NUM_THREADS, 1)
    sgemm_wmma_cpasync_adv_kernel(const half* matrix_a, const half* matrix_b, float* matrix_c,
                                  int num_rows_a, int num_cols_b, int num_cols_a) {
    static_assert(STAGES >= 2 && STAGES <= 3, "STAGES must be 2 or 3");
    constexpr int BLOCK_ROW_TILES = WARP_ROW_TILES * BLOCK_ROW_WARPS;
    constexpr int BLOCK_COL_TILES = WARP_COL_TILES * BLOCK_COL_WARPS;
    constexpr int BM = BLOCK_ROW_TILES * WMMA_M;
    constexpr int BN = BLOCK_COL_TILES * WMMA_N;
    constexpr int BK = BK_TILE;
    constexpr int A_STRIDE = BK + PAD;
    constexpr int B_STRIDE = BN + PAD;
    constexpr int ELEMS_PER_COPY = CP_ASYNC_BYTES / (int)sizeof(half);
    constexpr int K_TILES = BK / WMMA_K;
    constexpr int TOTAL_WARPS = BLOCK_ROW_WARPS * BLOCK_COL_WARPS;

    const uint warp_id = threadIdx.x / WARPSIZE;
    const uint lane_id = threadIdx.x % WARPSIZE;
    const uint warp_row = warp_id / BLOCK_COL_WARPS;
    const uint warp_col = warp_id % BLOCK_COL_WARPS;
    const bool load_a_warp = warp_id < (TOTAL_WARPS / 2);
    const bool load_b_warp = !load_a_warp;

    extern __shared__ __align__(16) half smem_pool[];
    half* tile_a = smem_pool;
    half* tile_b = tile_a + STAGES * BM * A_STRIDE;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[2];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[2];
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag[WARP_ROW_TILES]
                                                                           [WARP_COL_TILES];

#pragma unroll
    for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_COL_TILES; ++j) {
            wmma::fill_fragment(acc_frag[i][j], 0.0f);
        }
    }

    auto issue_load = [&](int stage, int block_k_idx) {
        half* smem_a = tile_a + stage * BM * A_STRIDE;
        half* smem_b = tile_b + stage * BK * B_STRIDE;
        const half* block_a = matrix_a + blockIdx.y * BM * num_cols_a + block_k_idx;
        const half* block_b = matrix_b + block_k_idx * num_cols_b + blockIdx.x * BN;

        const int half_warps = TOTAL_WARPS / 2;
        const int load_warp = load_a_warp ? (int)warp_id : (int)warp_id - half_warps;
        const int load_tid = load_warp * WARPSIZE + (int)lane_id;
        const int load_stride = half_warps * WARPSIZE * ELEMS_PER_COPY;

        if (load_a_warp) {
            for (int idx = load_tid * ELEMS_PER_COPY; idx < BM * BK; idx += load_stride) {
                int row = idx / BK;
                int col = idx % BK;
                cp_async_cg_16(&smem_a[row * A_STRIDE + col], block_a + row * num_cols_a + col);
            }
        }
        if (load_b_warp) {
            for (int idx = load_tid * ELEMS_PER_COPY; idx < BK * BN; idx += load_stride) {
                int row = idx / BN;
                int col = idx % BN;
                cp_async_cg_16(&smem_b[row * B_STRIDE + col], block_b + row * num_cols_b + col);
            }
        }
        cp_async_commit_group();
    };

    auto smem_a_tile = [&](const half* smem_a, int a_tile_row, int k_off) {
        return smem_a + (a_tile_row * WMMA_M) * A_STRIDE + k_off;
    };

    auto smem_b_tile = [&](const half* smem_b, int b_tile_col, int k_off) {
        return smem_b + k_off * B_STRIDE + b_tile_col * WMMA_N;
    };

    auto load_ab_frag = [&](int buf, const half* smem_a, const half* smem_b, int a_tile_row,
                            int b_tile_col, int k_off) {
        const half* a_ptr = smem_a_tile(smem_a, a_tile_row, k_off);
        const half* b_ptr = smem_b_tile(smem_b, b_tile_col, k_off);
        wmma::load_matrix_sync(a_frag[buf], a_ptr, A_STRIDE);
        wmma::load_matrix_sync(b_frag[buf], b_ptr, B_STRIDE);
    };

    auto compute_stage = [&](int stage) {
        const half* smem_a = tile_a + stage * BM * A_STRIDE;
        const half* smem_b = tile_b + stage * BK * B_STRIDE;
#pragma unroll
        for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
            for (int j = 0; j < WARP_COL_TILES; ++j) {
                int a_tile_row = warp_row * WARP_ROW_TILES + i;
                int b_tile_col = warp_col * WARP_COL_TILES + j;
                load_ab_frag(0, smem_a, smem_b, a_tile_row, b_tile_col, 0);
#pragma unroll
                for (int kt = 0; kt < K_TILES; ++kt) {
                    int cur = kt & 1;
                    int nxt = 1 - cur;
                    if (kt + 1 < K_TILES) {
                        load_ab_frag(nxt, smem_a, smem_b, a_tile_row, b_tile_col,
                                     (kt + 1) * WMMA_K);
                    }
                    wmma::mma_sync(acc_frag[i][j], a_frag[cur], b_frag[cur], acc_frag[i][j]);
                }
            }
        }
    };

    if constexpr (STAGES == 2) {
        issue_load(0, 0);
        cp_async_wait_group_0();
        __syncthreads();

        for (int block_k_idx = 0; block_k_idx < num_cols_a; block_k_idx += BK) {
            int cur = (block_k_idx / BK) % 2;
            int nxt = 1 - cur;
            if (block_k_idx + BK < num_cols_a) {
                issue_load(nxt, block_k_idx + BK);
            }
            compute_stage(cur);
            if (block_k_idx + BK < num_cols_a) {
                cp_async_wait_group_0();
            }
            __syncthreads();
        }
    } else {
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s * BK < num_cols_a) {
                issue_load(s, s * BK);
            }
        }
        cp_async_wait_group_0();
        __syncthreads();

        for (int block_k_idx = 0; block_k_idx < num_cols_a; block_k_idx += BK) {
            int cur = (block_k_idx / BK) % STAGES;
            int prefetch_k = block_k_idx + (STAGES - 1) * BK;
            int prefetch_stage = (block_k_idx / BK + STAGES - 1) % STAGES;
            if (prefetch_k < num_cols_a) {
                issue_load(prefetch_stage, prefetch_k);
            }
            compute_stage(cur);
            cp_async_wait_group_1();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < WARP_ROW_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WARP_COL_TILES; ++j) {
            int c_tile_row = warp_row * WARP_ROW_TILES + i;
            int c_tile_col = warp_col * WARP_COL_TILES + j;
            int global_row = blockIdx.y * BM + c_tile_row * WMMA_M;
            int global_col = blockIdx.x * BN + c_tile_col * WMMA_N;
            float* c_ptr = matrix_c + global_row * num_cols_b + global_col;
            wmma::store_matrix_sync(c_ptr, acc_frag[i][j], num_cols_b, wmma::mem_row_major);
        }
    }
}

constexpr size_t cpasync_opt_smem_bytes(int bm, int bk, int bn, int pad, int stages) {
    size_t a_bytes = (size_t)stages * bm * (bk + pad) * sizeof(half);
    size_t b_bytes = (size_t)stages * bk * (bn + pad) * sizeof(half);
    return a_bytes + b_bytes;
}

template <typename Kernel, int NUM_THREADS, int BM, int BK, int BN, int PAD, int STAGES>
void configure_kernel_smem(Kernel kernel) {
    size_t smem = cpasync_opt_smem_bytes(BM, BK, BN, PAD, STAGES);
    if (smem > 49152) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)smem));
    }
}

template <typename Kernel, int NUM_THREADS, int SMEM_BYTES>
void print_kernel_occupancy(const char* name, Kernel kernel) {
    int min_grid = 0, block_size = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&min_grid, &block_size, kernel, SMEM_BYTES));
    int max_blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, kernel, NUM_THREADS,
                                                             SMEM_BYTES));
    printf("  occupancy %-22s block=%d smem=%dB -> max_blocks/SM=%d\n", name, block_size,
           SMEM_BYTES, max_blocks);
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------
void sgemm_cpu(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

void init_matrix(float* mat, int rows, int cols, float scale) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            mat[i * cols + j] = scale * (float)((i + j) % 17);
        }
    }
}

void float_to_half(const float* src, half* dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = __float2half(src[i]);
    }
}

bool verify_result(const float* gpu, const float* cpu, int size, float tol = 1e-2f) {
    float max_err = 0.0f;
    int bad_idx = -1;
    for (int i = 0; i < size; i++) {
        float err = fabsf(gpu[i] - cpu[i]);
        if (err > max_err) {
            max_err = err;
            bad_idx = i;
        }
    }
    if (max_err > tol) {
        fprintf(stderr, "Mismatch at idx=%d: gpu=%.6f cpu=%.6f err=%.6f (tol=%.4f)\n", bad_idx,
                gpu[bad_idx], cpu[bad_idx], max_err, tol);
        return false;
    }
    return true;
}

template <typename LaunchFn>
double bench_gflops(LaunchFn launch, int M, int N, int K, int iters) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < 10; i++) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; i++) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaDeviceSynchronize());
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 2.0 * (double)M * N * K * iters / ((double)ms / 1000.0) / 1e9;
}

double bench_cublas_gemm(cublasHandle_t handle, half* d_A, half* d_B, float* d_C, int M, int N,
                         int K, int iters) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    auto launch = [&]() {
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B, CUDA_R_16F, N, d_A,
                     CUDA_R_16F, K, &beta, d_C, CUDA_R_32F, N, CUDA_R_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };
    return bench_gflops(launch, M, N, K, iters);
}

int main(int argc, char** argv) {
    constexpr int BM = 128, BN = 128, BK = 8;
    constexpr int TM_TT = 8, TN_TT = 8;
    constexpr int NUM_THREADS_WT = 128;
    constexpr int BM_TC = 256, BN_TC = 128;
    constexpr int NUM_THREADS_TC = 512;
    constexpr size_t SMEM_REG16 = cpasync_opt_smem_bytes(BM_TC, 16, BN_TC, 8, 2);
    constexpr size_t SMEM_REG32 = cpasync_opt_smem_bytes(BM_TC, 32, BN_TC, 8, 2);
    constexpr size_t SMEM_ADV = cpasync_opt_smem_bytes(BM_TC, 32, BN_TC, 8, 3);

    int run_hand = 1;
    int run_libs = 1;
    if (argc > 1) {
        if (strcmp(argv[1], "hand") == 0) {
            run_libs = 0;
        } else if (strcmp(argv[1], "libs") == 0) {
            run_hand = 0;
        }
    }

    configure_kernel_smem<decltype(sgemm_wmma_cpasync_opt_kernel<4, 4, 4, 2, 16, 16, 16,
                                                                 NUM_THREADS_TC, 32, 8, 1>),
                          NUM_THREADS_TC, BM_TC, 32, BN_TC, 8, 1>(
        sgemm_wmma_cpasync_opt_kernel<4, 4, 4, 2, 16, 16, 16, NUM_THREADS_TC, 32, 8, 1>);
    configure_kernel_smem<decltype(sgemm_wmma_cpasync_regbuf_kernel<4, 4, 4, 2, 16, 16, 16,
                                                                      NUM_THREADS_TC, 32, 8, 2, 1>),
                          NUM_THREADS_TC, BM_TC, 32, BN_TC, 8, 2>(
        sgemm_wmma_cpasync_regbuf_kernel<4, 4, 4, 2, 16, 16, 16, NUM_THREADS_TC, 32, 8, 2, 1>);
    configure_kernel_smem<decltype(sgemm_wmma_cpasync_adv_kernel<4, 4, 4, 2, 16, 16, 16,
                                                                 NUM_THREADS_TC, 32, 8, 3>),
                          NUM_THREADS_TC, BM_TC, 32, BN_TC, 16, 3>(
        sgemm_wmma_cpasync_adv_kernel<4, 4, 4, 2, 16, 16, 16, NUM_THREADS_TC, 32, 8, 3>);

    if (run_hand) {
        printf("=== Hand-written WMMA (TFLOPS) ===\n");
        constexpr int smem32db = (int)cpasync_opt_smem_bytes(BM_TC, 32, BN_TC, 8, 2);
        constexpr int smem_adv = (int)SMEM_ADV;
        print_kernel_occupancy<
            decltype(sgemm_wmma_cpasync_regbuf_kernel<4, 4, 4, 2, 16, 16, 16, NUM_THREADS_TC, 32,
                                                      8, 2, 1>),
            NUM_THREADS_TC, smem32db>(
            "reg32db",
            sgemm_wmma_cpasync_regbuf_kernel<4, 4, 4, 2, 16, 16, 16, NUM_THREADS_TC, 32, 8, 2, 1>);
        print_kernel_occupancy<
            decltype(sgemm_wmma_cpasync_adv_kernel<4, 4, 4, 2, 16, 16, 16, NUM_THREADS_TC, 32, 8,
                                                 3>),
            NUM_THREADS_TC, smem_adv>(
            "adv 3st+iwarp",
            sgemm_wmma_cpasync_adv_kernel<4, 4, 4, 2, 16, 16, 16, NUM_THREADS_TC, 32, 8, 3>);
        printf("\n%-18s %10s %10s %10s %10s\n", "Shape", "reg32db", "adv", "adv/r32",
               "notes");
        printf("%-18s %10s %10s %10s %10s\n", "------------------", "----------", "----------",
               "----------", "----------");
        fflush(stdout);
    }

    cublasHandle_t cublas_handle = nullptr;
    if (run_libs) {
        CUBLAS_CHECK(cublasCreate(&cublas_handle));
        cublasSetMathMode(cublas_handle, CUBLAS_TENSOR_OP_MATH);
    }

    struct Case {
        int m, n, k;
        int iters;
        int verify_cpu;
    };
    Case cases[] = {{256, 256, 64, 200, 1},
                    {1024, 1024, 256, 100, 1},
                    {4096, 4096, 512, 30, 0},
                    {8192, 8192, 1024, 10, 0}};

    bool all_ok = true;

    auto setup_case = [&](Case c, float** h_A, float** h_B, float** h_C, float** h_ref, half** h_Ah,
                          half** h_Bh, float** d_A, float** d_B, float** d_C, half** d_Ah,
                          half** d_Bh, dim3* grid_tc, dim3* block_tc) -> int {
        if (c.m % BM || c.n % BN || c.k % BK || c.k % 4 || c.n % 4) return 0;
        if (c.m % BM_TC || c.n % BN_TC || c.k % 16) return 0;

        size_t sa = (size_t)c.m * c.k;
        size_t sb = (size_t)c.k * c.n;
        size_t sc = (size_t)c.m * c.n;

        *h_A = (float*)malloc(sa * sizeof(float));
        *h_B = (float*)malloc(sb * sizeof(float));
        *h_C = (float*)malloc(sc * sizeof(float));
        *h_ref = (float*)malloc(sc * sizeof(float));
        *h_Ah = (half*)malloc(sa * sizeof(half));
        *h_Bh = (half*)malloc(sb * sizeof(half));

        init_matrix(*h_A, c.m, c.k, 0.01f);
        init_matrix(*h_B, c.k, c.n, 0.02f);
        if (c.verify_cpu) {
            sgemm_cpu(*h_A, *h_B, *h_ref, c.m, c.n, c.k);
        }
        float_to_half(*h_A, *h_Ah, sa);
        float_to_half(*h_B, *h_Bh, sb);

        CUDA_CHECK(cudaMalloc(d_A, sa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(d_B, sb * sizeof(float)));
        CUDA_CHECK(cudaMalloc(d_C, sc * sizeof(float)));
        CUDA_CHECK(cudaMalloc(d_Ah, sa * sizeof(half)));
        CUDA_CHECK(cudaMalloc(d_Bh, sb * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(*d_A, *h_A, sa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(*d_B, *h_B, sb * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(*d_Ah, *h_Ah, sa * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(*d_Bh, *h_Bh, sb * sizeof(half), cudaMemcpyHostToDevice));

        *grid_tc = dim3(CEIL(c.n, BN_TC), CEIL(c.m, BM_TC));
        *block_tc = dim3(NUM_THREADS_TC);
        return 1;
    };

    auto teardown_case = [&](float* h_A, float* h_B, float* h_C, float* h_ref, half* h_Ah,
                             half* h_Bh, float* d_A, float* d_B, float* d_C, half* d_Ah,
                             half* d_Bh) {
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        cudaFree(d_Ah);
        cudaFree(d_Bh);
        free(h_A);
        free(h_B);
        free(h_C);
        free(h_ref);
        free(h_Ah);
        free(h_Bh);
    };

    if (run_hand) {
        for (Case c : cases) {
            float *h_A = nullptr, *h_B = nullptr, *h_C = nullptr, *h_ref = nullptr;
            half *h_Ah = nullptr, *h_Bh = nullptr;
            float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
            half *d_Ah = nullptr, *d_Bh = nullptr;
            dim3 grid_tc, block_tc;
            if (!setup_case(c, &h_A, &h_B, &h_C, &h_ref, &h_Ah, &h_Bh, &d_A, &d_B, &d_C, &d_Ah, &d_Bh,
                            &grid_tc, &block_tc)) {
                continue;
            }

            if (c.verify_cpu) {
                CUDA_CHECK(cudaMemset(d_C, 0, (size_t)c.m * c.n * sizeof(float)));
                sgemm_wmma_cpasync_regbuf_kernel<4, 4, 4, 2, 16, 16, 16, NUM_THREADS_TC, 32, 8, 2,
                                                 1><<<grid_tc, block_tc, SMEM_REG32>>>(
                    d_Ah, d_Bh, d_C, c.m, c.n, c.k);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_C, d_C, (size_t)c.m * c.n * sizeof(float),
                                      cudaMemcpyDeviceToHost));
                all_ok &= verify_result(h_C, h_ref, c.m * c.n, 0.5f);

                if (c.k % 32 == 0) {
                    CUDA_CHECK(cudaMemset(d_C, 0, (size_t)c.m * c.n * sizeof(float)));
                    sgemm_wmma_cpasync_adv_kernel<4, 4, 4, 2, 16, 16, 16, NUM_THREADS_TC, 32, 8, 3>
                        <<<grid_tc, block_tc, SMEM_ADV>>>(d_Ah, d_Bh, d_C, c.m, c.n, c.k);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaMemcpy(h_C, d_C, (size_t)c.m * c.n * sizeof(float),
                                          cudaMemcpyDeviceToHost));
                    all_ok &= verify_result(h_C, h_ref, c.m * c.n, 0.5f);
                }
            }

            auto launch_reg32 = [&]() {
                sgemm_wmma_cpasync_regbuf_kernel<4, 4, 4, 2, 16, 16, 16, NUM_THREADS_TC, 32, 8, 2, 1>
                    <<<grid_tc, block_tc, SMEM_REG32>>>(d_Ah, d_Bh, d_C, c.m, c.n, c.k);
            };
            auto launch_adv = [&]() {
                sgemm_wmma_cpasync_adv_kernel<4, 4, 4, 2, 16, 16, 16, NUM_THREADS_TC, 32, 8, 3>
                    <<<grid_tc, block_tc, SMEM_ADV>>>(d_Ah, d_Bh, d_C, c.m, c.n, c.k);
            };

            if (c.k % 32 == 0) {
                double gf_reg32 = bench_gflops(launch_reg32, c.m, c.n, c.k, c.iters);
                double gf_adv = bench_gflops(launch_adv, c.m, c.n, c.k, c.iters);
                printf("%4dx%4dx%4d       %10.1f %10.1f %9.2fx  3st+iwarp (iters=%d)\n",
                       c.m, c.n, c.k, gf_reg32 / 1000.0, gf_adv / 1000.0, gf_adv / gf_reg32,
                       c.iters);
            } else {
                printf("%4dx%4dx%4d            n/a        n/a       n/a  need K%%32=0\n", c.m, c.n,
                       c.k);
            }
            fflush(stdout);
            teardown_case(h_A, h_B, h_C, h_ref, h_Ah, h_Bh, d_A, d_B, d_C, d_Ah, d_Bh);
        }
        printf("\nHand-written correctness: %s\n\n", all_ok ? "ALL PASS" : "FAIL");
    }

    if (run_libs) {
        printf("=== Library GEMM (TFLOPS) ===\n");
        printf("%-18s %12s %12s %12s %12s\n", "Shape", "cuBLAS", "cuBLASLt", "CUTLASS",
               "best tile");
        printf("%-18s %12s %12s %12s %12s\n", "------------------", "------------", "------------",
               "------------", "------------");
        fflush(stdout);

        for (Case c : cases) {
            float *h_A = nullptr, *h_B = nullptr, *h_C = nullptr, *h_ref = nullptr;
            half *h_Ah = nullptr, *h_Bh = nullptr;
            float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
            half *d_Ah = nullptr, *d_Bh = nullptr;
            dim3 grid_tc, block_tc;
            (void)grid_tc;
            (void)block_tc;
            if (!setup_case(c, &h_A, &h_B, &h_C, &h_ref, &h_Ah, &h_Bh, &d_A, &d_B, &d_C, &d_Ah, &d_Bh,
                            &grid_tc, &block_tc)) {
                continue;
            }

            double gf_cublas =
                bench_cublas_gemm(cublas_handle, d_Ah, d_Bh, d_C, c.m, c.n, c.k, c.iters);
            double gf_cublaslt = bench_cublaslt_gemm(d_Ah, d_Bh, d_C, c.m, c.n, c.k, c.iters);
            int best_cutlass = 0;
            double gf_cutlass =
                bench_cutlass_sweep(d_Ah, d_Bh, d_C, c.m, c.n, c.k, c.iters, &best_cutlass);
            printf("%4dx%4dx%4d       %12.1f %12.1f %12.1f %12s  (iters=%d)\n", c.m, c.n, c.k,
                   gf_cublas / 1000.0, gf_cublaslt / 1000.0, gf_cutlass / 1000.0,
                   cutlass_variant_name(best_cutlass), c.iters);
            fflush(stdout);
            teardown_case(h_A, h_B, h_C, h_ref, h_Ah, h_Bh, d_A, d_B, d_C, d_Ah, d_Bh);
        }
        cublasDestroy(cublas_handle);
    }

    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
