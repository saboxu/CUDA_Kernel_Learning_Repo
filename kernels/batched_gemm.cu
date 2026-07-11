#include <cuda_runtime.h>

#define CEIL(a, b) (((a) + (b) - 1) / (b))

template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void batched_sgemm_thread_tile_kernel(const float* A, const float* B, float* C, int BATCH,
                                                 int M, int N, int K) {
    const int batch_idx = blockIdx.z;
    if (batch_idx >= BATCH) {
        return;
    }

    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int block_row_thread = BN / TN;
    const int thread_num = block_row_thread * (BM / TM);

    const int tx = (threadIdx.x % block_row_thread) * TN;
    const int ty = (threadIdx.x / block_row_thread) * TM;

    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    const size_t batch_a_offset = (size_t)batch_idx * M * K;
    const size_t batch_b_offset = (size_t)batch_idx * K * N;
    const size_t batch_c_offset = (size_t)batch_idx * M * N;

    A = A + batch_a_offset + (size_t)by * BM * K;
    B = B + batch_b_offset + (size_t)bx * BN;
    C = C + batch_c_offset + (size_t)by * BM * N + (size_t)bx * BN;

    const int a_tile_row = threadIdx.x / BK;
    const int a_tile_col = threadIdx.x % BK;
    const int a_tile_stride = thread_num / BK;

    const int b_tile_row = threadIdx.x / BN;
    const int b_tile_col = threadIdx.x % BN;
    const int b_tile_stride = thread_num / BN;

    float accum[TM][TN] = {0.0f};

    for (int k = 0; k < K; k += BK) {
        for (int i = 0; i < BM; i += a_tile_stride) {
            const int row = a_tile_row + i;
            const int col = a_tile_col;
            float val = 0.0f;
            if (by * BM + row < M && k + col < K) {
                val = A[(size_t)row * K + col];
            }
            As[row * BK + col] = val;
        }

        for (int i = 0; i < BK; i += b_tile_stride) {
            const int row = b_tile_row + i;
            const int col = b_tile_col;
            float val = 0.0f;
            if (k + row < K && bx * BN + col < N) {
                val = B[(size_t)row * N + col];
            }
            Bs[row * BN + col] = val;
        }

        __syncthreads();

        A = A + BK;
        B = B + (size_t)BK * N;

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
        for (int col = 0; col < TN; col++) {
            const int global_row = by * BM + ty + row;
            const int global_col = bx * BN + tx + col;
            if (global_row < M && global_col < N) {
                C[(size_t)(ty + row) * N + (tx + col)] = accum[row][col];
            }
        }
    }
}

// A, B, C are device pointers
extern "C" void solve(const float* A, const float* B, float* C, int BATCH, int M, int N, int K) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 8;
    constexpr int TM = 8;
    constexpr int TN = 8;

    dim3 block(BN / TN * BM / TM);
    dim3 grid(CEIL(N, BN), CEIL(M, BM), BATCH);

    batched_sgemm_thread_tile_kernel<BM, BN, BK, TM, TN>
        <<<grid, block>>>(A, B, C, BATCH, M, N, K);
}
