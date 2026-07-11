#include <cuda_runtime.h>
#include <cstdint>

#define CEIL(a, b) (((a) + (b) - 1) / (b))

__device__ __forceinline__ int8_t quantize_output(int32_t acc, float scale_A, float scale_B,
                                                  float scale_C, int zero_point_C) {
    float val = static_cast<float>(acc) * scale_A * scale_B / scale_C +
                static_cast<float>(zero_point_C);
    int rounded = static_cast<int>(roundf(val));
    if (rounded > 127) return 127;
    if (rounded < -128) return -128;
    return static_cast<int8_t>(rounded);
}

template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void int8_gemm_kernel(const int8_t* A, const int8_t* B, int8_t* C, int M, int N, int K,
                                 float scale_A, float scale_B, float scale_C, int zero_point_A,
                                 int zero_point_B, int zero_point_C) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int block_row_thread = BN / TN;
    const int thread_num = block_row_thread * (BM / TM);

    const int tx = (threadIdx.x % block_row_thread) * TN;
    const int ty = (threadIdx.x / block_row_thread) * TM;

    __shared__ int8_t As[BM * BK];
    __shared__ int8_t Bs[BK * BN];

    A = A + (size_t)by * BM * K;
    B = B + (size_t)bx * BN;
    C = C + (size_t)by * BM * N + (size_t)bx * BN;

    const int a_tile_row = threadIdx.x / BK;
    const int a_tile_col = threadIdx.x % BK;
    const int a_tile_stride = thread_num / BK;

    const int b_tile_row = threadIdx.x / BN;
    const int b_tile_col = threadIdx.x % BN;
    const int b_tile_stride = thread_num / BN;

    int32_t accum[TM][TN] = {0};

    for (int k = 0; k < K; k += BK) {
        for (int i = 0; i < BM; i += a_tile_stride) {
            int row = a_tile_row + i;
            int col = a_tile_col;
            int8_t val = static_cast<int8_t>(zero_point_A);
            if (by * BM + row < M && k + col < K) {
                val = A[(size_t)row * K + col];
            }
            As[row * BK + col] = val;
        }

        for (int i = 0; i < BK; i += b_tile_stride) {
            int row = b_tile_row + i;
            int col = b_tile_col;
            int8_t val = static_cast<int8_t>(zero_point_B);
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
                    int32_t a_val = static_cast<int32_t>(As[(ty + row) * BK + i]) -
                                    static_cast<int32_t>(zero_point_A);
                    int32_t b_val = static_cast<int32_t>(Bs[i * BN + (tx + col)]) -
                                    static_cast<int32_t>(zero_point_B);
                    accum[row][col] += a_val * b_val;
                }
            }
        }

        __syncthreads();
    }

    for (int row = 0; row < TM; row++) {
        for (int col = 0; col < TN; col++) {
            int global_row = by * BM + ty + row;
            int global_col = bx * BN + tx + col;
            if (global_row < M && global_col < N) {
                int8_t out =
                    quantize_output(accum[row][col], scale_A, scale_B, scale_C, zero_point_C);
                C[(size_t)(ty + row) * N + (tx + col)] = out;
            }
        }
    }
}

// A, B, C are device pointers
extern "C" void solve(const int8_t* A, const int8_t* B, int8_t* C, int M, int N, int K,
                      float scale_A, float scale_B, float scale_C, int zero_point_A,
                      int zero_point_B, int zero_point_C) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 8;
    constexpr int TM = 8;
    constexpr int TN = 8;

    dim3 block(BN / TN * BM / TM);
    dim3 grid(CEIL(N, BN), CEIL(M, BM));

    int8_gemm_kernel<BM, BN, BK, TM, TN><<<grid, block>>>(
        A, B, C, M, N, K, scale_A, scale_B, scale_C, zero_point_A, zero_point_B, zero_point_C);
    cudaDeviceSynchronize();
}
