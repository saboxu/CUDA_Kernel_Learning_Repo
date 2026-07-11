#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CEIL(x, y) (((x) + (y) - 1) / (y))
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = call;                                                 \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));       \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void sgemm_scalar(float* A, float* B, float* C, int M, int N, int K) {
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int block_row_thread = BN / TN;
    int thread_num = block_row_thread * (BM / TM);
    int tx = (threadIdx.x % block_row_thread) * TN;
    int ty = (threadIdx.x / block_row_thread) * TM;

    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    A = &A[by * BM * K];
    B = &B[bx * BN];
    C = &C[by * BM * N + bx * BN];

    int a_tile_row = threadIdx.x / BK;
    int a_tile_col = threadIdx.x % BK;
    int a_tile_stride = thread_num / BK;
    int b_tile_row = threadIdx.x / BN;
    int b_tile_col = threadIdx.x % BN;
    int b_tile_stride = thread_num / BN;

    float accum[TM][TN] = {0.0f};
    for (int k = 0; k < K; k += BK) {
        for (int i = 0; i < BM; i += a_tile_stride) {
            As[(a_tile_row + i) * BK + a_tile_col] = A[(a_tile_row + i) * K + a_tile_col];
        }
        for (int i = 0; i < BK; i += b_tile_stride) {
            Bs[(b_tile_row + i) * BN + b_tile_col] = B[(b_tile_row + i) * N + b_tile_col];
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
        for (int col = 0; col < TN; col++) {
            C[(ty + row) * N + (tx + col)] = accum[row][col];
        }
    }
}

template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void sgemm_float4(float* A, float* B, float* C, int M, int N, int K) {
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

double bench_scalar(float* d_A, float* d_B, float* d_C, dim3 grid, dim3 block,
                    int M, int N, int K, int iters) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < 10; i++) {
        sgemm_scalar<128, 128, 8, 8, 8><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; i++) {
        sgemm_scalar<128, 128, 8, 8, 8><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    double flops = 2.0 * (double)M * N * K * iters;
    return flops / ((double)ms / 1000.0) / 1e9;
}

double bench_float4(float* d_A, float* d_B, float* d_C, dim3 grid, dim3 block,
                    int M, int N, int K, int iters) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < 10; i++) {
        sgemm_float4<128, 128, 8, 8, 8><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; i++) {
        sgemm_float4<128, 128, 8, 8, 8><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    double flops = 2.0 * (double)M * N * K * iters;
    return flops / ((double)ms / 1000.0) / 1e9;
}

int main() {
    const int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
    const int iters = 200;
    dim3 block(BM / TM * BN / TN);

    struct Case { int M, N, K; };
    Case cases[] = {{256, 256, 64}, {1024, 1024, 256}, {4096, 4096, 512}, {8192, 8192, 1024}};

    printf("BM=%d BN=%d BK=%d TM=%d TN=%d, iters=%d\n\n", BM, BN, BK, TM, TN, iters);
    printf("%-24s %12s %12s %10s\n", "Shape (M,N,K)", "Scalar GFLOPS", "Float4 GFLOPS", "Speedup");
    printf("%-24s %12s %12s %10s\n", "------------------------", "------------", "------------", "----------");

    for (auto c : cases) {
        dim3 grid(CEIL(c.N, BN), CEIL(c.M, BM));
        size_t sa = (size_t)c.M * c.K, sb = (size_t)c.K * c.N, sc = (size_t)c.M * c.N;
        float *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, sa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_B, sb * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_C, sc * sizeof(float)));

        double g_scalar = bench_scalar(d_A, d_B, d_C, grid, block, c.M, c.N, c.K, iters);
        CUDA_CHECK(cudaGetLastError());
        double g_float4 = bench_float4(d_A, d_B, d_C, grid, block, c.M, c.N, c.K, iters);
        CUDA_CHECK(cudaGetLastError());

        printf("%4d x %4d x %4d       %12.2f %12.2f %9.2fx\n",
               c.M, c.N, c.K, g_scalar, g_float4, g_float4 / g_scalar);

        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
    }

    return 0;
}
