#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/layout/matrix.h"

using ElementA = cutlass::half_t;
using ElementB = cutlass::half_t;
using ElementC = float;
using ElementAccumulator = float;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::RowMajor;
using LayoutC = cutlass::layout::RowMajor;

template <int M_, int N_, int K_, int Stages>
using CutlassGemmShape = cutlass::gemm::device::Gemm<
    ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, ElementAccumulator,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<M_, N_, K_>, cutlass::gemm::GemmShape<64, 64, K_>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<ElementC, 4, ElementAccumulator,
                                                 ElementAccumulator>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, Stages>;

using CutlassGemmDefault = CutlassGemmShape<128, 256, 64, 3>;
using CutlassGemm128 = CutlassGemmShape<128, 128, 64, 3>;
using CutlassGemm256 = CutlassGemmShape<256, 128, 64, 4>;
using CutlassGemm64 = CutlassGemmShape<64, 256, 64, 3>;

template <typename Gemm>
static double bench_cutlass_impl(Gemm& gemm, int M, int N, int K, int iters) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    for (int i = 0; i < 10; i++) {
        gemm();
    }
    cudaDeviceSynchronize();
    cudaEventRecord(start);
    for (int i = 0; i < iters; i++) {
        gemm();
    }
    cudaEventRecord(stop);
    cudaDeviceSynchronize();
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 2.0 * (double)M * N * K * iters / ((double)ms / 1000.0) / 1e9;
}

template <typename Gemm>
static double run_cutlass_variant(half* A, half* B, float* C, int M, int N, int K, int iters) {
    ElementA* ptr_a = reinterpret_cast<ElementA*>(A);
    ElementB* ptr_b = reinterpret_cast<ElementB*>(B);
    Gemm gemm;
    typename Gemm::Arguments args({M, N, K}, {ptr_a, K}, {ptr_b, N}, {C, N}, {C, N}, {1.0f, 0.0f});
    if (gemm(args) != cutlass::Status::kSuccess) {
        return -1.0;
    }
    return bench_cutlass_impl(gemm, M, N, K, iters);
}

extern "C" double bench_cutlass_gemm(half* A, half* B, float* C, int M, int N, int K, int iters,
                                     int variant) {
    switch (variant) {
        case 0:
            return run_cutlass_variant<CutlassGemmDefault>(A, B, C, M, N, K, iters);
        case 1:
            return run_cutlass_variant<CutlassGemm256>(A, B, C, M, N, K, iters);
        case 2:
            return run_cutlass_variant<CutlassGemm128>(A, B, C, M, N, K, iters);
        case 3:
            return run_cutlass_variant<CutlassGemm64>(A, B, C, M, N, K, iters);
        default:
            return -1.0;
    }
}

extern "C" double bench_cutlass_sweep(half* A, half* B, float* C, int M, int N, int K, int iters,
                                      int* best_variant_out) {
    double best = -1.0;
    int best_v = 0;
    for (int v = 0; v < 4; v++) {
        double g = bench_cutlass_gemm(A, B, C, M, N, K, iters, v);
        if (g > best) {
            best = g;
            best_v = v;
        }
    }
    if (best_variant_out) {
        *best_variant_out = best_v;
    }
    return best;
}

extern "C" const char* cutlass_variant_name(int variant) {
    switch (variant) {
        case 0:
            return "128x256x64 s3";
        case 1:
            return "256x128x64 s4";
        case 2:
            return "128x128x64 s3";
        case 3:
            return "64x256x64 s3";
        default:
            return "unknown";
    }
}
