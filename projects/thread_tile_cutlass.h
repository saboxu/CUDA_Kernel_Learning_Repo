#pragma once

#include <cuda_fp16.h>

#ifdef __cplusplus
extern "C" {
#endif

double bench_cutlass_gemm(half* A, half* B, float* C, int M, int N, int K, int iters,
                          int variant);
double bench_cutlass_sweep(half* A, half* B, float* C, int M, int N, int K, int iters,
                           int* best_variant_out);
const char* cutlass_variant_name(int variant);

#ifdef __cplusplus
}
#endif
