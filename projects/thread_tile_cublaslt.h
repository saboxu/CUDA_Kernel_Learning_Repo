#pragma once

#include <cuda_fp16.h>

#ifdef __cplusplus
extern "C" {
#endif

double bench_cublaslt_gemm(half* A, half* B, float* C, int M, int N, int K, int iters);

#ifdef __cplusplus
}
#endif
