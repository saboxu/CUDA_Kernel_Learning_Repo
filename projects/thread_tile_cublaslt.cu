#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

static double bench_ms(int iters, int M, int N, int K, cublasLtHandle_t lt,
                       cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a_desc,
                       cublasLtMatrixLayout_t b_desc, cublasLtMatrixLayout_t c_desc,
                       half* A, half* B, float* C, const cublasLtMatmulAlgo_t* algo,
                       void* workspace, size_t workspace_size) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int i = 0; i < 10; i++) {
        if (cublasLtMatmul(lt, op, &alpha, A, a_desc, B, b_desc, &beta, C, c_desc, C, c_desc, algo,
                           workspace, workspace_size, 0) != CUBLAS_STATUS_SUCCESS) {
            return -1.0;
        }
    }
    cudaDeviceSynchronize();
    cudaEventRecord(start);
    for (int i = 0; i < iters; i++) {
        if (cublasLtMatmul(lt, op, &alpha, A, a_desc, B, b_desc, &beta, C, c_desc, C, c_desc, algo,
                           workspace, workspace_size, 0) != CUBLAS_STATUS_SUCCESS) {
            return -1.0;
        }
    }
    cudaEventRecord(stop);
    cudaDeviceSynchronize();
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 2.0 * (double)M * N * K * iters / ((double)ms / 1000.0) / 1e9;
}

extern "C" double bench_cublaslt_gemm(half* A, half* B, float* C, int M, int N, int K,
                                      int iters) {
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    void* workspace = nullptr;
    double best_gflops = -1.0;

    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
        return -1.0;
    }

    cublasComputeType_t compute = CUBLAS_COMPUTE_32F;
    cudaDataType_t scale_type = CUDA_R_32F;
    if (cublasLtMatmulDescCreate(&op, compute, scale_type) != CUBLAS_STATUS_SUCCESS) {
        cublasLtDestroy(lt);
        return -1.0;
    }

    cublasOperation_t trans_a = CUBLAS_OP_N;
    cublasOperation_t trans_b = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));

    cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    if (cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16F, M, K, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16F, K, N, N) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32F, M, N, N) != CUBLAS_STATUS_SUCCESS) {
        goto cleanup;
    }
    cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
    cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
    cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));

    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        goto cleanup;
    }

    {
        size_t workspace_limit = 32 * 1024 * 1024;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &workspace_limit, sizeof(workspace_limit));

        const int req = 5;
        cublasLtMatmulHeuristicResult_t results[req];
        int found = 0;
        if (cublasLtMatmulAlgoGetHeuristic(lt, op, a_desc, b_desc, c_desc, c_desc, pref, req,
                                           results, &found) != CUBLAS_STATUS_SUCCESS ||
            found == 0) {
            goto cleanup;
        }

        int best_idx = 0;
        double best = 0.0;
        for (int i = 0; i < found; i++) {
            size_t ws_size = results[i].workspaceSize;
            if (ws_size > workspace_limit) {
                continue;
            }
            void* ws = nullptr;
            if (ws_size > 0 && cudaMalloc(&ws, ws_size) != cudaSuccess) {
                continue;
            }
            double gflops = bench_ms(iters, M, N, K, lt, op, a_desc, b_desc, c_desc, A, B, C,
                                     &results[i].algo, ws, ws_size);
            if (ws) {
                cudaFree(ws);
            }
            if (gflops > best) {
                best = gflops;
                best_idx = i;
            }
        }

        size_t ws_size = results[best_idx].workspaceSize;
        if (ws_size > 0) {
            if (cudaMalloc(&workspace, ws_size) != cudaSuccess) {
                goto cleanup;
            }
        }
        best_gflops = bench_ms(iters, M, N, K, lt, op, a_desc, b_desc, c_desc, A, B, C,
                               &results[best_idx].algo, workspace, ws_size);
    }

cleanup:
    if (workspace) cudaFree(workspace);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
    if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
    if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
    if (op) cublasLtMatmulDescDestroy(op);
    if (lt) cublasLtDestroy(lt);
    return best_gflops;
}
