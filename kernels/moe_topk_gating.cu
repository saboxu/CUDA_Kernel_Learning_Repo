#include <cuda_runtime.h>
#include <cfloat>

__device__ void insert_topk(float val, int idx, float* top_vals, int* top_idx, int k) {
    if (val <= top_vals[k - 1]) {
        return;
    }
    top_vals[k - 1] = val;
    top_idx[k - 1] = idx;
    for (int j = k - 1; j > 0; --j) {
        if (top_vals[j] > top_vals[j - 1]) {
            float tv = top_vals[j];
            top_vals[j] = top_vals[j - 1];
            top_vals[j - 1] = tv;
            int ti = top_idx[j];
            top_idx[j] = top_idx[j - 1];
            top_idx[j - 1] = ti;
        } else {
            break;
        }
    }
}

__device__ void softmax_topk(const float* top_vals, float* top_weights, int k) {
    const float max_val = top_vals[0];
    float sum = 0.0f;
    for (int j = 0; j < k; ++j) {
        top_weights[j] = expf(top_vals[j] - max_val);
        sum += top_weights[j];
    }
    for (int j = 0; j < k; ++j) {
        top_weights[j] /= sum;
    }
}

__global__ void moe_topk_gating_kernel(const float* logits, float* topk_weights, int* topk_indices,
                                       int M, int E, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) {
        return;
    }

    const float* row_logits = logits + (size_t)row * E;
    float* row_weights = topk_weights + (size_t)row * k;
    int* row_indices = topk_indices + (size_t)row * k;

    float top_vals[32];
    int top_idx[32];
    for (int j = 0; j < k; ++j) {
        top_vals[j] = -FLT_MAX;
        top_idx[j] = -1;
    }

    for (int e = 0; e < E; ++e) {
        insert_topk(row_logits[e], e, top_vals, top_idx, k);
    }

    softmax_topk(top_vals, row_weights, k);
    for (int j = 0; j < k; ++j) {
        row_indices[j] = top_idx[j];
    }
}

// logits, topk_weights, topk_indices are device pointers
extern "C" void solve(const float* logits, float* topk_weights, int* topk_indices, int M, int E,
                      int k) {
    const int block = 256;
    const int grid = (M + block - 1) / block;
    moe_topk_gating_kernel<<<grid, block>>>(logits, topk_weights, topk_indices, M, E, k);
}
