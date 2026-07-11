#include <cuda_runtime.h>

__device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ float block_reduce_sum(float val) {
    __shared__ float warp_sums[32];
    __shared__ float total;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        warp_sums[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        val = (lane < (blockDim.x + 31) / 32) ? warp_sums[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            total = val;
        }
    }
    __syncthreads();
    return total;
}

__global__ void token_embedding_kernel(const int* token_ids, const int* position_ids,
                                       const float* token_embeddings,
                                       const float* position_embeddings, const float* gamma,
                                       const float* beta, float* output, int B, int T, int D,
                                       float eps) {
    int b = blockIdx.x / T;
    int t = blockIdx.x % T;
    if (b >= B || t >= T) {
        return;
    }

    int token_id = token_ids[b * T + t];
    int pos_id = position_ids[t];

    const float* tok_row = token_embeddings + (size_t)token_id * D;
    const float* pos_row = position_embeddings + (size_t)pos_id * D;
    float* out_row = output + ((size_t)b * T + t) * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sum += tok_row[d] + pos_row[d];
    }
    float mean = block_reduce_sum(sum) / static_cast<float>(D);

    float sq_sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = tok_row[d] + pos_row[d] - mean;
        sq_sum += diff * diff;
    }
    float inv_std = rsqrtf(block_reduce_sum(sq_sum) / static_cast<float>(D) + eps);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float x = tok_row[d] + pos_row[d];
        out_row[d] = (x - mean) * inv_std * gamma[d] + beta[d];
    }
}

// token_ids, position_ids, token_embeddings, position_embeddings, gamma, beta, output are device
// pointers
extern "C" void solve(const int* token_ids, const int* position_ids, const float* token_embeddings,
                      const float* position_embeddings, const float* gamma, const float* beta,
                      float* output, int B, int T, int V, int P, int D, float eps) {
    (void)V;
    (void)P;

    token_embedding_kernel<<<B * T, 256>>>(token_ids, position_ids, token_embeddings,
                                           position_embeddings, gamma, beta, output, B, T, D, eps);
}
